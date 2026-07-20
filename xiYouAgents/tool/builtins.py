"""
Built-in tools — 示例工具，用于演示和测试.
"""

import ast
import operator as op
from typing import Any

from pydantic import BaseModel, Field

from .base import BaseTool


# ---------------------------------------------------------------------------
# Calculator
# ---------------------------------------------------------------------------

class CalculatorInput(BaseModel):
    """计算器工具的输入参数."""
    expression: str = Field(description="数学表达式，如 '2 + 3 * 4' 或 'sqrt(16)'")


class CalculatorTool(BaseTool):
    """
    安全的数学表达式计算器.

    支持: +, -, *, /, //, %, **, (), abs, round, min, max, sqrt
    """

    name = "calculator"
    description = "计算数学表达式。支持 + - * / ** sqrt abs round 等基本运算。"
    parameters_schema = CalculatorInput

    # 允许的操作符和函数
    _allowed_ops: dict[str, Any] = {
        ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul,
        ast.Div: op.truediv, ast.FloorDiv: op.floordiv,
        ast.Mod: op.mod, ast.Pow: op.pow, ast.USub: op.neg,
    }
    _allowed_funcs: dict[str, Any] = {
        "abs": abs, "round": round, "min": min, "max": max,
        "sqrt": lambda x: x ** 0.5,
    }

    async def execute(self, expression: str) -> str:
        try:
            tree = ast.parse(expression, mode="eval")
            result = self._eval_node(tree.body)
            return str(result)
        except Exception as exc:
            return f"Error: {exc}"

    def _eval_node(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            op_func = self._allowed_ops.get(type(node.op))
            if op_func is None:
                raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
            return op_func(left, right)
        if isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand)
            op_func = self._allowed_ops.get(type(node.op))
            if op_func is None:
                raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
            return op_func(operand)
        if isinstance(node, ast.Call):
            func_name = node.func.id if isinstance(node.func, ast.Name) else str(node.func)
            func = self._allowed_funcs.get(func_name)
            if func is None:
                raise ValueError(f"Unsupported function: {func_name}")
            args = [self._eval_node(a) for a in node.args]
            return func(*args)
        raise ValueError(f"Unsupported expression: {type(node).__name__}")


# ---------------------------------------------------------------------------
# MockSearch
# ---------------------------------------------------------------------------

class SearchInput(BaseModel):
    """搜索工具的输入参数."""
    query: str = Field(description="搜索查询字符串")


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------

class WeatherInput(BaseModel):
    """天气查询工具的输入参数."""
    city: str = Field(
        default="",
        description="城市名称，如 '北京' 或 'Beijing'。留空则自动定位当前城市。",
    )


class WeatherTool(BaseTool):
    """天气查询工具 — 通过 wttr.in 免费 API 获取实时天气数据.

    支持智能容错:
      - 未指定城市 → IP 定位 → 查询本地天气
      - 城市名拼写错误 → 返回具体错误，不捏造数据
    """

    name = "get_weather"
    description = (
        "查询指定城市的实时天气信息。不填城市名则自动获取当前所在地天气。"
        "返回天气状况、温度、体感温度、湿度、风力、能见度。"
    )
    parameters_schema = WeatherInput

    _WEATHER_URL = "https://wttr.in/{city}?format=j1"
    _IP_LOCATE_URL = "http://ip-api.com/json/"
    _LOCATION_KEYWORDS = {"本地", "当前", "这里", "当前位置", "本地天气", ""}

    @staticmethod
    def _is_local_request(city: str) -> bool:
        return city.strip() in WeatherTool._LOCATION_KEYWORDS

    @staticmethod
    async def _locate_by_ip() -> str | None:
        """通过 IP 定位获取当前城市名. 失败返回 None."""
        import json
        import urllib.request
        from urllib.error import URLError

        try:
            req = urllib.request.Request(
                WeatherTool._IP_LOCATE_URL,
                headers={"User-Agent": "xiYouAgents/1.0"},
            )
            resp = urllib.request.urlopen(req, timeout=5)
            data = json.loads(resp.read().decode())
            city = data.get("city", "")
            country = data.get("country", "")
            region = data.get("regionName", "")
            if city:
                return f"{city},{country}" if country else city
            if region:
                return f"{region},{country}" if country else region
            return None
        except (URLError, json.JSONDecodeError, KeyError):
            return None

    @staticmethod
    def _parse_weather(city: str, data: dict) -> str:
        """解析 wttr.in 的 j1 格式 JSON."""
        current = data.get("current_condition", [{}])[0]
        if not current:
            return f"城市 '{city}' 未找到天气数据，请检查城市名拼写。"

        temp = current.get("temp_C", "N/A")
        feels = current.get("FeelsLikeC", "N/A")
        humidity = current.get("humidity", "N/A")
        desc = current.get("weatherDesc", [{}])[0].get("value", "未知")
        wind_speed = current.get("windspeedKmph", "N/A")
        wind_dir = current.get("winddir16Point", "N/A")
        visibility = current.get("visibility", "N/A")

        return (
            f"城市: {city}\n"
            f"天气: {desc}\n"
            f"温度: {temp}°C  (体感 {feels}°C)\n"
            f"湿度: {humidity}%\n"
            f"风力: {wind_dir} {wind_speed} km/h\n"
            f"能见度: {visibility} km"
        )

    @staticmethod
    def _fetch_json(url: str, timeout: int = 10) -> dict:
        """HTTP GET → 解析 JSON."""
        import json
        import urllib.request

        req = urllib.request.Request(url, headers={"User-Agent": "xiYouAgents/1.0"})
        resp = urllib.request.urlopen(req, timeout=timeout)
        return json.loads(resp.read().decode())

    async def execute(self, city: str = "") -> str:
        import urllib.parse
        import json
        from urllib.error import URLError

        # ── 智能定位: 未指定城市 → IP 定位 ──
        located_from = None
        if self._is_local_request(city):
            located = await self._locate_by_ip()
            if located is None:
                return (
                    "天气查询失败: 未指定城市且 IP 定位失败。\n"
                    "提示: 请明确指定城市名，如 '北京' 或 'Shanghai'。"
                )
            located_from = city.strip() or "(未指定)"
            city = located

        # ── 查询天气 ──
        encoded = urllib.parse.quote(city)
        url = self._WEATHER_URL.format(city=encoded)

        try:
            data = self._fetch_json(url)
            result = self._parse_weather(city, data)

            if located_from is not None:
                result = (
                    f"[自动定位] 未指定城市，已通过 IP 定位到: {city}\n"
                    f"{'─' * 30}\n"
                    f"{result}"
                )

            return result
        except URLError as exc:
            return f"天气查询失败 (网络错误): {exc}\n提示: 请检查网络连接后重试。"
        except (json.JSONDecodeError, KeyError, IndexError) as exc:
            return f"天气查询失败 (数据解析错误): {exc}"


# ---------------------------------------------------------------------------
# Current Time
# ---------------------------------------------------------------------------

class TimeInput(BaseModel):
    """时间查询工具的输入参数."""
    timezone_offset: str = Field(
        default="+8",
        description="时区偏移量，如 '+8' 表示北京时间。不填默认东八区。",
    )


class TimeTool(BaseTool):
    """当前时间查询工具."""

    name = "get_current_time"
    description = "获取当前日期和时间。可指定时区偏移量，默认返回北京时间。"
    parameters_schema = TimeInput

    async def execute(self, timezone_offset: str = "+8") -> str:
        from datetime import datetime, timezone, timedelta
        try:
            hours = int(timezone_offset)
        except (ValueError, TypeError):
            hours = 8
        tz = timezone(timedelta(hours=hours))
        now = datetime.now(tz)
        weekdays = ["一", "二", "三", "四", "五", "六", "日"]
        return (
            f"日期: {now.strftime('%Y年%m月%d日')}\n"
            f"时间: {now.strftime('%H:%M:%S')}\n"
            f"星期: {weekdays[now.weekday()]}\n"
            f"时区: UTC{timezone_offset}"
        )


# ---------------------------------------------------------------------------
# MockSearch
# ---------------------------------------------------------------------------

class MockSearchTool(BaseTool):
    """模拟搜索工具 — 返回固定的假搜索结果."""

    name = "web_search"
    description = "搜索互联网获取信息。输入搜索查询，返回相关结果摘要。"
    parameters_schema = SearchInput

    _fake_results: dict[str, str] = {
        "python": "Python 是一种解释型、面向对象的高级编程语言。",
        "design pattern": "设计模式是软件设计中常见问题的可复用解决方案。",
        "agent": "AI Agent 是能够自主感知环境并采取行动实现目标的智能系统。",
    }

    async def execute(self, query: str) -> str:
        query_lower = query.lower()
        for key, result in self._fake_results.items():
            if key in query_lower:
                return f"[MockSearch] {result}"
        return f"[MockSearch] No results found for: {query}"
