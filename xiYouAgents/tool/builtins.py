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
# WebSearch
# ---------------------------------------------------------------------------

class SearchInput(BaseModel):
    """搜索工具的输入参数."""
    query: str = Field(description="搜索查询字符串")
    max_results: int = Field(default=5, description="最大返回结果数，默认 5")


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
# WebSearch (Bing HTML scraping + ddgs fallback)
# ---------------------------------------------------------------------------

class WebSearchTool(BaseTool):
    """互联网搜索工具 — Bing 搜索结果抓取，国内网络低延迟.

    实现策略:
      1. 直接请求 Bing 搜索页，解析 HTML 提取结果 (国内 <2s)
      2. 解析失败时回退到 ddgs 库 (需 pip install ddgs)
    """

    name = "web_search"
    description = (
        "搜索互联网获取实时信息。输入搜索查询，返回相关结果摘要和链接。"
        "适用于查找最新资讯、技术文档、概念解释等。"
    )
    parameters_schema = SearchInput

    _SNIPPET_MAX_CHARS: int = 300
    _BING_URL = "https://cn.bing.com/search"

    async def execute(self, query: str, max_results: int = 5) -> str:
        """执行网络搜索."""
        import asyncio

        try:
            loop = asyncio.get_running_loop()
            results = await asyncio.wait_for(
                loop.run_in_executor(_get_search_executor(), self._search, query, max_results),
                timeout=12,
            )
        except asyncio.TimeoutError:
            return "搜索超时: Bing 请求未在 12 秒内返回，请稍后重试。"
        except Exception as exc:
            return f"搜索失败: {exc}"

        if not results:
            return f"未找到与 '{query}' 相关的结果，请尝试更换关键词。"

        lines = [f"搜索: {query}"]
        for i, r in enumerate(results, 1):
            title = r.get("title", "无标题")
            body = r.get("body", "")
            href = r.get("href", "")
            if len(body) > self._SNIPPET_MAX_CHARS:
                body = body[:self._SNIPPET_MAX_CHARS] + "…"
            lines.append(f"{i}. {title}\n   {body}\n   {href}")

        return "\n\n".join(lines)

    @staticmethod
    def _search(query: str, max_results: int) -> list[dict]:
        """同步搜索: 优先 Bing HTML 解析，失败回退 ddgs."""
        results = _search_bing(query, max_results)
        if results:
            return results
        return _search_ddgs(query, max_results)


# ======================================================================
# 搜索专用线程池 (asyncio.to_thread 默认池与 urllib 不兼容)
# ======================================================================

import concurrent.futures as _cf

_search_executor: _cf.ThreadPoolExecutor | None = None


def _get_search_executor() -> _cf.ThreadPoolExecutor:
    """懒加载搜索专用线程池，避免 asyncio 默认池的 urllib 超时问题."""
    global _search_executor
    if _search_executor is None:
        _search_executor = _cf.ThreadPoolExecutor(max_workers=2)
    return _search_executor


# ======================================================================
# Bing HTML 解析 (国内低延迟)
# ======================================================================

def _search_bing(query: str, max_results: int) -> list[dict]:
    """从 Bing 搜索结果页提取摘要."""
    import re
    import urllib.request
    import urllib.parse
    import html as _html
    import socket

    # 双重超时保障: socket 级 + urlopen 级
    socket.setdefaulttimeout(10)

    url = f"{WebSearchTool._BING_URL}?q={urllib.parse.quote(query)}"
    req = urllib.request.Request(url, headers={
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.5",
    })

    try:
        resp = urllib.request.urlopen(req, timeout=8)
        raw = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return []

    # 解码 HTML 实体 (&ensp; &#0183; 等)
    html = _html.unescape(raw)

    results: list[dict] = []
    tag_strip = re.compile(r'<[^>]+>')
    ws_norm = re.compile(r'\s+')

    # 匹配 <li class="b_algo"> ... </li>
    algo_pattern = re.compile(
        r'<li\s[^>]*class="[^"]*\bb_algo\b[^"]*"[^>]*>(.*?)</li>',
        re.DOTALL,
    )

    for algo in algo_pattern.finditer(html):
        if len(results) >= max_results:
            break
        block = algo.group(1)

        # 提取 <a href="..."><h2>标题</h2></a>
        a_match = re.search(
            r'<a[^>]+href="(https?://[^"]+)"[^>]*>(.*?)</a>',
            block, re.DOTALL,
        )
        if not a_match:
            continue

        href = a_match.group(1)
        title_raw = a_match.group(2)

        # 提取纯文本: [domain] [URL-breadcrumb] › [标题]
        full_text = tag_strip.sub(' ', title_raw)
        full_text = ws_norm.sub(' ', full_text).strip()

        # 取最后一个面包屑分隔符之后的部分作为标题
        title = full_text
        for sep in [' › ', ' » ', ' - ']:
            if sep in title:
                parts = title.rsplit(sep, 1)
                if len(parts) > 1 and len(parts[-1].strip()) >= 2:
                    title = parts[-1].strip()
                    break

        # 去掉残留的域名/URL 前缀
        title = re.sub(r'^[\w.-]+\s+', '', title)
        title = re.sub(r'^https?://\S+\s*', '', title)
        title = ws_norm.sub(' ', title).strip()

        # 如果提取后仍为空，用域名作为标题兜底
        if not title or len(title) < 2:
            from urllib.parse import urlparse
            domain = urlparse(href).netloc.replace('www.', '')
            domain = re.sub(r'^cn\.', '', domain)
            if domain:
                title = domain

        if not title or len(title) < 2:
            continue

        # 提取摘要 — 多个可能的 class
        body = ""
        for cls in ("b_caption", "b_lineclamp", "b_algoSlug", "b_attribution"):
            for m in re.finditer(
                rf'<(?:p|div)[^>]*class="[^"]*\b{cls}\b[^"]*"[^>]*>(.*?)</(?:p|div)>',
                block, re.DOTALL,
            ):
                text = tag_strip.sub('', m.group(1)).strip()
                text = ws_norm.sub(' ', text)
                if len(text) > len(body):
                    body = text

        results.append({"title": title, "body": body, "href": href})

    # 相关性过滤: 结果标题或摘要必须包含查询关键词
    # 避免 "皮亚诺公理" 搜出 "皮" 的词典条目
    if results:
        query_chars = [c for c in query if c.isalpha() or '一' <= c <= '鿿']
        if len(query_chars) >= 2:
            # 至少命中半数查询字 (最少 1 个)
            min_hits = max(1, min(3, len(query_chars) // 2))
            filtered = []
            for r in results:
                combined = (r.get("title", "") + r.get("body", "")).lower()
                hits = sum(1 for c in query_chars if c.lower() in combined)
                if hits >= min_hits:
                    filtered.append(r)
            if filtered:
                results = filtered
            # 全都不相关 → 返回空, 触发 ddgs 回退

    return results


# ======================================================================
# ddgs 回退 (国外网络 / Bing 解析失败时)
# ======================================================================

def _search_ddgs(query: str, max_results: int) -> list[dict]:
    """ddgs 库搜索 — 回退方案."""
    try:
        from ddgs import DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            return []

    try:
        with DDGS(timeout=15) as ddgs:
            return list(ddgs.text(query, max_results=max_results))
    except Exception:
        return []


# 向后兼容别名
MockSearchTool = WebSearchTool
