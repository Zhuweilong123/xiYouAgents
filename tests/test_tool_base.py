"""测试工具系统."""

import pytest

from xiYouAgents.tool import ToolRegistry, CalculatorTool, WebSearchTool, MockSearchTool
from xiYouAgents.tool.base import BaseTool
from xiYouAgents.model.interfaces import ToolDefinition

from pydantic import BaseModel, Field


# 模块级自定义工具 (供 TestCustomTool 使用)
class _GreetInput(BaseModel):
    person_name: str = Field(description="要问候的名字")


class _GreetTool(BaseTool):
    name = "greet"
    description = "向某人问好"
    parameters_schema = _GreetInput

    async def execute(self, person_name: str) -> str:
        return f"Hello, {person_name}!"


class TestCalculatorTool:
    async def test_simple_addition(self):
        tool = CalculatorTool()
        result = await tool.execute(expression="2+3")
        assert "5" in result

    async def test_complex_expression(self):
        tool = CalculatorTool()
        result = await tool.execute(expression="2 + 3 * 4")
        assert "14" in result  # 3*4=12 + 2=14

    async def test_invalid_expression(self):
        tool = CalculatorTool()
        result = await tool.execute(expression="import os")
        assert "Error" in result

    def test_to_definition(self):
        tool = CalculatorTool()
        d = tool.to_definition()
        assert isinstance(d, ToolDefinition)
        assert d.name == "calculator"
        assert "expression" in str(d.parameters)


class TestWebSearchTool:
    def test_to_definition(self):
        tool = WebSearchTool()
        d = tool.to_definition()
        assert d.name == "web_search"
        assert "query" in str(d.parameters)

    def test_backward_compat_alias(self):
        """MockSearchTool 别名仍可用."""
        tool = MockSearchTool()
        assert isinstance(tool, WebSearchTool)
        assert tool.name == "web_search"

    async def test_search_error_message(self, monkeypatch):
        """搜索超时/失败时返回明确的错误提示."""
        from xiYouAgents.tool import builtins as _m

        # 模拟 _search 抛出异常
        def mock_search(*args, **kwargs):
            raise RuntimeError("Network unreachable")

        monkeypatch.setattr(_m, "_search_bing", mock_search)
        monkeypatch.setattr(_m, "_search_ddgs", lambda *a, **k: [])
        tool = WebSearchTool()
        result = await tool.execute(query="python")
        assert "搜索失败" in result
        assert "Network unreachable" in result


class TestToolRegistry:
    def test_register_and_get(self):
        reg = ToolRegistry()
        tool = CalculatorTool()
        reg.register(tool)
        assert reg.get("calculator") is tool

    def test_list_tools(self):
        reg = ToolRegistry()
        reg.register(CalculatorTool())
        assert "calculator" in reg.list_tools()

    def test_list_definitions(self):
        reg = ToolRegistry()
        reg.register(CalculatorTool())
        defs = reg.list_definitions()
        assert len(defs) == 1
        assert isinstance(defs[0], ToolDefinition)

    async def test_execute(self):
        reg = ToolRegistry()
        reg.register(CalculatorTool())
        result = await reg.execute("calculator", expression="7*8")
        assert "56" in result

    async def test_execute_unknown_tool(self):
        reg = ToolRegistry()
        with pytest.raises(ValueError, match="not found"):
            await reg.execute("nonexistent")

    def test_contains(self):
        reg = ToolRegistry()
        reg.register(CalculatorTool())
        assert "calculator" in reg
        assert "unknown" not in reg

    def test_unregister(self):
        reg = ToolRegistry()
        reg.register(CalculatorTool())
        reg.unregister("calculator")
        assert "calculator" not in reg

    def test_len(self):
        reg = ToolRegistry()
        assert len(reg) == 0
        reg.register(CalculatorTool())
        assert len(reg) == 1

    def test_register_empty_name_raises(self):
        reg = ToolRegistry()
        # BaseTool 是抽象类，但子类可以有不填 name 的情况
        # 因为 name 是 ClassVar，用类型检查来验证
        with pytest.raises(ValueError, match="must have a non-empty"):
            # 使用一个 name 为空的 stub 子类
            class _EmptyNameTool(BaseTool):
                name = ""
                description = "empty"
                parameters_schema = BaseModel
                async def execute(self, **kwargs):
                    return ""

            reg.register(_EmptyNameTool())


class TestCustomTool:
    """演示自定义工具的定义和使用 — 使用模块级定义的 _GreetTool."""

    async def test_custom_tool_execute(self):
        tool = _GreetTool()
        result = await tool.execute(person_name="World")
        assert result == "Hello, World!"

    async def test_custom_tool_registry(self):
        reg = ToolRegistry()
        reg.register(_GreetTool())
        result = await reg.execute("greet", person_name="Claude")
        assert result == "Hello, Claude!"

    def test_custom_tool_validation(self):
        """参数校验 - 缺少必填字段."""
        with pytest.raises(Exception):  # Pydantic ValidationError
            _GreetTool.validate_args()
