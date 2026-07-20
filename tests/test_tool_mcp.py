"""测试 MCP 适配器."""

import pytest

from xiYouAgents.tool.mcp_adapter import (
    MCPToolWrapper, discover_mcp_tools,
)


class TestMCPToolWrapper:
    def test_from_definition(self):
        tool_def = {
            "name": "get_weather",
            "description": "获取城市天气",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名"},
                },
                "required": ["city"],
            },
        }
        wrapper = MCPToolWrapper.from_mcp_definition(tool_def)
        assert wrapper.name == "get_weather"
        assert "城市天气" in wrapper.description

    def test_to_definition(self):
        tool_def = {
            "name": "search",
            "description": "搜索",
            "inputSchema": {"type": "object", "properties": {}},
        }
        wrapper = MCPToolWrapper.from_mcp_definition(tool_def)
        d = wrapper.to_definition()
        assert d.name == "search"

    async def test_execute_without_client_raises(self):
        tool_def = {
            "name": "remote_tool",
            "description": "远程工具",
            "inputSchema": {"type": "object", "properties": {}},
        }
        wrapper = MCPToolWrapper.from_mcp_definition(tool_def)
        with pytest.raises(NotImplementedError, match="mcp_client"):
            await wrapper.execute()

    def test_minimal_definition(self):
        """最简定义 — 无 properties 无 required."""
        tool_def = {
            "name": "minimal",
            "description": "",
            "inputSchema": {},
        }
        wrapper = MCPToolWrapper.from_mcp_definition(tool_def)
        assert wrapper.name == "minimal"


class TestDiscoverMcpTools:
    async def test_returns_empty_list(self):
        """Stub 实现 — 返回空列表."""
        tools = await discover_mcp_tools("python", ["-m", "my_mcp_server"])
        assert tools == []
