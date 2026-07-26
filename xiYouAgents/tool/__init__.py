"""工具系统 — BaseTool, ToolRegistry, builtin tools, MCP adapter."""

from .base import BaseTool
from .registry import ToolRegistry
from .builtins import CalculatorTool, WebSearchTool, MockSearchTool, WeatherTool, TimeTool
from .mcp_adapter import MCPToolWrapper, discover_mcp_tools

__all__ = [
    "BaseTool",
    "ToolRegistry",
    "CalculatorTool",
    "WebSearchTool",
    "MockSearchTool",
    "WeatherTool",
    "TimeTool",
    "MCPToolWrapper",
    "discover_mcp_tools",
]
