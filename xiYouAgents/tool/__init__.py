"""工具系统 — BaseTool, ToolRegistry, builtin tools, MCP adapter."""

from .base import BaseTool
from .registry import ToolRegistry
from .builtins import CalculatorTool, MockSearchTool, WeatherTool, TimeTool
from .mcp_adapter import MCPToolWrapper, discover_mcp_tools

__all__ = [
    "BaseTool",
    "ToolRegistry",
    "CalculatorTool",
    "MockSearchTool",
    "WeatherTool",
    "TimeTool",
    "MCPToolWrapper",
    "discover_mcp_tools",
]
