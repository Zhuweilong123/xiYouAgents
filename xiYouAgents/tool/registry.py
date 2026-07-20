"""
ToolRegistry — 工具注册中心.

管理所有可用工具，提供注册、查找、执行、列出定义等功能.
"""

from typing import Any, Optional

from .base import BaseTool
from ..model.interfaces import ToolDefinition


class ToolRegistry:
    """
    工具注册中心.

    支持:
      - register(tool)     注册工具
      - unregister(name)   移除工具
      - get(name)          按名获取
      - list_definitions() 获取所有工具定义 (给 LLM)
      - execute(name, **kwargs)  校验参数并执行工具

    Usage:
        reg = ToolRegistry()
        reg.register(CalculatorTool())
        reg.register(SearchTool())

        # 给模型提供工具列表
        tools_for_llm = reg.list_definitions()

        # 执行工具调用
        result = await reg.execute("calculator", expression="2+3")
    """

    def __init__(self):
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """注册工具. 同名工具会覆盖之前的."""
        if not tool.name:
            raise ValueError(f"Tool {tool!r} must have a non-empty 'name'")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        """移除工具. 不存在则静默忽略."""
        self._tools.pop(name, None)

    def get(self, name: str) -> Optional[BaseTool]:
        """按名获取工具, 不存在返回 None."""
        return self._tools.get(name)

    def list_tools(self) -> list[str]:
        """获取所有已注册工具的名称."""
        return list(self._tools.keys())

    def list_definitions(self) -> list[ToolDefinition]:
        """获取所有工具的定义 (传给 LLM)."""
        return [tool.to_definition() for tool in self._tools.values()]

    async def execute(self, tool_name: str, **kwargs: Any) -> Any:
        """
        校验参数并执行工具.

        Args:
            tool_name: 要执行的工具名称
            **kwargs:  传给工具的命名参数

        Raises:
            ValueError: 工具不存在
            pydantic.ValidationError: 参数校验失败
        """
        tool = self._tools.get(tool_name)
        if tool is None:
            raise ValueError(
                f"Tool '{tool_name}' not found. "
                f"Available: {self.list_tools()}"
            )

        # Pydantic 校验参数
        validated = tool.validate_args(**kwargs)
        return await tool.execute(**validated)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __repr__(self) -> str:
        return f"ToolRegistry(tools={self.list_tools()})"
