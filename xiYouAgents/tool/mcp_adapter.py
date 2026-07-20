"""
MCP 适配器 — 将 Model Context Protocol 工具包装为框架 BaseTool.

当前为接口预留:
  - MCPToolWrapper:  包装单个 MCP 工具定义
  - discover_mcp_tools: 从 MCP Server 发现工具列表

后续接入 MCP SDK 后实现真实的协议通信.
"""

from typing import Any, ClassVar, Optional

from pydantic import BaseModel, Field, create_model

from .base import BaseTool
from ..model.interfaces import ToolDefinition


class MCPToolWrapper(BaseTool):
    """
    将 MCP 工具定义包装为框架 BaseTool.

    接收 MCP 协议中的工具描述 (name, description, inputSchema),
    动态创建 Pydantic 参数模型.

    Usage:
        mcp_tool_def = {
            "name": "get_weather",
            "description": "获取城市天气",
            "inputSchema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
        tool = MCPToolWrapper.from_mcp_definition(mcp_tool_def)
        reg.register(tool)
    """

    name: ClassVar[str] = ""
    description: ClassVar[str] = ""
    parameters_schema: ClassVar[type[BaseModel]] = BaseModel

    def __init__(self, mcp_client: Any = None):
        """
        Args:
            mcp_client: MCP 客户端实例 (预留). 为 None 时 execute() 抛出 NotImplementedError.
        """
        self._mcp_client = mcp_client

    @classmethod
    def from_mcp_definition(
        cls,
        tool_def: dict[str, Any],
        mcp_client: Any = None,
    ) -> "MCPToolWrapper":
        """
        从 MCP 工具定义字典创建包装器实例.

        Args:
            tool_def:    MCP 工具定义 (name, description, inputSchema)
            mcp_client:  MCP 客户端 (可选)

        Returns:
            配置好的 MCPToolWrapper 子类实例
        """
        name = tool_def.get("name", "unknown_tool")
        description = tool_def.get("description", "")
        input_schema = tool_def.get("inputSchema", {})

        # 从 JSON Schema 动态创建 Pydantic 模型
        pydantic_model = _json_schema_to_pydantic(input_schema, name)

        # 动态创建子类 (每个 MCP 工具一个独立子类)
        wrapper_cls = type(
            f"MCP_{name}",
            (cls,),
            {
                "name": name,
                "description": description,
                "parameters_schema": pydantic_model,
            },
        )
        return wrapper_cls(mcp_client=mcp_client)

    async def execute(self, **kwargs: Any) -> Any:
        """
        执行 MCP 工具调用.

        如果提供了 mcp_client，通过它调用远程工具。
        否则抛出 NotImplementedError.
        """
        if self._mcp_client is not None:
            # 预留: mcp_client.call_tool(self.name, kwargs)
            return await self._mcp_client.call_tool(self.name, kwargs)

        raise NotImplementedError(
            f"MCP tool '{self.name}': no mcp_client provided. "
            f"Set mcp_client to enable remote execution."
        )


def _json_schema_to_pydantic(schema: dict, tool_name: str) -> type[BaseModel]:
    """
    将 JSON Schema (MCP inputSchema) 转为 Pydantic 模型.

    仅支持顶层 type="object" + properties + required.
    """
    properties = schema.get("properties", {})
    required_fields = set(schema.get("required", []))

    field_defs: dict[str, Any] = {}
    for prop_name, prop_schema in properties.items():
        py_type = _json_type_to_python(prop_schema)
        default = ... if prop_name in required_fields else None
        description = prop_schema.get("description", "")
        field_defs[prop_name] = (py_type, Field(default=default, description=description))

    if not field_defs:
        field_defs["placeholder"] = (str, Field(default=""))

    return create_model(f"MCPInput_{tool_name}", **field_defs)


def _json_type_to_python(schema: dict) -> type:
    """JSON Schema type → Python type."""
    type_map = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "array": list,
        "object": dict,
    }
    schema_type = schema.get("type", "string")
    return type_map.get(schema_type, str)


async def discover_mcp_tools(
    server_command: str = "",
    server_args: Optional[list[str]] = None,
) -> list[MCPToolWrapper]:
    """
    从 MCP Server 发现并包装所有可用工具.

    当前为 stub 实现，返回空列表。
    后续通过 MCP JSON-RPC 协议 (tools/list) 发现。

    Args:
        server_command: MCP Server 启动命令
        server_args:   启动参数

    Returns:
        MCPToolWrapper 列表 (当前为空)
    """
    # 预留: 启动 MCP Server 子进程, 发送 tools/list 请求
    return []
