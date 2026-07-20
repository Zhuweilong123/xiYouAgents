"""
工具格式适配器 — Anthropic 和 OpenAI 格式互相转换.

当前为接口预留实现 (生成正确的 schema 结构).
后续接入真实 API 时，extract_tool_calls 从原始响应中解析.
"""

from typing import Any

from .interfaces import ToolAdapter, ToolDefinition


class AnthropicToolAdapter(ToolAdapter):
    """
    Anthropic Claude tool_use 格式适配器.

    Anthropic 格式:
      {
        "name": "tool_name",
        "description": "...",
        "input_schema": {  # JSON Schema
          "type": "object",
          "properties": {...},
          "required": [...]
        }
      }
    """

    def adapt(self, tools: list[ToolDefinition]) -> list[dict[str, Any]]:
        result = []
        for tool in tools:
            result.append({
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters if tool.parameters else {
                    "type": "object",
                    "properties": {},
                },
            })
        return result

    def extract_tool_calls(self, raw: Any) -> list[dict[str, Any]]:
        """
        从 Anthropic 原始响应中提取 tool_use blocks.

        预留接口 — 接入真实 API 后实现.
        """
        # Anthropic content block 中含 type="tool_use" 的 block
        if hasattr(raw, "content"):
            result = []
            for block in raw.content:
                if hasattr(block, "type") and block.type == "tool_use":
                    result.append({
                        "id": getattr(block, "id", ""),
                        "name": getattr(block, "name", ""),
                        "arguments": getattr(block, "input", {}),
                    })
            return result
        return []


class OpenAIToolAdapter(ToolAdapter):
    """
    OpenAI function calling 格式适配器.

    OpenAI 格式:
      {
        "type": "function",
        "function": {
          "name": "tool_name",
          "description": "...",
          "parameters": { ... }  # JSON Schema
        }
      }
    """

    def adapt(self, tools: list[ToolDefinition]) -> list[dict[str, Any]]:
        result = []
        for tool in tools:
            result.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters if tool.parameters else {
                        "type": "object",
                        "properties": {},
                    },
                },
            })
        return result

    def extract_tool_calls(self, raw: Any) -> list[dict[str, Any]]:
        """
        从 OpenAI 原始响应中提取 tool_calls.

        预留接口 — 接入真实 API 后实现.
        """
        if hasattr(raw, "tool_calls") and raw.tool_calls:
            result = []
            for tc in raw.tool_calls:
                result.append({
                    "id": getattr(tc, "id", ""),
                    "name": getattr(tc.function, "name", "") if hasattr(tc, "function") else tc.get("function", {}).get("name", ""),
                    "arguments": getattr(tc.function, "arguments", "{}") if hasattr(tc, "function") else tc.get("function", {}).get("arguments", "{}"),
                })
            return result
        return []
