"""
Stub 模型 Provider — 用于测试和开发的确定性假模型.

不需要任何 API key 或网络连接，返回预定义响应序列。
"""

from typing import AsyncIterator, Optional

from .interfaces import ModelProvider, ModelResponse, ToolDefinition
from ..types import Message


class StubModelProvider(ModelProvider):
    """
    返回预定义响应序列的 ModelProvider.

    按顺序返回 responses 列表中的内容。用完最后一个后循环到开头。

    Usage:
        model = StubModelProvider(responses=[
            ModelResponse(content="第一步: 分析需求", finish_reason="stop"),
            ModelResponse(content="第二步: 执行方案", finish_reason="stop"),
        ])
    """

    def __init__(
        self,
        responses: Optional[list[ModelResponse | str]] = None,
        model_id: str = "stub",
    ):
        super().__init__(model_id=model_id)
        raw = responses or [
            ModelResponse(content="Stub response", finish_reason="stop"),
        ]
        # 统一转为 ModelResponse
        self._responses: list[ModelResponse] = []
        for r in raw:
            if isinstance(r, str):
                self._responses.append(ModelResponse(content=r, finish_reason="stop"))
            else:
                self._responses.append(r)
        self._index = 0

    async def generate(
        self,
        messages: list[Message],
        tools: Optional[list[ToolDefinition]] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stop: Optional[list[str]] = None,
        **kwargs,
    ) -> ModelResponse:
        resp = self._responses[self._index % len(self._responses)]
        self._index += 1
        return resp

    async def stream(
        self,
        messages: list[Message],
        tools: Optional[list[ToolDefinition]] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stop: Optional[list[str]] = None,
        **kwargs,
    ) -> AsyncIterator[ModelResponse]:
        resp = await self.generate(messages, tools, temperature, max_tokens, stop, **kwargs)
        # 按词拆分模拟流式
        words = resp.content.split()
        for i, word in enumerate(words):
            is_last = (i == len(words) - 1)
            yield ModelResponse(
                content=word + (" " if not is_last else ""),
                tool_calls=resp.tool_calls if is_last else [],
                finish_reason=resp.finish_reason if is_last else "",
                usage=resp.usage if is_last else {},
                raw=resp.raw if is_last else None,
            )
        if not words:
            yield resp

    def reset(self) -> None:
        """重置响应索引."""
        self._index = 0


class EchoModelProvider(ModelProvider):
    """
    回显模型 — 将最后一条用户消息作为响应返回.

    适合测试 Agent 的消息传递链路。
    """

    def __init__(self, model_id: str = "echo"):
        super().__init__(model_id=model_id)

    async def generate(
        self,
        messages: list[Message],
        tools: Optional[list[ToolDefinition]] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stop: Optional[list[str]] = None,
        **kwargs,
    ) -> ModelResponse:
        # 找最后一条 user 消息
        last_user = ""
        for msg in reversed(messages):
            if msg.role.value == "user":
                last_user = msg.content
                break

        # 如果消息中包含 tool 相关内容，模拟 tool call
        tool_calls = []
        if tools:
            for tool in tools:
                if tool.name.lower() in last_user.lower():
                    tool_calls.append({
                        "id": f"call_{tool.name}",
                        "name": tool.name,
                        "arguments": {},
                    })

        return ModelResponse(
            content=f"[Echo] {last_user}" if not tool_calls else "",
            tool_calls=tool_calls,
            finish_reason="tool_calls" if tool_calls else "stop",
        )

    async def stream(
        self,
        messages: list[Message],
        tools: Optional[list[ToolDefinition]] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stop: Optional[list[str]] = None,
        **kwargs,
    ) -> AsyncIterator[ModelResponse]:
        resp = await self.generate(messages, tools, temperature, max_tokens, stop, **kwargs)
        for char in resp.content:
            yield ModelResponse(content=char)
        if resp.tool_calls:
            yield ModelResponse(tool_calls=resp.tool_calls, finish_reason="tool_calls")
        if not resp.content and not resp.tool_calls:
            yield resp
