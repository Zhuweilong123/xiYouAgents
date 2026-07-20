"""
DeepSeek ModelProvider — 基于 OpenAI 兼容 API.

DeepSeek API 与 OpenAI SDK 完全兼容，只需修改 base_url 即可接入。

Usage:
    provider = DeepSeekModelProvider(
        api_key="sk-xxx",
        model_id="deepseek-v4-pro",
    )
    response = await provider.generate(messages)
"""

import os
import logging
from typing import AsyncIterator, Optional

from .interfaces import ModelProvider, ModelResponse, ToolDefinition
from ..types import Message, Role

logger = logging.getLogger(__name__)


class DeepSeekModelProvider(ModelProvider):
    """
    DeepSeek 模型 Provider — OpenAI SDK 兼容模式.

    支持 generate() 和 stream()，自动将框架的 Message 转换为 OpenAI 格式.

    Parameters:
        api_key:   DeepSeek API key (默认从环境变量 DEEPSEEK_API_KEY 读取)
        base_url:  DeepSeek API 地址 (默认 https://api.deepseek.com)
        model_id:  模型名称 (默认 deepseek-v4-pro)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_id: Optional[str] = None,
        config: Optional[dict] = None,
    ):
        super().__init__(
            model_id=model_id or os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro"),
            config=config,
        )
        self._api_key = api_key or os.getenv("DEEPSEEK_API_KEY", "")
        self._base_url = base_url or os.getenv(
            "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
        )
        self._client = None

    def _get_client(self):
        """延迟初始化 OpenAI client."""
        if self._client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError:
                raise ImportError(
                    "DeepSeekModelProvider requires 'openai' package. "
                    "Install it with: pip install openai"
                )

            if not self._api_key:
                raise ValueError(
                    "DeepSeek API key not set. Provide it as api_key= parameter "
                    "or set DEEPSEEK_API_KEY environment variable."
                )

            self._client = AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
            )
        return self._client

    async def generate(
        self,
        messages: list[Message],
        tools: Optional[list[ToolDefinition]] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stop: Optional[list[str]] = None,
        **kwargs,
    ) -> ModelResponse:
        client = self._get_client()

        # 转换消息格式
        openai_messages = self._to_openai_messages(messages)

        # 转换工具格式
        openai_tools = None
        if tools:
            openai_tools = self._to_openai_tools(tools)

        try:
            params = {
                "model": self.model_id,
                "messages": openai_messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if openai_tools:
                params["tools"] = openai_tools
            if stop:
                params["stop"] = stop
            # 透传额外参数 (response_format 等)
            for key in ("response_format", "top_p", "frequency_penalty",
                         "presence_penalty"):
                if key in kwargs:
                    params[key] = kwargs[key]

            response = await client.chat.completions.create(**params)
            choice = response.choices[0]

            # 提取工具调用
            tool_calls = []
            if choice.message.tool_calls:
                for tc in choice.message.tool_calls:
                    import json
                    try:
                        args = json.loads(tc.function.arguments)
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                    tool_calls.append({
                        "id": tc.id,
                        "name": tc.function.name,
                        "arguments": args,
                    })

            finish = choice.finish_reason or "stop"
            if tool_calls:
                finish = "tool_calls"

            return ModelResponse(
                content=choice.message.content or "",
                tool_calls=tool_calls,
                finish_reason=finish,
                usage={
                    "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                    "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                },
                raw=response,
            )

        except Exception as exc:
            logger.error(f"[DeepSeek] generate() error: {exc}")
            raise

    async def stream(
        self,
        messages: list[Message],
        tools: Optional[list[ToolDefinition]] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stop: Optional[list[str]] = None,
        **kwargs,
    ) -> AsyncIterator[ModelResponse]:
        import json

        client = self._get_client()

        openai_messages = self._to_openai_messages(messages)
        openai_tools = None
        if tools:
            openai_tools = self._to_openai_tools(tools)

        try:
            params = {
                "model": self.model_id,
                "messages": openai_messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
            }
            if openai_tools:
                params["tools"] = openai_tools
            if stop:
                params["stop"] = stop

            stream = await client.chat.completions.create(**params)

            # 流式模型可能分片返回 tool_calls，需要跨 chunk 累加
            tc_acc: dict[int, dict] = {}  # index → {id, name, args_str}

            async for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta is None:
                    continue

                # ── 累加 tool_calls 分片 ──
                if delta.tool_calls:
                    for tc_delta in delta.tool_calls:
                        idx = tc_delta.index
                        if idx not in tc_acc:
                            tc_acc[idx] = {
                                "id": tc_delta.id or "",
                                "name": "",
                                "args_str": "",
                            }
                        entry = tc_acc[idx]
                        if tc_delta.id:
                            entry["id"] = tc_delta.id
                        if tc_delta.function and tc_delta.function.name:
                            entry["name"] = tc_delta.function.name
                        if tc_delta.function and tc_delta.function.arguments:
                            entry["args_str"] += tc_delta.function.arguments

                # ── 序列化累加结果 ──
                finish = chunk.choices[0].finish_reason or ""
                tool_calls = []
                if finish and tc_acc:
                    for idx in sorted(tc_acc):
                        e = tc_acc[idx]
                        try:
                            args = json.loads(e["args_str"])
                        except (json.JSONDecodeError, TypeError):
                            args = {}
                        tool_calls.append({
                            "id": e["id"],
                            "name": e["name"],
                            "arguments": args,
                        })

                yield ModelResponse(
                    content=delta.content or "",
                    tool_calls=tool_calls,
                    finish_reason=finish,
                )

        except Exception as exc:
            logger.error(f"[DeepSeek] stream() error: {exc}")
            raise

    # ── 格式转换 ────────────────────────────────────────────────

    @staticmethod
    def _to_openai_messages(messages: list[Message]) -> list[dict]:
        """将框架 Message 转为 OpenAI 兼容格式."""
        import json

        result = []
        for msg in messages:
            role = msg.role.value
            item: dict = {"role": role, "content": msg.content}

            if msg.name:
                item["name"] = msg.name

            # tool result 消息需要 tool_call_id
            if role == "tool" and msg.tool_call_id:
                item["tool_call_id"] = msg.tool_call_id

            # assistant 消息可能携带 tool_calls (存在 metadata 中)
            if role == "assistant" and msg.metadata.get("tool_calls"):
                openai_tool_calls = []
                for tc in msg.metadata["tool_calls"]:
                    args = tc.get("arguments", {})
                    openai_tool_calls.append({
                        "id": tc.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": tc.get("name", ""),
                            "arguments": json.dumps(args, ensure_ascii=False),
                        },
                    })
                item["tool_calls"] = openai_tool_calls

            result.append(item)
        return result

    @staticmethod
    def _to_openai_tools(tools: list[ToolDefinition]) -> list[dict]:
        """将框架 ToolDefinition 转为 OpenAI function calling 格式."""
        from .adapters import OpenAIToolAdapter
        return OpenAIToolAdapter().adapt(tools)
