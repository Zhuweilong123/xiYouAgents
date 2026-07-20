"""测试模型系统."""

import pytest

from xiYouAgents.types import Message, Role
from xiYouAgents.model import (
    StubModelProvider, EchoModelProvider, ModelResponse,
    AnthropicToolAdapter, OpenAIToolAdapter, ToolDefinition,
)


class TestStubModelProvider:
    async def test_sequential_responses(self):
        model = StubModelProvider(responses=[
            ModelResponse(content="first"),
            ModelResponse(content="second"),
        ])
        r1 = await model.generate([])
        r2 = await model.generate([])
        assert r1.content == "first"
        assert r2.content == "second"

    async def test_cycles_when_exhausted(self):
        model = StubModelProvider(responses=[
            ModelResponse(content="only"),
        ])
        r1 = await model.generate([])
        r2 = await model.generate([])
        assert r1.content == "only"
        assert r2.content == "only"  # 循环

    async def test_stream_yields_chunks(self):
        model = StubModelProvider(responses=[
            ModelResponse(content="hello world"),
        ])
        chunks = []
        async for chunk in model.stream([]):
            chunks.append(chunk)
        assert len(chunks) >= 1

    async def test_reset(self):
        model = StubModelProvider(responses=[
            ModelResponse(content="a"),
            ModelResponse(content="b"),
        ])
        await model.generate([])  # "a"
        model.reset()
        r = await model.generate([])  # "a" again
        assert r.content == "a"


class TestEchoModelProvider:
    async def test_echoes_last_user_message(self):
        model = EchoModelProvider()
        messages = [
            Message(role=Role.USER, content="What is Python?"),
        ]
        r = await model.generate(messages)
        assert "[Echo]" in r.content
        assert "What is Python?" in r.content

    async def test_tool_call_detection(self):
        model = EchoModelProvider()
        tools = [ToolDefinition(
            name="calculator",
            description="Calculate math",
            parameters={"type": "object", "properties": {}},
        )]
        messages = [
            Message(role=Role.USER, content="Use calculator to compute"),
        ]
        r = await model.generate(messages, tools=tools)
        assert r.finish_reason == "tool_calls"
        assert len(r.tool_calls) == 1
        assert r.tool_calls[0]["name"] == "calculator"


class TestToolAdapters:
    def test_anthropic_adapter_format(self):
        tools = [
            ToolDefinition(
                name="search",
                description="Search the web",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            ),
        ]
        adapter = AnthropicToolAdapter()
        adapted = adapter.adapt(tools)
        assert len(adapted) == 1
        assert adapted[0]["name"] == "search"
        assert "input_schema" in adapted[0]

    def test_openai_adapter_format(self):
        tools = [
            ToolDefinition(
                name="search",
                description="Search the web",
                parameters={"type": "object", "properties": {}},
            ),
        ]
        adapter = OpenAIToolAdapter()
        adapted = adapter.adapt(tools)
        assert len(adapted) == 1
        assert adapted[0]["type"] == "function"
        assert "function" in adapted[0]

    def test_adapters_empty_tools(self):
        for adapter in [AnthropicToolAdapter(), OpenAIToolAdapter()]:
            assert adapter.adapt([]) == []
