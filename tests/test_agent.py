"""测试 Agent 核心."""

import pytest

from xiYouAgents.types import Task, Message, Observation, Role
from xiYouAgents.agent import BaseAgent, SimpleAgent
from xiYouAgents.model import EchoModelProvider, StubModelProvider, ModelResponse


class TestBaseAgentAbstract:
    def test_cannot_instantiate_abstract(self):
        with pytest.raises(TypeError):
            BaseAgent(name="test", model=EchoModelProvider())


class TestSimpleAgent:
    async def test_think_returns_message(self, simple_agent, sample_task):
        thought = await simple_agent.think(sample_task)
        assert isinstance(thought, Message)
        assert thought.role == Role.ASSISTANT

    async def test_act_returns_observation(self, simple_agent):
        thought = Message(
            role=Role.ASSISTANT,
            content="result",
            name="test_agent",
            metadata={"finish_reason": "stop"},
        )
        obs = await simple_agent.act(thought)
        assert isinstance(obs, Observation)
        assert obs.finish_reason == "stop"

    async def test_act_with_tool_calls(self, simple_agent):
        thought = Message(
            role=Role.ASSISTANT,
            content="",
            name="test_agent",
            metadata={
                "tool_calls": [
                    {"name": "calculator", "arguments": {"expression": "1+1"}},
                ],
                "finish_reason": "tool_calls",
            },
        )
        obs = await simple_agent.act(thought)
        assert "2" in obs.content
        assert obs.finish_reason == "tool_calls"

    async def test_step_returns_thought_and_observation(self, simple_agent, sample_task):
        thought, obs = await simple_agent.step(sample_task)
        assert isinstance(thought, Message)
        assert isinstance(obs, Observation)

    async def test_step_increments_count(self, simple_agent, sample_task):
        assert simple_agent.state.step_count == 0
        await simple_agent.step(sample_task)
        assert simple_agent.state.step_count == 1

    async def test_run_yields_observations(self, simple_agent, sample_task):
        results = []
        async for obs in simple_agent.run(sample_task, max_steps=2):
            results.append(obs)
        assert len(results) >= 1
        assert all(isinstance(r, Observation) for r in results)

    async def test_run_stops_at_max_steps(self):
        """max_steps 限制循环次数."""
        model = StubModelProvider(responses=[
            ModelResponse(content="step", finish_reason="continue"),
            ModelResponse(content="step", finish_reason="continue"),
            ModelResponse(content="step", finish_reason="continue"),
        ])
        agent = SimpleAgent(name="loop_test", model=model)
        task = Task(description="loop")

        results = []
        async for obs in agent.run(task, max_steps=3):
            results.append(obs)
        assert len(results) <= 3

    async def test_reset(self, simple_agent, sample_task):
        await simple_agent.step(sample_task)
        assert simple_agent.state.step_count > 0
        simple_agent.reset()
        assert simple_agent.state.step_count == 0
        assert simple_agent.state.messages == []

    async def test_think_with_echo_model(self, sample_task):
        """使用 EchoModel 测试完整 think 流程."""
        agent = SimpleAgent(
            name="echo_test",
            model=EchoModelProvider(),
            system_prompt="You are helpful",
        )
        thought = await agent.think(sample_task)
        assert "[Echo]" in thought.content

    async def test_run_with_tool_call_chain(self):
        """测试 Think → Act(tool_call) → 继续 的流程."""
        # 第一步: 触发工具调用
        model = StubModelProvider(responses=[
            ModelResponse(
                content="",
                tool_calls=[{"name": "calculator", "arguments": {"expression": "3*7"}}],
                finish_reason="tool_calls",
            ),
            ModelResponse(content="The result is 21", finish_reason="stop"),
        ])
        from xiYouAgents.tool import ToolRegistry, CalculatorTool
        tools = ToolRegistry()
        tools.register(CalculatorTool())

        agent = SimpleAgent(name="tool_user", model=model, tools=tools)
        task = Task(description="Calculate 3*7")

        results = []
        async for obs in agent.run(task, max_steps=3):
            results.append(obs)

        # 至少有一个包含 "21" 的结果
        assert any("21" in r.content for r in results)
