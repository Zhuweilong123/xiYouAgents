"""共享测试 fixtures."""

import pytest

from xiYouAgents.types import Task, Message, Observation, Role
from xiYouAgents.model import (
    StubModelProvider, EchoModelProvider, ModelResponse,
)
from xiYouAgents.tool import ToolRegistry, CalculatorTool, MockSearchTool
from xiYouAgents.bus import AgentBus
from xiYouAgents.context import SharedContext
from xiYouAgents.agent import SimpleAgent


@pytest.fixture
def stub_model():
    """预定义响应的 StubModelProvider."""
    return StubModelProvider(responses=[
        ModelResponse(content="I think we should proceed with option A",
                      finish_reason="stop"),
        ModelResponse(content="Task completed successfully",
                      finish_reason="stop"),
    ])


@pytest.fixture
def echo_model():
    """回显模型."""
    return EchoModelProvider()


@pytest.fixture
def tool_registry():
    """带内置工具的 ToolRegistry."""
    reg = ToolRegistry()
    reg.register(CalculatorTool())
    reg.register(MockSearchTool())
    return reg


@pytest.fixture
def agent_bus():
    """空消息总线."""
    return AgentBus()


@pytest.fixture
def shared_context():
    """空共享上下文."""
    return SharedContext()


@pytest.fixture
def sample_task():
    """示例任务."""
    return Task(description="测试任务：验证框架核心流程")


@pytest.fixture
def simple_agent(stub_model, tool_registry):
    """标准 SimpleAgent 实例."""
    return SimpleAgent(
        name="test_agent",
        model=stub_model,
        tools=tool_registry,
        system_prompt="You are a test agent.",
    )


@pytest.fixture
def agents_for_orchestration(stub_model, tool_registry):
    """用于编排测试的多个 Agent."""
    return {
        "planner": SimpleAgent(
            name="planner",
            model=StubModelProvider(responses=[
                ModelResponse(content="Step 1: analyze, Step 2: implement",
                              finish_reason="stop"),
            ]),
            tools=tool_registry,
            system_prompt="You are a planner.",
        ),
        "coder": SimpleAgent(
            name="coder",
            model=StubModelProvider(responses=[
                ModelResponse(content="Code implementation done",
                              finish_reason="stop"),
            ]),
            tools=tool_registry,
            system_prompt="You are a coder.",
        ),
        "reviewer": SimpleAgent(
            name="reviewer",
            model=StubModelProvider(responses=[
                ModelResponse(content="Review passed with minor suggestions",
                              finish_reason="stop"),
            ]),
            tools=tool_registry,
            system_prompt="You are a reviewer.",
        ),
    }
