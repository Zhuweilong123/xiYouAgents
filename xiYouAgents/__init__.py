"""
xiYouAgents — 多智能体协作框架

核心组件:
  - BaseAgent:       智能体基类 (Think-Act-Observe 循环)
  - ModelProvider:   模型抽象 (可插拔不同 LLM)
  - BaseTool:        工具基类 (Pydantic 自动 schema)
  - ToolRegistry:    工具注册中心
  - AgentBus:        消息总线 (pub/sub)
  - SharedContext:   共享上下文 (async 黑板)
  - Orchestrator:    编排器 (Sequential / Debate / Hierarchical)

快速使用:
    from xiYouAgents import SimpleAgent, SequentialOrchestrator, Task
    from xiYouAgents.model import EchoModelProvider
    from xiYouAgents.tool import ToolRegistry, CalculatorTool

    model = EchoModelProvider()
    tools = ToolRegistry()
    tools.register(CalculatorTool())

    agent = SimpleAgent(name="demo", model=model, tools=tools)
    task = Task(description="Calculate 2+3")

    async for obs in agent.run(task):
        print(obs.content)
"""

from .types import (
    Message, Task, Observation, TaskResult, AgentState,
    Role, TaskStatus,
)

# 延迟导入以避免循环依赖 — 子模块在首次访问时才加载


def __getattr__(name: str):
    """延迟导入子模块的公共 API."""
    _exports = {
        # Agent
        "BaseAgent": "agent.base",
        "SimpleAgent": "agent.base",
        # Model
        "ModelProvider": "model.interfaces",
        "ModelResponse": "model.interfaces",
        "ToolDefinition": "model.interfaces",
        "ToolAdapter": "model.interfaces",
        "StubModelProvider": "model.stub",
        "EchoModelProvider": "model.stub",
        "AnthropicToolAdapter": "model.adapters",
        "OpenAIToolAdapter": "model.adapters",
        # Tool
        "BaseTool": "tool.base",
        "ToolRegistry": "tool.registry",
        "CalculatorTool": "tool.builtins",
        "WebSearchTool": "tool.builtins",
        "MockSearchTool": "tool.builtins",
        "MCPToolWrapper": "tool.mcp_adapter",
        "discover_mcp_tools": "tool.mcp_adapter",
        # Bus
        "AgentBus": "bus.agent_bus",
        "AgentMessage": "bus.agent_bus",
        # Context
        "SharedContext": "context.shared_context",
        # Orchestration
        "Orchestrator": "orchestration.base",
        "SequentialOrchestrator": "orchestration.sequential",
        "DebateOrchestrator": "orchestration.debate",
        "HierarchicalOrchestrator": "orchestration.hierarchical",
    }

    if name in _exports:
        import importlib
        module_path, _ = _exports[name].rsplit(".", 1)
        module = importlib.import_module(f".{module_path}", __package__)
        attr = getattr(module, name)
        return attr

    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


__all__ = [
    # Types
    "Message", "Task", "Observation", "TaskResult", "AgentState",
    "Role", "TaskStatus",
    # Agent
    "BaseAgent", "SimpleAgent",
    # Model
    "ModelProvider", "ModelResponse", "ToolDefinition", "ToolAdapter",
    "StubModelProvider", "EchoModelProvider",
    "AnthropicToolAdapter", "OpenAIToolAdapter",
    # Tool
    "BaseTool", "ToolRegistry", "CalculatorTool", "WebSearchTool", "MockSearchTool",
    "MCPToolWrapper", "discover_mcp_tools",
    # Bus
    "AgentBus", "AgentMessage",
    # Context
    "SharedContext",
    # Orchestration
    "Orchestrator", "SequentialOrchestrator", "DebateOrchestrator",
    "HierarchicalOrchestrator",
]
__version__ = "0.1.0"
