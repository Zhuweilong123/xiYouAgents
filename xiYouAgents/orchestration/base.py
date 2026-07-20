"""
Orchestrator 基类 — 管理多 Agent 的编排生命周期.

子类必须实现 run(task) → TaskResult.
"""

import logging
from abc import ABC, abstractmethod
from typing import Optional

from ..types import Task, TaskResult, TaskStatus
from ..agent.base import BaseAgent
from ..bus.agent_bus import AgentBus
from ..context.shared_context import SharedContext

logger = logging.getLogger(__name__)


class Orchestrator(ABC):
    """
    编排器抽象基类.

    管理一组 Agent 的协作，提供统一的 bus 和 context.

    Parameters:
        agents:  名称 → Agent 实例的映射
        bus:     消息总线 (None = 自动创建)
        context: 共享上下文 (None = 自动创建)
    """

    def __init__(
        self,
        agents: dict[str, BaseAgent],
        bus: Optional[AgentBus] = None,
        context: Optional[SharedContext] = None,
    ):
        if not agents:
            raise ValueError("Orchestrator requires at least one agent")

        self._agents = agents
        self._bus = bus or AgentBus()
        self._context = context or SharedContext()

        # 将 bus 和 context 注入到所有 agent
        for agent in self._agents.values():
            agent.bus = self._bus
            agent.context = self._context

    @property
    def agents(self) -> dict[str, BaseAgent]:
        return self._agents

    @property
    def bus(self) -> AgentBus:
        return self._bus

    @property
    def context(self) -> SharedContext:
        return self._context

    @abstractmethod
    async def run(self, task: Task) -> TaskResult:
        """执行编排 — 子类必须实现."""
        ...

    async def close(self) -> None:
        """清理所有 Agent 和总线资源."""
        for agent in self._agents.values():
            await agent.close()
        await self._bus.close()

    def __repr__(self) -> str:
        agent_names = list(self._agents.keys())
        return f"{self.__class__.__name__}(agents={agent_names})"
