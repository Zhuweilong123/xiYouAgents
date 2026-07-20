"""
SequentialOrchestrator — 流水线编排.

Agent 按指定顺序依次执行，前一个 Agent 的输出注入到下一个 Agent 的输入.
"""

import logging
from typing import Optional

from ..types import Task, TaskResult, TaskStatus, Observation
from ..agent.base import BaseAgent
from .base import Orchestrator

logger = logging.getLogger(__name__)


class SequentialOrchestrator(Orchestrator):
    """
    顺序编排 — 流水线模式.

    Agent-A 处理 → 输出注入 Agent-B 的 input_data → Agent-B 处理 → ...

    Usage:
        orch = SequentialOrchestrator(
            agents={"planner": planner, "coder": coder, "reviewer": reviewer},
            order=["planner", "coder", "reviewer"],
        )
        result = await orch.run(task)
    """

    def __init__(
        self,
        agents: dict[str, BaseAgent],
        order: Optional[list[str]] = None,
        **kwargs,
    ):
        super().__init__(agents=agents, **kwargs)
        self._order = order or list(agents.keys())

        # 验证 order 中的 agent 都存在
        for name in self._order:
            if name not in self._agents:
                raise ValueError(
                    f"Agent '{name}' in order not found in agents: "
                    f"{list(self._agents.keys())}"
                )

    async def run(self, task: Task) -> TaskResult:
        """
        按顺序执行每个 Agent.

        每个 Agent 的输出内容会作为 _prev_output 注入下一个 Agent 的 input_data.
        """
        all_steps: list[dict] = []
        current_input = dict(task.input_data)
        last_output = ""

        for i, agent_name in enumerate(self._order):
            agent = self._agents[agent_name]
            logger.info(
                f"[Sequential] Step {i+1}/{len(self._order)}: {agent_name}"
            )

            # 构建子任务 — 注入前一个 Agent 的输出
            if i > 0 and last_output:
                current_input["_prev_output"] = last_output
                current_input["_prev_agent"] = self._order[i - 1]

            sub_task = Task(
                id=f"{task.id}.{agent_name}",
                description=task.description,
                input_data=current_input,
                context=task.context,
                metadata={"agent_name": agent_name, "step": i},
            )

            # 执行 Agent
            observations: list[Observation] = []
            async for obs in agent.run(sub_task, max_steps=10):
                observations.append(obs)
                # 将中间结果写入共享上下文
                await self._context.write(
                    f"{agent_name}_last", obs.content, agent=agent_name,
                )

            # 更新 last_output 给下一个 Agent
            if observations:
                last_output = observations[-1].content

            # 记录追踪
            all_steps.append({
                "agent_name": agent_name,
                "step_index": i,
                "observations": [o.model_dump() for o in observations],
                "final_output": last_output,
            })

            # 发布进度
            try:
                from ..bus.agent_bus import AgentMessage
                await self._bus.publish(AgentMessage(
                    sender="SequentialOrchestrator",
                    topic="orchestration.step",
                    payload={
                        "agent": agent_name,
                        "step": i + 1,
                        "total": len(self._order),
                        "output_preview": last_output[:200],
                    },
                ))
            except Exception:
                pass

        return TaskResult(
            task_id=task.id,
            status=TaskStatus.COMPLETED,
            output=last_output,
            agent_steps=all_steps,
        )
