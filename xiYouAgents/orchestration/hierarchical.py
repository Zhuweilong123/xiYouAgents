"""
HierarchicalOrchestrator — 层级编排 (Manager → Workers).

Manager Agent 分析任务并拆解为子任务，
Workers 并行执行子任务，
Manager 汇总结果。
"""

import asyncio
import logging
from typing import Optional

from ..types import Task, TaskResult, TaskStatus, Observation
from ..agent.base import BaseAgent
from .base import Orchestrator

logger = logging.getLogger(__name__)


class HierarchicalOrchestrator(Orchestrator):
    """
    层级编排 — Manager-Worker 模式.

    Usage:
        orch = HierarchicalOrchestrator(
            agents={
                "manager": planner_agent,
                "worker_a": coder_agent,
                "worker_b": researcher_agent,
            },
            manager="manager",
            workers=["worker_a", "worker_b"],
        )
        result = await orch.run(task)
    """

    def __init__(
        self,
        agents: dict[str, BaseAgent],
        manager: str,
        workers: list[str],
        **kwargs,
    ):
        super().__init__(agents=agents, **kwargs)
        self._manager = manager
        self._workers = workers

        if manager not in self._agents:
            raise ValueError(f"Manager '{manager}' not in agents")
        for name in workers:
            if name not in self._agents:
                raise ValueError(f"Worker '{name}' not in agents")

    async def run(self, task: Task) -> TaskResult:
        """
        Manager 拆解 → Workers 并行 → Manager 汇总.
        """
        all_steps: list[dict] = []

        # ── 1. Manager 拆解 ──
        logger.info(f"[Hierarchical] Manager '{self._manager}' decomposing task")
        manager_agent = self._agents[self._manager]

        decompose_task = Task(
            id=f"{task.id}.decompose",
            description=(
                f"你需要拆解以下任务为 {len(self._workers)} 个独立子任务。\n\n"
                f"原始任务: {task.description}\n\n"
                f"可用的 Worker: {', '.join(self._workers)}\n\n"
                f"请为每个 Worker 分配一个具体的子任务。"
                f"输出格式:\n"
                f"WORKER: worker_name\nTASK: 子任务描述\n---\n"
            ),
            context=task.context,
        )

        manager_obs: list[Observation] = []
        async for obs in manager_agent.run(decompose_task, max_steps=5):
            manager_obs.append(obs)

        manager_output = manager_obs[-1].content if manager_obs else ""
        all_steps.append({
            "agent_name": self._manager,
            "phase": "decompose",
            "output": manager_output,
        })

        # 解析子任务
        subtasks = self._parse_subtasks(manager_output, task.id)

        # ── 2. Workers 并行执行 ──
        logger.info(
            f"[Hierarchical] {len(subtasks)} subtasks → {len(self._workers)} workers"
        )

        worker_results = await asyncio.gather(*[
            self._run_worker(name, subtasks, task)
            for name in self._workers
        ])

        for agent_name, output in worker_results:
            all_steps.append({
                "agent_name": agent_name,
                "phase": "execute",
                "output": output,
            })
            await self._context.write(
                f"worker_{agent_name}", output, agent=agent_name,
            )

        # ── 3. Manager 汇总 ──
        logger.info(f"[Hierarchical] Manager '{self._manager}' aggregating results")
        worker_summaries = "\n\n".join(
            f"## {name}\n{output}"
            for name, output in worker_results
        )

        aggregate_task = Task(
            id=f"{task.id}.aggregate",
            description=(
                f"原始任务: {task.description}\n\n"
                f"以下是各 Worker 的执行结果:\n\n{worker_summaries}\n\n"
                f"请汇总所有结果，给出一份完整的最终报告。"
            ),
            context=task.context,
        )

        agg_obs: list[Observation] = []
        async for obs in manager_agent.run(aggregate_task, max_steps=5):
            agg_obs.append(obs)

        final_output = agg_obs[-1].content if agg_obs else manager_output
        all_steps.append({
            "agent_name": self._manager,
            "phase": "aggregate",
            "output": final_output,
        })

        return TaskResult(
            task_id=task.id,
            status=TaskStatus.COMPLETED,
            output=final_output,
            agent_steps=all_steps,
            metadata={
                "manager": self._manager,
                "workers": self._workers,
                "subtask_count": len(subtasks),
            },
        )

    async def _run_worker(
        self,
        name: str,
        subtasks: dict[str, str],
        task: Task,
    ) -> tuple[str, str]:
        """运行单个 Worker Agent."""
        agent = self._agents[name]
        worker_task_desc = subtasks.get(name, task.description)

        sub = Task(
            id=f"{task.id}.{name}",
            description=worker_task_desc,
            context=task.context,
            metadata={"worker": name},
        )

        observations: list[Observation] = []
        async for obs in agent.run(sub, max_steps=8):
            observations.append(obs)

        last = observations[-1].content if observations else ""
        return name, last

    @staticmethod
    def _parse_subtasks(manager_output: str, task_id: str) -> dict[str, str]:
        """
        从 Manager 输出中解析子任务分配.

        支持格式:
          WORKER: worker_name
          TASK: subtask description
          ---
        """
        import re

        subtasks: dict[str, str] = {}
        current_worker = ""
        current_task_lines: list[str] = []

        for line in manager_output.split("\n"):
            worker_match = re.match(r"WORKER:\s*(.+)", line, re.IGNORECASE)
            task_match = re.match(r"TASK:\s*(.+)", line, re.IGNORECASE)
            sep_match = re.match(r"^\s*---", line)

            if worker_match:
                # 保存前一个
                if current_worker and current_task_lines:
                    subtasks[current_worker.strip()] = " ".join(current_task_lines)
                current_worker = worker_match.group(1).strip()
                current_task_lines = []
            elif task_match:
                current_task_lines.append(task_match.group(1).strip())
            elif sep_match:
                if current_worker and current_task_lines:
                    subtasks[current_worker.strip()] = " ".join(current_task_lines)
                current_worker = ""
                current_task_lines = []
            elif current_worker:
                # 延续的多行任务描述
                stripped = line.strip()
                if stripped:
                    current_task_lines.append(stripped)

        # 最后一个
        if current_worker and current_task_lines:
            subtasks[current_worker.strip()] = " ".join(current_task_lines)

        return subtasks
