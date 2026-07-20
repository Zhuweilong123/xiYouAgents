"""
DebateOrchestrator — 辩论编排.

多 Agent 围绕议题进行多轮辩论:
  1. 每轮: 各方基于历史论点发表立场
  2. 最终: Judge (或投票) 做出裁决
"""

import asyncio
import logging
from typing import Optional

from ..types import Task, TaskResult, TaskStatus, Observation
from ..agent.base import BaseAgent
from .base import Orchestrator

logger = logging.getLogger(__name__)


class DebateOrchestrator(Orchestrator):
    """
    辩论编排 — 多方观点碰撞.

    Usage:
        orch = DebateOrchestrator(
            agents={"pro": agent_a, "con": agent_b, "judge": judge_agent},
            debaters=["pro", "con"],
            judge="judge",
            rounds=3,
        )
        result = await orch.run(task)
    """

    def __init__(
        self,
        agents: dict[str, BaseAgent],
        debaters: Optional[list[str]] = None,
        judge: Optional[str] = None,
        rounds: int = 3,
        **kwargs,
    ):
        super().__init__(agents=agents, **kwargs)
        self._debaters = debaters or [
            name for name in agents if name != judge
        ]
        self._judge = judge
        self._rounds = max(1, rounds)

        # 验证
        for name in self._debaters:
            if name not in self._agents:
                raise ValueError(f"Debater '{name}' not in agents")
        if self._judge and self._judge not in self._agents:
            raise ValueError(f"Judge '{self._judge}' not in agents")

    async def run(self, task: Task) -> TaskResult:
        """
        执行多轮辩论.

        Round 1..N: 各方发表/反驳观点
        Final:      Judge 做出裁决
        """
        all_steps: list[dict] = []
        debate_history: list[dict] = []

        # ── 辩论阶段 ──
        for round_idx in range(1, self._rounds + 1):
            logger.info(f"[Debate] Round {round_idx}/{self._rounds}")

            # 构建本轮上下文
            history_text = self._build_history(debate_history)

            round_results = await asyncio.gather(*[
                self._debate_turn(
                    agent_name=name,
                    task=task,
                    round_idx=round_idx,
                    history_text=history_text,
                )
                for name in self._debaters
            ])

            for agent_name, last_output in round_results:
                debate_history.append({
                    "round": round_idx,
                    "agent": agent_name,
                    "content": last_output,
                })
                all_steps.append({
                    "agent_name": agent_name,
                    "phase": f"round_{round_idx}",
                    "output": last_output,
                })

            # 存储到共享上下文
            await self._context.write(
                f"round_{round_idx}",
                {r[0]: r[1] for r in round_results},
                agent="DebateOrchestrator",
            )

        # ── 裁决阶段 ──
        final_output = ""
        if self._judge:
            judge_agent = self._agents[self._judge]
            history_text = self._build_history(debate_history)
            final_task = Task(
                id=f"{task.id}.verdict",
                description=(
                    f"议题: {task.description}\n\n"
                    f"以下是辩论记录:\n{history_text}\n\n"
                    f"作为裁判，请基于双方论点做出最终裁决。"
                    f"明确指出哪方的观点更有说服力，并说明理由。"
                ),
                input_data={"debate_history": debate_history},
                context=task.context,
            )

            observations: list[Observation] = []
            async for obs in judge_agent.run(final_task, max_steps=5):
                observations.append(obs)

            final_output = observations[-1].content if observations else ""
            all_steps.append({
                "agent_name": self._judge,
                "phase": "verdict",
                "output": final_output,
            })

            await self._context.write(
                "verdict", final_output, agent=self._judge,
            )
        else:
            # 无 Judge — 简单拼接所有最终论点
            final_output = "\n\n".join(
                f"## {h['agent']} (Round {h['round']})\n{h['content']}"
                for h in debate_history
            )

        return TaskResult(
            task_id=task.id,
            status=TaskStatus.COMPLETED,
            output=final_output,
            agent_steps=all_steps,
            metadata={
                "rounds": self._rounds,
                "debaters": self._debaters,
                "judge": self._judge,
            },
        )

    async def _debate_turn(
        self,
        agent_name: str,
        task: Task,
        round_idx: int,
        history_text: str,
    ) -> tuple[str, str]:
        """单个辩手的一轮发言."""
        agent = self._agents[agent_name]

        turn_task = Task(
            id=f"{task.id}.{agent_name}.r{round_idx}",
            description=(
                f"议题: {task.description}\n\n"
                f"===== 第 {round_idx}/{self._rounds} 轮辩论 =====\n"
                f"你是辩手 '{agent_name}'。基于以下历史记录，发表或反驳你的观点。"
                f"如果之前轮次有对方论点，请直接回应和反驳。\n\n"
                f"{history_text}"
            ),
            context=task.context,
            metadata={"round": round_idx, "role": "debater"},
        )

        observations: list[Observation] = []
        async for obs in agent.run(turn_task, max_steps=5):
            observations.append(obs)

        last = observations[-1].content if observations else ""
        return agent_name, last

    @staticmethod
    def _build_history(history: list[dict]) -> str:
        """构建辩论历史文本."""
        if not history:
            return "（无历史记录 — 请发表你的开篇论点）"

        lines = []
        for h in history:
            lines.append(
                f"[Round {h['round']}] {h['agent']}:\n{h['content']}\n"
            )
        return "\n".join(lines)
