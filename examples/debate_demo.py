"""
示例 3 — DebateOrchestrator 辩论编排.

演示:
  - 两方 (Pro vs Con) 围绕议题进行多轮辩论
  - Judge Agent 做出最终裁决
  - 共享上下文存储每轮论点
"""

import asyncio

from xiYouAgents import Task
from xiYouAgents.agent import SimpleAgent
from xiYouAgents.model import StubModelProvider, ModelResponse
from xiYouAgents.orchestration import DebateOrchestrator


async def main():
    agents = {
        "pro": SimpleAgent(
            name="pro",
            model=StubModelProvider(responses=[
                ModelResponse(
                    content="我认为应该使用微服务架构。微服务提供了更好的可扩展性、独立部署能力和技术栈灵活性。",
                    finish_reason="stop",
                ),
                ModelResponse(
                    content="反驳对方：虽然单体架构初期简单，但随着系统增长，维护成本急剧上升。"
                            "微服务的独立扩展能力在流量不均匀的场景下价值巨大。",
                    finish_reason="stop",
                ),
            ]),
            system_prompt="你是正方辩手，支持微服务架构。",
        ),
        "con": SimpleAgent(
            name="con",
            model=StubModelProvider(responses=[
                ModelResponse(
                    content="我认为单体架构更适合。对于中小型项目，单体架构开发效率高、调试方便、运维简单。",
                    finish_reason="stop",
                ),
                ModelResponse(
                    content="反驳：微服务引入了网络延迟、分布式事务复杂性、DevOps 成本。"
                            "大多数项目不需要这种复杂度。",
                    finish_reason="stop",
                ),
            ]),
            system_prompt="你是反方辩手，支持单体架构。",
        ),
        "judge": SimpleAgent(
            name="judge",
            model=StubModelProvider(responses=[
                ModelResponse(
                    content="裁决：双方论点都有道理。对于大型、高并发系统，微服务优势明显；"
                            "对于中小型项目或早期创业阶段，单体架构更务实。"
                            "建议采用渐进式拆分策略：从模块化单体开始，按需提取微服务。",
                    finish_reason="stop",
                ),
            ]),
            system_prompt="你是裁判。公正评价双方论点，给出平衡的结论。",
        ),
    }

    orch = DebateOrchestrator(
        agents=agents,
        debaters=["pro", "con"],
        judge="judge",
        rounds=2,
    )

    task = Task(description="微服务架构 vs 单体架构：哪个更适合新项目？")

    print("[Debate Orchestrator]")
    print(f"[Topic] {task.description}")
    print(f"[Debaters] pro, con | [Judge] judge")
    print(f"[Rounds] 2")
    print("=" * 50)

    result = await orch.run(task)

    for step in result.agent_steps:
        phase = step.get("phase", "unknown")
        print(f"\n--- {step['agent_name']} ({phase}) ---")
        output = step.get("output", "")
        print(f"   {output[:200]}...")

    print(f"\n{'='*50}")
    print(f"[Final Verdict]\n{result.output[:300]}")
    print(f"\n[Status] {result.status.value}")

    # 检查共享上下文
    for round_key in ["round_1", "round_2", "verdict"]:
        data = await orch.context.read(round_key)
        if data:
            print(f"[Context] '{round_key}': stored")

    await orch.close()


if __name__ == "__main__":
    asyncio.run(main())
