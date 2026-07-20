"""
示例 4 — HierarchicalOrchestrator 层级编排.

演示:
  - Manager Agent 将任务拆解为多个子任务
  - 两个 Worker Agent 并行执行各自的子任务
  - Manager 汇总所有结果生成最终报告
"""

import asyncio

from xiYouAgents import Task
from xiYouAgents.agent import SimpleAgent
from xiYouAgents.model import StubModelProvider, ModelResponse
from xiYouAgents.tool import ToolRegistry, MockSearchTool
from xiYouAgents.orchestration import HierarchicalOrchestrator


async def main():
    tools = ToolRegistry()
    tools.register(MockSearchTool())

    agents = {
        "manager": SimpleAgent(
            name="manager",
            model=StubModelProvider(responses=[
                ModelResponse(
                    content=(
                        "WORKER: researcher\n"
                        "TASK: 调研 Python Web 框架 (Django, Flask, FastAPI) 的优缺点\n"
                        "---\n"
                        "WORKER: implementer\n"
                        "TASK: 基于调研结果，设计一个 REST API 项目骨架方案\n"
                        "---"
                    ),
                    finish_reason="stop",
                ),
                ModelResponse(
                    content=(
                        "## 项目方案汇总\n\n"
                        "### 调研结果\n"
                        "- FastAPI 适合 API 优先项目，性能好，类型安全\n"
                        "- Django 适合全栈项目，ORM 强大\n"
                        "- Flask 适合小型项目和原型\n\n"
                        "### 实施方案\n"
                        "推荐使用 FastAPI + SQLAlchemy + Pydantic 构建 REST API，理由：\n"
                        "1. 自动生成 OpenAPI 文档\n"
                        "2. 异步支持原生\n"
                        "3. 类型安全的数据校验\n\n"
                        "项目结构:\n"
                        "```\n"
                        "app/\n"
                        "├── api/\n"
                        "├── models/\n"
                        "├── schemas/\n"
                        "└── services/\n"
                        "```"
                    ),
                    finish_reason="stop",
                ),
            ]),
            tools=tools,
            system_prompt="你是项目经理。将任务拆解并分配给团队。",
        ),
        "researcher": SimpleAgent(
            name="researcher",
            model=StubModelProvider(responses=[
                ModelResponse(
                    content=(
                        "## Python Web 框架调研\n\n"
                        "| 框架 | 优点 | 缺点 |\n"
                        "|------|------|------|\n"
                        "| FastAPI | 高性能、异步、自动文档 | 生态较新 |\n"
                        "| Django | 全栈、ORM、Admin | 笨重、同步 |\n"
                        "| Flask | 轻量、灵活、插件多 | 需要大量配置 |\n\n"
                        "结论: 对于纯 API 项目，推荐 FastAPI。"
                    ),
                    finish_reason="stop",
                ),
            ]),
            tools=tools,
            system_prompt="你是技术研究员。深入调研技术选型。",
        ),
        "implementer": SimpleAgent(
            name="implementer",
            model=StubModelProvider(responses=[
                ModelResponse(
                    content=(
                        "## REST API 项目骨架方案\n\n"
                        "基于 FastAPI 的项目结构:\n\n"
                        "```\n"
                        "project/\n"
                        "├── app/\n"
                        "│   ├── __init__.py\n"
                        "│   ├── main.py          # FastAPI app 入口\n"
                        "│   ├── api/v1/\n"
                        "│   │   ├── __init__.py\n"
                        "│   │   └── endpoints.py\n"
                        "│   ├── models/\n"
                        "│   │   └── database.py\n"
                        "│   ├── schemas/\n"
                        "│   └── services/\n"
                        "├── tests/\n"
                        "├── requirements.txt\n"
                        "└── docker-compose.yml\n"
                        "```\n\n"
                        "核心依赖: fastapi, uvicorn, sqlalchemy, alembic, pydantic"
                    ),
                    finish_reason="stop",
                ),
            ]),
            tools=tools,
            system_prompt="你是架构师。设计可实现的技术方案。",
        ),
    }

    orch = HierarchicalOrchestrator(
        agents=agents,
        manager="manager",
        workers=["researcher", "implementer"],
    )

    task = Task(description="为新的 Python REST API 项目选择框架并设计项目结构")

    print("[Hierarchical Orchestrator (Manager-Worker)]")
    print(f"[Task] {task.description}")
    print(f"[Manager] manager")
    print(f"[Workers] researcher, implementer")
    print("=" * 50)

    result = await orch.run(task)

    for step in result.agent_steps:
        phase = step.get("phase", "execute")
        output = step.get("output", "")[:120]
        print(f"\n {step['agent_name']} [{phase}]")
        print(f"   {output}...")

    print(f"\n{'='*50}")
    print(f"[Final Report]\n{result.output[:400]}")
    print(f"\n[Status] {result.status.value}")
    print(f"[Subtask count] {result.metadata.get('subtask_count', 0)}")

    await orch.close()


if __name__ == "__main__":
    asyncio.run(main())
