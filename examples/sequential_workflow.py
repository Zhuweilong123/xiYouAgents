"""
示例 2 — SequentialOrchestrator 流水线编排.

演示:
  - Planner Agent → Coder Agent → Reviewer Agent
  - 前一个Agent的输出注入到下一个Agent的输入
"""

import asyncio

from xiYouAgents import Task
from xiYouAgents.agent import SimpleAgent
from xiYouAgents.model import StubModelProvider, ModelResponse
from xiYouAgents.tool import ToolRegistry, CalculatorTool
from xiYouAgents.orchestration import SequentialOrchestrator


async def main():
    tools = ToolRegistry()
    tools.register(CalculatorTool())

    # 三个角色各司其职
    agents = {
        "planner": SimpleAgent(
            name="planner",
            model=StubModelProvider(responses=[
                ModelResponse(
                    content="计划: 1) 设计数据模型 2) 实现 API 3) 写测试",
                    finish_reason="stop",
                ),
            ]),
            tools=tools,
            system_prompt="你是项目规划专家。",
        ),
        "coder": SimpleAgent(
            name="coder",
            model=StubModelProvider(responses=[
                ModelResponse(
                    content=(
                        "代码实现:\n"
                        "```python\n"
                        "class DataModel:\n"
                        "    def __init__(self):\n"
                        "        self.data = {}\n"
                        "```"
                    ),
                    finish_reason="stop",
                ),
            ]),
            tools=tools,
            system_prompt="你是编程专家。根据计划编写代码。",
        ),
        "reviewer": SimpleAgent(
            name="reviewer",
            model=StubModelProvider(responses=[
                ModelResponse(
                    content="审查通过。建议: 添加类型注解。总体质量良好。",
                    finish_reason="stop",
                ),
            ]),
            tools=tools,
            system_prompt="你是代码审查专家。",
        ),
    }

    orch = SequentialOrchestrator(
        agents=agents,
        order=["planner", "coder", "reviewer"],
    )

    task = Task(description="实现一个简单的数据存储模块")

    print("[Sequential Workflow]")
    print(f"[Task] {task.description}")
    print(f"[Pipeline] planner -> coder -> reviewer")
    print("=" * 50)

    result = await orch.run(task)

    for step in result.agent_steps:
        print(f"\n[{step['agent_name']}]:")
        print(f"   {step['final_output'][:150]}...")

    print(f"\n Status: {result.status.value}")
    await orch.close()


if __name__ == "__main__":
    asyncio.run(main())
