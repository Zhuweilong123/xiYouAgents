"""
示例 1 — 单个 Agent 的 Think-Act-Observe 循环.

演示:
  - 创建 SimpleAgent
  - 注册工具
  - 执行任务并流式观察每一步的输出
"""

import asyncio

from xiYouAgents import Task
from xiYouAgents.agent import SimpleAgent
from xiYouAgents.model import StubModelProvider, ModelResponse
from xiYouAgents.tool import ToolRegistry, CalculatorTool


async def main():
    # 1. 创建模型 (Stub — 返回预定义响应)
    model = StubModelProvider(responses=[
        ModelResponse(
            content="",
            tool_calls=[{"name": "calculator", "arguments": {"expression": "15 * 7 + 3"}}],
            finish_reason="tool_calls",
        ),
        ModelResponse(
            content="15 * 7 + 3 = 108。所以答案是 108。",
            finish_reason="stop",
        ),
    ])

    # 2. 注册工具
    tools = ToolRegistry()
    tools.register(CalculatorTool())

    # 3. 创建 Agent
    agent = SimpleAgent(
        name="math_agent",
        model=model,
        tools=tools,
        system_prompt="你是一个数学助手，可以用 calculator 工具来计算。",
    )

    # 4. 创建任务
    task = Task(description="计算 15 乘以 7 再加 3 的结果")

    # 5. 运行 — 流式观察每一步
    print(f"[Agent] {agent.name}")
    print(f"[Task] {task.description}")
    print("=" * 50)

    step_num = 1
    async for obs in agent.run(task, max_steps=5):
        print(f"\n--- Step {step_num} ---")
        print(f"[Output] Output: {obs.content[:200]}")
        if obs.tool_calls:
            for tc in obs.tool_calls:
                print(f"[Tool] Tool: {tc['name']}({tc.get('arguments', {})})")
        print(f"[Finish] Finish: {obs.finish_reason}")
        step_num += 1

    print(f"\n[Done] Finished in {agent.state.step_count} steps")


if __name__ == "__main__":
    asyncio.run(main())
