"""测试编排系统."""

import pytest

from xiYouAgents.types import Task, TaskResult, TaskStatus
from xiYouAgents.orchestration import (
    Orchestrator, SequentialOrchestrator, DebateOrchestrator,
    HierarchicalOrchestrator,
)


class TestOrchestratorBase:
    def test_cannot_instantiate_abstract(self):
        with pytest.raises(TypeError):
            Orchestrator(agents={})


class TestSequentialOrchestrator:
    async def test_runs_agents_in_order(self, agents_for_orchestration):
        orch = SequentialOrchestrator(
            agents=agents_for_orchestration,
            order=["planner", "coder", "reviewer"],
        )
        task = Task(description="Build a feature")
        result = await orch.run(task)

        assert result.status == TaskStatus.COMPLETED
        assert len(result.agent_steps) == 3
        assert result.agent_steps[0]["agent_name"] == "planner"
        assert result.agent_steps[1]["agent_name"] == "coder"
        assert result.agent_steps[2]["agent_name"] == "reviewer"

    async def test_output_passed_to_next(self, agents_for_orchestration):
        orch = SequentialOrchestrator(
            agents=agents_for_orchestration,
            order=["planner", "coder"],
        )
        task = Task(description="Analyze and code")
        result = await orch.run(task)
        assert result.output is not None

    async def test_custom_order(self, agents_for_orchestration):
        # 自定义只有2个agent且有不同顺序
        orch = SequentialOrchestrator(
            agents=agents_for_orchestration,
            order=["reviewer", "planner"],  # 反向
        )
        task = Task(description="test")
        result = await orch.run(task)
        assert result.agent_steps[0]["agent_name"] == "reviewer"
        assert result.agent_steps[1]["agent_name"] == "planner"

    async def test_invalid_agent_in_order(self, agents_for_orchestration):
        with pytest.raises(ValueError, match="not found"):
            SequentialOrchestrator(
                agents=agents_for_orchestration,
                order=["nonexistent"],
            )

    async def test_close(self, agents_for_orchestration):
        orch = SequentialOrchestrator(agents=agents_for_orchestration)
        await orch.close()  # 不抛异常


class TestDebateOrchestrator:
    async def test_runs_all_rounds(self, agents_for_orchestration):
        """多轮辩论执行正确轮数."""
        # 使用 planner 和 coder 作为辩手, reviewer 作为裁判
        orch = DebateOrchestrator(
            agents=agents_for_orchestration,
            debaters=["planner", "coder"],
            judge="reviewer",
            rounds=2,
        )
        task = Task(description="Which design pattern is better?")
        result = await orch.run(task)

        assert result.status == TaskStatus.COMPLETED
        # 2 debaters x 2 rounds + 1 verdict = 5 steps
        assert len(result.agent_steps) == 5

    async def test_without_judge(self, agents_for_orchestration):
        """无裁判 — 直接拼结论点."""
        orch = DebateOrchestrator(
            agents=agents_for_orchestration,
            debaters=["planner", "coder"],
            rounds=1,
        )
        task = Task(description="A vs B?")
        result = await orch.run(task)
        assert result.status == TaskStatus.COMPLETED

    async def test_debate_results_in_context(self, agents_for_orchestration):
        orch = DebateOrchestrator(
            agents=agents_for_orchestration,
            debaters=["planner", "coder"],
            judge="reviewer",
            rounds=1,
        )
        task = Task(description="Debate topic")
        result = await orch.run(task)

        # 共享上下文中应该有辩轮记录
        round_data = await orch.context.read("round_1")
        assert round_data is not None
        assert "planner" in round_data

    async def test_invalid_debater_raises(self, agents_for_orchestration):
        with pytest.raises(ValueError, match="not in agents"):
            DebateOrchestrator(
                agents=agents_for_orchestration,
                debaters=["ghost"],
            )


class TestHierarchicalOrchestrator:
    async def test_manager_decompose_workers_execute(self, agents_for_orchestration):
        orch = HierarchicalOrchestrator(
            agents=agents_for_orchestration,
            manager="planner",
            workers=["coder", "reviewer"],
        )
        task = Task(description="Build a complete system")
        result = await orch.run(task)

        assert result.status == TaskStatus.COMPLETED
        # 3 phases: decompose, 2 workers execute, aggregate = 4 steps
        assert len(result.agent_steps) == 4

    async def test_worker_results_in_context(self, agents_for_orchestration):
        orch = HierarchicalOrchestrator(
            agents=agents_for_orchestration,
            manager="planner",
            workers=["coder"],
        )
        task = Task(description="Implement feature X")
        result = await orch.run(task)

        worker_output = await orch.context.read("worker_coder")
        assert worker_output is not None

    async def test_invalid_manager_raises(self, agents_for_orchestration):
        with pytest.raises(ValueError, match="not in agents"):
            HierarchicalOrchestrator(
                agents=agents_for_orchestration,
                manager="ghost",
                workers=["coder"],
            )

    async def test_invalid_worker_raises(self, agents_for_orchestration):
        with pytest.raises(ValueError, match="not in agents"):
            HierarchicalOrchestrator(
                agents=agents_for_orchestration,
                manager="planner",
                workers=["ghost"],
            )
