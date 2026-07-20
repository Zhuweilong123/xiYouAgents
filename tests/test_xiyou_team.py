"""测试西游团队应用层."""

import pytest

from xiYouAgents.model import EchoModelProvider, StubModelProvider, ModelResponse
from xiYouAgents.tool import ToolRegistry, CalculatorTool
from apps.xiyou_team import XiYouTeam, XiYouTeamConfig


@pytest.fixture
def echo_config():
    """基于共享 EchoModel 的测试配置."""
    return XiYouTeamConfig(
        model=EchoModelProvider(),
        tools=ToolRegistry(),
        debate_rounds=1,
    )


class TestXiYouTeamConfig:
    def test_defaults(self):
        """默认值 — 无model时 _model_for 抛出异常."""
        config = XiYouTeamConfig()
        assert config.debate_rounds == 2
        assert "孙悟空" in config.wukong_prompt
        assert "猪八戒" in config.bajie_prompt
        assert "唐僧" in config.tangseng_prompt
        assert "沙和尚" in config.shaheshang_prompt

    def test_shared_model_fallback(self):
        """不指定单独模型时 fallback 到共享 model."""
        shared = EchoModelProvider()
        config = XiYouTeamConfig(model=shared)
        assert config._model_for("wukong") is shared
        assert config._model_for("bajie") is shared
        assert config._model_for("tangseng") is shared
        assert config._model_for("shaheshang") is shared

    def test_per_agent_model_override(self):
        """角色专属模型覆盖共享模型."""
        shared = EchoModelProvider()
        pro = EchoModelProvider(model_id="pro")
        flash = EchoModelProvider(model_id="flash")

        config = XiYouTeamConfig(
            model=shared,
            wukong_model=pro,
            shaheshang_model=flash,
        )
        # 有专属模型的用专属
        assert config._model_for("wukong") is pro
        assert config._model_for("shaheshang") is flash
        # 没有的 fallback 到共享
        assert config._model_for("bajie") is shared
        assert config._model_for("tangseng") is shared

    def test_no_model_raises(self):
        """无任何模型配置时抛出异常."""
        config = XiYouTeamConfig()
        with pytest.raises(ValueError, match="No model configured"):
            config._model_for("wukong")

    def test_custom_prompts(self):
        config = XiYouTeamConfig(
            model=EchoModelProvider(),
            wukong_prompt="自定义悟空",
            debate_rounds=3,
        )
        assert config.wukong_prompt == "自定义悟空"
        assert config.debate_rounds == 3


class TestXiYouTeamAgents:
    def test_four_agents_created(self, echo_config):
        team = XiYouTeam(echo_config)
        assert team.wukong.name == "wukong"
        assert team.bajie.name == "bajie"
        assert team.tangseng.name == "tangseng"
        assert team.shaheshang.name == "shaheshang"

    def test_agents_have_system_prompts(self, echo_config):
        team = XiYouTeam(echo_config)
        assert len(team.wukong.system_prompt) > 50
        assert len(team.bajie.system_prompt) > 50
        assert len(team.tangseng.system_prompt) > 50
        assert len(team.shaheshang.system_prompt) > 50

    def test_per_agent_models_assigned(self):
        """验证每个角色使用各自的模型."""
        shared = StubModelProvider(responses=[
            ModelResponse(content="shared", finish_reason="stop"),
        ])
        wukong_pro = StubModelProvider(responses=[
            ModelResponse(content="wukong_pro", finish_reason="stop"),
        ])
        shaheshang_flash = StubModelProvider(responses=[
            ModelResponse(content="shaheshang_flash", finish_reason="stop"),
        ])

        config = XiYouTeamConfig(
            model=shared,
            wukong_model=wukong_pro,
            shaheshang_model=shaheshang_flash,
            debate_rounds=1,
        )
        team = XiYouTeam(config)

        # 验证模型分配
        assert team.wukong.model is wukong_pro
        assert team.bajie.model is shared       # fallback
        assert team.tangseng.model is shared    # fallback
        assert team.shaheshang.model is shaheshang_flash


class TestXiYouTeamRun:
    async def test_run_returns_completed(self, echo_config):
        team = XiYouTeam(echo_config)
        result = await team.run("测试任务：设计一个简单的缓存系统")

        assert result["status"] == "completed"
        assert result["task"] == "测试任务：设计一个简单的缓存系统"
        assert len(result["decision"]) > 0
        assert len(result["execution"]) > 0

        await team.close()

    async def test_run_debate_phase_steps(self, echo_config):
        team = XiYouTeam(echo_config)
        result = await team.run("简单测试")

        # 1 round: debaters=2, rounds=1 → 2 steps, judge=1 → 1 step = 3
        assert len(result["debate_steps"]) == 3

        await team.close()

    async def test_run_execution_phase_steps(self, echo_config):
        team = XiYouTeam(echo_config)
        result = await team.run("简单测试")

        # decompose + worker execute + aggregate = 3
        assert len(result["execution_steps"]) == 3

        await team.close()

    async def test_run_with_tools(self):
        tools = ToolRegistry()
        tools.register(CalculatorTool())
        config = XiYouTeamConfig(
            model=EchoModelProvider(),
            tools=tools,
            debate_rounds=1,
        )
        team = XiYouTeam(config)
        result = await team.run("计算 15 * 7 的结果")

        assert result["status"] == "completed"
        await team.close()

    async def test_run_different_topics(self, echo_config):
        team = XiYouTeam(echo_config)

        topics = [
            "设计一个简单的用户注册流程",
            "实现一个缓存淘汰策略",
        ]
        for topic in topics:
            result = await team.run(topic)
            assert result["status"] == "completed"

        await team.close()

    async def test_run_with_per_agent_models(self):
        """使用按角色分配的模型运行完整流程."""
        config = XiYouTeamConfig(
            wukong_model=EchoModelProvider(model_id="wukong_pro"),
            bajie_model=EchoModelProvider(model_id="bajie_pro"),
            tangseng_model=EchoModelProvider(model_id="tangseng_pro"),
            shaheshang_model=EchoModelProvider(model_id="shaheshang_flash"),
            debate_rounds=1,
        )
        team = XiYouTeam(config)
        result = await team.run("设计登录系统")

        assert result["status"] == "completed"
        assert len(result["decision"]) > 0
        assert len(result["execution"]) > 0
        await team.close()
