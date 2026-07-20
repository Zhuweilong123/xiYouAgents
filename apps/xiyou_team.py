"""
西游团队 — 四角色多智能体协作方案

角色设定:
  wukong     (孙悟空)  — 全局规划师  分析任务、制定方案
  bajie      (猪八戒)  — 挑战者      质疑 wukong 方案的漏洞和风险
  tangseng   (唐僧)    — 决策者      裁决争论、拍板定案
  shaheshang (沙和尚)  — 执行者      执行敲定后的简单任务

协作流程 (两阶段):
  Phase 1 - 方案论证 (Debate):
    wukong 提出方案 → bajie 质疑挑战 → tangseng 裁定拍板

  Phase 2 - 执行落地 (Hierarchical):
    wukong 将 tangseng 的决策拆解为子任务 → shaheshang 并行执行

使用方式:
    from xiYouAgents.model import DeepSeekModelProvider
    from apps.xiyou_team import XiYouTeam, XiYouTeamConfig

    # 方式1: 按角色分配模型
    config = XiYouTeamConfig(
        wukong_model=DeepSeekModelProvider(model_id="deepseek-v4-pro"),
        bajie_model=DeepSeekModelProvider(model_id="deepseek-v4-pro"),
        tangseng_model=DeepSeekModelProvider(model_id="deepseek-v4-pro"),
        shaheshang_model=DeepSeekModelProvider(model_id="deepseek-v4-flash"),
    )

    # 方式2: 统一模型 + 个别覆盖
    config = XiYouTeamConfig(
        model=DeepSeekModelProvider(model_id="deepseek-v4-pro"),
        shaheshang_model=DeepSeekModelProvider(model_id="deepseek-v4-flash"),
    )

    team = XiYouTeam(config)
    result = await team.run("为电商系统设计用户认证方案")
"""

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

from xiYouAgents.agent import SimpleAgent
from xiYouAgents.types import Task, TaskResult, TaskStatus, Observation
from xiYouAgents.model.interfaces import ModelProvider
from xiYouAgents.tool.registry import ToolRegistry
from xiYouAgents.bus.agent_bus import AgentBus
from xiYouAgents.context.shared_context import SharedContext
from xiYouAgents.orchestration.debate import DebateOrchestrator
from xiYouAgents.orchestration.hierarchical import HierarchicalOrchestrator
from .xiyou_config import (
    WUKONG_SYSTEM_PROMPT, BAJIE_SYSTEM_PROMPT,
    TANGSENG_SYSTEM_PROMPT, SHASHESANG_SYSTEM_PROMPT,
    ROLE_MAX_TOKENS, ROLE_TEMPERATURE,
    build_role_tools,
)


# ======================================================================
# Agent 工厂
# ======================================================================

@dataclass
class XiYouTeamConfig:
    """西游团队配置 — 每个成员可独立定制模型.

    模型分配优先级: 角色专属 model > 共享 model > 报错

    推荐配置 (DeepSeek):
        config = XiYouTeamConfig(
            wukong_model=DeepSeekModelProvider(model_id="deepseek-v4-pro"),
            bajie_model=DeepSeekModelProvider(model_id="deepseek-v4-pro"),
            tangseng_model=DeepSeekModelProvider(model_id="deepseek-v4-pro"),
            shaheshang_model=DeepSeekModelProvider(model_id="deepseek-v4-flash"),
        )
    """

    # ── 共享配置 ──
    model: Optional[ModelProvider] = None                               # 共享模型 (所有角色默认)
    tools: ToolRegistry = field(default_factory=ToolRegistry)            # 共享工具
    bus: Optional[AgentBus] = None                                       # 共享总线
    context: Optional[SharedContext] = None                              # 共享上下文
    memory_db_path: str = "./xiyou_memories.db"                          # 记忆数据库路径

    # ── 角色专属模型 (None = 使用共享 model) ──
    wukong_model: Optional[ModelProvider] = None     # 悟空 — v4-pro
    bajie_model: Optional[ModelProvider] = None       # 八戒 — v4-pro
    tangseng_model: Optional[ModelProvider] = None    # 唐僧 — v4-pro
    shaheshang_model: Optional[ModelProvider] = None  # 沙僧 — v4-flash

    # ── 角色系统提示词 (不提供则使用默认) ──
    wukong_prompt: str = WUKONG_SYSTEM_PROMPT
    bajie_prompt: str = BAJIE_SYSTEM_PROMPT
    tangseng_prompt: str = TANGSENG_SYSTEM_PROMPT
    shaheshang_prompt: str = SHASHESANG_SYSTEM_PROMPT

    # ── 滑动窗口参数 ──
    max_history: int = 40
    keep_recent: int = 20

    # ── 辩论轮次 ──
    debate_rounds: int = 2

    def _model_for(self, role: str) -> ModelProvider:
        """获取指定角色的模型，fallback 到共享 model."""
        role_model = getattr(self, f"{role}_model", None)
        if role_model is not None:
            return role_model
        if self.model is not None:
            return self.model
        raise ValueError(
            f"No model configured for '{role}'. "
            f"Set either 'model' (shared) or '{role}_model' in XiYouTeamConfig."
        )


class XiYouTeam:
    """
    西游团队 — 四角色多智能体协作编排.

    Phase 1 (辩论论证): wukong 方案 → bajie 质疑 → tangseng 裁定
    Phase 2 (执行落地): wukong 拆解 → shaheshang 执行

    Usage:
        from xiYouAgents.model import EchoModelProvider
        from apps.xiyou_team import XiYouTeam

        team = XiYouTeam(model=EchoModelProvider())
        result = await team.run("设计一个用户认证系统")

        print(f"裁决: {result['decision']}")
        print(f"执行: {result['execution']}")
    """

    def __init__(self, config: XiYouTeamConfig):
        self._config = config

        # ── 记忆系统 (每个 Agent 独立 project_id，共享 SQLite 文件) ──
        try:
            from memory_system import MemoryManager
            self._memory = MemoryManager(db_path=config.memory_db_path)
        except Exception:
            self._memory = None

        # 构建四个 Agent — 每个角色使用各自的模型 + 独立的记忆
        self._wukong = self._build_agent("wukong", config._model_for("wukong"),
                                          config.wukong_prompt)
        self._bajie = self._build_agent("bajie", config._model_for("bajie"),
                                         config.bajie_prompt)
        self._tangseng = self._build_agent("tangseng", config._model_for("tangseng"),
                                            config.tangseng_prompt)
        self._shaheshang = self._build_agent("shaheshang", config._model_for("shaheshang"),
                                              config.shaheshang_prompt)

        # 共享基础设施
        self._bus = config.bus or AgentBus()
        self._context = config.context or SharedContext()

    def _build_agent(self, name: str, model: ModelProvider,
                     system_prompt: str) -> SimpleAgent:
        return SimpleAgent(
            name=name,
            model=model,
            tools=build_role_tools(name, self._config.tools),
            memory_manager=self._memory,
            system_prompt=system_prompt,
            max_history=self._config.max_history,
            keep_recent=self._config.keep_recent,
            max_tokens=ROLE_MAX_TOKENS.get(name, 4096),
            temperature=ROLE_TEMPERATURE.get(name, 0.7),
        )

    async def run(self, task_description: str) -> dict[str, Any]:
        """
        执行完整的西游团队协作流程.

        Args:
            task_description: 用户需求描述

        Returns:
            {
                "task": str,              # 原始任务
                "decision": str,          # tangseng 的最终裁决
                "execution": str,         # shaheshang 的执行结果
                "debate_steps": [...],    # 辩论阶段的追踪
                "execution_steps": [...], # 执行阶段的追踪
                "status": str,            # completed | failed
            }
        """
        # ── Phase 1: 方案论证 (Debate) ──
        debate_orch = DebateOrchestrator(
            agents={
                "wukong": self._wukong,
                "bajie": self._bajie,
                "tangseng": self._tangseng,
            },
            debaters=["wukong", "bajie"],
            judge="tangseng",
            rounds=self._config.debate_rounds,
            bus=self._bus,
            context=self._context,
        )

        debate_task = Task(
            id="xiyou_phase1",
            description=task_description,
        )

        debate_result = await debate_orch.run(debate_task)

        # tangseng 的裁决
        decision = debate_result.output

        # ── Phase 2: 执行落地 (Hierarchical) ──
        exec_orch = HierarchicalOrchestrator(
            agents={
                "wukong": self._wukong,
                "shaheshang": self._shaheshang,
            },
            manager="wukong",
            workers=["shaheshang"],
            bus=self._bus,
            context=self._context,
        )

        exec_task = Task(
            id="xiyou_phase2",
            description=(
                f"原始需求: {task_description}\n\n"
                f"===== tangseng 的最终裁决 =====\n"
                f"{decision}\n"
                f"================================\n\n"
                f"请根据以上裁决，拆解为子任务并分配给 shaheshang 执行。"
            ),
        )

        exec_result = await exec_orch.run(exec_task)

        # ── 汇总 ──
        return {
            "task": task_description,
            "decision": decision,
            "execution": exec_result.output,
            "debate_steps": debate_result.agent_steps,
            "execution_steps": exec_result.agent_steps,
            "status": (
                TaskStatus.COMPLETED.value
                if exec_result.status == TaskStatus.COMPLETED
                else TaskStatus.FAILED.value
            ),
        }

    async def stream(self, task_description: str) -> AsyncIterator[dict[str, str]]:
        """
        流式执行 — Agent 每完成一个 Think-Act 步就实时 yield.

        Yields:
            {
                "phase":  "debate" | "execution",
                "agent":  "wukong" | "bajie" | "tangseng" | "shaheshang",
                "content": str,         # 当前产出文本
                "event":  "step" | "round_start" | "complete" | "error",
            }

        Usage:
            async for evt in team.stream("设计用户系统"):
                gui.update(evt["agent"], evt["content"])
        """
        debaters = ["wukong", "bajie"]
        rounds = self._config.debate_rounds

        # ============================================================
        # Phase 1: 辩论 (流式 — 每个 Agent 每步立刻 yield)
        # ============================================================
        yield {
            "phase": "debate", "agent": "system",
            "content": f"Phase 1: 方案论证 ({rounds} 回合)",
            "event": "step",
        }

        debate_history: list[dict] = []
        for r in range(1, rounds + 1):
            yield {
                "phase": "debate", "agent": "system",
                "content": f"--- 第 {r}/{rounds} 回合 ---",
                "event": "round_start",
            }

            history_text = self._build_debate_context(debate_history)

            for name in debaters:
                agent = self._get_agent(name)
                turn_task = Task(
                    id=f"db_{name}_r{r}",
                    description=(
                        f"议题: {task_description}\n\n"
                        f"===== 第 {r}/{rounds} 轮辩论 =====\n"
                        f"你是辩手 '{name}'。基于历史记录，发表或反驳观点。\n\n"
                        f"{history_text}"
                    ),
                    metadata={"round": r},
                )

                # ★ 逐 token 流式输出
                full_text = ""
                async for evt in agent.run_streaming(turn_task, max_steps=5):
                    if evt["type"] == "token":
                        full_text += evt["content"]
                        yield {
                            "phase": "debate",
                            "agent": name,
                            "content": evt["content"],
                            "event": "token",
                        }
                    elif evt["type"] == "tool_result":
                        yield {
                            "phase": "debate",
                            "agent": name,
                            "content": f"\n\n🔧 {evt['content']}\n",
                            "event": "token",
                        }
                    elif evt["type"] == "done":
                        pass

                full = full_text
                debate_history.append({
                    "round": r, "agent": name, "content": full,
                })
                await self._context.write(f"debate_{name}_r{r}", full, agent=name)
                # 每个辩手发言结束加换行
                yield {
                    "phase": "debate",
                    "agent": name,
                    "content": "\n",
                    "event": "token",
                }

        # ── tangseng 裁决 ──
        yield {
            "phase": "debate", "agent": "system",
            "content": "--- tangseng 裁决 ---",
            "event": "round_start",
        }

        judge = self._get_agent("tangseng")
        history_text = self._build_debate_context(debate_history)
        verdict_task = Task(
            id="db_verdict",
            description=(
                f"议题: {task_description}\n\n"
                f"以下是完整的辩论记录:\n{history_text}\n\n"
                f"作为裁判，请基于双方论点做出最终裁决。"
                f"明确指出哪方的观点更有说服力，并给出具体理由和执行边界。"
            ),
            input_data={"debate_history": debate_history},
        )

        decision_parts: list[str] = []
        async for evt in judge.run_streaming(verdict_task, max_steps=5):
            if evt["type"] == "token":
                decision_parts.append(evt["content"])
                yield {
                    "phase": "debate",
                    "agent": "tangseng",
                    "content": evt["content"],
                    "event": "token",
                }
            elif evt["type"] == "done":
                pass

        decision = "".join(decision_parts)
        await self._context.write("verdict", decision, agent="tangseng")

        yield {
            "phase": "debate", "agent": "tangseng",
            "content": decision,
            "event": "complete",
        }

        # ============================================================
        # Phase 2: 执行 (流式 — Manager 拆解 → Worker 执行 → 汇总)
        # ============================================================
        yield {
            "phase": "execution", "agent": "system",
            "content": "Phase 2: 执行落地",
            "event": "step",
        }

        # ── wukong 拆解 ──
        yield {
            "phase": "execution", "agent": "system",
            "content": "--- wukong 拆解任务 ---",
            "event": "round_start",
        }

        wukong = self._get_agent("wukong")
        decomp_task = Task(
            id="ex_decompose",
            description=(
                f"原始需求: {task_description}\n\n"
                f"===== tangseng 的最终裁决 =====\n{decision}\n"
                f"================================\n\n"
                f"请将以上裁决拆解为可执行的子任务。"
                f"使用格式:\nWORKER: shaheshang\nTASK: 具体子任务描述\n---"
            ),
        )

        decomp_parts: list[str] = []
        async for evt in wukong.run_streaming(decomp_task, max_steps=5):
            if evt["type"] == "token":
                decomp_parts.append(evt["content"])
                yield {
                    "phase": "execution",
                    "agent": "wukong",
                    "content": evt["content"],
                    "event": "token",
                }
            elif evt["type"] == "done":
                pass

        await self._context.write("wukong_decompose",
                                  "".join(decomp_parts), agent="wukong")

        # ── shaheshang 执行 ──
        yield {
            "phase": "execution", "agent": "system",
            "content": "--- shaheshang 执行 ---",
            "event": "round_start",
        }

        shaheshang = self._get_agent("shaheshang")
        exec_parts: list[str] = []
        async for evt in shaheshang.run_streaming(
            Task(
                id="ex_execute",
                description=(
                    f"原始需求: {task_description}\n\n"
                    f"===== tangseng 的裁决 =====\n{decision}\n\n"
                    f"===== wukong 的拆解 =====\n"
                    f"{''.join(decomp_parts)}\n\n"
                    f"请逐一执行以上拆解出的子任务，产出具体结果。"
                ),
            ),
            max_steps=8,
        ):
            if evt["type"] == "token":
                exec_parts.append(evt["content"])
                yield {
                    "phase": "execution",
                    "agent": "shaheshang",
                    "content": evt["content"],
                    "event": "token",
                }
            elif evt["type"] == "done":
                pass

        execution_result = "".join(exec_parts)
        await self._context.write("shaheshang_result", execution_result,
                                  agent="shaheshang")

        # ── wukong 汇总 ──
        yield {
            "phase": "execution", "agent": "system",
            "content": "--- wukong 汇总 ---",
            "event": "round_start",
        }

        async for evt in wukong.run_streaming(
            Task(
                id="ex_aggregate",
                description=(
                    f"原始需求: {task_description}\n\n"
                    f"===== shaheshang 的执行结果 =====\n{execution_result}\n\n"
                    f"请汇总执行结果，给出最终报告。"
                ),
            ),
            max_steps=5,
        ):
            if evt["type"] == "token":
                yield {
                    "phase": "execution",
                    "agent": "wukong",
                    "content": evt["content"],
                    "event": "token",
                }

        yield {
            "phase": "execution", "agent": "shaheshang",
            "content": execution_result,
            "event": "complete",
        }

    def _get_agent(self, name: str) -> SimpleAgent:
        mapping = {
            "wukong": self._wukong, "bajie": self._bajie,
            "tangseng": self._tangseng, "shaheshang": self._shaheshang,
        }
        return mapping[name]

    @staticmethod
    def _build_debate_context(history: list[dict]) -> str:
        if not history:
            return "（无历史记录 — 请发表你的开篇论点）"
        lines = []
        for h in history:
            lines.append(
                f"[Round {h['round']}] {h['agent']}:\n{h['content']}\n"
            )
        return "\n".join(lines)

    async def close(self) -> None:
        """清理资源."""
        await self._wukong.close()
        await self._bajie.close()
        await self._tangseng.close()
        await self._shaheshang.close()
        await self._bus.close()
        if self._memory is not None:
            try:
                self._memory.close()
            except Exception:
                pass

    # ── 便捷访问 ──

    @property
    def wukong(self) -> SimpleAgent:
        return self._wukong

    @property
    def bajie(self) -> SimpleAgent:
        return self._bajie

    @property
    def tangseng(self) -> SimpleAgent:
        return self._tangseng

    @property
    def shaheshang(self) -> SimpleAgent:
        return self._shaheshang
