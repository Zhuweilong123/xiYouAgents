"""
西游团队 P2P 版 — 去中心化多智能体协作.

与 XiYouTeam (中心化) 并列，通过配置切换:
    from apps.xiyou_team import XiYouTeam       # 中心化
    from apps.xiyou_team_p2p import P2PXiYouTeam  # P2P

协作流程:
  1. 发布 TASK_NEW(type=planning) → wukong 竞价 → 规划方案
  2. 每轮: 发布 debate.r{N}.wukong → wukong 竞价反驳
          发布 debate.r{N}.bajie  → bajie 竞价反驳
  3. 发布 verdict → tangseng 竞价 → 裁决
  4. 发布 decompose → wukong 竞价 → 拆解
  5. 发布 execute   → shaheshang 竞价 → 执行
  6. 发布 aggregate → wukong 竞价 → 汇总
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

from xiYouAgents.model.interfaces import ModelProvider
from xiYouAgents.model.deepseek import DeepSeekModelProvider
from xiYouAgents.tool.registry import ToolRegistry
from xiYouAgents.bus.agent_bus import AgentBus, AgentMessage
from xiYouAgents.context.shared_context import SharedContext
from xiYouAgents.p2p.agent import P2PAgent
from xiYouAgents.p2p.auth_center import AuthCenter
from xiYouAgents.p2p.protocol import (
    Topic, new_task_message,
)
from .xiyou_config import (
    WUKONG_SYSTEM_PROMPT, BAJIE_SYSTEM_PROMPT,
    TANGSENG_SYSTEM_PROMPT, SHASHESANG_SYSTEM_PROMPT,
    ROLE_MAX_TOKENS, ROLE_THRESHOLDS, ROLE_CAPABILITIES,
    ROLE_BACKOFF, ROLE_SILENCE, ROLE_TEMPERATURE,
    ROLE_DISPLAY_NAMES,
    build_role_tools,
)
from xiYouAgents.p2p.protocol import AgentProfile

logger = logging.getLogger(__name__)
try:
    from .interaction_log import log as ilog
except Exception:
    ilog = logger

# 角色话题订阅
ROLE_TOPICS = {
    "wukong": [
        Topic.TASK_NEW, Topic.TASK_GRANT, Topic.TASK_DENY,
        Topic.TASK_TRANSFER, Topic.HEARTBEAT,
        Topic.TASK_DONE, Topic.VERDICT, Topic.EXEC_RESULT,
    ],
    "bajie": [
        Topic.TASK_NEW, Topic.TASK_GRANT, Topic.TASK_DENY,
        Topic.TASK_TRANSFER, Topic.HEARTBEAT,
        Topic.TASK_DONE,
    ],
    "tangseng": [
        Topic.TASK_NEW, Topic.TASK_GRANT, Topic.TASK_DENY,
        Topic.TASK_TRANSFER, Topic.HEARTBEAT,
        Topic.TASK_DONE,
    ],
    "shaheshang": [
        Topic.TASK_NEW, Topic.TASK_GRANT, Topic.TASK_DENY,
        Topic.TASK_TRANSFER, Topic.HEARTBEAT,
        Topic.TASK_DONE, Topic.EXEC_DECOMPOSE,
    ],
}


@dataclass
class P2PXiYouTeamConfig:
    """P2P 西游团队配置."""

    # 模型
    wukong_model: Optional[ModelProvider] = None
    bajie_model: Optional[ModelProvider] = None
    tangseng_model: Optional[ModelProvider] = None
    shaheshang_model: Optional[ModelProvider] = None

    tools: ToolRegistry = field(default_factory=ToolRegistry)
    memory_db_path: str = "./xiyou_memories.db"
    debate_rounds: int = 2
    max_history: int = 40
    keep_recent: int = 20
    llm_gate: bool = True  # LLM 准入判断 (Agent 自主决定是否发言)
    max_turns: int = 12
    low_novelty_threshold: float = 0.3   # 信息增益低于此值视为"低增益轮"
    max_low_novelty_rounds: int = 2      # 连续低增益轮数触发对话结束

    # 默认从 .env 创建模型
    @classmethod
    def from_env(cls) -> "P2PXiYouTeamConfig":
        pro = DeepSeekModelProvider(model_id="deepseek-v4-pro")
        flash = DeepSeekModelProvider(model_id="deepseek-v4-flash")
        return cls(
            wukong_model=pro,
            bajie_model=pro,
            tangseng_model=pro,
            shaheshang_model=flash,
        )


class P2PXiYouTeam:
    """
    西游团队 P2P 版 — 去中心化编排.

    与 XiYouTeam API 兼容: 同样提供 run() 和 stream().
    """

    def __init__(self, config: P2PXiYouTeamConfig):
        self._config = config
        self._bus = AgentBus()
        self._context = SharedContext()
        from .xiyou_config import ROLE_SILENCE
        self._auth = AuthCenter(
            self._bus,
            collect_window=ROLE_SILENCE.get("collect_window", 2.0),
        )

        # 记忆
        try:
            from memory_system import MemoryManager
            self._memory = MemoryManager(db_path=config.memory_db_path)
        except Exception:
            self._memory = None

        # Session 持久化
        from .session_manager import SessionManager
        self._sessions = SessionManager()
        self._session_id: str = ""

        # 共享负载表
        load_table = self._load_table = __import__(
            'xiYouAgents.p2p.protocol', fromlist=['LoadTable']
        ).LoadTable()

        # 构建四角色 P2PAgent
        self.wukong = self._build("wukong", config.wukong_model,
                                   WUKONG_SYSTEM_PROMPT, load_table)
        self.bajie = self._build("bajie", config.bajie_model,
                                  BAJIE_SYSTEM_PROMPT, load_table)
        self.tangseng = self._build("tangseng", config.tangseng_model,
                                     TANGSENG_SYSTEM_PROMPT, load_table)
        self.shaheshang = self._build("shaheshang", config.shaheshang_model,
                                       SHASHESANG_SYSTEM_PROMPT, load_table)

        self._agents = {
            "wukong": self.wukong,
            "bajie": self.bajie,
            "tangseng": self.tangseng,
            "shaheshang": self.shaheshang,
        }

    def _build(self, name: str, model: ModelProvider,
               system_prompt: str, load_table) -> P2PAgent:
        thresholds = ROLE_THRESHOLDS.get(name, {})
        profile = AgentProfile(
            role=name,
            base_limit=thresholds.get("base_limit", 1),
            factor=thresholds.get("factor", 1.0),
            max_concurrent=thresholds.get("max_concurrent", 3),
            capability_tags=ROLE_CAPABILITIES.get(name, []),
            bid_backoff_range=ROLE_BACKOFF.get(name, (0.1, 2.0)),
            silence_timeout=ROLE_SILENCE.get("silence_timeout", 8.0),
        )
        return P2PAgent(
            name=name, model=model, profile=profile,
            tools=build_role_tools(name, self._config.tools),
            memory_manager=self._memory,
            system_prompt=system_prompt,
            bus=self._bus,
            auth_center=self._auth,
            load_table=load_table,
            max_history=self._config.max_history,
            keep_recent=self._config.keep_recent,
            max_tokens=ROLE_MAX_TOKENS.get(name, 4096),
            temperature=ROLE_TEMPERATURE.get(name, 0.7),
            llm_gate_enabled=self._config.llm_gate,
        )

    # ==================================================================
    # Session 持久化
    # ==================================================================

    def _save_snapshot(self, task: str, conversation: str, last_speaker: str) -> None:
        """保存当前 team 和各 Agent 状态到 session 文件."""
        from .session_manager import Session, AgentStateSnapshot

        agent_states = {}
        for name, agent in self._agents.items():
            agent_states[name] = AgentStateSnapshot(
                messages=[m.model_dump() for m in agent.state.messages],
                step_count=agent.state.step_count,
                finished=agent.state.finished,
            )

        session = Session(
            id=self._session_id,
            task=task,
            created_at=self._session_created_at,
            updated_at="",  # save() 会填
            last_speaker=last_speaker,
            agents=list(self._agents.keys()),
            conversation=conversation,
            agent_states=agent_states,
        )
        self._sessions.save(session)

    def _restore_agent_states(self, agent_states: dict) -> None:
        """从 session 恢复各 Agent 的内部状态."""
        from ..types import Message

        for name, snapshot in agent_states.items():
            if name not in self._agents:
                continue
            agent = self._agents[name]
            agent.state._messages = [
                Message(**m) for m in snapshot.messages
            ]
            agent.state._step_count = snapshot.step_count
            agent.state._finished = snapshot.finished

    # ==================================================================
    # Public API
    # ==================================================================

    async def run(self, task_description: str, history: str = "",
                  resume_session: str = "") -> dict[str, Any]:
        """执行完整 P2P 协作流程 (收集所有结果后返回)."""
        results = []
        async for evt in self.stream(task_description, history=history,
                                      resume_session=resume_session):
            results.append(evt)
        return self._build_result(results, task_description)

    async def stream(self, task_description: str,
                     history: str = "",
                     resume_session: str = "") -> AsyncIterator[dict]:
        """开放对话模式 — 支持多轮历史累积 + Session 持久化.

        Args:
            task_description: 用户输入
            history:          对话历史文本 (纯文本, 兼容旧接口)
            resume_session:   session_id — 不为空则从该 session 恢复 Agent 状态
        """
        await self._auth.listen()
        for agent in self._agents.values():
            await agent.listen(ROLE_TOPICS.get(agent.name, []))
            await agent.start_heartbeat()
        await asyncio.sleep(1.0)

        max_turns = self._config.max_turns
        directed_to, clean_task = self._parse_mention(task_description)

        # ── Session 初始化 ──
        if resume_session:
            loaded = self._sessions.load(resume_session)
            if loaded:
                self._session_id = loaded.id
                self._session_created_at = loaded.created_at
                self._restore_agent_states(loaded.agent_states)
                conversation = (
                    f"{loaded.conversation}\n\n【用户】\n{task_description}"
                    if loaded.conversation else f"【初始需求】\n{task_description}"
                )
                ilog.info(f">>> 恢复 Session: {resume_session}")
            else:
                self._session_id = self._sessions.new_session_id()
                self._session_created_at = ""
                conversation = f"【初始需求】\n{task_description}"
        else:
            self._session_id = self._sessions.new_session_id()
            self._session_created_at = ""
            conversation = f"{history}\n\n【用户】\n{task_description}" if history else f"【初始需求】\n{task_description}"

        ilog.info(f">>> 用户提问: {task_description[:100]}...")
        yield {"phase": "system", "agent": "system",
               "content": f"开放对话模式 (max {max_turns} turns){' [恢复: '+resume_session+']' if resume_session else ''}",
               "event": "step", "session_id": self._session_id}

        last_speaker = ""
        premature_end = False
        consecutive_low_novelty = 0
        for turn in range(1, max_turns + 1):
            ilog.info(f"--- Turn {turn}/{max_turns} ---")
            yield {"phase": "system", "agent": "system",
                   "content": f"--- Turn {turn} ---",
                   "event": "round_start"}

            result = ""
            gate_stats: dict = {}
            # @指定 → 流式执行 (逐 token yield, 与广播路径一致)
            if directed_to and directed_to in self._agents:
                yield {"phase": "debate", "agent": "system",
                       "content": f"@指定 → {directed_to}", "event": "step"}
                agent = self._agents[directed_to]
                last_speaker = directed_to
                async for evt in self._stream_directed(
                    agent, directed_to, conversation,
                ):
                    if evt.get("event") == "result":
                        result = evt["content"]
                    else:
                        yield evt
                directed_to = None
                # @指定执行轮: 重置低增益计数 (执行轮不算讨论空转)
                consecutive_low_novelty = 0
            else:
                async for evt in self._broadcast_and_stream(
                    conversation, "general", "debate",
                    gate_stats=gate_stats,
                ):
                    if evt.get("event") == "result":
                        result = evt["content"]
                        ilog.info(f">>> Turn {turn} result 收到: {len(result)}字")
                    else:
                        agent_name = evt.get("agent", "")
                        if agent_name and agent_name in self._agents:
                            last_speaker = agent_name
                        yield evt

            if not result:
                loads = ", ".join(
                    f"{n}={a.current_load:.0f}"
                    for n, a in self._agents.items()
                )
                ilog.info(f">>> 无人发言 ({loads}), 对话结束")
                yield {"phase": "system", "agent": "system",
                       "content": f"无人发言 (loads: {loads})，对话结束",
                       "event": "complete"}
                premature_end = True
                break

            # 拼接时带上说话人标签，让模型明确知道每段话是谁说的
            speaker = ROLE_DISPLAY_NAMES.get(last_speaker, last_speaker)
            conversation += f"\n\n【{speaker}】\n{result}"

            # ── 信息增益判定: 低增益 或 唐僧终止信号 → 累计 → 结束
            tangseng_closed = (
                last_speaker == "tangseng"
                and self._detect_closure(result)
            )
            round_max_novelty = gate_stats.get("max_novelty_gain", 1.0)
            thresh = self._config.low_novelty_threshold
            max_low = self._config.max_low_novelty_rounds

            if round_max_novelty < thresh or tangseng_closed:
                consecutive_low_novelty += 1
                reasons: list[str] = []
                if round_max_novelty < thresh:
                    reasons.append(f"max_novelty={round_max_novelty:.2f}<{thresh}")
                if tangseng_closed:
                    reasons.append("唐僧终止信号")
                ilog.info(
                    f">>> 低增益轮 {consecutive_low_novelty}/{max_low} "
                    f"({', '.join(reasons)})"
                )
                if consecutive_low_novelty >= max_low:
                    ilog.info(
                        f">>> 连续 {consecutive_low_novelty} 轮低增益, "
                        f"对话结束"
                    )
                    yield {"phase": "system", "agent": "system",
                           "content": "话题已充分讨论，对话自然结束",
                           "event": "complete"}
                    premature_end = True
                    break
            else:
                if consecutive_low_novelty > 0:
                    ilog.info(
                        f">>> 低增益计数器重置 "
                        f"(max_novelty={round_max_novelty:.2f} >= {thresh})"
                    )
                consecutive_low_novelty = 0

            # ── 每轮结束存盘 ──
            self._save_snapshot(task_description, conversation, last_speaker)

            # Agent 间 @mention: 解析上一轮发言首行, 定向下一轮
            next_target, _ = self._parse_mention(result)
            if next_target and next_target != last_speaker:
                directed_to = next_target
                last_speaker = ""  # 重置, 下一轮定向执行后重新设置

        # ── 对话结束终存 ──
        if not premature_end:
            self._save_snapshot(task_description, conversation, last_speaker)
            yield {"phase": "system", "agent": "system",
                   "content": f"对话结束 (max {max_turns} turns)",
                   "event": "complete"}
        else:
            self._save_snapshot(task_description, conversation, last_speaker)

        for agent in self._agents.values():
            await agent.stop()

    # ==================================================================
    # Directed Streaming — 流式逐 token yield, 最后 yield result sentinel
    # ==================================================================

    async def _stream_directed(self, agent, role: str,
                               description: str) -> "AsyncIterator[dict]":
        """
        @指定 Agent 的流式执行 — 逐 token yield, 最后 yield result sentinel.

        与 _broadcast_and_stream 返回值格式一致:
          {"event": "token", ...}     # 逐字
          {"event": "result", ...}    # 最后一条: 完整结果
        """
        from uuid import uuid4
        task_id = uuid4().hex[:12]
        stream_topic = f"task.stream.{task_id}"
        q: asyncio.Queue = asyncio.Queue()
        done = asyncio.Event()
        result_text = ""

        async def _on_token(msg: AgentMessage) -> None:
            pl = msg.payload or {}
            if pl.get("task_id") == task_id:
                q.put_nowait(pl)

        async def _on_done(msg: AgentMessage) -> None:
            nonlocal result_text
            pl = msg.payload or {}
            if pl.get("task_id") == task_id:
                if not result_text:
                    result_text = pl.get("result", "")
                done.set()

        self._bus.subscribe("orch_direct", stream_topic, _on_token)
        self._bus.subscribe("orch_direct", Topic.TASK_DONE, _on_done)

        try:
            exec_task = asyncio.create_task(
                agent._execute(task_id, description)
            )

            while not done.is_set():
                try:
                    pl = await asyncio.wait_for(q.get(), timeout=0.1)
                    yield {
                        "phase": "debate", "agent": pl.get("agent", role),
                        "content": pl.get("content", ""), "event": "token",
                    }
                except asyncio.TimeoutError:
                    if exec_task.done():
                        break

            while not q.empty():
                pl = q.get_nowait()
                yield {
                    "phase": "debate", "agent": pl.get("agent", role),
                    "content": pl.get("content", ""), "event": "token",
                }
        finally:
            self._bus.unsubscribe("orch_direct", stream_topic)
            self._bus.unsubscribe("orch_direct", Topic.TASK_DONE)

        if not result_text and exec_task.done():
            result_text = exec_task.result()
        yield {
            "phase": "debate", "agent": "", "content": result_text,
            "event": "result",
        }

    # ==================================================================
    # Broadcast Helper — async generator, yield tokens + sentinel
    # ==================================================================

    async def _broadcast_and_stream(self, description: str,
                                     task_type: str, phase: str,
                                     gate_stats: Optional[dict] = None,
                                     ) -> AsyncIterator[dict]:
        """
        发布广播任务 → 逐 token yield → 最后 yield result sentinel.

        调用方:
            result = ""
            async for evt in self._broadcast_and_stream(desc, type, phase):
                if evt.get("event") == "result":
                    result = evt["content"]
                else:
                    yield evt  # token to GUI
        """
        task_msg = new_task_message(description=description, task_type=task_type)
        task_id = task_msg["id"]
        stream_topic = f"task.stream.{task_id}"
        gate_topic = f"task.gate.{task_id}"

        q: asyncio.Queue = asyncio.Queue()
        done = asyncio.Event()
        result_text = ""
        gate_results: dict[str, dict] = {}  # agent → {willingness, load}
        granted = False  # 有 agent 被 AuthCenter 授权, 正在执行
        granted_holder = ""  # GRANT 的 holder, 只放行其 token 防串话

        async def _on_token(msg: AgentMessage) -> None:
            pl = msg.payload or {}
            if pl.get("task_id") == task_id:
                # 只放行 GRANT holder 的 token: 若因异常出现多个执行者
                # 对同一 task_id 流式输出, 丢弃非 holder 的, 防止串话。
                if granted_holder and pl.get("agent") != granted_holder:
                    return
                q.put_nowait(pl)

        async def _on_done(msg: AgentMessage) -> None:
            nonlocal result_text
            pl = msg.payload or {}
            if pl.get("task_id") == task_id:
                if not result_text:
                    result_text = pl.get("result", "")
                done.set()

        async def _on_gate(msg: AgentMessage) -> None:
            pl = msg.payload or {}
            gate_results[pl.get("agent", msg.sender)] = {
                "willingness": pl.get("willingness", 0.5),
                "novelty_gain": pl.get("novelty_gain", 0.5),
                "load": pl.get("load", 0),
            }

        async def _on_grant(msg: AgentMessage) -> None:
            nonlocal elapsed, granted, granted_holder
            pl = msg.payload or {}
            if pl.get("task_id") == task_id:
                # AuthCenter 已授权 → 即将开始执行。
                # 标记 granted 并重置静默计时，防止 Gate Check 在
                # LLM 首 token 延迟期间误判"无人发言"。
                granted = True
                granted_holder = pl.get("holder", "")
                elapsed = 0
                ilog.info(f">>> GRANT {pl.get('holder', '?')} — 重置静默计时")

        self._bus.subscribe("orch", stream_topic, _on_token)
        self._bus.subscribe("orch", Topic.TASK_DONE, _on_done)
        self._bus.subscribe("orch", gate_topic, _on_gate)
        self._bus.subscribe("orch", Topic.TASK_GRANT, _on_grant)

        # 发布广播任务
        await self._bus.publish(AgentMessage(
            sender="orchestrator", topic=Topic.TASK_NEW, payload=task_msg,
        ))

        # 逐 token yield (max 120s total timeout)
        max_wait = 120.0
        # Gate Check 必须覆盖最坏情况:
        #   意愿评估最长 ~6s + 退避最长 ~7s + AuthCenter 收集 2s ≈ 15s
        # 设 15s 确保慢 Agent 也有机会完成竞标再判定"无人发言"
        GATE_CHECK_DELAY = 15.0
        elapsed = 0.0
        gate_checked = False

        while not done.is_set() and elapsed < max_wait:
            try:
                pl = await asyncio.wait_for(q.get(), timeout=0.1)
                elapsed = 0  # reset on activity
                yield {
                    "phase": phase, "agent": pl.get("agent", ""),
                    "content": pl.get("content", ""), "event": "token",
                }
            except asyncio.TimeoutError:
                elapsed += 0.1

                # 静默超时后检查意愿分 + 信息增益
                if not gate_checked and elapsed >= GATE_CHECK_DELAY:
                    gate_checked = True
                    gate_summary = ", ".join(
                        f"{a}={g.get('willingness', '?'):.2f}"
                        for a, g in sorted(gate_results.items())
                    ) if gate_results else "(无上报)"
                    # 计算本轮最高信息增益
                    novelty_values = [g.get("novelty_gain", 0.5) for g in gate_results.values()]
                    max_novelty = max(novelty_values) if novelty_values else 1.0
                    novelty_summary = ", ".join(
                        f"{a}={g.get('novelty_gain', '?'):.2f}"
                        for a, g in sorted(gate_results.items())
                    ) if gate_results else "(无上报)"
                    ilog.info(
                        f">>> Gate check @ {GATE_CHECK_DELAY:.0f}s: "
                        f"{len(gate_results)}/4 [意愿: {gate_summary}] "
                        f"[增益: {novelty_summary}] max_novelty={max_novelty:.2f}"
                    )
                    # 传出 max_novelty_gain 给调用方
                    if gate_stats is not None:
                        gate_stats["max_novelty_gain"] = max_novelty
                    if len(gate_results) >= 3:
                        all_skipped = all(
                            g.get("willingness", 0.5) <= 0.1
                            for g in gate_results.values()
                        )
                        # 已有 agent 被授权执行 → 不判全员跳过。
                        # (willingness 低分可能是意愿评估解析失败的假值,
                        #  但 GRANT 是 AuthCenter 的真实仲裁结果)
                        if all_skipped and not granted:
                            ilog.info(">>> 全员跳过, 本轮无人可发言")
                            break
                        if all_skipped and granted:
                            ilog.info(
                                ">>> 意愿分普遍偏低, 但已有 agent 执行中, "
                                "继续等待其输出"
                            )

        # 清理队列
        while not q.empty():
            pl = q.get_nowait()
            yield {
                "phase": phase, "agent": pl.get("agent", ""),
                "content": pl.get("content", ""), "event": "token",
            }

        ilog.info(f">>> broadcast 结束: result={len(result_text)}字, elapsed={elapsed:.0f}s")

        self._bus.unsubscribe("orch", stream_topic)
        self._bus.unsubscribe("orch", Topic.TASK_DONE)
        self._bus.unsubscribe("orch", gate_topic)
        self._bus.unsubscribe("orch", Topic.TASK_GRANT)

        # 返回结果
        yield {
            "phase": phase, "agent": "", "content": result_text,
            "event": "result",
        }

    # ==================================================================
    # Helpers
    # ==================================================================

    # @mention 别名表 (首行 @角色名 才触发定向)
    _MENTION_MAP = {
        "@wukong": "wukong", "@悟空": "wukong", "@wk": "wukong",
        "@bajie": "bajie", "@八戒": "bajie", "@bj": "bajie",
        "@tangseng": "tangseng", "@唐僧": "tangseng", "@ts": "tangseng",
        "@shaheshang": "shaheshang", "@沙僧": "shaheshang",
        "@沙和尚": "shaheshang", "@shs": "shaheshang",
    }

    @classmethod
    def _parse_mention(cls, text: str) -> tuple[Optional[str], str]:
        """
        解析文本首行的 @mention.

        Returns:
            (directed_role, cleaned_text)
            - directed_role: 被 @ 的角色名 (None = 无定向)
            - cleaned_text:  去掉 @mention 前缀后的文本
        """
        if not text or not text.startswith("@"):
            return None, text
        first_line = text.split("\n")[0]
        for alias, role in cls._MENTION_MAP.items():
            if first_line.startswith(alias):
                # 去掉 @角色名 前缀
                remaining = first_line[len(alias):].strip()
                if remaining:
                    clean = remaining + text[len(first_line):]
                else:
                    # 首行只有 @角色名, 去掉整行
                    rest = text[len(first_line):].lstrip("\n")
                    clean = rest
                return role, clean
        return None, text

    # ── 唐僧终止信号检测 ──────────────────────────────────────────

    # 唐僧输出中出现这些短语 → 判定讨论结束
    _CLOSURE_PHRASES: tuple[str, ...] = (
        "讨论结束", "对话结束",
        "此事到此为止", "此事已定", "此事已了",
        "都散了", "都散了罢", "散了吧",
        "不必再议", "无需再争", "无需再议",
        "到此为止", "到此结束",
    )

    @classmethod
    def _detect_closure(cls, text: str) -> bool:
        """检测唐僧输出中是否包含讨论终止信号."""
        return any(phrase in text for phrase in cls._CLOSURE_PHRASES)

    @staticmethod
    def _format_history(history: list[dict]) -> str:
        if not history:
            return "(无)"
        lines = []
        for h in history:
            lines.append(f"[Round {h['round']}] {h['agent']}: {h['content'][:300]}")
        return "\n".join(lines)

    def _build_result(self, events: list, task: str) -> dict:
        """从事件流构建结果字典."""
        last_content = ""
        for evt in reversed(events):
            if evt.get("event") == "complete":
                last_content = evt.get("content", "")
                break
        return {
            "task": task,
            "output": last_content,
            "status": "completed",
            "events": events,
        }

    async def close(self) -> None:
        await self._auth.stop()
        for agent in self._agents.values():
            await agent.close()
        await self._bus.close()
        if self._memory:
            try:
                self._memory.close()
            except Exception:
                pass
