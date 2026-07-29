"""
P2PAgent — 去中心化智能体 (认领协议版).

在 SimpleAgent 基础上增加:
  - 心跳发送 (周期上报负载)
  - 负载表维护 (从心跳更新)
  - 路由判断 (@指定 → 直接执行, 广播 → CLAM/GRANT/DENY)
  - 两级拒绝策略 (静默等待 → 超时转派)
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Optional

from ..agent.base import SimpleAgent
from ..bus.agent_bus import AgentBus, AgentMessage
from ..model.interfaces import ModelProvider
from ..tool.registry import ToolRegistry
from .protocol import (
    AgentProfile, LoadTable, DynamicThreshold,
    Topic, ROLE_PROFILES, new_task_message,
)

ROLE_NAMES = {
    "wukong": "悟空", "bajie": "八戒",
    "tangseng": "唐僧", "shaheshang": "沙僧",
}
from .claiming import TaskClaiming
from .auth_center import AuthCenter

logger = logging.getLogger(__name__)

def _get_ilog():
    """获取交互日志, 失败不抛异常."""
    try:
        from apps.interaction_log import log
        return log
    except Exception:
        return None

HEARTBEAT_INTERVAL = 5.0


@dataclass
class WillingnessResult:
    """发言意愿 + 信息增益评估结果."""
    willingness: float
    novelty_gain: float
    reason: str = ""


class P2PAgent(SimpleAgent):
    """
    去中心化 Agent — 自主监听、认领、执行.

    消息路由:
      1. @指定 (recipient == self.name) → 专属通道, 直接执行
      2. 广播 (recipient is None) → CLAIM → AuthCenter → GRANT/DENY
    """

    def __init__(
        self,
        name: str,
        model: ModelProvider,
        profile: Optional[AgentProfile] = None,
        tools: Optional[ToolRegistry] = None,
        memory_manager: Optional[Any] = None,
        system_prompt: str = "",
        bus: Optional[AgentBus] = None,
        auth_center: Optional[AuthCenter] = None,
        load_table: Optional[LoadTable] = None,
        max_history: int = 40,
        keep_recent: int = 20,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        llm_gate_enabled: bool = True,
        max_tool_calls_per_turn: int = 5,
    ):
        super().__init__(
            name=name, model=model, tools=tools,
            memory_manager=memory_manager,
            system_prompt=system_prompt, bus=bus,
            max_history=max_history, keep_recent=keep_recent,
            max_tokens=max_tokens,
            temperature=temperature,
            max_tool_calls_per_turn=max_tool_calls_per_turn,
        )
        self.profile = profile or ROLE_PROFILES.get(name, AgentProfile(role=name))
        self.auth = auth_center
        self.load_table = load_table or LoadTable()
        self._task_count = 0  # 历史执行计数 (只增不减, 均衡各角色负载)
        self._llm_gate_enabled = llm_gate_enabled
        self._heartbeat_task: Optional[asyncio.Task] = None
        self._active_claiming: Optional[TaskClaiming] = None
        # 沉默检测 (P2P gossip)
        self._last_task_at: float = 0.0
        self._last_task_id: str = ""
        self._seen_task_done: dict[str, bool] = {}
        self._executed: set[str] = set()  # 已执行的 task_id, 防重复执行
        self._silence_boost: bool = False  # 接盘模式, 临时降低阈值

    # ── 心跳 ──────────────────────────────────────────────────────

    async def start_heartbeat(self) -> None:
        if self._heartbeat_task is not None:
            return
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

    async def _heartbeat_loop(self) -> None:
        while True:
            try:
                await self._publish(Topic.HEARTBEAT, {
                    "load": self.current_load,
                    "total": self._task_count,
                    "role": self.profile.role,
                    "last_task_at": self._last_task_at,
                })
            except Exception as exc:
                logger.warning(f"[{self.name}] Heartbeat error: {exc}")
            await asyncio.sleep(HEARTBEAT_INTERVAL)

    # ── 属性 ──────────────────────────────────────────────────────

    @property
    def current_load(self) -> float:
        # 接盘模式下汇报较低负载, 让动态阈值更容易通过
        base = float(self._task_count)
        if self._silence_boost:
            return base * 0.5  # 减半报告, 降低"超载"判定
        return base

    def _detect_silence(self) -> bool:
        """
        从心跳 gossip 检测系统沉默.

        如果有邻居的 last_task_at 和自己差不多 → 大家都在跟进, 不沉默.
        如果所有邻居的 last_task_at 都比自己旧 > 5s → 自己是唯一在跟进的 → 沉默.
        """
        if not self.load_table or len(self.load_table) == 0:
            return False
        gap = self.load_table.time_since_last_activity(exclude_self=self.name)
        return gap > 5.0

    # ── 消息监听 ──────────────────────────────────────────────────

    async def listen(self, topics: list[str]) -> None:
        if self.bus is None:
            raise RuntimeError("P2PAgent requires a bus to listen")
        for topic in topics:
            self.bus.subscribe(self.name, topic, self._on_message)

    async def _on_message(self, msg: AgentMessage) -> None:
        payload = msg.payload or {}
        recipient = msg.recipient or payload.get("recipient")

        # AuthCenter 的 GRANT/DENY 始终走 broadcast handler
        # (内部有 _active_claiming + holder 校验，不会误触发)
        if msg.topic in (Topic.TASK_GRANT, Topic.TASK_DENY):
            await self._handle_broadcast(msg)
        elif recipient == self.name:
            # @指定 → 专属通道
            await self._handle_direct(msg)
        elif recipient is None:
            # 广播 → 认领流程
            await self._handle_broadcast(msg)

    # ── 专属通道 ──────────────────────────────────────────────────

    async def _handle_direct(self, msg: AgentMessage) -> None:
        payload = msg.payload or {}
        task_id = payload.get("id", msg.id)
        description = payload.get("description", "")
        if not description:
            return

        self._just_spoke = False  # @指定不触发冷却
        if (l := _get_ilog()): l.info(f"[{self.name}] @指定: {description[:60]}...")
        await self._execute(task_id, description)

    # ── 广播 + 认领 + GRANT/DENY ──────────────────────────────────

    async def _handle_broadcast(self, msg: AgentMessage) -> None:
        # 不处理自己发布的消息
        if msg.sender == self.name:
            return

        topic = msg.topic
        payload = msg.payload or {}

        if topic == Topic.HEARTBEAT:
            sender = msg.sender
            if sender and sender != self.name:
                self.load_table.update(
                    sender,
                    load=payload.get("load", 0),
                    active=payload.get("active", 0),
                    last_task_at=payload.get("last_task_at", 0),
                )
                # 从心跳感知: 如果自己的 last_task_at 比其他人都新,
                # 说明自己可能是唯一在跟进当前任务的 (用于沉默检测)

        elif topic == Topic.TASK_DONE:
            task_id = payload.get("task_id", "")
            if task_id:
                self._seen_task_done[task_id] = True
                # 清理旧记录 (保留最近 20 个)
                if len(self._seen_task_done) > 20:
                    oldest = min(self._seen_task_done.keys(),
                                 key=lambda k: len(self._seen_task_done))
                    del self._seen_task_done[oldest]

        elif topic == Topic.TASK_GRANT:
            task_id = payload.get("task_id", "")
            holder = payload.get("holder", "")
            # 只允许 AuthCenter 指定的 holder 执行，防止竞态下
            # 其他尚在退避中的 Agent 也误触发 on_granted
            if holder != self.name:
                return
            if (self._active_claiming
                    and self._active_claiming.task["id"] == task_id):
                # 正常竞价获胜
                await self._active_claiming.on_granted(self._publish)
                self._active_claiming = None
            else:
                # 转派授权: 我没在竞价这个任务, AuthCenter 直接把任务判给我。
                # AuthCenter 已原子登记我为 holder (与竞价互斥), 不会重复执行。
                if getattr(self, '_seen_task_done', {}).get(task_id):
                    return  # 任务已被完成, 不重复执行
                task = payload.get("task", {})
                desc = task.get("description", "")
                if desc:
                    if (l := _get_ilog()):
                        l.info(f"[{self.name}] 接受转派授权, 执行 ({task_id[:8]})")
                    await self._execute(task_id, desc)

        elif topic == Topic.TASK_DENY:
            if self._active_claiming:
                self._active_claiming.on_denied(
                    payload.get("holder", "")
                )
                self._active_claiming = None

        elif topic == Topic.TASK_TRANSFER:
            # 转派请求由 AuthCenter 统一仲裁 (见 AuthCenter._on_transfer),
            # 登记成功后会广播 GRANT, 接收方凭 GRANT 执行。
            # 此处不再直接执行, 避免与竞价通道并发导致同一任务被多人执行。
            pass

        elif topic == Topic.TASK_NEW:
            task = payload
            if not task.get("description"):
                return
            asyncio.create_task(self._run_claiming(task))

    # ── 认领流程 ──────────────────────────────────────────────────

    async def _run_claiming(self, task: dict) -> None:
        """P2P 竞价: 评估意愿 → 竞价 → (失败则观望重评)."""
        async def on_win(t: dict) -> None:
            await self._execute(
                t.get("id", ""), t.get("description", "")
            )

        # 刚发过言 → 跳过本轮, 不抢自己的讨论 (保留硬冷却)
        if getattr(self, '_just_spoke', False):
            self._just_spoke = False
            if (l := _get_ilog()): l.info(f"[{self.name}] 刚发言, 跳过本轮")
            # 上报意愿=0, 让编排器知道本轮不参与 (用于 Gate check 正确判断)
            await self._publish(f"task.gate.{task.get('id', '')}", {
                "agent": self.name, "willingness": 0,
                "novelty_gain": 0, "load": self.current_load,
            })
            return
        self._just_spoke = False

        task_id = task.get("id", "")
        description = task.get("description", "")

        # 记录任务时间戳 (用于心跳 gossip)
        self._last_task_at = time.time()
        self._last_task_id = task_id

        # 1. 评估意愿 (总是执行, 不跳过)
        wresult = await self.assess_willingness(description)

        # 上报意愿 + 信息增益 (便于诊断 + Gate check)
        await self._publish(f"task.gate.{task_id}", {
            "agent": self.name,
            "willingness": wresult.willingness,
            "novelty_gain": wresult.novelty_gain,
            "load": self.current_load,
        })

        # 2. 竞价 — 永远参与, 意愿只影响退避速度
        claiming = TaskClaiming(
            task=task,
            profile=self.profile,
            load_table=self.load_table,
            current_load=self.current_load,
            auth_center=self.auth,
            on_win=on_win,
            willingness=wresult.willingness,
            is_done_fn=self._is_task_done,
        )
        self._active_claiming = claiming
        await claiming.run(
            publish_fn=self._publish_claim,
            sleep_fn=asyncio.sleep,
        )

        # 3. 观望重评: 竞价失败 → 等 TASK_DONE, N 秒无人完成 → 重新竞价
        if not getattr(claiming, '_won_bid', False):
            # 我没赢 → 观望等待赢家完成
            await self._watch_and_reassess(task)

    async def _watch_and_reassess(self, task: dict) -> None:
        """观望: 等 AuthCenter 仲裁 + 赢家完成. 超时则接盘 (P2P liveness 保证)."""
        task_id = task.get("id", "")
        tick = 0.3

        # Phase 1: 等 AuthCenter 完成仲裁 (collect_window 通常 2s, 给 4s 安全边界)
        arb_elapsed = 0.0
        arb_timeout = 4.0
        while arb_elapsed < arb_timeout:
            if getattr(self, '_seen_task_done', {}).pop(task_id, False):
                return  # 有人已完成
            if self.auth and self.auth.is_claimed(task_id):
                break  # 有人认领了, 进入 Phase 2
            await asyncio.sleep(tick)
            arb_elapsed += tick

        if not self.auth or not self.auth.is_claimed(task_id):
            # 仲裁窗口过了仍无人认领 → 系统沉默, 接盘
            return await self._rebid(task)

        # Phase 2: 有人认领, 等赢家完成 (最长 12s)
        holder = self.auth.get_holder(task_id)
        if holder == self.name:
            return  # 我就是持有者, 不需要等

        exec_elapsed = 0.0
        exec_timeout = 12.0
        while exec_elapsed < exec_timeout:
            if getattr(self, '_seen_task_done', {}).pop(task_id, False):
                return  # 赢家完成了
            if not self.auth.is_claimed(task_id):
                # 认领超时释放了 → 接盘
                return await self._rebid(task)
            await asyncio.sleep(tick)
            exec_elapsed += tick

        # 赢家超时未完成 → 接盘
        if self.auth and self.auth.is_claimed(task_id):
            return  # 还持有中, 但不等于失败, 再给点时间
        await self._rebid(task)

    async def _rebid(self, task: dict) -> None:
        """降阈值重新竞价."""
        ilog = _get_ilog()
        task_id = task.get("id", "")
        # 竞态防护: 赢家"正常完成并 release"与"超时未释放"在本节点都表现为
        # is_claimed=False。接盘前最后确认任务没被正常完成, 避免重复执行。
        if getattr(self, '_seen_task_done', {}).get(task_id):
            msg = f"[{self.name}] Rebid 取消: {task_id[:8]} 已被正常完成"
            if ilog:
                ilog.info(msg)
            else:
                logger.info(msg)
            return
        msg = f"[{self.name}] Rebid: taking over {task_id}"
        if ilog:
            ilog.info(msg)
        else:
            logger.info(msg)
        self._silence_boost = True
        try:
            claiming = TaskClaiming(
                task=task,
                profile=self.profile,
                load_table=self.load_table,
                current_load=self.current_load,
                auth_center=self.auth,
                on_win=lambda t: asyncio.create_task(
                    self._execute(t.get("id", ""), t.get("description", ""))
                ),
                willingness=0.7,
                is_done_fn=self._is_task_done,
            )
            self._active_claiming = claiming
            await claiming.run(
                publish_fn=self._publish_claim,
                sleep_fn=asyncio.sleep,
            )
        finally:
            self._silence_boost = False

    def _is_task_done(self, task_id: str) -> bool:
        """任务是否已完成 — 被他人做完 (_seen_task_done) 或本 agent 已执行过."""
        return (task_id in getattr(self, '_seen_task_done', {})
                or task_id in self._executed)

    async def _publish_claim(self, topic: str, data: dict) -> None:
        """发 CLAIM 或 TASK_DONE 到 AuthCenter/bus."""
        await self._publish(topic, data)

    # ── 任务执行 ──────────────────────────────────────────────────

    async def _execute(self, task_id: str, description: str) -> str:
        # 防重复: 同一 task_id 只执行一次, 无论经转派/竞价/接盘哪条路径进来。
        # (agent 借转派执行后, 其并行 _run_claiming 可能仍发出 CLAIM 并再次
        #  被授权, 没有这个守卫就会把同一任务重做一遍)
        if task_id and task_id in self._executed:
            if (l := _get_ilog()):
                l.info(f"[{self.name}] 跳过重复执行 ({task_id[:8]})")
            return ""
        self._executed.add(task_id)
        if len(self._executed) > 50:  # 容量控制, 只留最近
            self._executed = set(list(self._executed)[-25:])

        self._task_count += 1
        self._just_spoke = True  # 发言后冷却, 下一轮不抢
        ilog = _get_ilog()
        if ilog: ilog.info(f"[{self.name}] 执行 (load={self._task_count}) — 上下文 {len(description)}字")
        from ..types import Task as AgentTask

        task = AgentTask(id=task_id or "p2p_task", description=description)
        result_parts: list[str] = []
        async for evt in self.run_streaming(task):
            if evt["type"] == "token":
                result_parts.append(evt["content"])
                await self._publish(f"task.stream.{task_id}", {
                    "agent": self.name,
                    "content": evt["content"],
                    "task_id": task_id,
                })
            elif evt["type"] == "tool_call":
                tool_name = evt.get("name", "?")
                tool_args = evt.get("arguments", {})
                if ilog: ilog.info(f"[{self.name}] 🔧 调用工具: {tool_name}({tool_args})")
            elif evt["type"] == "tool_result":
                tool_content = evt.get("content", "")
                if ilog: ilog.info(f"[{self.name}] 📋 工具结果 ({len(tool_content)}字): {tool_content[:200]}")
        result = "".join(result_parts)
        if ilog: ilog.info(f"[{self.name}] 输出 ({len(result)}字):\n{result}")

        await self._publish(Topic.TASK_DONE, {
            "task_id": task_id, "agent": self.name, "result": result,
        })
        if (l := _get_ilog()): l.info(f"[{self.name}] TASK_DONE 已发布 ({task_id[:8]})")
        if self.auth:
            self.auth.release(task_id)
        return result

    # ── 辅助 ──────────────────────────────────────────────────────

    # ── LLM 发言意愿评估 ──────────────────────────────────────────

    async def assess_willingness(self, conversation: str) -> WillingnessResult:
        """
        评估发言意愿 + 信息增益, 永不为 0.

        willingness (0~1): 发言意愿 — 不决定参不参与, 只影响退避速度.
        novelty_gain (0~1): 信息增益 — 最近一轮对话增加了多少新信息.

        Pydantic 约束输出 JSON:
          {"willingness": 0.8, "novelty_gain": 0.7, "reason": "有重要质疑需要提出"}

        解析失败默认 willingness=0.1, novelty_gain=0.1.
        """
        from ..types import Message, Role
        from pydantic import BaseModel

        class WillingnessDecision(BaseModel):
            willingness: float
            novelty_gain: float = 0.5  # 默认 0.5 兼容旧模型输出
            reason: str = ""

        # JSON Schema 严格约束 (用于 structured output)
        _WILLINGNESS_JSON_SCHEMA = {
            "type": "object",
            "properties": {
                "willingness": {
                    "type": "number",
                    "description": "发言意愿 0~1，永不归零，最低 0.05",
                },
                "novelty_gain": {
                    "type": "number",
                    "description": "最近一轮对话的信息增益 0~1，永不归零，最低 0.05",
                },
                "reason": {
                    "type": "string",
                    "description": "一句话评估理由",
                },
            },
            "required": ["willingness", "novelty_gain", "reason"],
            "additionalProperties": False,
        }

        # 工具感知 — 让 Agent 知道手里有哪些武器再评估意愿
        tool_list = ""
        available = self.tools.list_tools()
        if available:
            tool_list = f"可用工具: {', '.join(available)}\n"

        prompt = (
            f"你是 {ROLE_NAMES.get(self.name, self.name)}。\n"
            f"角色定位: {self.system_prompt[:200]}\n"
            f"{tool_list}\n"
            f"=== 当前对话 ===\n{conversation[:1500]}\n=== 对话结束 ===\n\n"
            f"评估两个指标 (0~1):\n"
            f"1. willingness 发言意愿 — 你多想参与当前讨论\n"
            f"  0.8+有独特能力/视角, 0.5~0.7有些想法, 0.2~0.4没啥说的, 0.05~0.15不该参与\n"
            f"2. novelty_gain 信息增益 — 最近一轮发言给对话增加了多少新信息\n"
            f"  0.8+全新观点/质疑/事实, 0.5~0.7实质补充, 0.2~0.4确认总结, 0.05~0.15纯重复\n"
            f"关键: 有可用工具且对话需查事实→willingness给高分. 永不为0, 最低0.05.\n"
            f"输出 JSON: {{\"willingness\": 0.5, \"novelty_gain\": 0.5, \"reason\": \"理由\"}}"
        )

        try:
            response = await asyncio.wait_for(
                self.model.generate(
                    messages=[Message(role=Role.USER, content=prompt)],
                    temperature=0.1,
                    response_format={"type": "json_object"},
                ),
                timeout=20.0,
            )
            import json
            content = response.content.strip()
            # 去掉可能的 markdown 代码块包裹
            if content.startswith("```"):
                # 取第一个 ``` 和最后一个 ``` 之间的内容
                parts = content.split("```")
                if len(parts) >= 3:
                    content = parts[1]
                    if content.startswith("json"):
                        content = content[4:]
                    content = content.strip()
            data = json.loads(content)
            decision = WillingnessDecision(**data)
            # 钳制在 [0.05, 1.0], 永不归零
            w = max(0.05, min(1.0, decision.willingness))
            ng = max(0.05, min(1.0, decision.novelty_gain))

            ilog = _get_ilog()
            if ilog:
                ilog.info(f"[{self.name}] Willingness={w:.2f} novelty={ng:.2f} — {decision.reason[:80]}")
            else:
                logger.info(f"[{self.name}] Willingness={w:.2f} novelty={ng:.2f} — {decision.reason[:80]}")
            return WillingnessResult(willingness=w, novelty_gain=ng, reason=decision.reason)

        except asyncio.TimeoutError:
            ilog = _get_ilog()
            msg = f"[{self.name}] Willingness API timeout, fallback=0.1"
            if ilog:
                ilog.warning(msg)
            else:
                logger.warning(msg)
            return WillingnessResult(willingness=0.1, novelty_gain=0.1, reason="API timeout")

        except Exception as exc:
            ilog = _get_ilog()
            msg = f"[{self.name}] Willingness parse failed, fallback=0.1: {exc}"
            if ilog:
                ilog.warning(msg)
            else:
                logger.warning(msg)
            return WillingnessResult(willingness=0.1, novelty_gain=0.1, reason=f"parse error: {exc}")

    # ── 辅助 ──────────────────────────────────────────────────────

    async def _publish(self, topic: str, payload: dict) -> None:
        if self.bus is None:
            return
        try:
            await self.bus.publish(AgentMessage(
                sender=self.name, topic=topic, payload=payload,
            ))
        except Exception as exc:
            logger.warning(f"[{self.name}] Publish error on {topic}: {exc}")

    # ── 生命周期 ──────────────────────────────────────────────────

    async def stop(self) -> None:
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            self._heartbeat_task = None

    async def close(self) -> None:
        await self.stop()
        await super().close()
