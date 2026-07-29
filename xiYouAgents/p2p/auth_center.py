"""
AuthCenter — 轻量任务鉴权中心 (智能仲裁版).

职责:
  1. 接收 CLAIM 请求，微窗口收集 (0.5s)
  2. 窗口关闭后按评分仲裁：负载率低 + 能力匹配高 → 获胜
  3. GRANT 最优者, DENY 其余
  4. 超时释放: 认领后 N 秒未完成 → 可重新认领

评分公式:
  load_rate  = current_load / dynamic_limit   (负载率, 越低越好)
  score      = (1 - load_rate) × capability   (综合分, 越高越好)
"""

import asyncio
import logging
import time
from typing import Optional

from ..bus.agent_bus import AgentBus, AgentMessage
from .protocol import Topic

logger = logging.getLogger(__name__)
try:
    from apps.interaction_log import log as ilog
except Exception:
    ilog = logger

CLAIM_TIMEOUT = 60.0       # 认领超时 (秒)
COLLECT_WINDOW = 0.5       # CLAIM 收集窗口 (秒)


class AuthCenter:
    """
    任务鉴权中心 — 微窗口收集 + 智能评分仲裁.

    Usage:
        center = AuthCenter(bus)
        await center.listen()
    """

    def __init__(self, bus: AgentBus,
                 claim_timeout: float = CLAIM_TIMEOUT,
                 collect_window: float = COLLECT_WINDOW):
        self._bus = bus
        self._claim_timeout = claim_timeout
        self._collect_window = collect_window
        self._grants: dict[str, dict] = {}
        self._pending: dict[str, dict] = {}  # task_id → {collector_task, claims: {agent→{load,capability}}}
        self._lock = asyncio.Lock()

    # ── Public API ────────────────────────────────────────────────

    async def listen(self) -> None:
        self._bus.subscribe("auth_center", Topic.TASK_CLAIM, self._on_claim)
        self._bus.subscribe("auth_center", Topic.TASK_TRANSFER, self._on_transfer)

    async def stop(self) -> None:
        self._bus.unsubscribe("auth_center")

    def is_claimed(self, task_id: str) -> bool:
        return task_id in self._grants

    def get_holder(self, task_id: str) -> Optional[str]:
        info = self._grants.get(task_id)
        return info["holder"] if info else None

    def release(self, task_id: str) -> None:
        self._grants.pop(task_id, None)

    # ── Internal ───────────────────────────────────────────────────

    async def _on_claim(self, msg: AgentMessage) -> None:
        payload = msg.payload or {}
        task_id = payload.get("task_id", "")
        claimant = msg.sender
        load = float(payload.get("load", 0))
        capability = float(payload.get("capability", 0))
        willingness = float(payload.get("willingness", 0.5))
        dynamic_limit = float(payload.get("dynamic_limit", 1))

        if not task_id or not claimant:
            return

        async with self._lock:
            # 已被授权 → DENY
            if task_id in self._grants:
                holder = self._grants[task_id]["holder"]
                if time.time() - self._grants[task_id]["timestamp"] > self._claim_timeout:
                    logger.info(f"[AuthCenter] {task_id} timed out, releasing")
                    self._grants.pop(task_id)
                else:
                    await self._deny(task_id, claimant, holder)
                    return

            # 首次 CLAIM → 启动收集窗口
            if task_id not in self._pending:
                self._pending[task_id] = {
                    "claims": {},
                    "collector": asyncio.create_task(
                        self._collect_and_arbitrate(task_id)
                    ),
                }

            # 记录 CLAIM (保存所有评分参数)
            self._pending[task_id]["claims"][claimant] = {
                "load": load,
                "capability": capability,
                "willingness": willingness,
                "dynamic_limit": dynamic_limit,
            }
            logger.debug(
                f"[AuthCenter] CLAIM {task_id} from {claimant} "
                f"(load={load:.1f}, cap={capability:.2f})"
            )

    async def _collect_and_arbitrate(self, task_id: str) -> None:
        """等待收集窗口关闭 → 评分 → GRANT/DENY."""
        await asyncio.sleep(self._collect_window)

        async with self._lock:
            pending = self._pending.pop(task_id, None)
            if pending is None:
                return

            claims = pending["claims"]
            if not claims:
                return

            # 评分: load_rate 越低越好, cap 越高越好, willingness 越高越好
            # 意愿因子 0.3+0.7*w 范围 [0.335, 1.0], 意愿最低者得分约为最高者的 1/3
            scored = []
            for agent, info in claims.items():
                dl = max(info.get("dynamic_limit", 1), 1)
                load_rate = min(info["load"] / dl, 1.0)
                w = info.get("willingness", 0.5)
                willingness_factor = 0.3 + 0.7 * w
                score = (1.0 - load_rate) * info["capability"] * willingness_factor
                scored.append((agent, score, info))

            # 最高分获胜
            winner, best_score, _ = max(scored, key=lambda x: x[1])

            self._grants[task_id] = {
                "holder": winner,
                "timestamp": time.time(),
            }

            # 构建竞标详情用于日志 (w=意愿, s=得分, l=负载率)
            bid_details = ", ".join(
                f"{a}(w={info.get('willingness', 0.5):.2f},lr={min(info['load']/max(info.get('dynamic_limit',1),1),1.0):.2f},s={s:.2f})"
                for a, s, info in scored
            )
            ilog.info(
                f"[AuthCenter] 仲裁 {task_id}: "
                f"{len(claims)}人竞标 → GRANT {winner} (score={best_score:.2f}) [{bid_details}]"
            )

            # GRANT 获胜者
            await self._publish(Topic.TASK_GRANT, {
                "task_id": task_id,
                "holder": winner,
            }, recipient=winner)

            # DENY 其余
            for agent in claims:
                if agent != winner:
                    await self._deny(task_id, agent, winner)

    async def _on_transfer(self, msg: AgentMessage) -> None:
        """
        超载转派请求 — 由 AuthCenter 原子登记, 与竞价互斥 (同一任务只授权一人).

        点对点转派保留 (超载者点名接班人), 但不再由接收方直接执行,
        而是经 AuthCenter 登记后广播 GRANT, 接收方凭 GRANT 执行。
        这样转派和竞价都过同一把 _lock, 先合法先得, 后到的一律拒绝。
        """
        payload = msg.payload or {}
        task_id = payload.get("task_id", "")
        target = payload.get("to", "")
        requester = payload.get("from", msg.sender)
        task = payload.get("task", {})
        if not task_id or not target:
            return

        async with self._lock:
            # 任务已被认领/授权 → 转派失败 (已有执行者, 无需再转派)
            if task_id in self._grants:
                ilog.info(
                    f"[AuthCenter] 转派被拒: {task_id[:8]} 已归 "
                    f"{self._grants[task_id]['holder']}, 忽略 {requester}→{target}"
                )
                return

            # 取消该任务上排队中的竞价, 并 DENY 这些竞价者:
            # 否则其仲裁窗口关闭后会把转派授予的 holder 顶掉, 造成重复授权。
            pending = self._pending.pop(task_id, None)
            if pending:
                queued = list(pending.get("claims", {}).keys())
                if queued:
                    ilog.info(
                        f"[AuthCenter] 转派优先: 取消 {task_id[:8]} 上 "
                        f"{len(queued)}个排队竞价 ({', '.join(queued)})"
                    )
                    for agent in queued:
                        await self._deny(task_id, agent, target)

            # 任务空闲 → 原子登记 target 为 holder, 广播 GRANT (带任务内容)
            self._grants[task_id] = {
                "holder": target,
                "timestamp": time.time(),
            }
            ilog.info(
                f"[AuthCenter] 转派 {task_id[:8]}: {requester} → {target} (登记授权)"
            )
            # 转派授权必须带 task: 接收方没在竞价, 手里可能没有任务描述
            await self._publish(Topic.TASK_GRANT, {
                "task_id": task_id,
                "holder": target,
                "task": task,
            }, recipient=None)

    async def _deny(self, task_id: str, claimant: str, holder: str) -> None:
        await self._publish(Topic.TASK_DENY, {
            "task_id": task_id,
            "holder": holder,
        }, recipient=claimant)

    async def _publish(self, topic: str, payload: dict,
                       recipient: str) -> None:
        await self._bus.publish(AgentMessage(
            sender="auth_center",
            topic=topic,
            recipient=recipient,
            payload=payload,
        ))
