"""
P2P 竞价协议 — 退避 + 竞价窗口 + 分布式共识.

协议流程:
  1. Agent 收到 TASK_NEW 广播
  2. 动态阈值检查: 超载? → 静默退出
  3. 能力评估: 匹配任务类型?
  4. 随机退避: 等待 backoff 秒 (按负载加权)
  5. 发布 TASK_BID {load, capability} 到 bus
  6. 等竞价窗口关闭
  7. 所有 Agent 看到相同出价列表 → 独立仲裁 (负载最低者胜)
  8. 胜者执行, 败者退出
"""

import asyncio
import logging
import random
import time
from typing import Any, Callable, Optional

from .protocol import (
    TaskBid, Topic, DynamicThreshold, AgentProfile, LoadTable,
)

logger = logging.getLogger(__name__)

# 回调签名: async def on_win(task: dict) -> None
WinCallback = Callable[[dict], Any]


class TaskBidding:
    """
    单个任务竞价流程的状态机.

    每个任务创建独立的 Bidding 实例管理其竞价生命周期.
    """

    def __init__(
        self,
        task: dict,
        profile: AgentProfile,
        load_table: LoadTable,
        current_load: float,
        on_win: WinCallback,
    ):
        self.task = task
        self.profile = profile
        self.load_table = load_table
        self.current_load = current_load
        self._on_win = on_win
        self._bids: dict[str, TaskBid] = {}  # bidder → bid
        self._bid_sent = False
        self._won = False
        self._done = asyncio.Event()

    # ── 公开 API ──────────────────────────────────────────────────

    async def run(self, publish_fn: Callable, sleep_fn=asyncio.sleep):
        """运行完整竞价流程 (在调用方的事件循环中)."""
        try:
            # 1. 能力评估
            if not self._can_handle():
                logger.debug(f"[{self.profile.role}] Cannot handle task {self.task['id']}")
                return

            # 2. 动态阈值
            avg_load = self.load_table.system_avg_load(
                exclude_self=self.profile.role
            )
            threshold = DynamicThreshold(self.profile)
            if threshold.is_overloaded(self.current_load, avg_load):
                logger.info(
                    f"[{self.profile.role}] Overloaded "
                    f"(load={self.current_load:.1f}, limit={threshold.compute_limit(avg_load):.1f})"
                )
                await self._handle_overload(publish_fn, sleep_fn)
                return

            # 3. 随机退避
            lo, hi = self.profile.bid_backoff_range
            backoff = random.uniform(lo, hi) * (1.0 + self.current_load)
            logger.debug(f"[{self.profile.role}] Backoff {backoff:.2f}s")
            await sleep_fn(backoff)

            # 检查是否已被其他人认领
            if self._won:
                return

            # 4. 发出竞价
            self._bid_sent = True
            capability = self._compute_capability()
            bid = TaskBid(
                task_id=self.task["id"],
                bidder=self.profile.role,
                load=self.current_load,
                capability=capability,
            )
            self._bids[self.profile.role] = bid
            await publish_fn(Topic.TASK_BID, bid)
            logger.debug(
                f"[{self.profile.role}] Bid: load={bid.load:.1f}, "
                f"cap={bid.capability:.2f}, score={bid.score:.2f}"
            )

            # 5. 等竞价窗口
            await sleep_fn(self.profile.bid_window)
            await self._arbitrate(publish_fn)

        except Exception as exc:
            logger.error(f"[{self.profile.role}] Bidding error: {exc}")
        finally:
            self._done.set()

    def on_bid(self, bid: TaskBid) -> None:
        """收到其他 Agent 的竞价."""
        if bid.task_id != self.task["id"]:
            return
        if bid.bidder != self.profile.role:
            self._bids[bid.bidder] = bid

    def on_award(self, winner: str) -> None:
        """收到任务授予消息."""
        if winner == self.profile.role:
            self._won = True

    # ── 内部 ──────────────────────────────────────────────────────

    def _can_handle(self) -> bool:
        """能力评估: 检查 capability_tags 是否匹配任务类型."""
        task_type = self.task.get("type", "general")
        tags = self.profile.capability_tags

        # 映射: task_type → required capability
        type_capability_map = {
            "planning":  ["planning"],
            "challenge": ["challenge", "debate"],
            "debate":    ["debate"],
            "judge":     ["judge", "decide"],
            "execute":   ["execute", "implement"],
            "decompose": ["decompose", "planning"],
            "aggregate": ["aggregate", "planning"],
            "general":   [],  # general → any agent can try
        }
        required = type_capability_map.get(task_type, [])

        if not required:
            return True  # general task, anyone can bid
        return any(r in tags for r in required)

    def _compute_capability(self) -> float:
        """计算对当前任务的能力匹配度 (0~1)."""
        task_type = self.task.get("type", "general")
        tags = self.profile.capability_tags
        type_capability_map = {
            "planning":  ["planning"],
            "challenge": ["challenge", "debate"],
            "debate":    ["debate"],
            "judge":     ["judge", "decide"],
            "execute":   ["execute", "implement"],
            "decompose": ["decompose", "planning"],
            "aggregate": ["aggregate", "planning"],
            "general":   [],
        }
        required = type_capability_map.get(task_type, [])
        if not required:
            return 0.5  # general: moderate capability
        hits = sum(1 for r in required if r in tags)
        return hits / len(required)

    async def _arbitrate(self, publish_fn: Callable) -> None:
        """独立仲裁: 所有 Agent 用相同算法 → 相同结果."""
        if not self._bids:
            return

        # 找 score 最高的竞价者
        best = max(self._bids.values(), key=lambda b: b.score)
        winner = best.bidder

        if winner == self.profile.role:
            logger.info(f"[{self.profile.role}] Won task {self.task['id']}!")
            self._won = True
            await publish_fn(Topic.TASK_AWARD, {
                "task_id": self.task["id"],
                "winner": self.profile.role,
            })
            # 执行回调
            await self._on_win(self.task)

    async def _handle_overload(self, publish_fn: Callable,
                                sleep_fn) -> None:
        """超载静默 + 两级容错."""
        # 第一级: 静默等待
        logger.info(
            f"[{self.profile.role}] Overloaded, silence "
            f"{self.profile.silence_timeout}s"
        )
        await sleep_fn(self.profile.silence_timeout)

        # 第二级: 超时检查
        if self._won:
            logger.info(f"[{self.profile.role}] Task already claimed, exit")
            return

        # 仍无人认领 → 找最低负载者转派
        least = self.load_table.least_loaded(exclude_self=self.profile.role)
        if least:
            logger.info(
                f"[{self.profile.role}] Transferring task "
                f"{self.task['id']} to {least}"
            )
            await publish_fn(Topic.TASK_TRANSFER, {
                "task_id": self.task["id"],
                "from": self.profile.role,
                "to": least,
                "task": self.task,
            })
