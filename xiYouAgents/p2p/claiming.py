"""
P2P 任务认领协议 — 鉴权中心 + 两级拒绝策略.

协议流程:
  @指定 (recipient==self.name):
    → 专属通道, 直接执行, 不经过鉴权中心

  广播 (recipient==None):
    1. 计算动态上限: DynamicLimit = max(BaseLimit, SysAvgLoad × Factor)
    2. 判定:
       - CurrentLoad < DynamicLimit → 有资格, 能力评估
         → 匹配? → 加权退避 → 向 AuthCenter 发 CLAIM
         → 不匹配? → 静默退出
       - CurrentLoad >= DynamicLimit → 超载
         → 第一级: 静默等待 8s (等待负载降低/他人认领)
         → 第二级: 超时检查
           → 已被认领? → 退出
           → 仍未认领? → 查最低负载者 → @指定 TRANSFER
"""

import asyncio
import logging
import random
import time
from typing import Any, Callable, Optional

from .protocol import (
    Topic, DynamicThreshold, AgentProfile, LoadTable,
)

logger = logging.getLogger(__name__)
try:
    from apps.interaction_log import log as ilog
except Exception:
    ilog = logger

WinCallback = Callable[[dict], Any]


class TaskClaiming:
    """单个任务的认领流程状态机."""

    def __init__(
        self,
        task: dict,
        profile: AgentProfile,
        load_table: LoadTable,
        current_load: float,
        auth_center,   # AuthCenter 实例
        on_win: WinCallback,
        willingness: float = 0.5,  # 发言意愿 0~1, 影响退避而非决定参不参与
        is_done_fn: Optional[Callable[[str], bool]] = None,  # 任务是否已完成
    ):
        self.task = task
        self.profile = profile
        self.load_table = load_table
        self.current_load = current_load
        self._auth = auth_center
        self._on_win = on_win
        self._willingness = willingness
        self._is_done_fn = is_done_fn
        self._claimed = False
        self._won_bid = False   # True=胜出, False=败北或未竞标
        self._done = asyncio.Event()

    # ── 公开 API ──────────────────────────────────────────────────

    async def run(self, publish_fn: Callable, sleep_fn=asyncio.sleep):
        """运行完整认领流程. 意愿分低不退出, 只延长退避."""
        try:
            task_id = self.task["id"]

            # 1. 能力评估
            if not self._can_handle():
                logger.debug(
                    f"[{self.profile.role}] Cannot handle task {task_id}"
                )
                return

            # 2. 动态阈值 (可被 SilenceAdaptiveThreshold 放宽)
            sys_avg = self.load_table.system_avg_load(
                exclude_self=self.profile.role
            )
            threshold = self._make_threshold()

            if threshold.is_overloaded(self.current_load, sys_avg):
                await self._two_level_rejection(publish_fn, sleep_fn)
                return

            # 3. 加权退避: 能力高+意愿高→快抢; 能力低+意愿低→慢退
            capability = self._compute_capability()
            # 意愿影响: 意愿 1.0→0.1s, 意愿 0.05→6s
            willingness_backoff = (1.0 - self._willingness) * 6.0
            capability_backoff = (1.0 - capability) * 2.0
            backoff = willingness_backoff + capability_backoff
            backoff += random.uniform(-0.2, 0.2)  # 小量抖动防碰撞
            backoff = max(0.05, backoff)  # 保底, 不阻塞

            logger.debug(
                f"[{self.profile.role}] w={self._willingness:.2f} "
                f"cap={capability:.2f} → backoff {backoff:.2f}s"
            )
            await sleep_fn(backoff)

            # 退避期间检查是否已被认领
            if self._auth.is_claimed(task_id):
                logger.debug(
                    f"[{self.profile.role}] Task {task_id} already claimed"
                )
                return

            # 检查任务是否已完成 (被他人做完, 或本 agent 已借转派执行过):
            # 已完成则放弃认领, 避免对同一任务二次授权/重复执行。
            if self._is_done_fn and self._is_done_fn(task_id):
                ilog.info(
                    f"[{self.profile.role}] 任务 {task_id[:8]} 已完成, 放弃认领"
                )
                return

            # 4. 向 AuthCenter 发 CLAIM (携带负载 + 上限 + 能力 + 意愿)
            await publish_fn(Topic.TASK_CLAIM, {
                "task_id": task_id,
                "load": self.current_load,
                "dynamic_limit": threshold.compute_limit(sys_avg),
                "capability": capability,
                "willingness": self._willingness,
            })
            ilog.info(
                f"[{self.profile.role}] CLAIM sent for {task_id[:8]} "
                f"(w={self._willingness:.2f}, cap={capability:.2f})"
            )

        except Exception as exc:
            logger.error(f"[{self.profile.role}] Claiming error: {exc}")
        finally:
            self._done.set()

    def _make_threshold(self):
        """构建阈值计算器, 可能被 SilenceAdaptive 包装."""
        return DynamicThreshold(self.profile)

    async def on_granted(self, publish_fn: Callable) -> None:
        """收到 GRANT — 执行任务. _on_win → _execute 已发布 TASK_DONE."""
        self._claimed = True
        self._won_bid = True
        ilog.info(
            f"[{self.profile.role}] GRANTED task {self.task['id'][:8]}"
        )
        await self._on_win(self.task)

    def on_denied(self, holder: str) -> None:
        """收到 DENY — 别人先认领了."""
        self._claimed = True
        logger.debug(
            f"[{self.profile.role}] DENIED for {self.task['id']} "
            f"(held by {holder})"
        )

    # ── 内部 ──────────────────────────────────────────────────────

    def _can_handle(self) -> bool:
        task_type = self.task.get("type", "general")
        tags = self.profile.capability_tags

        type_map = {
            "planning":  ["planning"],
            "debate_pro": ["debate_pro"],
            "challenge": ["challenge"],
            "judge":     ["judge", "decide"],
            "execute":   ["execute", "implement"],
            "decompose": ["decompose", "planning"],
            "aggregate": ["aggregate", "planning"],
            "general":   [],
        }
        required = type_map.get(task_type, [])
        if not required:
            return True
        return any(r in tags for r in required)

    def _compute_capability(self) -> float:
        task_type = self.task.get("type", "general")
        tags = self.profile.capability_tags
        type_map = {
            "planning":  ["planning"],
            "debate_pro": ["debate_pro"],
            "challenge": ["challenge"],
            "judge":     ["judge", "decide"],
            "execute":   ["execute", "implement"],
            "decompose": ["decompose", "planning"],
            "aggregate": ["aggregate", "planning"],
            "general":   [],
        }
        required = type_map.get(task_type, [])
        if not required:
            return 0.5
        hits = sum(1 for r in required if r in tags)
        return hits / len(required)

    # ── 两级拒绝 ──────────────────────────────────────────────────

    async def _two_level_rejection(
        self, publish_fn: Callable, sleep_fn
    ) -> None:
        """
        第一级: 静默等待 (等自己负载降低 / 等别人认领)
        第二级: 超时转派 (找最低负载者 @指定)
        """
        timeout = self.profile.silence_timeout
        ilog.info(
            f"[{self.profile.role}] Level 1: silence {timeout}s "
            f"(load={self.current_load:.1f})"
        )

        # 第一级: 静默等待
        elapsed = 0.0
        tick = 0.5
        while elapsed < timeout:
            await sleep_fn(tick)
            elapsed += tick

            # 检查是否已被认领
            if self._auth.is_claimed(self.task["id"]):
                logger.info(
                    f"[{self.profile.role}] Task claimed by others "
                    f"during silence, exit"
                )
                return

            # 检查自己负载是否降低了
            # (外部调用方在每次任务完成后更新 load，这里重新读)
            if self.current_load < self.profile.base_limit:
                logger.info(
                    f"[{self.profile.role}] Load dropped, "
                    f"exiting silence early"
                )
                # 可以重新尝试认领 — 递归调用 run
                # 但为了避免栈溢出，简单退出让调用方重新发起
                return

        # 第二级: 超时检查
        if self._auth.is_claimed(self.task["id"]):
            logger.info(f"[{self.profile.role}] Already claimed, exit")
            return

        # 仍未认领 → 找最低负载者转派
        least = self.load_table.least_loaded(
            exclude_self=self.profile.role
        )
        if least:
            ilog.info(
                f"[{self.profile.role}] Level 2: 请求转派 "
                f"{self.task['id'][:8]} → {least} (经 AuthCenter 仲裁)"
            )
            await publish_fn(Topic.TASK_TRANSFER, {
                "task_id": self.task["id"],
                "from": self.profile.role,
                "to": least,
                "task": self.task,
            })
        else:
            ilog.warning(
                f"[{self.profile.role}] No available agent "
                f"for transfer, task {self.task['id'][:8]} lost"
            )
