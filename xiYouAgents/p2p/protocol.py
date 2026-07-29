"""
P2P 协议数据模型 — AgentProfile, DynamicThreshold, TaskBid, 消息协议常量.

去中心化任务分配的核心数据结构.
"""

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
from uuid import uuid4


# ======================================================================
# 消息协议 Topic 常量
# ======================================================================

class Topic:
    """P2P 消息协议 — 所有 topic 常量."""

    # 任务生命周期
    TASK_NEW      = "task.new"       # 新任务广播 (broadcast)
    TASK_CLAIM    = "task.claim"     # 认领请求 → AuthCenter (directed)
    TASK_GRANT    = "task.grant"     # 认领授权 ← AuthCenter (broadcast, 编排器需感知)
    TASK_DENY     = "task.deny"      # 认领拒绝 ← AuthCenter (directed)
    TASK_TRANSFER = "task.transfer"  # 超时转派 (directed)
    TASK_DONE     = "task.done"      # 任务完成 (broadcast)

    # 系统心跳
    HEARTBEAT     = "system.heartbeat"

    # 负载查询
    LOAD_QUERY    = "system.load_query"
    LOAD_REPLY    = "system.load_reply"

    # 辩论阶段
    DEBATE_PREFIX = "debate"         # debate.{round}.{role}

    # 执行阶段
    EXEC_DECOMPOSE = "execution.decompose"
    EXEC_RESULT    = "execution.result"
    EXEC_AGGREGATE = "execution.aggregate"

    # 阶段控制
    PHASE_START   = "phase.start"
    PHASE_END     = "phase.end"
    VERDICT       = "verdict"


# ======================================================================
# TaskBid — 竞价数据结构
# ======================================================================

@dataclass
class TaskBid:
    """Agent 对任务的竞价出价."""

    task_id: str
    bidder: str
    load: float           # 当前负载
    capability: float     # 能力匹配度 (0~1)
    score: float = 0.0    # 综合评分 (load 越低 + capability 越高 = 越优先)
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self):
        # 综合评分: 能力越高越好, 负载越低越好
        self.score = self.capability / max(self.load + 0.1, 0.1)


# ======================================================================
# AgentProfile — 角色能力配置
# ======================================================================

@dataclass
class AgentProfile:
    """Agent 的角色画像 — 定义负载和竞价行为.

    Attributes:
        role:            角色名
        base_limit:      保底负载阈值 (系统空闲时)
        factor:          负载系数 (>1 扛更多, <1 保护自己)
        max_concurrent:  硬上限 (绝对不能超过)
        capability_tags: 能力标签 (用于匹配任务类型)
        bid_backoff_range: 竞价退避时间范围 (秒)
        bid_window:      竞价窗口时长 (秒)
        silence_timeout: 超载静默时长 (秒)
    """

    role: str
    base_limit: int = 1
    factor: float = 1.0
    max_concurrent: int = 3
    capability_tags: list[str] = field(default_factory=list)
    bid_backoff_range: tuple[float, float] = (0.0, 2.0)
    bid_window: float = 2.0
    silence_timeout: float = 8.0


# ======================================================================
# 角色预设
# ======================================================================

ROLE_PROFILES = {
    "wukong": AgentProfile(
        role="wukong",
        base_limit=2,
        factor=1.5,
        max_concurrent=5,
        capability_tags=["planning", "decompose", "aggregate", "debate_pro"],
        bid_backoff_range=(0.1, 1.0),
    ),
    "bajie": AgentProfile(
        role="bajie",
        base_limit=1,
        factor=1.0,
        max_concurrent=3,
        capability_tags=["challenge", "review"],
        bid_backoff_range=(0.2, 1.5),
    ),
    "tangseng": AgentProfile(
        role="tangseng",
        base_limit=1,
        factor=1.3,
        max_concurrent=3,
        capability_tags=["judge", "decide", "moderate"],
        bid_backoff_range=(0.5, 2.0),
    ),
    "shaheshang": AgentProfile(
        role="shaheshang",
        base_limit=1,
        factor=0.8,
        max_concurrent=4,
        capability_tags=["execute", "implement"],
        bid_backoff_range=(0.3, 2.0),
    ),
}


# ======================================================================
# DynamicThreshold — 动态阈值计算
# ======================================================================

@dataclass
class DynamicThreshold:
    """
    动态负载阈值计算器.

    DynamicLimit = max(BaseLimit, SystemAvgLoad × Factor)

    判定:
      - CurrentLoad < DynamicLimit → 有资格竞价
      - CurrentLoad >= DynamicLimit → 超载，静默处理
    """

    profile: AgentProfile

    def compute_limit(self, system_avg_load: float) -> float:
        adaptive = system_avg_load * self.profile.factor
        return max(float(self.profile.base_limit), adaptive)

    def is_overloaded(self, current_load: float, system_avg_load: float) -> bool:
        limit = self.compute_limit(system_avg_load)
        return current_load >= limit

    def can_bid(self, current_load: float, system_avg_load: float) -> bool:
        return not self.is_overloaded(current_load, system_avg_load)


# ======================================================================
# LoadTable — 邻居负载表 (来自心跳)
# ======================================================================

class LoadTable:
    """
    从心跳维护的邻居负载表.

    每个 Agent 维护一份，用于计算 SystemAvgLoad 和找最低负载者.
    """

    def __init__(self, ttl: float = 15.0):
        self._table: dict[str, dict] = {}  # agent_name → {load, timestamp, ...}
        self._ttl = ttl

    def update(self, agent: str, load: float, active: int,
               last_task_at: float = 0.0) -> None:
        self._table[agent] = {
            "load": load,
            "active": active,
            "last_task_at": last_task_at,
            "timestamp": time.time(),
        }

    def get_alive(self, exclude: Optional[str] = None) -> dict[str, dict]:
        """获取所有存活节点 (TTL 内有心跳)."""
        now = time.time()
        result = {}
        for name, info in self._table.items():
            if name == exclude:
                continue
            if now - info["timestamp"] <= self._ttl:
                result[name] = info
        return result

    def system_avg_load(self, exclude_self: Optional[str] = None) -> float:
        """系统平均负载 (排除自己以避免反馈循环)."""
        alive = self.get_alive(exclude=exclude_self)
        if not alive:
            return 0.0
        return sum(v["load"] for v in alive.values()) / len(alive)

    def least_loaded(self, exclude_self: Optional[str] = None) -> Optional[str]:
        """找当前负载最低的存活节点."""
        alive = self.get_alive(exclude=exclude_self)
        if not alive:
            return None
        return min(alive, key=lambda k: alive[k]["load"])

    def time_since_last_activity(self, exclude_self: Optional[str] = None) -> float:
        """
        所有邻居中最新的 'last_task_at' 距现在多久.

        返回值大 = 所有 Agent 都没在跟进任务 → 系统正在沉默.
        """
        alive = self.get_alive(exclude=exclude_self)
        if not alive:
            return 999.0  # 没有邻居 → 自己就是唯一, 不算沉默
        latest = max(v.get("last_task_at", 0) for v in alive.values())
        return max(0.0, time.time() - latest)

    def __len__(self) -> int:
        return len(self.get_alive())

    def __repr__(self) -> str:
        alive = self.get_alive()
        loads = ", ".join(f"{k}={v['load']:.1f}" for k, v in alive.items())
        return f"LoadTable({loads})"


# ======================================================================
# 任务消息体
# ======================================================================

def new_task_message(description: str, task_type: str = "general",
                     recipient: Optional[str] = None) -> dict:
    """构建新任务消息. 首行 @角色名 自动解析为 recipient."""
    role_map = {"wukong": "wukong", "悟空": "wukong", "wk": "wukong",
                "bajie": "bajie", "八戒": "bajie", "bj": "bajie",
                "tangseng": "tangseng", "唐僧": "tangseng", "ts": "tangseng",
                "shaheshang": "shaheshang", "沙僧": "shaheshang",
                "沙和尚": "shaheshang", "shs": "shaheshang"}

    desc = description.strip()
    resolved_recipient = recipient
    if not resolved_recipient and desc.startswith("@"):
        first_line = desc.split("\n")[0]
        for alias, role_name in role_map.items():
            if first_line.startswith(f"@{alias}") or first_line.startswith(f"@ {alias}"):
                resolved_recipient = role_name
                # 去掉 @角色名 前缀
                prefix_len = len(first_line.split(alias)[0]) + len(alias) + 1
                remaining = desc[prefix_len:].strip()
                desc = remaining if remaining else desc
                break

    return {
        "id": uuid4().hex[:12],
        "description": desc,
        "type": task_type,
        "recipient": resolved_recipient,
        "timestamp": time.time(),
    }


def task_award_message(task_id: str, winner: str) -> dict:
    """构建任务授予消息."""
    return {
        "task_id": task_id,
        "winner": winner,
        "timestamp": time.time(),
    }
