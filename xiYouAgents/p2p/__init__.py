"""
P2P 去中心化协议 — 鉴权中心 + 认领协议 + 两级拒绝.

核心组件:
  - AuthCenter:       任务鉴权中心 (先到先得)
  - P2PAgent:         去中心化 Agent (心跳 + 认领 + 负载管理)
  - TaskClaiming:     认领协议 (退避 + CLAIM + 静默 + 转派)
  - AgentProfile:     角色画像 (阈值/系数/能力标签)
  - LoadTable:        邻居负载表 (心跳驱动)
  - DynamicThreshold: 动态阈值计算
"""

from .protocol import (
    AgentProfile, LoadTable, DynamicThreshold,
    ROLE_PROFILES, TaskBid, Topic, new_task_message,
)
from .auth_center import AuthCenter
from .claiming import TaskClaiming
from .agent import P2PAgent

__all__ = [
    "AuthCenter",
    "P2PAgent",
    "TaskClaiming",
    "AgentProfile",
    "LoadTable",
    "DynamicThreshold",
    "ROLE_PROFILES",
    "TaskBid",
    "Topic",
    "new_task_message",
]
