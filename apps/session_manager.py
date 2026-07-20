"""
SessionManager — 对话会话持久化管理.

每个 session 保存:
  - 团队级 conversation (对外发言流)
  - 每个 Agent 的 state (含工具调用链等内部推理过程)
  - 元数据 (id, task, 时间戳, turn 数, 最后发言者)

存储:
  sessions/
  ├── index.json              # 快速列表
  └── {session_id}.json       # 完整 session
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


SESSIONS_DIR = Path(__file__).resolve().parent.parent / "sessions"


# ======================================================================
# Data Models
# ======================================================================

@dataclass
class SessionMeta:
    """索引条目 — 只存轻量信息，用于列表展示."""
    id: str
    task: str
    created_at: str
    updated_at: str
    turn_count: int = 0
    last_speaker: str = ""
    agents: list[str] = field(default_factory=list)


@dataclass
class AgentStateSnapshot:
    """单个 Agent 的状态快照."""
    messages: list[dict[str, Any]] = field(default_factory=list)
    step_count: int = 0
    finished: bool = False


@dataclass
class Session:
    """完整 session — 包含所有可恢复数据."""
    id: str
    task: str
    created_at: str
    updated_at: str
    turn_count: int = 0
    last_speaker: str = ""
    agents: list[str] = field(default_factory=list)
    conversation: str = ""
    agent_states: dict[str, AgentStateSnapshot] = field(default_factory=dict)

    def to_meta(self) -> SessionMeta:
        return SessionMeta(
            id=self.id,
            task=self.task,
            created_at=self.created_at,
            updated_at=self.updated_at,
            turn_count=self.turn_count,
            last_speaker=self.last_speaker,
            agents=list(self.agents),
        )


# ======================================================================
# SessionManager
# ======================================================================

class SessionManager:
    """对话会话管理器 — 增删改查."""

    def __init__(self, sessions_dir: Optional[str | Path] = None):
        self._dir = Path(sessions_dir) if sessions_dir else SESSIONS_DIR
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._dir / "index.json"
        self._index: dict[str, SessionMeta] = {}
        self._load_index()

    # ── 索引操作 ──────────────────────────────────────────────────

    def _load_index(self) -> None:
        if self._index_path.exists():
            try:
                data = json.loads(self._index_path.read_text("utf-8"))
                for item in data.get("sessions", []):
                    meta = SessionMeta(**item)
                    self._index[meta.id] = meta
            except (json.JSONDecodeError, TypeError):
                self._index = {}

    def _save_index(self) -> None:
        items = [asdict(m) for m in sorted(
            self._index.values(),
            key=lambda m: m.updated_at, reverse=True,
        )]
        self._index_path.write_text(
            json.dumps({"sessions": items}, ensure_ascii=False, indent=2),
            "utf-8",
        )

    # ── CRUD ──────────────────────────────────────────────────────

    def save(self, session: Session) -> str:
        """保存 (创建或更新) session. 返回 session_id."""
        session.updated_at = _utc_now()
        session.turn_count = len([
            line for line in session.conversation.split("\n")
            if line.startswith("[")
        ])

        # 存 session 文件
        file_path = self._dir / f"{session.id}.json"
        file_path.write_text(
            json.dumps(_session_to_dict(session), ensure_ascii=False, indent=2),
            "utf-8",
        )

        # 更新索引
        self._index[session.id] = session.to_meta()
        self._save_index()
        return session.id

    def load(self, session_id: str) -> Optional[Session]:
        """加载完整 session. 不存在返回 None."""
        file_path = self._dir / f"{session_id}.json"
        if not file_path.exists():
            return None
        try:
            data = json.loads(file_path.read_text("utf-8"))
            return _dict_to_session(data)
        except (json.JSONDecodeError, TypeError, KeyError):
            return None

    def list_sessions(self, limit: int = 50) -> list[SessionMeta]:
        """列出所有 session（按更新时间倒序）."""
        return sorted(
            self._index.values(),
            key=lambda m: m.updated_at, reverse=True,
        )[:limit]

    def delete(self, session_id: str) -> bool:
        """删除 session. 返回是否成功."""
        file_path = self._dir / f"{session_id}.json"
        removed = False
        if file_path.exists():
            file_path.unlink()
            removed = True
        if session_id in self._index:
            del self._index[session_id]
            self._save_index()
            removed = True
        return removed

    # ── 便捷方法 ──────────────────────────────────────────────────

    @staticmethod
    def new_session_id() -> str:
        """生成新 session id: YYYYMMDD_HHMMSS."""
        return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


# ======================================================================
# Serialization Helpers
# ======================================================================

def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _session_to_dict(s: Session) -> dict:
    return {
        "id": s.id,
        "task": s.task,
        "created_at": s.created_at,
        "updated_at": s.updated_at,
        "turn_count": s.turn_count,
        "last_speaker": s.last_speaker,
        "agents": s.agents,
        "conversation": s.conversation,
        "agent_states": {
            name: asdict(state) for name, state in s.agent_states.items()
        },
    }


def _dict_to_session(d: dict) -> Session:
    states = {}
    for name, state_data in d.get("agent_states", {}).items():
        states[name] = AgentStateSnapshot(**state_data)
    return Session(
        id=d["id"],
        task=d["task"],
        created_at=d["created_at"],
        updated_at=d["updated_at"],
        turn_count=d.get("turn_count", 0),
        last_speaker=d.get("last_speaker", ""),
        agents=d.get("agents", []),
        conversation=d.get("conversation", ""),
        agent_states=states,
    )
