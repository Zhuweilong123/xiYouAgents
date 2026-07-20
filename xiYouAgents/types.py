"""
共享数据模型 — 框架内所有组件使用的 Pydantic 类型。

所有模型都设计为:
  - 可序列化 (model_dump / model_validate)
  - 类型安全 (Pydantic 校验)
  - 可扩展 (extra="allow" 或 metadata 字段)
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Role(str, Enum):
    """消息角色."""
    USER      = "user"
    ASSISTANT = "assistant"
    SYSTEM    = "system"
    TOOL      = "tool"


class TaskStatus(str, Enum):
    """任务状态."""
    PENDING   = "pending"
    RUNNING   = "running"
    COMPLETED = "completed"
    FAILED    = "failed"


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return uuid4().hex[:12]


# ---------------------------------------------------------------------------
# Core Data Models
# ---------------------------------------------------------------------------

class Message(BaseModel):
    """
    统一消息格式 — 用于 Agent ↔ Model ↔ Tool 之间传递信息.

    Attributes:
        role:         发送者角色
        content:      消息文本内容
        name:         发送者名称 (agent name 或 tool name)
        tool_call_id: 工具调用 ID (用于 tool result 消息关联)
        metadata:     额外元数据
    """
    role:         Role = Role.USER
    content:      str = ""
    name:         Optional[str] = None
    tool_call_id: Optional[str] = None
    metadata:     dict[str, Any] = Field(default_factory=dict)

    model_config = {"extra": "allow"}


class Task(BaseModel):
    """
    任务定义 — 从用户/编排器发出，由 Agent 执行.

    Attributes:
        id:          任务唯一 ID
        description: 任务描述 (自然语言)
        input_data:  任务输入数据 (上一个 Agent 的输出、文件内容等)
        context:     可选的共享上下文引用数据
        metadata:    额外元数据
    """
    id:          str = Field(default_factory=_new_id)
    description: str = ""
    input_data:  dict[str, Any] = Field(default_factory=dict)
    context:     dict[str, Any] = Field(default_factory=dict)
    metadata:    dict[str, Any] = Field(default_factory=dict)


class Observation(BaseModel):
    """
    Agent 单步执行的观察结果 — Think-Act-Observe 中 Observe 的产物.

    Attributes:
        content:       文本输出 (模型回复 或 工具执行结果)
        tool_calls:    本次产生的工具调用列表 [{name, arguments, call_id}, ...]
        finish_reason: 结束原因 (stop / tool_calls / length / error)
        usage:         token 用量 (prompt_tokens, completion_tokens)
        raw:           原始模型响应 (调试用)
    """
    content:       str = ""
    tool_calls:    list[dict[str, Any]] = Field(default_factory=list)
    finish_reason: str = "stop"
    usage:         dict[str, int] = Field(default_factory=dict)
    raw:           Any = None


class TaskResult(BaseModel):
    """
    任务执行结果 — Orchestrator.run() 的返回值.

    Attributes:
        task_id:     关联的任务 ID
        status:      最终状态
        output:      最终产出
        messages:    完整对话历史
        agent_steps: 每个 Agent 的执行追踪 [{agent_name, thought, observation}, ...]
        metadata:    额外元数据
    """
    task_id:     str
    status:      TaskStatus = TaskStatus.COMPLETED
    output:      Any = None
    messages:    list[Message] = Field(default_factory=list)
    agent_steps: list[dict[str, Any]] = Field(default_factory=list)
    metadata:    dict[str, Any] = Field(default_factory=dict)


class AgentState(BaseModel):
    """
    Agent 运行时状态.

    Attributes:
        messages:   对话历史
        context:    Agent 本地上下文 (与 SharedContext 不同)
        step_count: 已执行步数
        finished:   是否已完成任务
    """
    messages:   list[Message] = Field(default_factory=list)
    context:    dict[str, Any] = Field(default_factory=dict)
    step_count: int = 0
    finished:   bool = False
