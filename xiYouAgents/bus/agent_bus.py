"""
AgentBus — 多 Agent 之间的消息总线.

提供两种通信模式:
  1. Pub/Sub:     publish(topic, payload) → 所有订阅该 topic 的 Agent 收到消息
  2. Request/Reply: request(message, timeout) → 等待第一个回复

还维护一个 message_log 用于调试和追踪.
"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# callback 类型
MessageCallback = Callable[["AgentMessage"], Awaitable[None]]


def _new_id() -> str:
    from uuid import uuid4
    return uuid4().hex[:12]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# AgentMessage
# ---------------------------------------------------------------------------

class AgentMessage(BaseModel):
    """
    Agent 间消息.

    Attributes:
        id:        消息唯一 ID
        sender:    发送者名称 (agent name)
        recipient: 接收者名称 (None = 广播)
        topic:     消息主题 (用于 pub/sub 路由)
        payload:   消息负载 (任意可序列化数据)
        reply_to:  关联的消息 ID (用于 request-reply)
        timestamp: 发送时间
    """
    id:        str = Field(default_factory=_new_id)
    sender:    str = ""
    recipient: Optional[str] = None
    topic:     str = ""
    payload:   Any = None
    reply_to:  Optional[str] = None
    timestamp: str = Field(default_factory=_utc_now)

    model_config = {"arbitrary_types_allowed": True}


# ---------------------------------------------------------------------------
# AgentBus
# ---------------------------------------------------------------------------

class AgentBus:
    """
    Agent 消息总线.

    Usage:
        bus = AgentBus()

        # 订阅
        async def on_task(msg: AgentMessage):
            print(f"Received: {msg.payload}")

        bus.subscribe("agent_a", "task.progress", on_task)

        # 发布 (广播到所有订阅 topic 的 Agent)
        await bus.publish(AgentMessage(
            sender="agent_a", topic="task.progress",
            payload={"pct": 50},
        ))

        # 请求-回复
        reply = await bus.request(AgentMessage(
            sender="agent_a", topic="query",
            payload="需要更多信息",
        ), timeout=10.0)
    """

    def __init__(self):
        # topic → {agent_name: callback}
        self._subscriptions: dict[str, dict[str, MessageCallback]] = {}
        # message_id → asyncio.Future (用于 request-reply)
        self._pending_requests: dict[str, asyncio.Future] = {}
        self._message_log: list[AgentMessage] = []
        self._lock = asyncio.Lock()

    # ── Subscribe / Unsubscribe ─────────────────────────────────────

    def subscribe(
        self,
        agent_name: str,
        topic: str,
        callback: MessageCallback,
    ) -> None:
        """
        订阅某个 topic.

        Args:
            agent_name: 订阅者名称
            topic:      消息主题
            callback:   收到消息时调用的异步回调
        """
        if topic not in self._subscriptions:
            self._subscriptions[topic] = {}
        self._subscriptions[topic][agent_name] = callback
        logger.debug(f"[AgentBus] {agent_name} subscribed to '{topic}'")

    def unsubscribe(self, agent_name: str, topic: Optional[str] = None) -> None:
        """
        取消订阅.

        Args:
            agent_name: 订阅者名称
            topic:      主题 (None = 取消所有)
        """
        if topic is not None:
            subs = self._subscriptions.get(topic, {})
            subs.pop(agent_name, None)
            if not subs:
                self._subscriptions.pop(topic, None)
        else:
            for t in list(self._subscriptions.keys()):
                self._subscriptions[t].pop(agent_name, None)
                if not self._subscriptions[t]:
                    del self._subscriptions[t]

    # ── Publish ─────────────────────────────────────────────────────

    async def publish(self, message: AgentMessage) -> None:
        """
        发布消息到指定 topic.

        - 如果 message.recipient 有值: 只投递给该 Agent
        - 否则: 广播给所有订阅了 message.topic 的 Agent

        Args:
            message: 要发布的消息
        """
        self._message_log.append(message)

        subs = self._subscriptions.get(message.topic, {})
        if not subs:
            return

        tasks = []
        for agent_name, callback in subs.items():
            if message.recipient is not None and agent_name != message.recipient:
                continue
            tasks.append(self._safe_call(agent_name, callback, message))

        if tasks:
            await asyncio.gather(*tasks)

    # ── Request-Reply ───────────────────────────────────────────────

    async def request(
        self,
        message: AgentMessage,
        timeout: float = 30.0,
    ) -> AgentMessage:
        """
        发送请求并等待回复.

        将消息发布后，设置一个 Future 等待第一个以 reply_to=message.id 回复的消息.

        Args:
            message: 请求消息
            timeout: 超时秒数

        Returns:
            回复消息

        Raises:
            asyncio.TimeoutError: 超时
        """
        future: asyncio.Future = asyncio.get_event_loop().create_future()
        self._pending_requests[message.id] = future

        try:
            await self.publish(message)
            return await asyncio.wait_for(future, timeout=timeout)
        finally:
            self._pending_requests.pop(message.id, None)

    async def reply(self, original_msg: AgentMessage, payload: Any) -> None:
        """
        回复一条请求消息.

        Args:
            original_msg: 原始请求消息
            payload:     回复内容
        """
        reply_msg = AgentMessage(
            sender=original_msg.recipient or "unknown",
            recipient=original_msg.sender,
            topic="reply",
            payload=payload,
            reply_to=original_msg.id,
        )
        self._message_log.append(reply_msg)

        # 如果有等待的 future，完成它
        if original_msg.id in self._pending_requests:
            self._pending_requests[original_msg.id].set_result(reply_msg)
        else:
            # 否则作为普通消息投递
            await self.publish(reply_msg)

    # ── Observability ───────────────────────────────────────────────

    @property
    def message_log(self) -> list[AgentMessage]:
        """获取所有已发布消息的日志."""
        return list(self._message_log)

    def clear_log(self) -> None:
        """清除消息日志."""
        self._message_log.clear()

    # ── Lifecycle ───────────────────────────────────────────────────

    async def close(self) -> None:
        """取消所有等待中的请求."""
        for mid, future in self._pending_requests.items():
            if not future.done():
                future.cancel()
        self._pending_requests.clear()
        self._subscriptions.clear()

    # ── Internal ────────────────────────────────────────────────────

    async def _safe_call(
        self,
        agent_name: str,
        callback: MessageCallback,
        message: AgentMessage,
    ) -> None:
        """安全调用回调，吞掉异常."""
        try:
            await callback(message)
        except Exception as exc:
            logger.error(
                f"[AgentBus] Callback error for {agent_name} "
                f"on topic '{message.topic}': {exc}"
            )
