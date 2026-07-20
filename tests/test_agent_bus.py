"""测试 AgentBus."""

import asyncio
import pytest

from xiYouAgents.bus import AgentBus, AgentMessage


class TestAgentBusPubSub:
    async def test_subscribe_and_publish(self, agent_bus):
        received = []

        async def handler(msg: AgentMessage):
            received.append(msg)

        agent_bus.subscribe("agent_a", "test.topic", handler)
        await agent_bus.publish(AgentMessage(
            sender="agent_x", topic="test.topic", payload="hello",
        ))
        await asyncio.sleep(0.01)  # 让异步回调执行
        assert len(received) == 1
        assert received[0].payload == "hello"

    async def test_publish_with_recipient_filter(self, agent_bus):
        received_a = []
        received_b = []

        async def handler_a(msg):
            received_a.append(msg)

        async def handler_b(msg):
            received_b.append(msg)

        agent_bus.subscribe("agent_a", "task", handler_a)
        agent_bus.subscribe("agent_b", "task", handler_b)

        # 只发送给 agent_a
        await agent_bus.publish(AgentMessage(
            sender="x", topic="task", recipient="agent_a", payload="private",
        ))
        await asyncio.sleep(0.01)

        assert len(received_a) == 1
        assert len(received_b) == 0

    async def test_publish_no_subscribers(self, agent_bus):
        """没有订阅者 — 不报错."""
        await agent_bus.publish(AgentMessage(
            sender="x", topic="no.subscribers", payload="data",
        ))
        # 不抛异常就算通过

    async def test_unsubscribe(self, agent_bus):
        received = []

        async def handler(msg):
            received.append(msg)

        agent_bus.subscribe("a", "topic", handler)
        agent_bus.unsubscribe("a", "topic")
        await agent_bus.publish(AgentMessage(sender="x", topic="topic"))
        await asyncio.sleep(0.01)
        assert len(received) == 0

    async def test_unsubscribe_all_topics(self, agent_bus):
        received = []

        async def handler(msg):
            received.append(msg)

        agent_bus.subscribe("a", "t1", handler)
        agent_bus.subscribe("a", "t2", handler)
        agent_bus.unsubscribe("a")  # 取消所有
        await agent_bus.publish(AgentMessage(sender="x", topic="t1"))
        await agent_bus.publish(AgentMessage(sender="x", topic="t2"))
        await asyncio.sleep(0.01)
        assert len(received) == 0


class TestAgentBusMessageLog:
    async def test_logs_all_messages(self, agent_bus):
        await agent_bus.publish(AgentMessage(sender="a", topic="t1"))
        await agent_bus.publish(AgentMessage(sender="b", topic="t2"))
        assert len(agent_bus.message_log) == 2

    async def test_clear_log(self, agent_bus):
        await agent_bus.publish(AgentMessage(sender="a", topic="t"))
        agent_bus.clear_log()
        assert len(agent_bus.message_log) == 0


class TestAgentBusRequestReply:
    async def test_request_reply(self, agent_bus):
        """请求-回复模式."""
        # 设置一个订阅者来回复
        async def replier(msg: AgentMessage):
            await agent_bus.reply(msg, "answer: 42")

        agent_bus.subscribe("server", "query", replier)

        reply = await agent_bus.request(AgentMessage(
            sender="client", topic="query", payload="what is the answer?",
        ), timeout=5.0)

        assert reply.payload == "answer: 42"

    async def test_request_timeout(self, agent_bus):
        """无回复时超时."""
        with pytest.raises(asyncio.TimeoutError):
            await agent_bus.request(AgentMessage(
                sender="client", topic="query",
            ), timeout=0.1)


class TestAgentBusLifecycle:
    async def test_close(self, agent_bus):
        await agent_bus.close()
        assert len(agent_bus._subscriptions) == 0
        assert len(agent_bus._pending_requests) == 0
