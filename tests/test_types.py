"""测试 types.py 数据模型."""

from xiYouAgents.types import (
    Message, Task, Observation, TaskResult, AgentState,
    Role, TaskStatus,
)


class TestRole:
    def test_roles_exist(self):
        assert Role.USER.value == "user"
        assert Role.ASSISTANT.value == "assistant"
        assert Role.SYSTEM.value == "system"
        assert Role.TOOL.value == "tool"


class TestMessage:
    def test_defaults(self):
        m = Message()
        assert m.role == Role.USER
        assert m.content == ""
        assert m.name is None

    def test_full_message(self):
        m = Message(
            role=Role.ASSISTANT,
            content="Hello",
            name="agent_x",
            tool_call_id="call_123",
            metadata={"key": "val"},
        )
        assert m.role == Role.ASSISTANT
        assert m.content == "Hello"
        assert m.name == "agent_x"
        assert m.tool_call_id == "call_123"

    def test_serialization_roundtrip(self):
        m = Message(role=Role.USER, content="test", name="user")
        data = m.model_dump()
        m2 = Message(**data)
        assert m2.content == m.content
        assert m2.role == m.role


class TestTask:
    def test_auto_id(self):
        t = Task(description="test")
        assert len(t.id) == 12

    def test_input_data(self):
        t = Task(description="test", input_data={"prev": "result"})
        assert t.input_data["prev"] == "result"


class TestObservation:
    def test_defaults(self):
        o = Observation()
        assert o.content == ""
        assert o.finish_reason == "stop"
        assert o.tool_calls == []

    def test_with_tools(self):
        o = Observation(
            content="result",
            tool_calls=[{"name": "calc", "arguments": {}}],
            finish_reason="tool_calls",
        )
        assert len(o.tool_calls) == 1
        assert o.finish_reason == "tool_calls"


class TestTaskResult:
    def test_create(self):
        r = TaskResult(task_id="t1", status=TaskStatus.COMPLETED,
                       output="done")
        assert r.task_id == "t1"
        assert r.status == TaskStatus.COMPLETED


class TestAgentState:
    def test_defaults(self):
        s = AgentState()
        assert s.step_count == 0
        assert s.finished is False
        assert s.messages == []

    def test_append_messages(self):
        s = AgentState()
        s.messages.append(Message(content="hello"))
        assert len(s.messages) == 1
