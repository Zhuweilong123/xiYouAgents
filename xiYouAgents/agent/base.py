"""
BaseAgent — Think-Act-Observe 循环的抽象基类.

所有 Agent 类型必须继承 BaseAgent 并实现:
  - think(task) → Message:    推理阶段
  - act(thought) → Observation: 行动阶段

step() 是模板方法，组合 think + act 构成一个完整步。
run() 是循环驱动，持续 step 直到任务完成或达到最大步数。

集成 memory_system: Agent 在 think() 中自主检索记忆并注入 system_prompt.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Optional

from ..types import (
    Message, Task, Observation, AgentState, Role, TaskStatus,
)
from ..model.interfaces import ModelProvider, ToolDefinition
from ..tool.registry import ToolRegistry

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    智能体基类 — Think-Act-Observe 循环.

    子类必须实现:
      - think(task) → Message     推理
      - act(thought) → Observation  行动

    Parameters:
        name:          Agent 名称
        model:         模型 Provider (注入)
        tools:         工具注册中心 (注入, 可选)
        memory_manager: 记忆管理器 (注入 memory_system.MemoryManager, 可选)
        system_prompt: 系统提示词
        bus:           消息总线 (注入, 可选)
        context:       共享上下文 (注入, 可选)
    """

    def __init__(
        self,
        name: str,
        model: ModelProvider,
        tools: Optional[ToolRegistry] = None,
        memory_manager: Optional[Any] = None,  # memory_system.MemoryManager
        system_prompt: str = "",
        bus: Optional[Any] = None,       # AgentBus
        context: Optional[Any] = None,   # SharedContext
    ):
        if not name:
            raise ValueError("Agent name must not be empty")
        self.name = name
        self.model = model
        self.tools = tools or ToolRegistry()
        self.memory_manager = memory_manager
        self.system_prompt = system_prompt
        self.bus = bus
        self.context = context
        self._state = AgentState()

    # ── Properties ─────────────────────────────────────────────────

    @property
    def state(self) -> AgentState:
        return self._state

    # ── Abstract methods (子类必须实现) ─────────────────────────────

    @abstractmethod
    async def think(self, task: Task) -> Message:
        """
        推理阶段 — 分析任务，形成思考.

        Args:
            task: 当前任务

        Returns:
            表达 Agent 推理结果的 Message
        """
        ...

    @abstractmethod
    async def act(self, thought: Message) -> Observation:
        """
        行动阶段 — 执行思考中的意图.

        可能产生工具调用、生成回复等.

        Args:
            thought: think() 产生的推理消息

        Returns:
            观察结果
        """
        ...

    # ── Template method (不覆写) ───────────────────────────────────

    async def step(self, task: Task) -> tuple[Message, Observation]:
        """
        执行一个完整的 Think-Act-Observe 步.

        这是模板方法 — 不应该被子类覆写.

        Returns:
            (thought, observation) 元组
        """
        thought = await self.think(task)
        observation = await self.act(thought)

        # 更新状态
        self._state.messages.append(thought)
        self._state.messages.append(
            Message(role=Role.TOOL, content=observation.content,
                    metadata={"observation": observation.model_dump()})
        )
        self._state.step_count += 1

        if observation.finish_reason == "stop":
            self._state.finished = True

        # 发布到消息总线
        if self.bus is not None:
            try:
                from ..bus.agent_bus import AgentMessage
                msg = AgentMessage(
                    sender=self.name,
                    topic="agent.step",
                    payload={
                        "thought": thought.model_dump(),
                        "observation": observation.model_dump(),
                        "step_count": self._state.step_count,
                    },
                )
                await self.bus.publish(msg)
            except Exception:
                pass

        return thought, observation

    # ── Loop runner ────────────────────────────────────────────────

    async def run(
        self,
        task: Task,
        max_steps: int = 10,
    ) -> AsyncIterator[Observation]:
        """
        执行 Think-Act-Observe 循环直到任务完成.

        Args:
            task:      要执行的任务
            max_steps: 最大步数 (防止无限循环)

        Yields:
            每一步的 Observation
        """
        self._state = AgentState()  # 重置状态

        for _ in range(max_steps):
            if self._state.finished:
                break

            _, observation = await self.step(task)
            yield observation

            if observation.finish_reason == "stop":
                break

        # 标记完成
        self._state.finished = True

        # 发布最终结果
        if self.bus is not None:
            try:
                from ..bus.agent_bus import AgentMessage
                msg = AgentMessage(
                    sender=self.name,
                    topic="agent.done",
                    payload={"state": self._state.model_dump()},
                )
                await self.bus.publish(msg)
            except Exception:
                pass

    # ── Lifecycle ──────────────────────────────────────────────────

    def reset(self) -> None:
        """重置 Agent 状态."""
        self._state = AgentState()

    async def close(self) -> None:
        """清理资源 (预留)."""
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, steps={self._state.step_count})"


# ======================================================================
# SimpleAgent — 标准 ReAct 实现
# ======================================================================

class SimpleAgent(BaseAgent):
    """
    标准 Think-Act-Observe Agent，支持持久状态 + 滑动窗口 + 自动归档.

    状态管理:
      - 每次 run_streaming() / run() 不再 reset state，消息持续累积
      - 超过 max_history 条时，自动归档旧消息到 memory_system (SQLite)
      - 保留最近 keep_recent 条在内存中作为热上下文

    think() / run_streaming():
      1. 从 memory_system 检索归档记忆 (如果有 memory_manager)
      2. 从 state.messages 取最近 keep_recent 条作为热上下文
      3. 两者合并注入 system_prompt → 发给模型

    Parameters:
        max_history:  内存中最大消息条数 (默认 40)
        keep_recent:  超过上限后保留最近的条数 (默认 20)
    """

    def __init__(
        self,
        name: str,
        model: ModelProvider,
        tools: Optional[ToolRegistry] = None,
        memory_manager: Optional[Any] = None,
        system_prompt: str = "",
        bus: Optional[Any] = None,
        context: Optional[Any] = None,
        max_history: int = 40,
        keep_recent: int = 20,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        max_tool_calls_per_turn: int = 8,
    ):
        super().__init__(name, model, tools, memory_manager, system_prompt, bus, context)
        self.max_history = max_history
        self.keep_recent = min(keep_recent, max_history)
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_tool_calls_per_turn = max_tool_calls_per_turn

    # ── 消息构建 (think() 和 run_streaming() 共用) ───────────────

    async def _build_messages(self, task: Task) -> tuple[list[Message], list, list]:
        """
        构建发往模型的完整消息列表.

        合并三个来源:
          1. 归档记忆 (memory_system recall → inject)
          2. 热上下文 (state.messages 最近 self.keep_recent 条)
          3. 当前 task 描述

        返回 (messages, tool_defs, recall_results).
        """
        enriched_prompt = self.system_prompt
        recall_results = []

        # 1. 从 memory_system 检索归档记忆
        if self.memory_manager is not None:
            try:
                recall_results = await self.memory_manager.recall(
                    project_id=self.name,
                    query=task.description,
                    top_k=5,
                )
                if recall_results:
                    enriched_prompt = self.memory_manager.inject_memories(
                        self.system_prompt, recall_results,
                    )
            except Exception as exc:
                logger.warning(f"[{self.name}] Memory recall failed: {exc}")

        messages: list[Message] = []
        if enriched_prompt:
            messages.append(Message(role=Role.SYSTEM, content=enriched_prompt))

        # 2. 热上下文 — state 中最近 keep_recent 条消息
        if self._state.messages:
            recent = self._state.messages[-self.keep_recent:]
            messages.extend(recent)

        # 3. 当前 task
        messages.append(
            Message(role=Role.USER, content=task.description,
                    name="user", metadata=task.metadata)
        )

        if task.input_data:
            context_text = "\n".join(
                f"{k}: {v}" for k, v in task.input_data.items()
            )
            if context_text:
                messages.append(
                    Message(role=Role.USER, content=f"上下文信息:\n{context_text}")
                )

        tool_defs = self.tools.list_definitions() if self.tools else []
        return messages, tool_defs, recall_results

    # ── 滑动窗口归档 ──────────────────────────────────────────────

    async def _maybe_archive(self) -> None:
        """
        消息超过 max_history 时, 归档旧消息到 memory_system.

        - 保留最近 keep_recent 条在 state.messages
        - 旧消息: 有 memory_manager → 存入 SQLite; 无 → 丢弃
        """
        total = len(self._state.messages)
        if total <= self.max_history:
            return

        overflow = total - self.keep_recent
        to_archive = self._state.messages[:overflow]

        if self.memory_manager is not None:
            try:
                db = self.memory_manager.db
                from memory_system.models import MemoryEntry, MemoryType, _utc_now

                for msg in to_archive:
                    if not msg.content.strip():
                        continue
                    entry = MemoryEntry(
                        project_id=self.name,
                        memory_type=MemoryType.INSIGHT,
                        summary=msg.content[:300],
                        original_text=msg.content,
                        source="agent_conversation",
                        metadata={
                            "role": msg.role.value,
                            "name": msg.name or "",
                        },
                    )
                    db.add(entry)

                logger.info(
                    f"[{self.name}] Archived {len(to_archive)} messages "
                    f"to memory_system, keeping {self.keep_recent}"
                )
            except Exception as exc:
                logger.warning(f"[{self.name}] Archive failed: {exc}")

        # 截断 — 保留最近 keep_recent 条, 但不拆散 tool_calls ↔ tool 配对
        keep = min(self.keep_recent, total)
        trimmed = self._state.messages[-keep:]

        # 如果截断后第一条是 tool 角色, 往前扫描找到对应的 assistant(tool_calls)
        # 否则 API 会报 "tool must be a response to a preceding tool_calls"
        while trimmed and trimmed[0].role == Role.TOOL:
            keep += 1
            if keep > total:
                break
            trimmed = self._state.messages[-keep:]
        # 同样, 如果截断后第一条是 tool 消息但没有前置 assistant, 向后去掉孤儿 tool
        first_non_tool = 0
        while (first_non_tool < len(trimmed)
               and trimmed[first_non_tool].role == Role.TOOL):
            # 检查前面是否有对应的 assistant(tool_calls)
            has_parent = any(
                m.role == Role.ASSISTANT
                and getattr(m, 'tool_calls', None)
                for m in self._state.messages[-keep:-keep + first_non_tool]
            )
            if not has_parent:
                first_non_tool += 1
            else:
                break
        if first_non_tool > 0:
            trimmed = trimmed[first_non_tool:]

        self._state.messages = trimmed
        logger.debug(
            f"[{self.name}] State trimmed: {total} → {len(self._state.messages)}"
        )

    async def think(self, task: Task) -> Message:
        """推理: 构建 prompt → 调用 model.generate()."""
        messages, tool_defs, recall_results = await self._build_messages(task)

        try:
            response = await self.model.generate(
                messages=messages,
                tools=tool_defs if tool_defs else None,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
        except Exception as exc:
            logger.error(f"[{self.name}] Model generate failed: {exc}")
            return Message(
                role=Role.ASSISTANT,
                content=f"Error: {exc}",
                name=self.name,
            )

        return Message(
            role=Role.ASSISTANT,
            content=response.content,
            name=self.name,
            metadata={
                "tool_calls": response.tool_calls,
                "finish_reason": response.finish_reason,
                "usage": response.usage,
                "recall_count": len(recall_results),
            },
        )

    # ── 流式运行 (逐 token yield) ─────────────────────────────────

    async def run_streaming(
        self, task: Task, max_steps: int = 10,
    ) -> "AsyncIterator[dict[str, Any]]":
        """
        流式执行 — 使用 model.stream() 逐 token yield.

        状态持久: 不 reset state，消息持续累积。
        超过 max_history 时自动归档旧消息到 memory_system。

        Yields:
            {"type": "token",       "content": "片"}    # 逐字
            {"type": "tool_call",   "name": "calc", ...}  # 工具调用
            {"type": "tool_result", "content": "42"}       # 工具结果
            {"type": "done"}                                 # 完成
        """
        # 不 reset — 保持持久状态
        self._state.finished = False
        tool_call_count = 0  # 本轮工具调用计数, 防止无限重试

        for _ in range(max_steps):
            if self._state.finished:
                break

            # 工具调用超限: 强制结束本轮, 不再调用模型
            if tool_call_count >= self.max_tool_calls_per_turn:
                logger.warning(
                    f"[{self.name}] 工具调用达上限 "
                    f"({tool_call_count}/{self.max_tool_calls_per_turn}), 强制结束"
                )
                break

            messages, tool_defs, recall_results = await self._build_messages(task)

            # ── think 阶段: 流式调用模型 ──
            full_content = ""
            tool_calls_info: list[dict] = []
            finish_reason = "stop"

            try:
                async for chunk in self.model.stream(
                    messages=messages,
                    tools=tool_defs if tool_defs else None,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                ):
                    if chunk.content:
                        full_content += chunk.content
                        yield {"type": "token", "content": chunk.content}

                    if chunk.tool_calls:
                        tool_calls_info = chunk.tool_calls

                    if chunk.finish_reason:
                        finish_reason = chunk.finish_reason
            except Exception as exc:
                logger.error(f"[{self.name}] stream error: {exc}")
                yield {"type": "token", "content": f"\n[Error: {exc}]"}
                break

            # 记录 thought
            thought = Message(
                role=Role.ASSISTANT,
                content=full_content,
                name=self.name,
                metadata={
                    "tool_calls": tool_calls_info,
                    "finish_reason": finish_reason,
                    "recall_count": len(recall_results),
                },
            )
            self._state.messages.append(thought)
            self._state.step_count += 1

            # ── act 阶段 ──
            if tool_calls_info:
                for tc in tool_calls_info:
                    yield {
                        "type": "tool_call",
                        "name": tc.get("name", ""),
                        "arguments": tc.get("arguments", {}),
                    }

                results = []
                for tc in tool_calls_info:
                    tool_name = tc.get("name", "")
                    tool_call_id = tc.get("id", "")
                    tool_args = tc.get("arguments", {})

                    tool_call_count += 1

                    if isinstance(tool_args, str):
                        import json
                        try:
                            tool_args = json.loads(tool_args)
                        except json.JSONDecodeError:
                            tool_args = {}

                    tool_result: str
                    try:
                        tool_result = await self.tools.execute(tool_name, **tool_args)
                    except Exception as exc:
                        tool_result = f"Error: {exc}"

                    results.append(f"[{tool_name}] {tool_result}")
                    self._state.messages.append(
                        Message(
                            role=Role.TOOL,
                            content=f"[{tool_name}] {tool_result}",
                            tool_call_id=tool_call_id,
                        )
                    )

                combined = "\n".join(results)
                yield {"type": "tool_result", "content": combined}
            else:
                self._state.finished = True
                break

        # ── 归档旧消息 ──
        await self._maybe_archive()

        yield {"type": "done"}

    async def act(self, thought: Message) -> Observation:
        """
        行动: 执行 tool_calls 或直接返回 LLM 回复.
        """
        tool_calls = thought.metadata.get("tool_calls", [])
        finish_reason = thought.metadata.get("finish_reason", "stop")

        # 没有工具调用 → 直接返回 LLM 的文本回复
        if not tool_calls:
            return Observation(
                content=thought.content,
                finish_reason=finish_reason,
                usage=thought.metadata.get("usage", {}),
            )

        # 有工具调用 → 依次执行
        results = []
        for tc in tool_calls:
            tool_name = tc.get("name", "")
            tool_args = tc.get("arguments", {})

            # 处理 arguments 可能是 JSON 字符串的情况
            if isinstance(tool_args, str):
                import json
                try:
                    tool_args = json.loads(tool_args)
                except json.JSONDecodeError:
                    tool_args = {}

            try:
                result = await self.tools.execute(tool_name, **tool_args)
                results.append(f"[{tool_name}] {result}")
            except Exception as exc:
                results.append(f"[{tool_name}] Error: {exc}")

        combined = "\n".join(results)
        return Observation(
            content=combined,
            tool_calls=tool_calls,
            finish_reason="tool_calls",
        )
