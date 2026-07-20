"""
SharedContext — Async-safe 共享键值存储 (黑板模式).

多 Agent 协作时, SharedContext 作为所有 Agent 共享的工作空间:
  - 一个 Agent 写入中间结果
  - 另一个 Agent 读取后继续处理
  - 编排器读取最终结果

线程安全: 所有写操作受 asyncio.Lock 保护.
"""

import asyncio
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


class SharedContext:
    """
    Async-safe 共享上下文 (黑板).

    用途:
      - 多轮辩论中存储各轮论点
      - 层级编排中 Manager 写入子任务, Workers 读取
      - 顺序编排中 Agent-A 产出 → Agent-B 消费

    Usage:
        ctx = SharedContext()

        await ctx.write("plan", plan_dict, agent="planner")
        plan = await ctx.read("plan")

        snapshot = await ctx.snapshot()
    """

    def __init__(self):
        self._data: dict[str, Any] = {}
        self._lock = asyncio.Lock()

    async def write(self, key: str, value: Any, agent: str = "") -> None:
        """
        写入键值.

        Args:
            key:   键名
            value: 值 (任意可序列化对象)
            agent: 写入者名称 (用于日志)
        """
        async with self._lock:
            self._data[key] = value
            logger.debug(f"[SharedContext] '{agent}' wrote key='{key}'")

    async def read(self, key: str, default: Any = None) -> Any:
        """
        读取键值.

        Args:
            key:     键名
            default: 键不存在时的默认值

        Returns:
            存储的值或默认值
        """
        async with self._lock:
            return self._data.get(key, default)

    async def update(self, key: str, value: Any, agent: str = "") -> None:
        """别名 — 同 write()."""
        await self.write(key, value, agent)

    async def delete(self, key: str) -> bool:
        """
        删除键.

        Returns:
            True 如果键存在并被删除.
        """
        async with self._lock:
            if key in self._data:
                del self._data[key]
                return True
            return False

    async def exists(self, key: str) -> bool:
        """检查键是否存在."""
        async with self._lock:
            return key in self._data

    async def snapshot(self) -> dict[str, Any]:
        """获取所有数据的完整拷贝."""
        async with self._lock:
            return dict(self._data)

    async def keys(self) -> list[str]:
        """获取所有键名."""
        async with self._lock:
            return list(self._data.keys())

    async def clear(self) -> None:
        """清空所有数据."""
        async with self._lock:
            self._data.clear()

    async def merge(self, other: dict[str, Any], agent: str = "") -> None:
        """
        批量写入.

        Args:
            other: 要合并的字典
            agent: 写入者名称
        """
        async with self._lock:
            self._data.update(other)
            logger.debug(f"[SharedContext] '{agent}' merged {len(other)} keys")

    def __contains__(self, key: str) -> bool:
        """同步检查 — 仅用于非竞争场景."""
        return key in self._data

    def __getitem__(self, key: str) -> Any:
        """同步读取 — 仅用于非竞争场景."""
        return self._data.get(key)

    def __repr__(self) -> str:
        return f"SharedContext(keys={list(self._data.keys())})"
