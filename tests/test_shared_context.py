"""测试 SharedContext."""

import asyncio
import pytest

from xiYouAgents.context import SharedContext


class TestSharedContext:
    async def test_write_and_read(self):
        ctx = SharedContext()
        await ctx.write("key1", "value1", agent="test")
        result = await ctx.read("key1")
        assert result == "value1"

    async def test_read_default(self):
        ctx = SharedContext()
        result = await ctx.read("nonexistent", default="fallback")
        assert result == "fallback"

    async def test_delete(self):
        ctx = SharedContext()
        await ctx.write("key", "val", agent="test")
        assert await ctx.delete("key") is True
        assert await ctx.delete("key") is False

    async def test_exists(self):
        ctx = SharedContext()
        assert await ctx.exists("key") is False
        await ctx.write("key", "val", agent="test")
        assert await ctx.exists("key") is True

    async def test_snapshot(self):
        ctx = SharedContext()
        await ctx.write("a", 1, agent="test")
        await ctx.write("b", 2, agent="test")
        snap = await ctx.snapshot()
        assert snap == {"a": 1, "b": 2}
        # 快照是拷贝
        snap["c"] = 3
        assert await ctx.exists("c") is False

    async def test_keys(self):
        ctx = SharedContext()
        await ctx.write("x", 1, agent="test")
        await ctx.write("y", 2, agent="test")
        keys = await ctx.keys()
        assert set(keys) == {"x", "y"}

    async def test_clear(self):
        ctx = SharedContext()
        await ctx.write("a", 1, agent="test")
        await ctx.clear()
        assert await ctx.snapshot() == {}

    async def test_merge(self):
        ctx = SharedContext()
        await ctx.merge({"p": 1, "q": 2}, agent="test")
        assert await ctx.read("p") == 1
        assert await ctx.read("q") == 2

    async def test_concurrent_writes(self):
        """并发写入不损坏数据."""
        ctx = SharedContext()

        async def writer(key, val):
            await ctx.write(key, val, agent=f"writer_{key}")

        async with asyncio.TaskGroup() as tg:
            for i in range(20):
                tg.create_task(writer(f"k{i}", f"v{i}"))

        snap = await ctx.snapshot()
        assert len(snap) == 20
        for i in range(20):
            assert snap[f"k{i}"] == f"v{i}"

    async def test_container_methods(self):
        """同步 __contains__ 和 __getitem__."""
        ctx = SharedContext()
        await ctx.write("hello", "world", agent="test")
        assert "hello" in ctx
        assert ctx["hello"] == "world"
        assert "missing" not in ctx
