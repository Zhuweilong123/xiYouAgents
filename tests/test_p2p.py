"""测试 P2P 去中心化协议."""

import asyncio
import pytest

from xiYouAgents.bus.agent_bus import AgentBus, AgentMessage
from xiYouAgents.p2p.protocol import (
    AgentProfile, LoadTable, DynamicThreshold, Topic,
    ROLE_PROFILES, TaskBid, new_task_message,
)
from xiYouAgents.p2p.claiming import TaskClaiming
from xiYouAgents.p2p.auth_center import AuthCenter
from xiYouAgents.model import EchoModelProvider, StubModelProvider, ModelResponse
from xiYouAgents.tool import ToolRegistry, CalculatorTool


# ======================================================================
# Protocol Tests
# ======================================================================

class TestLoadTable:
    def test_update_and_get(self):
        lt = LoadTable(ttl=999)
        lt.update("wukong", load=0.5, active=1)
        lt.update("bajie", load=0.2, active=0)

        alive = lt.get_alive()
        assert len(alive) == 2
        assert alive["wukong"]["load"] == 0.5
        assert alive["bajie"]["load"] == 0.2

    def test_exclude_self(self):
        lt = LoadTable(ttl=999)
        lt.update("wukong", 0.8, 2)
        lt.update("bajie", 0.3, 1)

        alive = lt.get_alive(exclude="wukong")
        assert "wukong" not in alive
        assert "bajie" in alive

    def test_ttl_expired(self):
        lt = LoadTable(ttl=0.01)
        lt.update("wukong", 0.5, 1)
        # Wait for TTL to expire
        import time
        time.sleep(0.02)
        alive = lt.get_alive()
        assert len(alive) == 0

    def test_system_avg_load(self):
        lt = LoadTable(ttl=999)
        lt.update("wukong", 0.5, 1)
        lt.update("bajie", 0.3, 1)
        lt.update("tangseng", 0.1, 0)

        avg = lt.system_avg_load(exclude_self="wukong")
        assert 0.1 < avg < 0.4  # (0.3 + 0.1) / 2

    def test_least_loaded(self):
        lt = LoadTable(ttl=999)
        lt.update("wukong", 2.0, 5)
        lt.update("bajie", 0.5, 1)
        lt.update("tangseng", 0.1, 0)

        least = lt.least_loaded()
        assert least == "tangseng"

        least2 = lt.least_loaded(exclude_self="tangseng")
        assert least2 == "bajie"

    def test_empty_table(self):
        lt = LoadTable()
        assert lt.system_avg_load() == 0.0
        assert lt.least_loaded() is None
        assert len(lt) == 0


class TestDynamicThreshold:
    def test_base_limit_kicks_in_when_idle(self):
        profile = AgentProfile(role="test", base_limit=2, factor=1.0)
        dt = DynamicThreshold(profile)

        # 系统空闲 (avg=0) → 用保底
        limit = dt.compute_limit(system_avg_load=0.0)
        assert limit == 2.0

    def test_adaptive_when_busy(self):
        profile = AgentProfile(role="test", base_limit=1, factor=1.5)
        dt = DynamicThreshold(profile)

        limit = dt.compute_limit(system_avg_load=4.0)
        assert limit == 6.0  # max(1, 4.0 * 1.5)

    def test_is_overloaded(self):
        profile = AgentProfile(role="test", base_limit=1, factor=1.0)
        dt = DynamicThreshold(profile)

        # current=0.5 < base=1 → not overloaded
        assert not dt.is_overloaded(0.5, 0.0)
        # current=2.0 > base=1 → overloaded
        assert dt.is_overloaded(2.0, 0.0)

    def test_can_bid(self):
        profile = AgentProfile(role="test", base_limit=1, factor=1.5)
        dt = DynamicThreshold(profile)

        # wukong profile (base=2, factor=1.5), load=1, sys_avg=0 → can bid
        wk = ROLE_PROFILES["wukong"]
        dt2 = DynamicThreshold(wk)
        assert dt2.can_bid(current_load=1.0, system_avg_load=0.0)


class TestRoleProfiles:
    def test_all_roles_have_profiles(self):
        for role in ["wukong", "bajie", "tangseng", "shaheshang"]:
            assert role in ROLE_PROFILES

    def test_wukong_has_highest_factor(self):
        factors = {r: p.factor for r, p in ROLE_PROFILES.items()}
        assert factors["wukong"] == max(factors.values())

    def test_shaheshang_has_lowest_factor(self):
        factors = {r: p.factor for r, p in ROLE_PROFILES.items()}
        assert factors["shaheshang"] == min(factors.values())

    def test_wukong_capability_tags(self):
        wk = ROLE_PROFILES["wukong"]
        assert "planning" in wk.capability_tags
        assert "debate_pro" in wk.capability_tags

    def test_bajie_capability_tags(self):
        bj = ROLE_PROFILES["bajie"]
        assert "challenge" in bj.capability_tags


class TestTaskBid:
    def test_score_calculation(self):
        # high capability + low load = high score
        bid1 = TaskBid(task_id="t1", bidder="A", load=0.1, capability=0.9)
        bid2 = TaskBid(task_id="t1", bidder="B", load=2.0, capability=0.9)
        assert bid1.score > bid2.score

    def test_winner_selection(self):
        bids = [
            TaskBid(task_id="t1", bidder="A", load=2.0, capability=0.5),
            TaskBid(task_id="t1", bidder="B", load=0.1, capability=0.9),
            TaskBid(task_id="t1", bidder="C", load=1.0, capability=0.7),
        ]
        winner = max(bids, key=lambda b: b.score)
        assert winner.bidder == "B"


class TestNewTaskMessage:
    def test_broadcast_task(self):
        msg = new_task_message("分析需求", task_type="planning")
        assert msg["recipient"] is None  # 广播
        assert len(msg["id"]) == 12
        assert msg["type"] == "planning"

    def test_directed_task(self):
        msg = new_task_message("执行", task_type="execute",
                               recipient="shaheshang")
        assert msg["recipient"] == "shaheshang"


# ======================================================================
# Bidding Protocol Tests
# ======================================================================

class TestTaskClaimingCapability:
    def _make_claiming(self, task_type, role):
        profile = ROLE_PROFILES[role]
        lt = LoadTable(ttl=999)
        task = new_task_message("test", task_type=task_type)
        bus = AgentBus()
        auth = AuthCenter(bus)
        return TaskClaiming(
            task=task, profile=profile, load_table=lt,
            current_load=0.5, auth_center=auth,
            on_win=lambda t: None,
        )

    def test_wukong_can_handle_planning(self):
        c = self._make_claiming("planning", "wukong")
        assert c._can_handle() is True

    def test_bajie_cannot_handle_planning(self):
        c = self._make_claiming("planning", "bajie")
        assert c._can_handle() is False

    def test_general_task_anyone_can_handle(self):
        for role in ["wukong", "bajie", "tangseng", "shaheshang"]:
            c = self._make_claiming("general", role)
            assert c._can_handle() is True


class TestAuthCenter:
    async def test_first_claim_wins(self):
        bus = AgentBus()
        auth = AuthCenter(bus, collect_window=0.05)  # 短窗口加速测试
        await auth.listen()

        # 第一个 CLAIM → GRANT
        grants = []
        bus.subscribe("wukong", Topic.TASK_GRANT, lambda m: grants.append(m))
        await bus.publish(AgentMessage(
            sender="wukong", topic=Topic.TASK_CLAIM,
            payload={"task_id": "t1"},
        ))
        await asyncio.sleep(0.15)  # > collect_window
        assert len(grants) == 1
        assert grants[0].payload["holder"] == "wukong"

        # 第二个 CLAIM (窗口已过，任务已授权) → DENY
        denials = []
        bus.subscribe("bajie", Topic.TASK_DENY, lambda m: denials.append(m))
        await bus.publish(AgentMessage(
            sender="bajie", topic=Topic.TASK_CLAIM,
            payload={"task_id": "t1"},
        ))
        await asyncio.sleep(0.05)
        assert len(denials) == 1
        assert denials[0].payload["holder"] == "wukong"

        await auth.stop()
        await bus.close()

    async def test_smart_arbitration(self):
        """窗口内多个 CLAIM → 按分数仲裁."""
        bus = AgentBus()
        auth = AuthCenter(bus, collect_window=0.1)
        await auth.listen()

        grants = []
        denials = []
        bus.subscribe("wukong", Topic.TASK_GRANT, lambda m: grants.append(m))
        bus.subscribe("bajie", Topic.TASK_DENY, lambda m: denials.append(m))

        # 几乎同时发 CLAIM (在窗口内)
        await bus.publish(AgentMessage(
            sender="bajie", topic=Topic.TASK_CLAIM,
            payload={"task_id": "t4", "load": 3.0, "dynamic_limit": 4, "capability": 0.3},
        ))
        await bus.publish(AgentMessage(
            sender="wukong", topic=Topic.TASK_CLAIM,
            payload={"task_id": "t4", "load": 0.5, "dynamic_limit": 4, "capability": 0.9},
        ))

        await asyncio.sleep(0.2)  # > collect_window
        # wukong: load_rate=0.5/4=0.125, score=(1-0.125)*0.9=0.787
        # bajie:  load_rate=3.0/4=0.75,  score=(1-0.75)*0.3=0.075
        # wukong 应该胜出
        assert len(grants) == 1
        assert grants[0].payload["holder"] == "wukong"
        assert len(denials) == 1
        assert denials[0].payload["holder"] == "wukong"

        await auth.stop()
        await bus.close()

    async def test_release_after_grant(self):
        bus = AgentBus()
        auth = AuthCenter(bus, collect_window=0.05)
        await auth.listen()

        grants = []
        bus.subscribe("A", Topic.TASK_GRANT, lambda m: grants.append(m))
        await bus.publish(AgentMessage(
            sender="A", topic=Topic.TASK_CLAIM,
            payload={"task_id": "t2"},
        ))
        await asyncio.sleep(0.15)
        assert len(grants) == 1

        auth.release("t2")

        grants2 = []
        bus.subscribe("B", Topic.TASK_GRANT, lambda m: grants2.append(m))
        await bus.publish(AgentMessage(
            sender="B", topic=Topic.TASK_CLAIM,
            payload={"task_id": "t2"},
        ))
        await asyncio.sleep(0.15)
        assert len(grants2) == 1
        assert grants2[0].payload["holder"] == "B"

        await auth.stop()
        await bus.close()

    async def test_is_claimed(self):
        bus = AgentBus()
        auth = AuthCenter(bus, collect_window=0.05)
        await auth.listen()

        assert not auth.is_claimed("t3")
        await bus.publish(AgentMessage(
            sender="A", topic=Topic.TASK_CLAIM,
            payload={"task_id": "t3"},
        ))
        await asyncio.sleep(0.15)
        assert auth.is_claimed("t3")
        assert auth.get_holder("t3") == "A"

        await auth.stop()
        await bus.close()

    async def test_grant_is_broadcast_to_observer(self):
        """回归: GRANT 必须广播, 非 winner 的旁观者(编排器 orch)也能收到.

        此前 GRANT recipient=winner, 总线只投递给 winner, 编排器收不到
        导致 Gate check 静默计时不被重置, 误判"全员跳过"提前终止对话.
        """
        bus = AgentBus()
        auth = AuthCenter(bus, collect_window=0.05)
        await auth.listen()

        winner_grants, observer_grants = [], []
        bus.subscribe("wukong", Topic.TASK_GRANT,
                      lambda m: winner_grants.append(m))
        # "orch" 不是竞标者, 模拟编排器 — 必须也能收到 GRANT
        bus.subscribe("orch", Topic.TASK_GRANT,
                      lambda m: observer_grants.append(m))

        await bus.publish(AgentMessage(
            sender="wukong", topic=Topic.TASK_CLAIM,
            payload={"task_id": "t9"},
        ))
        await asyncio.sleep(0.15)

        assert len(winner_grants) == 1
        assert len(observer_grants) == 1, "编排器(非winner)应收到 GRANT 广播"
        assert observer_grants[0].payload["holder"] == "wukong"

        await auth.stop()
        await bus.close()

    async def test_transfer_grants_target_atomically(self):
        """转派经 AuthCenter 原子登记授权, 与后续竞价互斥 (单一执行者)."""
        bus = AgentBus()
        auth = AuthCenter(bus, collect_window=0.05)
        await auth.listen()

        grants = []
        bus.subscribe("bajie", Topic.TASK_GRANT, lambda m: grants.append(m))

        # shaheshang 超载, 转派给 bajie
        await bus.publish(AgentMessage(
            sender="shaheshang", topic=Topic.TASK_TRANSFER,
            payload={"task_id": "t5", "from": "shaheshang", "to": "bajie",
                     "task": {"id": "t5", "description": "执行任务"}},
        ))
        await asyncio.sleep(0.05)

        # bajie 应被登记为 holder, 且 GRANT 携带 task (接收方没在竞价)
        assert auth.get_holder("t5") == "bajie"
        bajie_grants = [g for g in grants if g.payload.get("holder") == "bajie"]
        assert len(bajie_grants) == 1
        assert bajie_grants[0].payload.get("task", {}).get("description") == "执行任务"

        # 后续竞价 CLAIM 应被拒绝 (任务已归 bajie)
        denials = []
        bus.subscribe("tangseng", Topic.TASK_DENY, lambda m: denials.append(m))
        await bus.publish(AgentMessage(
            sender="tangseng", topic=Topic.TASK_CLAIM,
            payload={"task_id": "t5"},
        ))
        await asyncio.sleep(0.05)
        assert len(denials) == 1
        assert auth.get_holder("t5") == "bajie"

        await auth.stop()
        await bus.close()

    async def test_transfer_rejected_when_already_claimed(self):
        """任务已被竞价认领后, 转派请求应被拒绝 (holder 不被覆盖)."""
        bus = AgentBus()
        auth = AuthCenter(bus, collect_window=0.05)
        await auth.listen()

        # tangseng 先竞价认领
        await bus.publish(AgentMessage(
            sender="tangseng", topic=Topic.TASK_CLAIM,
            payload={"task_id": "t6"},
        ))
        await asyncio.sleep(0.15)
        assert auth.get_holder("t6") == "tangseng"

        # shaheshang 再转派 → 应被拒, holder 不变, bajie 不获授权
        bajie_grants = []
        bus.subscribe("bajie", Topic.TASK_GRANT, lambda m: bajie_grants.append(m))
        await bus.publish(AgentMessage(
            sender="shaheshang", topic=Topic.TASK_TRANSFER,
            payload={"task_id": "t6", "from": "shaheshang", "to": "bajie",
                     "task": {"id": "t6", "description": "x"}},
        ))
        await asyncio.sleep(0.05)
        assert auth.get_holder("t6") == "tangseng"
        assert len(bajie_grants) == 0

        await auth.stop()
        await bus.close()

    async def test_transfer_cancels_queued_bid(self):
        """转派授权后, 该任务上排队的竞价不得再顶掉转派 holder (互斥)."""
        bus = AgentBus()
        auth = AuthCenter(bus, collect_window=0.1)  # 窗口稍长, 便于插入转派
        await auth.listen()

        grants, denials = [], []
        # GRANT 是广播, 单个 observer 即可捕获全部 (避免多订阅者重复计数)
        bus.subscribe("observer", Topic.TASK_GRANT, lambda m: grants.append(m))
        bus.subscribe("tangseng", Topic.TASK_DENY, lambda m: denials.append(m))

        # 1. tangseng 先发 CLAIM (进入收集窗口)
        await bus.publish(AgentMessage(
            sender="tangseng", topic=Topic.TASK_CLAIM,
            payload={"task_id": "t8", "load": 0, "capability": 0.9},
        ))
        # 2. 窗口未关闭时, shaheshang 转派给 bajie
        await bus.publish(AgentMessage(
            sender="shaheshang", topic=Topic.TASK_TRANSFER,
            payload={"task_id": "t8", "from": "shaheshang", "to": "bajie",
                     "task": {"id": "t8", "description": "x"}},
        ))
        await asyncio.sleep(0.2)  # 等原仲裁窗口关闭

        # holder 必须是 bajie (转派优先), tangseng 不得被授权, 且应收到 DENY
        assert auth.get_holder("t8") == "bajie"
        assert len([g for g in grants if g.payload.get("holder") == "bajie"]) == 1
        assert len([g for g in grants if g.payload.get("holder") == "tangseng"]) == 0
        assert len(denials) == 1

        await auth.stop()
        await bus.close()


# ======================================================================
# P2P Agent Tests
# ======================================================================

class TestP2PAgent:
    def test_agent_creation(self):
        from xiYouAgents.p2p.agent import P2PAgent

        agent = P2PAgent(
            name="test_agent",
            model=EchoModelProvider(),
            profile=ROLE_PROFILES["wukong"],
        )
        assert agent.name == "test_agent"
        assert agent.profile.role == "wukong"
        assert agent.current_load == 0.0
        assert agent.load_table is not None
        # auth can be None when not connected to a bus
        assert agent.auth is None

    async def test_heartbeat(self):
        from xiYouAgents.p2p.agent import P2PAgent
        bus = AgentBus()

        agent = P2PAgent(
            name="test_agent",
            model=EchoModelProvider(),
            profile=ROLE_PROFILES["wukong"],
            bus=bus,
        )

        heartbeats = []
        bus.subscribe("collector", Topic.HEARTBEAT,
                      lambda m: heartbeats.append(m))

        await agent.start_heartbeat()
        await asyncio.sleep(0.1)  # 等一个心跳周期
        await agent.stop()

        # 心跳在后台需要等 HEARTBEAT_INTERVAL=5s，测试中等不了那么久
        # 至少验证方法不报错
        assert True  # 不抛异常

    async def test_direct_execution(self):
        """测试 @指定 直接执行."""
        from xiYouAgents.p2p.agent import P2PAgent
        bus = AgentBus()

        agent = P2PAgent(
            name="worker",
            model=StubModelProvider(responses=[
                ModelResponse(content="任务完成", finish_reason="stop"),
            ]),
            profile=AgentProfile(role="worker", capability_tags=["execute"]),
            bus=bus,
        )

        await agent.listen([Topic.TASK_NEW])

        # 发送 @指定 消息
        task = new_task_message("执行测试任务", task_type="execute",
                                recipient="worker")
        await bus.publish(AgentMessage(
            sender="system", topic=Topic.TASK_NEW,
            payload=task,
        ))

        # 等 agent 处理
        await asyncio.sleep(0.2)

        # state 中应有输出
        assert agent.state.step_count > 0
        await agent.close()
        await bus.close()

    async def test_transfer_grant_execution(self):
        """转派授权 (GRANT 带 task 且无 _active_claiming) → 接收方直接执行."""
        from xiYouAgents.p2p.agent import P2PAgent
        bus = AgentBus()
        auth = AuthCenter(bus)

        agent = P2PAgent(
            name="worker",
            model=StubModelProvider(responses=[
                ModelResponse(content="转派任务完成", finish_reason="stop"),
            ]),
            profile=AgentProfile(role="worker", capability_tags=["execute"]),
            bus=bus, auth_center=auth,
        )
        await agent.listen([Topic.TASK_GRANT])

        done = []
        bus.subscribe("observer", Topic.TASK_DONE, lambda m: done.append(m))

        # 模拟 AuthCenter 的转派授权 GRANT (holder=worker, 带 task)
        await bus.publish(AgentMessage(
            sender="auth_center", topic=Topic.TASK_GRANT,
            payload={"task_id": "t7", "holder": "worker",
                     "task": {"id": "t7", "description": "转派的任务"}},
        ))
        await asyncio.sleep(0.3)

        assert agent.state.step_count > 0, "转派授权应触发执行"
        assert len(done) == 1
        assert done[0].payload.get("agent") == "worker"
        await agent.close()
        await bus.close()

    async def test_no_duplicate_execution(self):
        """同一 task_id 不会被重复执行 (转派/竞价/接盘任何路径)."""
        from xiYouAgents.p2p.agent import P2PAgent
        bus = AgentBus()
        agent = P2PAgent(
            name="worker",
            model=StubModelProvider(responses=[
                ModelResponse(content="结果", finish_reason="stop"),
            ]),
            profile=AgentProfile(role="worker", capability_tags=["execute"]),
            bus=bus,
        )
        r1 = await agent._execute("dup1", "任务")
        r2 = await agent._execute("dup1", "任务")  # 同一 task_id 再次
        assert r1 != "", "第一次应正常执行"
        assert r2 == "", "第二次应被防重复守卫跳过"
        assert agent._task_count == 1, "只应执行一次"
        await agent.close()
        await bus.close()


# ======================================================================
# P2P XiYouTeam Tests
# ======================================================================

class TestP2PXiYouTeam:
    async def test_team_creation(self):
        from apps.xiyou_team_p2p import P2PXiYouTeam, P2PXiYouTeamConfig

        config = P2PXiYouTeamConfig(
            wukong_model=EchoModelProvider(),
            bajie_model=EchoModelProvider(),
            tangseng_model=EchoModelProvider(),
            shaheshang_model=EchoModelProvider(),
            debate_rounds=1,
        )
        team = P2PXiYouTeam(config)

        assert team.wukong.name == "wukong"
        assert team.bajie.name == "bajie"
        assert team.tangseng.name == "tangseng"
        assert team.shaheshang.name == "shaheshang"
        await team.close()

    async def test_willingness_fallback(self):
        """意愿评估解析失败应默认 0.1 (低意愿+低增益)."""
        from xiYouAgents.p2p.agent import P2PAgent, WillingnessResult
        bus = AgentBus()
        auth = AuthCenter(bus)
        shs = P2PAgent(
            name="shaheshang",
            model=StubModelProvider(responses=[
                ModelResponse(content="not json", finish_reason="stop"),
            ]),
            profile=ROLE_PROFILES["shaheshang"],
            bus=bus, auth_center=auth,
        )
        result = await shs.assess_willingness("设计认证系统")
        assert isinstance(result, WillingnessResult)
        assert 0.0 < result.willingness <= 1.0, f"willingness={result.willingness}"
        assert 0.0 < result.novelty_gain <= 1.0, f"novelty_gain={result.novelty_gain}"
        await bus.close()

    async def test_willingness_parsed(self):
        """意愿评估正常解析应返回 WillingnessResult."""
        from xiYouAgents.p2p.agent import P2PAgent, WillingnessResult
        import json
        bus = AgentBus()
        auth = AuthCenter(bus)
        wk = P2PAgent(
            name="wukong",
            model=StubModelProvider(responses=[
                ModelResponse(
                    content=json.dumps({"willingness": 0.9, "reason": "需要分析需求"}),
                    finish_reason="stop",
                ),
            ]),
            profile=ROLE_PROFILES["wukong"],
            bus=bus, auth_center=auth,
        )
        result = await wk.assess_willingness("设计认证系统")
        assert isinstance(result, WillingnessResult)
        assert 0.05 <= result.willingness <= 1.0, f"willingness={result.willingness}"
        assert result.willingness == 0.9, f"expected 0.9, got {result.willingness}"
        # 旧格式 JSON 无 novelty_gain → 默认 0.5 钳制后仍为 0.5
        assert result.novelty_gain == 0.5, f"novelty_gain default should be 0.5, got {result.novelty_gain}"
        await bus.close()

    async def test_willingness_full_fields(self):
        """意愿评估包含 novelty_gain 字段."""
        from xiYouAgents.p2p.agent import P2PAgent, WillingnessResult
        import json
        bus = AgentBus()
        auth = AuthCenter(bus)
        wk = P2PAgent(
            name="wukong",
            model=StubModelProvider(responses=[
                ModelResponse(
                    content=json.dumps({
                        "willingness": 0.3,
                        "novelty_gain": 0.15,
                        "reason": "话题已充分讨论",
                    }),
                    finish_reason="stop",
                ),
            ]),
            profile=ROLE_PROFILES["wukong"],
            bus=bus, auth_center=auth,
        )
        result = await wk.assess_willingness("已经讨论完了")
        assert isinstance(result, WillingnessResult)
        assert result.willingness == 0.3
        assert result.novelty_gain == 0.15
        assert "话题已充分讨论" in result.reason
        await bus.close()

    async def test_directed_mention(self):
        """首行 @八戒 → bajie 被定向执行."""
        from apps.xiyou_team_p2p import P2PXiYouTeam, P2PXiYouTeamConfig
        config = P2PXiYouTeamConfig(
            wukong_model=StubModelProvider(responses=[
                ModelResponse(content="方案", finish_reason="stop"),
            ]),
            bajie_model=StubModelProvider(responses=[
                ModelResponse(content="质疑", finish_reason="stop"),
            ]),
            tangseng_model=StubModelProvider(responses=[
                ModelResponse(content="裁决", finish_reason="stop"),
            ]),
            shaheshang_model=StubModelProvider(responses=[
                ModelResponse(content="执行", finish_reason="stop"),
            ]),
            llm_gate=False, max_turns=2,
            memory_db_path="./test_p2p_directed.db",
        )
        team = P2PXiYouTeam(config)
        events = []
        async for evt in team.stream("@八戒 猴哥说的对吗"):
            events.append(evt)
        bajie_tokens = [e for e in events
                         if e.get("agent") == "bajie" and e.get("event") == "token"]
        assert len(bajie_tokens) > 0, "@mention should direct to bajie"
        await team.close()
        import os
        try: os.remove("./test_p2p_directed.db")
        except Exception: pass

    async def test_broadcast_basic_flow(self):
        """测试开放对话 + AuthCenter 协作."""
        from apps.xiyou_team_p2p import P2PXiYouTeam, P2PXiYouTeamConfig

        import json as _json
        _w = lambda score, reason: ModelResponse(
            content=_json.dumps({"willingness": score, "reason": reason}),
            finish_reason="stop",
        )

        config = P2PXiYouTeamConfig(
            wukong_model=StubModelProvider(responses=[
                _w(0.9, "需要规划方案"),           # Turn 1: willingness
                ModelResponse(content="方案", finish_reason="stop"),
                _w(0.2, "只需跟进"),               # Turn 2: willingness
                ModelResponse(content="反驳", finish_reason="stop"),
                _w(0.8, "拆解任务"),               # Turn 3: willingness
                ModelResponse(content="拆解", finish_reason="stop"),
            ]),
            bajie_model=StubModelProvider(responses=[
                _w(0.1, "暂无方案可质疑"),          # Turn 1: willingness
                _w(0.1, "无需质疑"),               # Turn 2: willingness
                _w(0.9, "需要质疑"),               # Turn 3: willingness
                ModelResponse(content="质疑", finish_reason="stop"),
            ]),
            tangseng_model=StubModelProvider(responses=[
                _w(0.1, "无需裁决"),               # Turn 1: willingness
                _w(0.9, "需要裁决"),               # Turn 2: willingness
                ModelResponse(content="裁决", finish_reason="stop"),
                _w(0.1, "已裁决完毕"),              # Turn 3: willingness
            ]),
            shaheshang_model=StubModelProvider(responses=[
                _w(0.1, "等待指派"),               # Turn 1: willingness
                _w(0.1, "等待指派"),               # Turn 2: willingness
                _w(0.9, "需要执行"),               # Turn 3: willingness
                ModelResponse(content="执行", finish_reason="stop"),
            ]),
            debate_rounds=1,
            llm_gate=False,
            max_turns=3,
            memory_db_path="./test_p2p_broadcast.db",
        )
        team = P2PXiYouTeam(config)
        assert team._auth is not None
        assert len(team._agents) == 4

        # 启动并跑一个完整 flow (广播模式)
        events = []
        async for evt in team.stream("test task"):
            events.append(evt)

        # 验证有 token 输出
        tokens = [e for e in events if e.get("event") == "token"]
        assert len(tokens) > 0, f"No token events, got {len(events)} events"

        # 验证有完成事件
        complete = [e for e in events if e.get("event") == "complete"]
        assert len(complete) == 1

        await team.close()
        import os
        try:
            os.remove("./test_p2p_broadcast.db")
        except Exception:
            pass
