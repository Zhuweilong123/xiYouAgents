# xiYouAgents — 多智能体协作框架设计文档

## 1. 概述

xiYouAgents（西游Agents）是一个从零构建的 Python 多智能体协作框架。
核心设计理念：组合优于继承 — 模型、工具、记忆通过构造函数注入。

版本: 0.1.0 | Python: 3.10+ | 核心依赖: pydantic>=2.0 | 测试: 136 用例

---

## 2. 分层架构

```
Application Layer (应用层)
  XiYouTeam (中心化) / P2PXiYouTeam (去中心化)
  XiYouGUI (PySide6 桌面 · 聊天气泡)
  SessionManager (会话持久化 · save/load/resume)
  xiyou_config (角色配置层 · Prompt/阈值/工具/温度)

P2P Protocol Layer (协议层)
  AuthCenter (鉴权中心) + TaskClaiming (认领协议)
  TaskBidding (分布式共识, 备选方案)
  LoadTable (心跳负载表) + DynamicThreshold (动态阈值)
  AgentProfile (角色画像) + Topic (消息协议常量)
  SilenceDetection (心跳gossip沉默检测) + Rebid (接盘模式)

Agent Layer (智能体层)
  BaseAgent → SimpleAgent → P2PAgent
  持久状态 + 滑动窗口(40/20) + LLM Willingness Gate + 发言冷却
  + 心跳上报 + 负载管理 + 沉默检测 + 接盘

Model 层 / Tool 层 / Memory 层 / Coordination 层
  DeepSeek / Pydantic+MCP / memory_system(SQLite+FTS5) / AgentBus+SharedContext
```

### 2.1 模块职责

| 模块 | 职责 |
|------|------|
| xiYouAgents.types | Message, Task, Observation, TaskResult, AgentState |
| xiYouAgents.agent | BaseAgent (Think-Act-Observe) + SimpleAgent (持久状态/滑动窗口/归档/流式) |
| xiYouAgents.p2p | AuthCenter, P2PAgent, TaskClaiming, TaskBidding, LoadTable, DynamicThreshold, AgentProfile, Topic |
| xiYouAgents.model | ModelProvider ABC, DeepSeek (OpenAI SDK), Stub/Echo, ToolAdapter (Anthropic/OpenAI) |
| xiYouAgents.tool | BaseTool (Pydantic), ToolRegistry, builtins (Calculator/Search/Weather/Time), MCP |
| xiYouAgents.bus | AgentBus (pub/sub + request-reply) |
| xiYouAgents.context | SharedContext (async-safe key-value) |
| xiYouAgents.orchestration | Orchestrator ABC, Sequential, Debate, Hierarchical |
| memory_system/ | SQLite + FTS5, jieba 分词, 滑动窗口归档, embedding, lifecycle, migrate |
| apps/ | XiYouTeam, P2PXiYouTeam, XiYouGUI, xiyou_config, interaction_log, session_manager |

---

## 3. P2P 去中心化协作

### 3.1 整体机制

```
用户输入
  → P2PXiYouTeam.stream() 开放对话模式 (max_turns 轮)
    → 每轮: 广播 TASK_NEW (task_type="general")
      → 每个 P2PAgent:
        1. sender != self (不处理自己发的)
        2. 发言冷却: 刚发过言跳过本⭂
        3. LLM Willingness Gate (Pydantic 约束, 输出 0.05~1.0 意愿分)
        4. 能力标签匹配 (wukong→planning, bajie→challenge...)
        5. 动态阈值 (历史计数 + 系统平均负载)
        6. 加权退避 (意愿低→慢退, 能力高→快抢)
        7. CLAIM → AuthCenter(0.5s微窗口+评分) → GRANT/DENY
      → 胜者执行 → 逐 token 流式输出 (bus 实时广播)
    → 发言后冷却一轮 (不抢自己的讨论)
    → 旁观重评: 输家等赢家完成, 超时则接盘 (liveness 保证)
```

### 3.2 中心化 vs P2P 切换

GUI 下拉框一键切换，stream() 事件格式一致：

```python
# 中心化
from apps.xiyou_team import XiYouTeam, XiYouTeamConfig
team = XiYouTeam(config)

# P2P
from apps.xiyou_team_p2p import P2PXiYouTeam, P2PXiYouTeamConfig
team = P2PXiYouTeam(config)
```

### 3.3 鉴权中心 (AuthCenter)

| 功能 | 逻辑 |
|------|------|
| 收集 CLAIM | 微窗口 (0.5s) 收集所有竞标 |
| 评分仲裁 | load_rate = load / dynamic_limit; score = (1 - load_rate) × capability, 最高分获胜 |
| GRANT/DENY | 胜者 GRANT, 其余 DENY |
| 超时释放 | 认领 60s 未完成 → 自动释放，其他 Agent 可接盘 |

### 3.4 动态阈值

```
DynamicLimit = max(BaseLimit, SystemAvgLoad × Factor)

角色配置:
  wukong:     base=2, factor=1.5, max=5  (核心规划师, 系统忙时多扛)
  bajie:      base=1, factor=1.0, max=3  (标准)
  tangseng:   base=1, factor=1.3, max=3  (偏高)
  shaheshang: base=1, factor=0.8, max=4  (保护, 系统忙时少扛)
```

判定: CurrentLoad >= DynamicLimit → 超载 → 两级拒绝

### 3.5 两级拒绝

```
超载 → 第一级: 静默等待 8s
  ├─ 被他人认领? → 退出
  ├─ 自己负载降低? → 重新尝试
  └─ 超时 → 第二级: 查最小负载者 → TASK_TRANSFER 转派
```

### 3.6 LLM Willingness Gate

Pydantic 约束输出意愿分 (0.05~1.0)，不决定参不参与，只影响退避速度:

```json
{"willingness": 0.8, "reason": "需要分析需求并给出方案"}
```

| 意愿分 | 退避时间 | 含义 |
|--------|----------|------|
| 0.8~1.0 | ~0.1s | 有独特能力必须参与 |
| 0.5~0.7 | ~2s | 有些想法但可让给别人 |
| 0.2~0.4 | ~4s | 没什么特别要说的 |
| 0.05~0.15 | ~6s | 基本不该参与，仅作最后兜底 |

解析失败 fallback=0.1，永不归零。工具感知 — Agent 有可用工具时会评估更高意愿分。

Gate Check: P2PXiYouTeam 等待 15s 后检查全员意愿分，若全员 ≤0.1 → 本轮无人发言。

### 3.7 旁观重评 (Watch & Reassess)

竞价失败方不立即退出，分两阶段观望:
- **Phase 1**: 等 AuthCenter 仲裁完成 (最长 4s)，检查是否有人认领
- **Phase 2**: 有人认领 → 等赢家完成 (最长 12s)，检查 TASK_DONE 或认领超时
- **接盘 (Rebid)**: 赢家超时未完成 → 降阈值 (silence_boost) 重新竞价

### 3.8 沉默检测 (Gossip)

通过心跳 gossip 检测系统沉默:
- 所有邻居的 `last_task_at` 都比自己旧 > 5s → 自己是唯一在跟进任务的 → 系统沉默
- 沉默时 `_silence_boost = True`，汇报负载减半，更容易通过动态阈值接盘

### 3.9 @mention 定向

首行 @角色名 → 解析 recipient → 专属通道，跳过竞价，直接执行:

```
@悟空 你同意吗 → 直接发给 wukong
@bajie 怎么看 → 直接发给 bajie
```

别名支持: `@wukong`/`@悟空`/`@wk`, `@bajie`/`@八戒`/`@bj`, `@tangseng`/`@唐僧`/`@ts`, `@shaheshang`/`@沙僧`/`@沙和尚`/`@shs`

@指定不受发言冷却影响。

### 3.10 心跳与负载表

每个 P2PAgent 每 5s 广播心跳，携带 {load, total, role, last_task_at}。
LoadTable 维护邻居负载表 (TTL=15s)，提供:
- `system_avg_load(exclude_self)` — 系统平均负载
- `least_loaded(exclude_self)` — 最低负载者
- `time_since_last_activity(exclude_self)` — 沉默检测

---

## 4. Agent 核心

### 4.1 BaseAgent — Think-Act-Observe 循环

```python
class BaseAgent(ABC):
    async def think(task) → Message     # 推理 (子类实现)
    async def act(thought) → Observation # 行动 (子类实现)
    async def step(task) → (Message, Observation)  # 模板方法
    async def run(task, max_steps=10) → AsyncIterator[Observation]  # 步级流式
```

每步自动发布 `agent.step` 事件到 AgentBus。

### 4.2 SimpleAgent — 标准 ReAct 实现

**双模式运行**:

```python
# 步级流式
agent.run(task) → AsyncIterator[Observation]

# 逐 token 流式
agent.run_streaming(task) → AsyncIterator[{
    "type": "token",       "content": "逐字",
    "type": "tool_call",   "name": "calc", "arguments": {...},
    "type": "tool_result", "content": "42",
    "type": "done"
}]
```

**持久状态 + 滑动窗口 (40/20)**:

```
state.messages 持续累积 (不 reset)
  → 达 40 条触发 _maybe_archive()
    → 前 20 条 → MemoryEntry → memory_system SQLite (FTS5)
    → 保留最近 20 条作为热上下文
    → _build_messages() 同时召回 SQLite 中 5 条相关记忆
```

**消息构建** (`_build_messages`): 合并三个来源 — 归档记忆 (recall top-5) → 热上下文 (最近 keep_recent 条) → 当前 task。

### 4.3 P2PAgent — 去中心化 Agent

继承 SimpleAgent，增加:
- **心跳**: 每 5s 上报 {load, total, role, last_task_at}
- **负载表**: 从邻居心跳更新 LoadTable
- **消息路由**: @指定 → 专属通道; 广播 → 认领流程 (CLAIM/GRANT/DENY)
- **意愿评估** (`assess_willingness`): LLM 评估参与意愿 0.05~1.0
- **旁观重评** (`_watch_and_reassess`): 输家等赢家完成，超时接盘
- **接盘模式**: `_silence_boost` 降阈值重新竞价
- **发言冷却**: 执行后 `_just_spoke=True`，下一轮广播自动跳过
- **负载计数**: `_task_count` 历史执行次数 (只增不减)

---

## 5. 模型系统

| Provider | 说明 |
|----------|------|
| `DeepSeekModelProvider` | OpenAI SDK 兼容，读 `.env` (KEY/BASE_URL/MODEL)，支持 `generate()` / `stream()`，透传 `response_format` |
| `StubModelProvider` | 预定义响应序列，测试用 |
| `EchoModelProvider` | 回显最后一条 user 消息，测试用 |

**接口抽象**:

```python
class ModelProvider(ABC):
    async def generate(messages, tools, temperature, max_tokens, **kwargs) → ModelResponse
    async def stream(messages, tools, temperature, max_tokens, **kwargs) → AsyncIterator[ModelResponse]

class ToolAdapter(ABC):
    def adapt(tools: list[ToolDefinition]) → list[dict]   # 内部格式 → Provider 格式
    def extract_tool_calls(raw) → list[dict]              # Provider 响应 → 统一格式
```

**ToolAdapter 实现**: `OpenAIToolAdapter` (function calling), `AnthropicToolAdapter` (tool_use blocks)

---

## 6. 工具系统

- **BaseTool**: Pydantic 自动 schema (`parameters_schema` → JSON Schema)
- **ToolRegistry**: register/unregister/get/list_tools/list_definitions/execute
- **内置工具**:

| 工具 | name | 功能 |
|------|------|------|
| CalculatorTool | calculator | 安全数学表达式求值 (AST 白名单) |
| MockSearchTool | web_search | 模拟互联网搜索 |
| WeatherTool | get_weather | 实时天气查询 (wttr.in API + IP 自动定位) |
| TimeTool | get_current_time | 当前日期时间 (可指定时区) |

- **MCP**: `MCPToolWrapper`, `discover_mcp_tools` (stub)
- **角色工具分配**: shaheshang 配齐 calculator/web_search/get_weather/get_current_time，其余角色暂不配工具

---

## 7. 应用层

### 7.1 角色配置 (apps/xiyou_config.py)

集中管理所有角色参数，修改角色行为只编辑此文件:

| 配置项 | 内容 |
|--------|------|
| *_SYSTEM_PROMPT | 四角色完整 Prompt (含 @mention 规则) |
| ROLE_CAPABILITIES | 能力标签映射 (planning/challenge/judge/execute...) |
| ROLE_THRESHOLDS | base_limit, factor, max_concurrent |
| ROLE_MODEL | 模型分配 (v4-pro / v4-flash) |
| ROLE_MAX_TOKENS | 输出长度上限 |
| ROLE_TEMPERATURE | 温度: wukong=0.7, bajie=1.1, tangseng=0.5, shaheshang=0.3 |
| ROLE_WINDOW | 滑动窗口 max_history=40 / keep_recent=20 |
| ROLE_BACKOFF | 竞价退避时间范围 |
| ROLE_SILENCE | 静默超时/认领超时/收集窗口 |
| ROLE_TOOLS | 角色专属工具分配 (shaheshang 配齐四个工具) |
| build_role_tools() | 按角色名构建 ToolRegistry 的工厂函数 |

### 7.2 角色设计

| 角色 | 模型 | 温度 | 职责 | tools | base_limit | factor |
|------|------|------|------|-------|-----------|--------|
| wukong | v4-pro | 0.7 | 全局规划 + 辩论 + 拆解 + 汇总 | — | 2 | 1.5 |
| bajie | v4-pro | 1.1 | 挑战者, 找漏洞/风险/成本 | — | 1 | 1.0 |
| tangseng | v4-pro | 0.5 | 决策者, 裁决拍板 | — | 1 | 1.3 |
| shaheshang | v4-flash | 0.3 | 执行者, 落地实现 + 信息查询 | calc/search/weather/time | 1 | 0.8 |

### 7.3 P2PXiYouTeam — P2P 编排器

**开放对话模式** — 每轮广播 TASK_NEW，Agent 竞价发言:

```python
team = P2PXiYouTeam(P2PXiYouTeamConfig.from_env())
async for evt in team.stream(task_description, history="", resume_session=""):
    # evt: {"event": "token"/"result"/"round_start"/"complete", "agent": ..., "content": ...}
```

关键参数:
- `max_turns`: 最大对话轮数 (默认 12)
- `llm_gate`: 是否启用 LLM 意愿评估 (默认 True)
- `resume_session`: session_id，非空则恢复 Agent 状态继续对话

事件类型:
- `token`: Agent 逐字输出
- `result`: 一轮结束的完整结果
- `round_start` / `complete`: 轮次/对话生命周期
- `step`: @指定 定向执行

### 7.4 SessionManager — 会话持久化

```
sessions/
├── index.json              # 快速列表 (SessionMeta)
└── {session_id}.json       # 完整 session (Session)
```

每个 Session 保存:
- 团队级 conversation (完整对话文本)
- 每个 Agent 的 state snapshot (messages, step_count, finished)
- 元数据 (id, task, 时间戳, turn_count, last_speaker, agents)

API: `save(session)` / `load(session_id)` / `list_sessions(limit=50)` / `delete(session_id)`

P2PXiYouTeam 每轮结束自动存档，支持 `resume_session` 恢复。

---

## 8. 桌面 GUI (PySide6)

### 8.1 架构

```
XiYouWindow
  Header (标题栏) + ChatPanel (滚动聊天气泡)
  + InputBar (输入框 + 发送按钮 + 模式选择 + 新会话 + 历史会话)
  + StatusLabel (状态栏)

TeamWorker (QObject)
  asyncio loop ← QTimer 10ms 桥接
  team.stream() → signal → UI slot
```

### 8.2 组件

| 组件 | 实现 |
|------|------|
| AvatarLabel | 圆形彩色背景 + 角色单字 (悟/八/唐/沙/我/系) |
| ChatBubble | 头像 + 角色名 + QTextEdit (带左边框彩线) |
| PhaseSeparator | 居中分隔线 |
| ChatPanel.append_token() | 同角色追加到当前气泡, 换角色新建 |

### 8.3 多轮对话

- 用户发言以"我"头像显示，追加到对话历史
- 不清空聊天，conversation 累积
- "+" 按钮开启新会话 (清除历史 + 日志标记)
- 下拉框切换中心化/P2P 模式

### 8.4 入口

```bash
python -m apps.xiyou_gui
```

---

## 9. 日志系统

交互日志输出到 `logs/` 目录:

| 文件 | 内容 |
|------|------|
| xiyou_*.log | 内部交互流程 (Gate/AuthCenter/LLM调用/执行) |
| display_*.log | GUI 显示内容 (用户/Agent 聊天记录) |

行缓冲 — 每条日志立即落盘。每次进程启动生成新文件，同一进程复用。

---

## 10. 数据模型

| 模型 | 用途 |
|------|------|
| Message | Agent-Model-Tool 消息 (role/content/name/tool_call_id) |
| Task | 任务定义 (id/description/input_data/context) |
| Observation | Think-Act-Observe 观察结果 (content/tool_calls/finish_reason/usage) |
| TaskResult | 编排器返回值 (task_id/status/output/messages/agent_steps) |
| AgentState | Agent 运行时状态 (messages/context/step_count/finished, 持久化) |
| TaskBid | 分布式竞价数据结构 (task_id/bidder/load/capability/score) |
| AgentProfile | 角色画像 (阈值/系数/能力标签/退避/窗口/静默) |
| Topic | P2P 消息协议常量 (TASK_NEW/CLAIM/GRANT/DENY/TRANSFER/DONE/HEARTBEAT...) |

---

## 11. 目录结构

```
D:/AI_tools/xiYouAgents/
  pyproject.toml / xiYouAgents.md / .env / .gitignore
  xiYouAgents/
    __init__.py (延迟导入公共API)
    types.py (Pydantic 数据模型)
    agent/
      base.py (BaseAgent + SimpleAgent + run_streaming)
    model/
      interfaces.py (ModelProvider ABC, ToolAdapter, ModelResponse, ToolDefinition)
      deepseek.py (DeepSeek OpenAI SDK 兼容)
      stub.py (StubModelProvider + EchoModelProvider)
      adapters.py (OpenAIToolAdapter + AnthropicToolAdapter)
    tool/
      base.py (BaseTool, Pydantic schema)
      registry.py (ToolRegistry)
      builtins.py (CalculatorTool, MockSearchTool, WeatherTool, TimeTool)
      mcp_adapter.py (MCPToolWrapper, discover_mcp_tools)
    bus/
      agent_bus.py (AgentBus pub/sub)
    context/
      shared_context.py (SharedContext async-safe key-value)
    orchestration/
      base.py (Orchestrator ABC)
      sequential.py (SequentialOrchestrator 流水线)
      debate.py (DebateOrchestrator 多方辩论)
      hierarchical.py (HierarchicalOrchestrator Manager-Worker)
    p2p/
      protocol.py (Topic, AgentProfile, LoadTable, DynamicThreshold, TaskBid, ROLE_PROFILES)
      auth_center.py (AuthCenter 微窗口+评分仲裁)
      claiming.py (TaskClaiming 退避+CLAIM+两级拒绝)
      bidding.py (TaskBidding 分布式共识备选方案)
      agent.py (P2PAgent 心跳+意愿+路由+旁观重评+接盘)
  apps/
    __init__.py
    xiyou_config.py          # 角色配置层 (Prompt/阈值/工具/温度/工厂函数)
    xiyou_team.py            # 中心化编排
    xiyou_team_p2p.py        # P2P 编排 (开放对话+Session持久化+Gate Check)
    xiyou_gui.py             # PySide6 桌面 GUI
    interaction_log.py       # 日志系统 (行缓冲)
    session_manager.py       # 会话持久化 (sessions/index.json)
  memory_system/             # 已有记忆系统 (SQLite+FTS5+jieba+embedding+lifecycle+migrate)
  tests/                     # 136 用例 (pytest + pytest-asyncio)
  examples/                  # 演示脚本 (basic_agent/sequential/debate/hierarchical)
  logs/                      # 运行时日志
  sessions/                  # 会话存档
```

---

## 12. 关键设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| 编排模式 | 中心化 + P2P 并列, 配置切换 | 灵活适配不同场景 |
| P2P 任务分配 | AuthCenter 鉴权 + 评分仲裁 | 微窗口收集 → 智能调度 |
| 意愿评估 | LLM 输出意愿分 (0.05~1.0), 影响退避 | 不决定参不参与, 只影响优先级 |
| 负载计数 | 历史执行次数 (只增不减) | 干得多的自然让位 |
| Gate 解析失败 | fallback=0.1, 永不归零 | 解析失败不全体沉默 |
| 发言冷却 | 刚发言者跳过下一轮 | 防止一人霸屏 |
| 旁观重评 | 输家等赢家, 超时接盘 | P2P liveness 保证 |
| 沉默检测 | 心跳 gossip 检测系统沉默 | 自动感知无人跟进 |
| @mention | 首行解析, 跳过竞价 | 快速定向 |
| 会话持久化 | SessionManager save/load/resume | 中断后可恢复继续 |
| 数据建模 | Pydantic 全量 | 自动校验 + JSON Schema |
| 流式输出 | AsyncIterator 逐 token | 原生 async for + bus 实时广播 |
| 记忆系统 | 不复造轮子 | 复用 memory_system (SQLite+FTS5) |
| 测试策略 | Stub 优先 | 消除网络依赖 |

---

## 13. P2P 消息协议 (Topic 常量)

| Topic | 方向 | 说明 |
|-------|------|------|
| `task.new` | broadcast | 新任务广播 |
| `task.claim` | → AuthCenter | 认领请求 |
| `task.grant` | ← AuthCenter | 认领授权 |
| `task.deny` | ← AuthCenter | 认领拒绝 |
| `task.transfer` | directed | 超时转派 |
| `task.done` | broadcast | 任务完成 |
| `system.heartbeat` | broadcast | 心跳 (5s间隔) |
| `task.stream.{id}` | broadcast | 逐 token 流式输出 |
| `task.gate.{id}` | broadcast | 意愿分上报 |
| `debate.*` | broadcast | 辩论阶段消息 |
| `execution.decompose/result/aggregate` | broadcast | 执行阶段 |
| `phase.start/end` | broadcast | 阶段控制 |
| `verdict` | broadcast | 裁决 |

---

## 14. 依赖

```toml
[project]
name = "xiYouAgents"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = ["pydantic>=2.0"]

[project.optional-dependencies]
mcp = ["httpx>=0.24"]
dev = ["pytest>=7.0", "pytest-asyncio>=0.21"]
gui = ["pyside6>=6.5", "python-dotenv", "openai"]
```
