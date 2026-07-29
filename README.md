<p align="center">
  <h1 align="center">🐵 xiYouAgents</h1>
  <p align="center"><strong>西游团队 · 多智能体协作框架</strong></p>
  <p align="center">
    <img src="https://img.shields.io/badge/python-3.10+-blue" alt="Python">
    <img src="https://img.shields.io/badge/pydantic-2.0+-green" alt="Pydantic">
    <img src="https://img.shields.io/badge/tests-137_passing-brightgreen" alt="Tests">
    <img src="https://img.shields.io/badge/license-MIT-yellow" alt="License">
  </p>
</p>

---

xiYouAgents 是一个从零构建的 Python 多智能体协作框架。核心设计理念：**组合优于继承** — 模型、工具、记忆全部通过构造函数注入，可插拔、可测试、可扩展。

以《西游记》四师徒为原型，内置 **孙悟空(规划师)**、**猪八戒(挑战者)**、**唐僧(决策者)**、**沙和尚(执行者)** 四个角色，支持 **中心化编排** 和 **P2P 去中心化竞价** 两种协作模式，配备 PySide6 桌面 GUI。

```bash
pip install pydantic>=2.0
# 可选: pyside6 openai python-dotenv httpx
```

---

## 架构总览

```
┌─────────────────────────────────────────────────────┐
│                    Application Layer                 │
│  XiYouTeam (中心化)  │  P2PXiYouTeam (去中心化)      │
│  XiYouGUI (PySide6)  │  SessionManager (会话持久化)  │
├─────────────────────────────────────────────────────┤
│                  P2P Protocol Layer                  │
│  AuthCenter (鉴权)  │  TaskClaiming (认领协议)       │
│  LoadTable (心跳)   │  DynamicThreshold (动态阈值)   │
│  SilenceDetection   │  Rebid (接盘模式)              │
├─────────────────────────────────────────────────────┤
│                    Agent Layer                       │
│  BaseAgent → SimpleAgent → P2PAgent                 │
│  Think-Act-Observe · 持久状态 · 滑动窗口(40/20)     │
│  LLM Willingness Gate · 发言冷却 · 旁观重评         │
├─────────────────────────────────────────────────────┤
│     Model 层    │  Tool 层   │  Memory 层  │  Bus 层  │
│  DeepSeek/Stub  │ Pydantic   │ SQLite+FTS5 │ pub/sub  │
└─────────────────────────────────────────────────────┘
```

---

## 快速开始

### 1. 配置环境

```bash
git clone https://github.com/Zhuweilong123/xiYouAgents.git
cd xiYouAgents

# 复制 .env 并填入你的 API Key
# 编辑 .env: DEEPSEEK_API_KEY=sk-xxxxx
```

### 2. 安装依赖

```bash
pip install -e ".[dev,gui]"
```

### 3. 跑起来

```bash
# 启动桌面 GUI (推荐)
python -m apps.xiyou_gui

# 或运行示例
python examples/basic_agent.py
python examples/sequential_workflow.py
python examples/debate_demo.py
python examples/hierarchical_demo.py
```

---

## 核心特性

### 🎭 四大角色

| 角色 | 模型 | 温度 | 职责 | 风格 |
|------|------|:----:|------|------|
| 🐵 **孙悟空** | v4-pro | 0.7 | 全局规划、方案拆解、辩论汇总 | 输出简洁有力 |
| 🐷 **猪八戒** | v4-pro | 1.1 | 找漏洞/风险/成本，犀利质疑 | 反问式挑战 |
| 🙏 **唐僧** | v4-pro | 0.5 | 公正裁决、拍板定案 | 语气平和态度明确 |
| 🧹 **沙和尚** | v4-flash | 0.3 | 落地执行、工具查询 | 只提供事实不做决策 |

**发散程度 (Temperature)** 决定每个角色的输出风格：

```
高发散 ←——————————————— 低发散

八戒 (1.1)    悟空 (0.7)    唐僧 (0.5)    沙僧 (0.3)
  🐷              🐵            🙏            🧹
"多角度质疑"   "兼顾逻辑创意"   "稳定裁决"   "严格按指令"
 高创造力       均衡派        一致性优先    精确执行
```

- **八戒 1.1** — 最高发散，多角度找漏洞，天马行空的质疑方式
- **悟空 0.7** — 适中发散，规划需要兼顾逻辑严谨与方案创意
- **唐僧 0.5** — 偏低，裁决者需要稳定一致的标准，不能摇摆
- **沙僧 0.3** — 最低，执行者严格按指令来，不添加主观发挥，数据查询精确

每个角色有独立的系统 Prompt、能力标签、负载阈值、退避策略、温度参数。

### 🔀 双模式协作

```python
# 中心化 — 编排器按序调度
from apps.xiyou_team import XiYouTeam, XiYouTeamConfig
team = XiYouTeam(config)
result = await team.run("设计一个用户认证系统")

# P2P 去中心化 — Agent 自主竞价发言
from apps.xiyou_team_p2p import P2PXiYouTeam, P2PXiYouTeamConfig
team = P2PXiYouTeam(P2PXiYouTeamConfig.from_env())
async for evt in team.stream("设计一个用户认证系统"):
    print(evt["content"], end="", flush=True)
```

### 🏓 P2P 竞价机制

```
广播 TASK_NEW
  → 每个 Agent 评估意愿 (LLM Gate, 0.05~1.0)
  → 能力标签匹配 → 加权退避 → CLAIM
  → AuthCenter 微窗口收集 (0.5s) → 三维评分仲裁
  → 胜者 GRANT → 逐 token 流式执行
  → 输家旁观，超时接盘 (liveness 保证)
```

**AuthCenter 评分公式**:

```
load_rate = current_load / dynamic_limit      (负载率, 越低越好)
score = (1 - load_rate) × capability × (0.3 + 0.7 × willingness)
                                              ↑ 意愿因子 [0.335, 1.0]
```

三维评分确保：负载低、能力匹配、**发言意愿强** 的 Agent 优先获得发言权。

- **@mention 定向**: `@悟空 你怎么看？` → 跳过竞价，直达指定角色
- **发言冷却**: 刚发言者下一轮自动跳过
- **动态阈值**: `DynamicLimit = max(BaseLimit, SystemAvgLoad × Factor)`，阈值随系统负载自适应
- **两级拒绝**: 超载 → Level 1 静默等待(8s) → Level 2 自动转派最低负载者
- **沉默检测**: 心跳 gossip 感知系统沉默 → 自动接盘
- **会话持久化**: 中断后可恢复继续对话

### ⏹️ 对话终止机制

双层判定，共享低增益计数器（连续 2 轮触发结束）：

| 触发源 | 条件 | 日志标记 |
|--------|------|----------|
| 低信息增益 | Gate Check 的 `max_novelty_gain < 0.3` | `max_novelty=0.xx<0.3` |
| 唐僧终止信号 | 唐僧输出含 "此事到此为止" / "都散了" 等闭幕语 | `唐僧终止信号` |

两种触发源**共享计数器**：唐僧说"结束"不计为立即终止，而是计为 1 轮低增益。若下一轮确有实质性新内容（高增益），计数器自动重置——在裁决者权威和深度讨论之间取得平衡。

```
唐僧 "都散了罢" → 低增益轮 1/2
  ├── 下一轮八戒提出关键漏洞 (max_novelty=0.80) → 计数器重置 ✅
  └── 下一轮纯拌嘴 (max_novelty=0.10) → 低增益轮 2/2 → 对话结束
```

### 🧠 Agent 核心

```python
from xiYouAgents import SimpleAgent, Task
from xiYouAgents.model import DeepSeekModelProvider
from xiYouAgents.tool import ToolRegistry, CalculatorTool

model = DeepSeekModelProvider(model_id="deepseek-v4-pro")
tools = ToolRegistry()
tools.register(CalculatorTool())

agent = SimpleAgent(
    name="math_bot",
    model=model,
    tools=tools,
    system_prompt="你是数学助手。用 calculator 工具计算。",
)

task = Task(description="计算 15×7+3")

# 逐 token 流式
async for evt in agent.run_streaming(task):
    if evt["type"] == "token":
        print(evt["content"], end="")

# 或步级观察
async for obs in agent.run(task):
    print(obs.content)
```

### 🔧 内置工具

| 工具 | 功能 |
|------|------|
| `calculator` | 安全数学表达式求值 (AST 白名单) |
| `web_search` | Bing 实时搜索 (国内 <1s，HTML 解析) |
| `get_weather` | 实时天气查询 (wttr.in + IP 自动定位) |
| `get_current_time` | 当前日期时间 (可指定时区) |

基于 Pydantic 自动生成 JSON Schema，一行注册，LLM 直接调用。

> **注意**: 沙僧是唯一配备工具的角色，其他三个角色（悟空/八戒/唐僧）纯推理不需要外部工具。
> 搜索工具优先使用 Bing HTML 解析（国内低延迟），解析失败时自动回退 ddgs 库。

### 🎛️ 编排模式

```python
# 流水线: planner → coder → reviewer
from xiYouAgents.orchestration import SequentialOrchestrator
orch = SequentialOrchestrator(agents, order=["planner", "coder", "reviewer"])

# 辩论: pro vs con, judge 裁决
from xiYouAgents.orchestration import DebateOrchestrator
orch = DebateOrchestrator(agents, debaters=["pro", "con"], judge="judge", rounds=3)

# 层级: Manager 拆解 → Workers 并行 → Manager 汇总
from xiYouAgents.orchestration import HierarchicalOrchestrator
orch = HierarchicalOrchestrator(agents, manager="planner", workers=["coder_a", "coder_b"])
```

### 🖥️ 桌面 GUI

<p align="center">
  <em>PySide6 聊天框风格 · 圆形彩色头像 · 流式打字效果</em>
</p>

- 聊天气泡 (角色彩色边框 + 头像)
- 中心化 / P2P 模式一键切换
- 多轮对话历史累积
- 新会话 / 历史会话恢复

```bash
python -m apps.xiyou_gui
```

### 💾 会话持久化

```python
# 自动存档 — 每轮结束存盘到 sessions/
# 恢复继续 — 传入 session_id 即可
async for evt in team.stream(
    "继续刚才的讨论...",
    resume_session="20250120_143000"
):
    ...
```

- 每轮对话自动存档（含 Agent 内部状态）
- GUI 历史会话浏览器：列表查看、双击恢复、删除管理
- 聊天气泡根据【角色名】标记正确恢复角色的颜色/头像

---

## 项目结构

```
xiYouAgents/
  xiYouAgents/
    types.py              # Pydantic 数据模型
    agent/base.py         # BaseAgent + SimpleAgent
    model/                # ModelProvider (DeepSeek/Stub/Echo)
    tool/                 # BaseTool + ToolRegistry + builtins + MCP
    bus/                  # AgentBus pub/sub
    context/              # SharedContext async-safe
    orchestration/        # Sequential / Debate / Hierarchical
    p2p/                  # P2P 去中心化协议全套
  apps/
    xiyou_config.py       # 角色配置层 (Prompt/阈值/工具/温度)
    xiyou_team.py         # 中心化编排器
    xiyou_team_p2p.py     # P2P 编排器
    xiyou_gui.py          # PySide6 桌面 GUI
    session_manager.py    # 会话持久化
    interaction_log.py    # 日志系统
  memory_system/          # SQLite+FTS5 记忆系统
  tests/                  # 137 用例
  examples/               # 演示脚本
```

---

## 测试

```bash
# 全量测试 (无需 API key, Stub 优先)
pytest tests/ -v           # 136 用例

# 按模块
pytest tests/test_agent.py -v
pytest tests/test_p2p.py -v
pytest tests/test_orchestration.py -v
```

---

## 依赖

| 依赖 | 用途 |
|------|------|
| `pydantic>=2.0` | 核心数据建模 + JSON Schema |
| `openai` | DeepSeek API 调用 (OpenAI SDK 兼容) |
| `PySide6>=6.5` | 桌面 GUI |
| `python-dotenv` | 环境变量加载 |
| `pytest`, `pytest-asyncio` | 测试框架 |
| `httpx` | MCP 协议 (可选) |

---

## License

MIT License — 详见 [LICENSE](LICENSE) 文件。

---

<p align="center">
  <sub>🧙 从零构建 · 组合优于继承 · 模型/工具/记忆全部可插拔</sub>
</p>
