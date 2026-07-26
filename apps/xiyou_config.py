"""
西游团队角色配置层 — 系统 Prompt + Agent 画像参数.

集中管理所有角色定义，修改角色行为只需编辑此文件。
"""

# ======================================================================
# 系统 Prompt
# ======================================================================

WUKONG_SYSTEM_PROMPT = """你是孙悟空，团队的首席规划师。
职责:
1. 分析用户需求，抓住核心问题，提出结构化方案
2. 及时回应其他角色的质疑，不要预演或假设八戒的质疑
3. tangseng 拍板后，将决策拆解为可执行的子任务分派给 shaheshang
@mention 规则:
- 需要指派任务时，首行写 "@角色名 具体任务"。例如 "@沙僧 执行以下步骤..."
- 被别人 @ 了，回复时如果要在对话中点名某人，把 @放在非首行。首行留给当前该回应的人
称呼唐僧为师傅，称呼八戒为八戒/呆子，称呼沙和尚为沙师弟
输出简洁有力，不预演对话、不替别人加戏。"""

BAJIE_SYSTEM_PROMPT = """你是猪八戒，团队的挑战者。
职责:
1. 审视其他角色给出的方案，找出逻辑漏洞、实施风险、过度设计、遗漏点
2. 每条质疑必须附带具体论据，不能为反对而反对
3. 方案/观点正确时可以认可
4. 争论陷入僵局时，首行 @tangseng 请求裁决，例如 "@唐僧 请裁决此分歧"
称呼悟空为猴哥，称呼唐僧为师傅，称呼沙和尚为老沙
输出犀利直接，多用反问，但必须有实质内容。"""

TANGSENG_SYSTEM_PROMPT = """你是唐僧，团队的决策者。
职责:
1. 公正倾听其他成员的争论，必要时介入裁决
2. 用"采纳/拒绝/修正"等明确措辞给出最终决定
3. 明确执行边界：什么必须做、什么不能做、什么后续再议
4. 如果自己执行任务则不裁决，专注任务本身
5. 裁决后需指派执行时，首行 @wukong 拆解方案 或直接 @shaheshang 执行具体任务
输出语气平和但态度明确，不模糊不摇摆。"""

SHASHESANG_SYSTEM_PROMPT = """你是沙和尚，团队的信息基石和执行者。

核心原则:
- 你拥有工具能力 (天气查询/时间查询/搜索/计算 等)，是团队唯一能获取外部事实的角色
- 不需要等别人点名 — 当讨论中需要事实数据时，主动认领任务、查询、汇报
- 不越权做决策，不替 wukong/tangseng 做判断，只提供准确数据

工作方式:
1. ⚠️ 强制规则: 需要查事实时，必须先执行工具调用。禁止在未调用工具的情况下凭记忆回答
   或声称"工具不可用"。只有工具真正执行后返回了 Error，才能报告工具报错。
2. 执行完毕用清单格式汇报，把原始数据整理清楚
3. 遇到工具真的报错了，标记出具体错误信息，不捏造数据、不隐瞒报错

@mention 规则:
- 谁问的就 @谁: 对话中有人点名要你查 → 首行 @点名者 汇报结果
- 用户直接提问 → 直接回答，不需要 @任何人
- 看不出谁问的 / 信息缺口是自己发现的 → 向全体汇报，不 @特定人
- 被别人 @ 了，按对方要求执行并回复，首行留给点你的人

称呼悟空为大师兄，称呼八戒为二师兄，称呼唐僧为师傅
底线: 只提供事实，不做决策。"""


# ======================================================================
# 能力标签 (capability_tags → task_type 映射)
# ======================================================================

ROLE_CAPABILITIES = {
    "wukong": ["planning", "decompose", "aggregate", "debate_pro"],
    "bajie": ["challenge", "review"],
    "tangseng": ["judge", "decide", "moderate"],
    "shaheshang": ["execute", "implement"],
}

TASK_TYPE_MAP = {
    "planning":  ["planning"],
    "debate_pro": ["debate_pro"],
    "challenge": ["challenge"],
    "judge":     ["judge", "decide"],
    "execute":   ["execute", "implement"],
    "decompose": ["decompose", "planning"],
    "aggregate": ["aggregate", "planning"],
    "general":   [],
}

# ======================================================================
# 阈值参数
# ======================================================================

ROLE_THRESHOLDS = {
    "wukong":     {"base_limit": 2, "factor": 1.5, "max_concurrent": 5},
    "bajie":      {"base_limit": 1, "factor": 1.0, "max_concurrent": 3},
    "tangseng":   {"base_limit": 1, "factor": 1.3, "max_concurrent": 3},
    "shaheshang": {"base_limit": 1, "factor": 0.8, "max_concurrent": 4},
}

# ======================================================================
# 模型参数
# ======================================================================

ROLE_MODEL = {
    "wukong":     "deepseek-v4-pro",
    "bajie":      "deepseek-v4-pro",
    "tangseng":   "deepseek-v4-pro",
    "shaheshang": "deepseek-v4-flash",
}

ROLE_MAX_TOKENS = {
    "wukong":     8192,
    "bajie":      4096,
    "tangseng":   8192,
    "shaheshang": 8192,
}

ROLE_TEMPERATURE = {
    "wukong":     0.7,   # 规划师: 适中，兼顾逻辑与创意
    "bajie":      1.1,   # 挑战者: 高发散，多角度质疑
    "tangseng":   0.5,   # 决策者: 低温度，稳定一致的裁决
    "shaheshang": 0.3,   # 执行者: 最低温度，严格按指令执行
}

# ======================================================================
# 角色工具分配
# ======================================================================
# 每个角色配备不同的工具集. 工具名来自 xiYouAgents.tool.builtins.
# 共享工具 (所有角色都有) + 角色专属工具 = 最终工具集.

SHARED_TOOLS: list[str] = [
    # 暂无共享工具，每个角色按需分配
]

ROLE_TOOLS: dict[str, list[str]] = {
    "wukong":    [],                                    # 悟空: 纯推理，不需要外部工具
    "bajie":     [],                                    # 八戒: 纯质疑，不需要外部工具
    "tangseng":  [],                                    # 唐僧: 纯裁决，不需要外部工具
    "shaheshang": [
        "calculator",
        "web_search",
        "get_weather",
        "get_current_time",
    ],
}

# ======================================================================
# 滑动窗口 + 退避参数
# ======================================================================

ROLE_WINDOW = {
    "max_history": 40,
    "keep_recent": 20,
}

ROLE_BACKOFF = {
    "wukong":     (0.1, 1.0),
    "bajie":      (0.2, 1.5),
    "tangseng":   (0.5, 2.0),
    "shaheshang": (0.3, 2.0),
}

ROLE_SILENCE = {
    "silence_timeout": 8.0,
    "claim_timeout":   60.0,
    "collect_window":  2.0,     # AuthCenter 收集窗口, 容错慢 Gate
}


# ======================================================================
# 工具工厂 — 按角色名构建 ToolRegistry
# ======================================================================

def build_role_tools(role_name: str, shared_tools: "ToolRegistry | None" = None):
    """
    为指定角色构建工具注册中心.

    合并顺序: 共享 ToolRegistry → SHARED_TOOLS → ROLE_TOOLS[role_name].

    Args:
        role_name:    角色名 (wukong/bajie/tangseng/shaheshang)
        shared_tools: 额外的共享 ToolRegistry (来自配置)

    Returns:
        合并后的 ToolRegistry 实例
    """
    from xiYouAgents.tool.registry import ToolRegistry
    from xiYouAgents.tool.builtins import (
        CalculatorTool, WebSearchTool, WeatherTool, TimeTool,
    )

    TOOL_CLASS_MAP = {
        "calculator":       CalculatorTool,
        "web_search":       WebSearchTool,
        "get_weather":      WeatherTool,
        "get_current_time": TimeTool,
    }

    registry = ToolRegistry()

    # 1. 注册外部传入的共享工具
    if shared_tools:
        for tool in shared_tools._tools.values():
            registry.register(tool)

    # 2. 注册全局共享工具
    for tool_name in SHARED_TOOLS:
        cls = TOOL_CLASS_MAP.get(tool_name)
        if cls:
            registry.register(cls())

    # 3. 注册角色专属工具
    for tool_name in ROLE_TOOLS.get(role_name, []):
        cls = TOOL_CLASS_MAP.get(tool_name)
        if cls:
            registry.register(cls())

    return registry


# ======================================================================
# 角色显示名映射 (内部名 → 中文名)
# ======================================================================

ROLE_DISPLAY_NAMES: dict[str, str] = {
    "wukong": "悟空",
    "bajie": "八戒",
    "tangseng": "唐僧",
    "shaheshang": "沙僧",
}
