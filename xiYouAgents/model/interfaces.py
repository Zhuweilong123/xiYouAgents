"""
模型系统接口 — 定义 ModelProvider 和 ToolAdapter 的抽象契约.

所有模型 Provider (Claude, OpenAI, 本地模型等) 实现 ModelProvider.
所有工具格式适配器实现 ToolAdapter 来转换内部工具定义到 Provider 特定格式.
"""

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Optional

from pydantic import BaseModel, Field

from ..types import Message


# ---------------------------------------------------------------------------
# ToolDefinition
# ---------------------------------------------------------------------------

class ToolDefinition(BaseModel):
    """
    统一的工具定义 — 内部格式，由 BaseTool.to_definition() 生成.

    Attributes:
        name:        工具名称
        description: 工具描述 (给 LLM 看)
        parameters:  JSON Schema 对象 (参数定义)
    """
    name:        str
    description: str
    parameters:  dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# ModelResponse
# ---------------------------------------------------------------------------

class ModelResponse(BaseModel):
    """
    模型返回的统一响应.

    Attributes:
        content:       文本内容
        tool_calls:    工具调用列表 [{id, name, arguments: dict}, ...]
        finish_reason: 结束原因
        usage:         token 用量
        raw:           原始响应 (调试用)
    """
    content:       str = ""
    tool_calls:    list[dict[str, Any]] = Field(default_factory=list)
    finish_reason: str = "stop"
    usage:         dict[str, int] = Field(default_factory=dict)
    raw:           Any = None


# ---------------------------------------------------------------------------
# ModelProvider — LLM 后端抽象
# ---------------------------------------------------------------------------

class ModelProvider(ABC):
    """
    模型 Provider 抽象基类.

    所有 LLM 后端 (Anthropic, OpenAI, Ollama, 自定义) 必须实现此接口.

    Usage:
        model = SomeProvider(model_id="claude-sonnet-5")
        response = await model.generate(messages, tools=tool_defs)
        async for chunk in model.stream(messages, tools=tool_defs):
            print(chunk.content)
    """

    def __init__(self, model_id: str = "", config: Optional[dict] = None):
        self.model_id = model_id
        self.config = config or {}

    @abstractmethod
    async def generate(
        self,
        messages: list[Message],
        tools: Optional[list[ToolDefinition]] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stop: Optional[list[str]] = None,
        **kwargs,
    ) -> ModelResponse:
        """
        同步生成 — 发送消息给模型，返回完整响应.

        Args:
            messages:    对话历史
            tools:       可用工具定义列表 (None = 不使用工具)
            temperature: 温度参数
            max_tokens:  最大输出 token 数
            stop:        停止词列表

        Returns:
            模型响应
        """
        ...

    @abstractmethod
    async def stream(
        self,
        messages: list[Message],
        tools: Optional[list[ToolDefinition]] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stop: Optional[list[str]] = None,
        **kwargs,
    ) -> AsyncIterator[ModelResponse]:
        """
        流式生成 — 逐步 yield 部分响应.

        每个 chunk 的 content 是增量文本，最后一个 chunk 包含 finish_reason 和 usage.
        """
        ...

    def supports_tools(self) -> bool:
        """此模型是否支持 tool calling."""
        return True


# ---------------------------------------------------------------------------
# ToolAdapter — 工具格式转换
# ---------------------------------------------------------------------------

class ToolAdapter(ABC):
    """
    工具格式适配器 — 将内部 ToolDefinition 转为各 Provider 的特定格式.

    每个 ModelProvider 实现对应一个 ToolAdapter:
      - AnthropicToolAdapter  → 生成 tool_use blocks 格式
      - OpenAIToolAdapter    → 生成 function calling 格式
    """

    @abstractmethod
    def adapt(self, tools: list[ToolDefinition]) -> list[dict[str, Any]]:
        """
        将内部工具定义列表转为 Provider 特定格式.

        Args:
            tools: 内部工具定义列表

        Returns:
            Provider 特定格式的工具列表 (可直接传入 API)
        """
        ...

    @abstractmethod
    def extract_tool_calls(self, raw: Any) -> list[dict[str, Any]]:
        """
        从原始 Provider 响应中提取工具调用.

        Args:
            raw: Provider 的原始响应对象

        Returns:
            统一的工具调用列表 [{id, name, arguments: dict}, ...]
        """
        ...
