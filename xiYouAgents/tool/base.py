"""
BaseTool — 基于 Pydantic 的工具基类.

子类只需定义:
  - name (ClassVar[str])
  - description (ClassVar[str])
  - parameters_schema (ClassVar[type[BaseModel]])  # 自动生成 JSON Schema
  - execute(**kwargs) → Any

Pydantic 自动校验参数 + 生成 JSON Schema 给 LLM.
"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from pydantic import BaseModel as PydanticBase

from ..model.interfaces import ToolDefinition


class BaseTool(ABC):
    """
    工具抽象基类.

    Usage:
        class AddInput(PydanticBase):
            a: float = Field(description="第一个数")
            b: float = Field(description="第二个数")

        class AddTool(BaseTool):
            name = "add"
            description = "两数相加"
            parameters_schema = AddInput

            async def execute(self, a: float, b: float) -> str:
                return str(a + b)
    """

    name: ClassVar[str] = ""
    description: ClassVar[str] = ""
    parameters_schema: ClassVar[type[PydanticBase]] = PydanticBase

    @abstractmethod
    async def execute(self, **kwargs: Any) -> Any:
        """
        执行工具 — 子类必须实现.

        Pydantic 在调用前已校验参数类型.
        """
        ...

    async def __call__(self, **kwargs: Any) -> Any:
        """委托到 execute()."""
        return await self.execute(**kwargs)

    @classmethod
    def to_definition(cls) -> ToolDefinition:
        """
        转为 LLM 可理解的工具定义.

        从 parameters_schema 的 Pydantic model 自动生成 JSON Schema.
        """
        try:
            schema = cls.parameters_schema.model_json_schema()
        except Exception:
            schema = {"type": "object", "properties": {}}

        return ToolDefinition(
            name=cls.name,
            description=cls.description,
            parameters=schema,
        )

    @classmethod
    def validate_args(cls, **kwargs: Any) -> dict[str, Any]:
        """用 Pydantic 校验参数，返回校验后的 dict."""
        return cls.parameters_schema(**kwargs).model_dump()
