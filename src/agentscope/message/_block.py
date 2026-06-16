# -*- coding: utf-8 -*-
"""消息内容块模块

定义消息中各种类型的内容块，包括文本、思考过程、二进制数据、
提示信息、工具调用和工具结果等。
"""
import uuid
from enum import StrEnum
from typing import Literal, List, TypeAlias
from pydantic import BaseModel, Field, AnyUrl, field_serializer, ConfigDict

from ..permission import PermissionRule


class TextBlock(BaseModel):
    """文本内容块

    用于存储纯文本消息内容。
    """

    type: Literal["text"] = "text"
    """内容块类型，固定为 'text'"""
    text: str
    """文本内容"""
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    """内容块的唯一标识符"""


class ThinkingBlock(BaseModel):
    """思考过程内容块

    用于存储模型的思考过程内容（如链式思考 CoT）。
    支持允许额外的提供商特定字段（如 Anthropic 的 `signature`），
    通过 `extra="allow"` 使得模型实现可以传递任意元数据而无需子类化。
    """

    model_config = ConfigDict(extra="allow")

    type: Literal["thinking"] = "thinking"
    """内容块类型，固定为 'thinking'"""
    thinking: str
    """思考过程内容"""
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    """内容块的唯一标识符"""


class Base64Source(BaseModel):
    """Base64 编码数据源

    用于表示以 base64 编码的二进制数据，如图片、音频等。
    """

    type: Literal["base64"] = "base64"
    """数据源类型，固定为 'base64'"""
    data: str
    """Base64 编码的数据内容"""
    media_type: str
    """数据媒体类型，如 'image/png'、'audio/mpeg' 等"""


class URLSource(BaseModel):
    """URL 数据源

    用于表示通过 URL 访问的数据，如网络图片等。
    """

    type: Literal["url"] = "url"
    """数据源类型，固定为 'url'"""
    url: AnyUrl
    """符合 RFC 3986 的有效 URI 字符串"""
    media_type: str
    """数据媒体类型，如 'image/png'、'audio/mpeg' 等"""

    @field_serializer("url")
    def serialize_url(self, url: AnyUrl) -> str:
        """将 URL 序列化为字符串"""
        return str(url)


class DataBlock(BaseModel):
    """数据内容块

    用于存储二进制内容（图片、音频、视频等）。
    """

    type: Literal["data"] = "data"
    """内容块类型，固定为 'data'"""
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    """内容块的唯一标识符"""
    source: Base64Source | URLSource
    """数据源，可以是 Base64 编码字符串或 URL"""
    name: str | None = None
    """数据块的名称，可选"""


class HintBlock(BaseModel):
    """提示内容块

    用于在推理-行动循环中向 LLM 提供指令或提示。
    传递给 LLM API 时，提示块会被转换为用户消息。

    `hint` 字段可以是纯字符串（仅文本）或 TextBlock/DataBlock 列表
    （多模态内容，如包含文本和图片的后台工具结果）。
    """

    type: Literal["hint"] = "hint"
    """内容块类型，固定为 'hint'"""
    hint: str | list[TextBlock | DataBlock]
    """提示内容 — 纯文本或多模态内容块列表"""
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    """内容块的唯一标识符"""
    source: str | None = None
    """提示的发送者或来源。对于团队消息，这是发送者的显示名称（如 "alice"）；
    对于系统通知，可能是 "system" 或 None"""


class ToolCallState(StrEnum):
    """工具调用状态枚举

    定义工具调用在生命周期中的各种状态。
    """

    PENDING = "pending"
    """待处理：工具调用尚未被权限系统处理"""
    ASKING = "asking"
    """询问中：等待用户确认"""
    ALLOWED = "allowed"
    """已允许：获得权限系统/用户许可，等待执行"""
    SUBMITTED = "submitted"
    """已提交：已提交到外部执行，等待结果"""
    FINISHED = "finished"
    """已完成：工具调用已完成（成功或失败）"""


class ToolCallBlock(BaseModel):
    """工具调用内容块

    支持允许额外的提供商特定字段（如 OpenAI Responses API 的 `call_id`），
    通过 `extra="allow"` 使得无需子类化即可传递任意元数据。
    """

    model_config = ConfigDict(use_enum_values=True, extra="allow")

    type: Literal["tool_call"] = "tool_call"
    """内容块类型，固定为 'tool_call'"""
    id: str
    """工具调用块的唯一标识符"""
    name: str
    """要调用的工具名称"""
    input: str
    """工具的原始 JSON 字符串输入，在流式传输期间累积"""
    state: ToolCallState = ToolCallState.PENDING
    """工具调用状态

    状态转换
    --------
    pending
      ├── 权限拒绝 / 输入验证失败 ──► finished
      ├── 权限询问 ────────────────── ► asking
      │       ├── 用户拒绝 ──────────► finished
      │       └── 用户批准 ──────────► allowed
      └── 权限允许 ──────────────────► allowed

    allowed
      ├── 本地工具  ── (执行) ───────► finished
      └── 外部工具 ──────────────────► submitted

    submitted
      └── 收到 ExternalExecutionResultEvent ──► finished
    """
    suggested_rules: list[PermissionRule] = Field(default_factory=list)
    """向用户询问时此工具调用的建议规则，用于在请求之间维护建议"""


class ToolResultState(StrEnum):
    """工具结果状态枚举

    定义工具执行结果的几种状态。
    """

    SUCCESS = "success"
    """成功：工具执行成功"""
    ERROR = "error"
    """错误：工具执行失败"""
    INTERRUPTED = "interrupted"
    """中断：工具执行被中断"""
    DENIED = "denied"
    """拒绝：工具调用被权限系统拒绝"""
    RUNNING = "running"
    """运行中：工具正在执行"""


class ToolResultBlock(BaseModel):
    """工具结果内容块

    存储工具执行的结果。
    """

    model_config = ConfigDict(use_enum_values=True)

    type: Literal["tool_result"] = "tool_result"
    """内容块类型，固定为 'tool_result'"""
    id: str
    """工具结果块的唯一标识符"""
    name: str
    """工具名称"""
    output: str | List[TextBlock | DataBlock]
    """工具输出，可以是原始字符串或文本/多模态块列表"""
    state: ToolResultState = ToolResultState.RUNNING
    """工具执行状态"""

# 内容块类型别名，包含所有可能的内容块类型
ContentBlock: TypeAlias = (
    TextBlock
    | ThinkingBlock
    | HintBlock
    | ToolCallBlock
    | ToolResultBlock
    | DataBlock
)

# 内容块类型字符串别名
ContentBlockTypes: TypeAlias = Literal[
    "text",
    "thinking",
    "hint",
    "tool_call",
    "tool_result",
    "data",
]
