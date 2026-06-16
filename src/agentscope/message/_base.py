# -*- coding: utf-8 -*-
"""消息模块

定义消息类和相关的工厂函数，用于在 AgentScope 智能体之间
存储和传输信息。
"""
import uuid
from datetime import datetime
from typing import Literal, List, overload, Sequence, Self, TYPE_CHECKING, Any

from pydantic import BaseModel, Field, model_validator

from ._block import (
    TextBlock,
    ThinkingBlock,
    HintBlock,
    DataBlock,
    Base64Source,
    URLSource,
    ToolCallBlock,
    ToolCallState,
    ToolResultBlock,
    ToolResultState,
    ContentBlock,
    ContentBlockTypes,
)
from .._logging import logger

if TYPE_CHECKING:
    from ..event import AgentEvent
else:
    AgentEvent = Any


def _assert_user_content_blocks(content: Sequence[ContentBlock]) -> None:
    """验证用户消息的内容块是否有效

    用户消息只能包含文本块或数据块。

    Raises:
        ValueError: 如果包含无效的内容块类型
    """
    for block in content:
        if block.type not in ["text", "data"]:
            raise ValueError(
                "User message can only contain text blocks or data blocks.",
            )


def _assert_system_content_blocks(
    content: Sequence[ContentBlock],
) -> None:
    """验证系统消息的内容块是否有效

    系统消息只能包含文本块。

    Raises:
        ValueError: 如果包含无效的内容块类型
    """
    for block in content:
        if block.type not in ["text"]:
            raise ValueError("System message can only contain text blocks.")


def _to_blocks(content: str | list) -> list:
    """将纯字符串转换为单元素 TextBlock 列表

    Args:
        content: 纯字符串或已为列表的内容

    Returns:
        内容块列表
    """
    if isinstance(content, str):
        return [TextBlock(text=content)]
    return content


class Usage(BaseModel):
    """消息的 Token 使用信息

    记录消息生成和处理的 Token 消耗情况。
    """

    input_tokens: int
    """输入 Token 数量"""
    output_tokens: int
    """输出 Token 数量"""


class Msg(BaseModel):
    """消息基类

    AgentScope 中的消息类，负责在不同智能体之间存储和传输信息。
    """

    name: str
    """发送者名称"""
    content: list[ContentBlock]
    """消息内容，以内容块列表形式存储"""
    role: Literal["user", "assistant", "system"]
    """发送者角色：user（用户）、assistant（助手）或 system（系统）"""
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    """消息唯一标识符"""
    metadata: dict = Field(default_factory=dict)
    """消息的元数据，可存储任意键值对"""
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    """消息创建时间，ISO 格式"""
    finished_at: str | None = Field(default=None)
    """消息完成时间，ISO 格式"""
    usage: Usage | None = Field(default=None)
    """消息的 Token 使用信息"""

    @model_validator(mode="after")
    def validate_role_content(self) -> Self:
        """根据角色验证内容块的有效性

        Returns:
            验证后的消息对象

        Raises:
            ValueError: 当内容块与角色不匹配时抛出
        """
        match self.role:
            case "user":
                _assert_user_content_blocks(self.content)
            case "system":
                _assert_system_content_blocks(self.content)
            case "assistant":
                pass
        return self

    def has_content_blocks(
        self,
        block_type: ContentBlockTypes | list[ContentBlockTypes] | None = None,
    ) -> bool:
        """检查消息是否包含指定类型的内容块

        Args:
            block_type: 要检查的块类型。如果为 None，检查是否有任何块。
                        如果是列表，检查是否有列表中任意类型的块。

        Returns:
            bool: 如果存在指定类型的内容块返回 True，否则返回 False

        Examples:
            >>> msg.has_content_blocks("text")  # 检查是否有文本块
            True
            >>> msg.has_content_blocks(["text", "data"])  # 检查是否有文本或数据块
            True
        """
        if block_type is None:
            return len(self.content) > 0

        typs = [block_type] if isinstance(block_type, str) else block_type
        return any(b.type in typs for b in self.content)

    def get_text_content(self, separator: str = "\n") -> str | None:
        """获取所有文本块的连接文本

        Args:
            separator: 文本之间的分隔符，默认为换行符

        Returns:
            连接后的文本字符串，如果没有文本块则返回 None

        Examples:
            >>> msg.get_text_content()
            '第一行\\n第二行'
            >>> msg.get_text_content(separator=" | ")
            '第一行 | 第二行'
        """
        gathered = [b.text for b in self.content if b.type == "text"]
        return separator.join(gathered) if gathered else None

    @overload
    def get_content_blocks(
        self,
        block_type: Literal["text"],
    ) -> list[TextBlock]:
        ...

    @overload
    def get_content_blocks(
        self,
        block_type: Literal["thinking"],
    ) -> list[ThinkingBlock]:
        ...

    @overload
    def get_content_blocks(
        self,
        block_type: Literal["tool_call"],
    ) -> list[ToolCallBlock]:
        ...

    @overload
    def get_content_blocks(
        self,
        block_type: Literal["tool_result"],
    ) -> list[ToolResultBlock]:
        ...

    @overload
    def get_content_blocks(
        self,
        block_type: Literal["data"],
    ) -> list[DataBlock]:
        ...

    @overload
    def get_content_blocks(
        self,
        block_type: None = None,
    ) -> list[ContentBlock]:
        ...

    @overload
    def get_content_blocks(
        self,
        block_type: Literal["hint"],
    ) -> list[HintBlock]:
        ...

    def get_content_blocks(
        self,
        block_type: ContentBlockTypes | List[ContentBlockTypes] | None = None,
    ) -> Sequence[ContentBlock]:
        """Get content blocks, optionally filtered by type.

        Args:
            block_type (`ContentBlockTypes | List[ContentBlockTypes] | None`, \
            optional):
                The type of the block to be extracted. If `None`, all blocks
                will be returned.

        Returns:
            `List[ContentBlock]`:
                The content blocks.
        """
        blocks: list[ContentBlock] = self.content or []
        if isinstance(block_type, str):
            blocks = [b for b in blocks if b.type == block_type]
        elif isinstance(block_type, list):
            blocks = [b for b in blocks if b.type in block_type]
        return blocks

    def _find_block(
        self,
        block_type: str,
        block_id: str,
    ) -> ContentBlock | None:
        """Find a block in content by type and id."""
        for block in self.content:
            if block.type == block_type and block.id == block_id:
                return block
        return None

    def append_event(self, event: AgentEvent) -> Self:
        """Update the message by applying a streaming event.

        Mutates ``self.content``, ``self.finished_at``, and ``self.usage``:
        content blocks are appended/updated by block-level events,
        ``finished_at`` is stamped by ``REPLY_END``, and ``usage`` is
        initialized then accumulated across each ``MODEL_CALL_END``.
        Events whose ``reply_id`` does not match ``self.id`` are skipped with
        a warning. Block-level delta/end events whose target block cannot be
        found are also skipped with a warning.

        Args:
            event (`AgentEvent`):
                The event to apply.
        """
        from ..event import EventType  # local import to avoid circular dep

        if event.reply_id != self.id:
            logger.warning(
                "Event %s with reply_id %r does not match message id %r, "
                "skipping.",
                event.__class__.__name__,
                event.reply_id,
                self.id,
            )
            return self

        match event.type:
            case EventType.REPLY_END:
                self.finished_at = event.created_at

            case EventType.MODEL_CALL_END:
                if self.usage is None:
                    self.usage = Usage(
                        input_tokens=event.input_tokens,
                        output_tokens=event.output_tokens,
                    )
                else:
                    self.usage.input_tokens += event.input_tokens
                    self.usage.output_tokens += event.output_tokens

            case EventType.TEXT_BLOCK_START:
                self.content.append(TextBlock(id=event.block_id, text=""))

            case EventType.TEXT_BLOCK_DELTA:
                block = self._find_block("text", event.block_id)
                if block is None:
                    logger.warning(
                        "TextBlock %r not found, skipping.",
                        event.block_id,
                    )
                else:
                    block.text += event.delta

            case EventType.TEXT_BLOCK_END:
                pass

            case EventType.DATA_BLOCK_START:
                self.content.append(
                    DataBlock(
                        id=event.block_id,
                        source=Base64Source(
                            data="",
                            media_type=event.media_type,
                        ),
                    ),
                )

            case EventType.DATA_BLOCK_DELTA:
                block = self._find_block("data", event.block_id)
                if block is None:
                    logger.warning(
                        "DataBlock %s not found, skipping.",
                        event.block_id,
                    )
                elif event.data:
                    block.source.data += event.data

            case EventType.DATA_BLOCK_END:
                pass

            case EventType.THINKING_BLOCK_START:
                self.content.append(
                    ThinkingBlock(id=event.block_id, thinking=""),
                )

            case EventType.THINKING_BLOCK_DELTA:
                block = self._find_block("thinking", event.block_id)
                if block is None:
                    logger.warning(
                        "ThinkingBlock %r not found, skipping.",
                        event.block_id,
                    )
                else:
                    block.thinking += event.delta

            case EventType.THINKING_BLOCK_END:
                pass

            case EventType.HINT_BLOCK:
                # One-shot event — the full HintBlock content arrives in
                # a single event, so just append it to ``content`` for
                # persistence and replay.
                self.content.append(
                    HintBlock(
                        id=event.block_id,
                        source=event.source,
                        hint=event.hint,
                    ),
                )

            case EventType.TOOL_CALL_START:
                self.content.append(
                    ToolCallBlock(
                        id=event.tool_call_id,
                        name=event.tool_call_name,
                        input="",
                    ),
                )

            case EventType.TOOL_CALL_DELTA:
                block = self._find_block("tool_call", event.tool_call_id)
                if block is None:
                    logger.warning(
                        "ToolCallBlock %r not found, skipping.",
                        event.tool_call_id,
                    )
                else:
                    assert isinstance(block, ToolCallBlock)
                    block.input += event.delta

            case EventType.TOOL_CALL_END:
                pass

            case EventType.TOOL_RESULT_START:
                self.content.append(
                    ToolResultBlock(
                        id=event.tool_call_id,
                        name=event.tool_call_name,
                        output=[],
                        state=ToolResultState.RUNNING,
                    ),
                )

            case EventType.TOOL_RESULT_TEXT_DELTA:
                block = self._find_block("tool_result", event.tool_call_id)
                if block is None:
                    logger.warning(
                        "ToolResultBlock %r not found, skipping.",
                        event.tool_call_id,
                    )
                else:
                    assert isinstance(block, ToolResultBlock)
                    if isinstance(block.output, str):
                        block.output = [TextBlock(text=block.output)]
                    # Append the text
                    if not block.output or block.output[-1].type != "text":
                        block.output.append(TextBlock(text=event.delta))
                    else:
                        block.output[-1].text += event.delta

            case EventType.TOOL_RESULT_DATA_DELTA:
                block = self._find_block("tool_result", event.tool_call_id)
                if block is None:
                    logger.warning(
                        "ToolResultBlock %r not found, skipping.",
                        event.tool_call_id,
                    )
                else:
                    assert isinstance(block, ToolResultBlock)
                    if isinstance(block.output, str):
                        block.output = [TextBlock(text=block.output)]
                    src = (
                        Base64Source(
                            data=event.data,
                            media_type=event.media_type,
                        )
                        if event.data is not None
                        else URLSource(
                            url=str(event.url),
                            media_type=event.media_type,
                        )
                    )
                    block.output.append(
                        DataBlock(id=event.block_id, source=src),
                    )

            case EventType.TOOL_RESULT_END:
                block = self._find_block("tool_result", event.tool_call_id)
                if block is None:
                    logger.warning(
                        "ToolResultBlock %r not found, skipping.",
                        event.tool_call_id,
                    )
                else:
                    assert isinstance(block, ToolResultBlock)
                    block.state = event.state
                # The paired ToolCallBlock's lifecycle ends with its
                # result — flip it to FINISHED here so the SSE-rebuilt
                # reply_msg matches ``agent.state.context``, which
                # ``_update_tool_call_state`` mutates directly.
                call_block = self._find_block("tool_call", event.tool_call_id)
                if call_block is not None:
                    assert isinstance(call_block, ToolCallBlock)
                    call_block.state = ToolCallState.FINISHED

            case EventType.REQUIRE_USER_CONFIRM:
                for tool_call in event.tool_calls:
                    b = self._find_block("tool_call", tool_call.id)
                    if b is not None:
                        assert isinstance(b, ToolCallBlock)
                        # Update the state
                        b.state = ToolCallState.ASKING
                        # Record the suggestions
                        b.suggested_rules = tool_call.suggested_rules

            case EventType.USER_CONFIRM_RESULT:
                for result in event.confirm_results:
                    b = self._find_block("tool_call", result.tool_call.id)
                    if b is not None:
                        assert isinstance(b, ToolCallBlock)
                        b.state = (
                            ToolCallState.ALLOWED
                            if result.confirmed
                            else ToolCallState.FINISHED
                        )

            case EventType.REQUIRE_EXTERNAL_EXECUTION:
                for tool_call in event.tool_calls:
                    b = self._find_block("tool_call", tool_call.id)
                    if b is not None:
                        assert isinstance(b, ToolCallBlock)
                        b.state = ToolCallState.SUBMITTED

            case EventType.EXTERNAL_EXECUTION_RESULT:
                for result in event.execution_results:
                    self.content.append(result)

        return self


def UserMsg(
    name: str,
    content: str | list[TextBlock | DataBlock],
    metadata: dict | None = None,
    created_at: str | None = None,
    finished_at: str | None = None,
    id: str | None = None,  # pylint: disable=redefined-builtin
) -> Msg:
    """创建角色为 "user" 的用户消息

    Args:
        name: 发送者名称
        content: 消息内容。纯字符串会自动包装为 TextBlock。
                用户消息只允许 TextBlock 和 DataBlock
        metadata: 附加到消息的任意键值元数据，默认为空字典
        created_at: 消息创建时间的 ISO 格式时间戳，默认为当前时间
        finished_at: 消息完成时间的 ISO 格式时间戳，
                    默认与 created_at 相同
        id: 消息唯一标识符，未提供时生成随机 UUID 十六进制字符串

    Returns:
        role 为 "user" 的 Msg 实例

    Examples:
        >>> UserMsg("Alice", "Hello, how are you?")
        Msg(name='Alice', content=[TextBlock(text='Hello, how are you?')], role='user')
    """
    created_at = created_at or datetime.now().isoformat()
    if finished_at is None:
        finished_at = created_at
    return Msg(
        name=name,
        content=_to_blocks(content),
        role="user",
        metadata=metadata or {},
        created_at=created_at,
        finished_at=finished_at,
        id=id or uuid.uuid4().hex,
    )


def AssistantMsg(
    name: str,
    content: str | list[ContentBlock],
    metadata: dict | None = None,
    created_at: str | None = None,
    finished_at: str | None = None,
    id: str | None = None,  # pylint: disable=redefined-builtin
    usage: Usage | None = None,
) -> Msg:
    """创建角色为 "assistant" 的助手消息

    Args:
        name: 发送者名称
        content: 消息内容。纯字符串会自动包装为 TextBlock。
                助手消息允许任意 ContentBlock 子类型
        metadata: 附加到消息的任意键值元数据，默认为空字典
        created_at: 消息创建时间的 ISO 格式时间戳，默认为当前时间
        finished_at: 消息完成时间的 ISO 格式时间戳，默认不设置
        id: 消息唯一标识符，未提供时生成随机 UUID 十六进制字符串
        usage: 消息的 Token 使用信息

    Returns:
        role 为 "assistant" 的 Msg 实例

    Examples:
        >>> AssistantMsg("Bot", "I'm here to help!")
        Msg(name='Bot', content=[TextBlock(text="I'm here to help!")], role='assistant')
    """
    return Msg(
        name=name,
        content=_to_blocks(content),
        role="assistant",
        metadata=metadata or {},
        created_at=created_at or datetime.now().isoformat(),
        finished_at=finished_at,
        id=id or uuid.uuid4().hex,
        usage=usage,
    )


def SystemMsg(
    name: str,
    content: str | list[TextBlock],
    metadata: dict | None = None,
    created_at: str | None = None,
    finished_at: str | None = None,
    id: str | None = None,  # pylint: disable=redefined-builtin
) -> Msg:
    """创建角色为 "system" 的系统消息

    Args:
        name: 发送者名称
        content: 消息内容。纯字符串会自动包装为 TextBlock。
                系统消息只允许 TextBlock
        metadata: 附加到消息的任意键值元数据，默认为空字典
        created_at: 消息创建时间的 ISO 格式时间戳，默认为当前时间
        finished_at: 消息完成时间的 ISO 格式时间戳，
                    默认与 created_at 相同
        id: 消息唯一标识符，未提供时生成随机 UUID 十六进制字符串

    Returns:
        role 为 "system" 的 Msg 实例

    Examples:
        >>> SystemMsg("System", "You are a helpful assistant.")
        Msg(name='System', content=[TextBlock(text='You are a helpful assistant.')], role='system')
    """
    created_at = created_at or datetime.now().isoformat()
    if finished_at is None:
        finished_at = created_at
    return Msg(
        name=name,
        content=_to_blocks(content),
        role="system",
        metadata=metadata or {},
        created_at=created_at,
        finished_at=finished_at,
        id=id or uuid.uuid4().hex,
    )
