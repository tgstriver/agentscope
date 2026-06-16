# -*- coding: utf-8 -*-
"""AgentScope 库中的统一 agent 类。

本模块定义了 :class:`Agent` 类，它是 AgentScope 框架的核心，
负责编排 ReAct（Reasoning-Acting）循环：接收输入、调用模型进行推理、
执行工具调用，并通过事件流向外推送运行状态。
"""
import asyncio
import inspect
import uuid

from asyncio import Queue
from copy import deepcopy
from typing import (
    Any,
    AsyncGenerator,
    Sequence,
    Literal,
    List,
    TYPE_CHECKING,
)

import jsonschema

from ._config import ContextConfig, ReActConfig, ModelConfig
from ..state import AgentState
from ._utils import _ToolCallBatch
from .._logging import logger
from .._utils._common import _json_loads_with_repair
from ..event import (
    AgentEvent,
    ModelCallEndEvent,
    ModelCallStartEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    TextBlockStartEvent,
    ThinkingBlockDeltaEvent,
    ThinkingBlockEndEvent,
    ThinkingBlockStartEvent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultDataDeltaEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
    RequireUserConfirmEvent,
    RequireExternalExecutionEvent,
    ExternalExecutionResultEvent,
    UserConfirmResultEvent,
    DataBlockStartEvent,
    DataBlockDeltaEvent,
    DataBlockEndEvent,
    ExceedMaxItersEvent,
)
from ..exception import AgentOrientedException
from ..model import (
    ChatResponse,
    ChatUsage,
    ChatModelBase,
)
from ..message import (
    Msg,
    AssistantMsg,
    SystemMsg,
    UserMsg,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
    DataBlock,
    Base64Source,
    URLSource,
    ToolCallState,
    ToolResultState,
    Usage,
)
from ..tool import (
    Toolkit,
    ToolChunk,
    ToolChoice,
    ToolResponse,
)
from ..permission import (
    PermissionBehavior,
    PermissionEngine,
    PermissionDecision,
)
from ..workspace import Offloader, WorkspaceBase

if TYPE_CHECKING:
    from ..middleware import MiddlewareBase
else:
    # 运行时 MiddlewareBase 可能是任意类型，用 Any 兜底，
    # 避免循环导入问题
    MiddlewareBase = Any


class Agent:
    """Agent 类 —— AgentScope 框架的核心执行单元。

    每个 Agent 实例封装了一个完整的对话代理，包含：
    - 系统提示词
    - 聊天模型（LLM）
    - 工具集（Toolkit）
    - 中间件链
    - 状态管理

    通过 ReAct 循环实现：接收输入 → 推理（调用模型）→ 执行工具 → 循环，
    直到任务完成或达到最大迭代次数。
    """

    def __init__(
        self,
        name: str,
        system_prompt: str,
        model: ChatModelBase,
        toolkit: Toolkit | None = None,
        middlewares: list[MiddlewareBase] | None = None,
        state: AgentState | None = None,
        offloader: Offloader | None = None,
        # Agent 配置
        model_config: ModelConfig = ModelConfig(),
        context_config: ContextConfig = ContextConfig(),
        react_config: ReActConfig = ReActConfig(),
    ) -> None:
        """初始化 AgentScope 中的 agent 实例。

        Args:
            name:
                agent 的唯一标识符
            system_prompt:
                agent 的系统提示词。运行过程中可能会动态追加额外指令
            model:
                该 agent 使用的聊天模型 / LLM
            toolkit:
                工具集，用于注册工具、MCP 和技能，作为唯一的工具来源
            middlewares:
                应用于 agent 的中间件列表，可在不修改源码的情况下修改
                agent 行为。支持的钩子点包括：reply、reasoning、acting、
                model call 和 system prompt 获取
            state:
                agent 的状态对象。如果未提供，会自动创建新的 AgentState
            offloader:
                上下文卸载器。如果提供，压缩后的上下文和工具结果将被
                卸载到外部存储
            model_config:
                额外的聊天模型配置，包括 fallback 模型和重试次数
            context_config:
                上下文压缩和工具结果压缩的配置
            react_config:
                ReAct 推理-执行循环的配置
        """
        self.name = name
        self._system_prompt = system_prompt
        self.model = model
        self.state = state or AgentState()

        self.model_config = model_config
        self.context_config = context_config
        self.react_config = react_config

        # 权限引擎 —— 基于 state 中的权限上下文进行工具调用权限判断
        self._engine = PermissionEngine(self.state.permission_context)

        # 上下文卸载器 / 工作区
        self.offloader = offloader

        # ====================================================================
        # 工具相关逻辑
        # ====================================================================
        self.toolkit = toolkit or Toolkit()

        # ====================================================================
        # 中间件相关属性
        # ====================================================================
        # 根据中间件实现的钩子方法进行分类（只在初始化时做一次），
        # 避免后续每次调用都遍历整个中间件列表
        middlewares = middlewares or []
        self._reply_middlewares = [
            _ for _ in middlewares if _.is_implemented("on_reply")
        ]
        self._reasoning_middlewares = [
            _ for _ in middlewares if _.is_implemented("on_reasoning")
        ]
        self._acting_middlewares = [
            _ for _ in middlewares if _.is_implemented("on_acting")
        ]
        self._model_call_middlewares = [
            _ for _ in middlewares if _.is_implemented("on_model_call")
        ]
        self._system_prompt_middlewares = [
            _ for _ in middlewares if _.is_implemented("on_system_prompt")
        ]
        self._compress_context_middlewares = [
            _ for _ in middlewares if _.is_implemented("on_compress_context")
        ]

    # =======================================================================
    # Agent 公开方法
    # =======================================================================

    async def reply_stream(
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | ExternalExecutionResultEvent
        | None = None,
    ) -> AsyncGenerator[AgentEvent, None]:
        """对给定输入进行回复，并以流式方式产出 agent 事件。

        **注意**：

        - 如果多个工具调用需要外部交互（用户确认或外部执行），
          且只收到了部分确认或执行结果，agent 不会重新发送那些
          未被确认或未被执行的工具调用的事件。
        """
        try:
            async for chunk in self._reply(inputs=inputs):
                if not isinstance(chunk, Msg):
                    yield chunk
        finally:
            pass

    async def reply(
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | ExternalExecutionResultEvent
        | None = None,
    ) -> Msg:
        """对给定输入进行回复，消费所有流式事件后返回最终消息。

        Args:
            inputs:
                触发本次回复的输入。可以是：

                - 单个 ``Msg`` 或 ``Msg`` 列表，用于启动新的回复
                - ``UserConfirmResultEvent`` 或 ``ExternalExecutionResultEvent``，
                  用于继续上一次回复中需要外部交互的操作
                - ``None``，表示没有新的输入（例如仅从当前状态继续）

        Returns:
            最终的回复消息
        """
        try:
            final_msg: Msg | None = None
            async for evt_or_msg in self._reply(inputs=inputs):
                if isinstance(evt_or_msg, Msg):
                    final_msg = evt_or_msg
            if final_msg is None:
                raise RuntimeError("Agent 未能生成最终消息。")
            return final_msg
        finally:
            pass

    async def observe(self, msgs: Msg | list[Msg] | None = None) -> None:
        """接收外部观察消息并将其保存到上下文中。"""
        await self._handle_incoming_messages(msgs)

    async def compress_context(
        self,
        context_config: ContextConfig | None = None,
    ) -> None:
        """当 token 数超过阈值时压缩 agent 的上下文。

        Args:
            context_config:
                如果提供，则使用该配置进行压缩；否则使用 agent 默认的
                上下文压缩配置
        """
        if not self._compress_context_middlewares:
            await self._compress_context_impl(context_config=context_config)
        else:

            async def execute_chain(
                index: int = 0,
                context_config: ContextConfig | None = context_config,
            ) -> None:
                """执行 compress_context 中间件链。"""
                if index >= len(self._compress_context_middlewares):
                    # 中间件链执行完毕，调用实际实现
                    await self._compress_context_impl(
                        context_config=context_config,
                    )
                else:
                    mw = self._compress_context_middlewares[index]
                    input_kwargs = {"context_config": context_config}

                    async def next_handler(**kwargs: Any) -> None:
                        await execute_chain(index + 1, **kwargs)

                    await mw.on_compress_context(
                        agent=self,
                        input_kwargs=input_kwargs,
                        next_handler=next_handler,
                    )

            await execute_chain()

    async def _compress_context_impl(
        self,
        context_config: ContextConfig | None = None,
    ) -> None:
        """上下文压缩的实际实现 —— 当 token 数超过阈值时压缩上下文。

        压缩策略：
        1. 计算当前 token 数，判断是否超过触发阈值
        2. 将上下文按比例拆分为"待压缩"和"保留"两部分
        3. 调用模型生成压缩后的摘要（结构化输出）
        4. 用摘要替换被压缩的消息，保留最近的消息

        Args:
            context_config:
                如果提供，则使用该配置进行压缩；否则使用 agent 默认的配置
        """
        cfg: ContextConfig = context_config or self.context_config

        # 计算当前 token 数
        kwargs = await self._prepare_model_input()
        estimated_tokens = await self.model.count_tokens(**kwargs)

        # 如果未超过阈值，跳过压缩
        threshold = cfg.trigger_ratio * self.model.context_size
        if estimated_tokens < threshold:
            return

        logger.info(
            "[AGENT %s]: 当前 token 数 %d 超过阈值 %d，启动压缩。",
            self.name,
            int(estimated_tokens),
            int(threshold),
        )

        if len(self.state.context) == 0:
            # 系统提示词和摘要（如果存在）本身就超过了阈值，
            # 这种情况无法压缩，直接抛出错误给开发者
            suffix = ""
            if self.state.summary:
                suffix = "和压缩摘要 "
            raise RuntimeError(
                f"系统提示词 {suffix}超过了压缩阈值（{threshold} tokens），"
                f"无法压缩。",
            )

        # 将上下文拆分为"待压缩"和"保留"两部分
        tools = kwargs.get("tools", [])
        (
            msgs_to_compress,
            msgs_to_reserve,
        ) = await self._split_context_for_compression(
            cfg.reserve_ratio * self.model.context_size,
            tools,
        )

        if len(msgs_to_compress) == 0:
            # 保留比例太大导致虽然超过了触发阈值，但没有消息可压缩
            # 回退：降低保留比例以压缩更多上下文
            logger.warning(
                "保留比例 %.2f 太大，无法压缩任何上下文。"
                "将保留比例降为 0 作为回退方案。",
                cfg.reserve_ratio,
            )
            (
                msgs_to_compress,
                msgs_to_reserve,
            ) = await self._split_context_for_compression(
                0 * self.model.context_size,
                tools,
            )

            # 此处待压缩消息不可能为空，除非系统提示词和摘要
            # 已经超过了上下文长度，这种情况前面已经处理过了

        # 准备压缩所用的消息
        msgs_system = [
            SystemMsg(
                name="system",
                content=await self._get_system_prompt(),
            ),
        ]
        if self.state.summary:
            msgs_system.append(UserMsg("user", self.state.summary))

        messages = (
            msgs_system
            + msgs_to_compress
            + [
                UserMsg(name="user", content=cfg.compression_prompt),
            ]
        )

        # 压缩提示词本身可能超出上下文长度，这里用 bool 标记溢出
        compression_tool_schema = [
            {
                "type": "function",
                "function": {
                    "name": "generate_structured_output",
                    "description": "调用此函数以生成用户所需的"
                    "结构化输出。",
                    "parameters": cfg.summary_schema,
                },
            },
        ]
        context_overflow = False
        estimated_compression_tokens = await self.model.count_tokens(
            messages,
            compression_tool_schema,
        )
        if estimated_compression_tokens > self.model.context_size:
            logger.warning(
                "当前上下文长度超过了模型的上下文长度（%d tokens），"
                "压缩可能因预留空间不足而失败。",
                self.model.context_size,
            )
            context_overflow = True

        # 调用模型生成压缩摘要
        try:
            res = await self.model.generate_structured_output(
                messages=messages,
                structured_model=cfg.summary_schema,
            )

        except Exception as e:
            if context_overflow:
                logger.warning(
                    "压缩上下文失败，可能是预留空间不足导致。"
                    "尝试移除最旧的上下文后重新压缩。",
                )
                for i in range(1, len(msgs_to_compress) + 1):
                    messages = (
                        msgs_system
                        + msgs_to_compress[i:]
                        + [
                            UserMsg(
                                name="user",
                                content=cfg.compression_prompt,
                            ),
                        ]
                    )
                    estimated_compression_tokens = (
                        await self.model.count_tokens(
                            messages,
                            compression_tool_schema,
                        )
                    )
                    # trigger_ratio <= 0.9，至少预留 10% 的 token 给
                    # 压缩响应
                    if (
                        estimated_compression_tokens
                        < self.model.context_size * cfg.trigger_ratio
                    ):
                        break

                res = await self.model.generate_structured_output(
                    messages=messages,
                    structured_model=cfg.summary_schema,
                )

            else:
                raise e from None

        # 更新摘要
        self.state.summary = cfg.summary_template.format(**res.content)

        if self.offloader:
            # 将被压缩的上下文卸载到外部存储
            path = await self.offloader.offload_context(
                self.state.session_id,
                msgs=msgs_to_compress,
            )

            self.state.summary += (
                f"\n<system-reminder>被压缩的上下文已卸载到 "
                f"'{path}'，你可以根据需要引用它。</system-reminder>"
            )

        # 清理不再需要的 Read 缓存
        await self._clear_unreserved_read_cache(msgs_to_reserve)

        # 更新上下文为保留的消息
        self.state.context = msgs_to_reserve

        logger.info(
            "[AGENT %s]: 上下文压缩完成。",
            self.name,
        )

    # ======================================================================
    # Agent 核心方法，包括 _reply、_reasoning、_acting 等
    # ======================================================================

    async def _reply(
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | ExternalExecutionResultEvent
        | None = None,
    ) -> AsyncGenerator[AgentEvent | Msg, None]:
        """回复入口点（可能被中间件包装）。

        如果注册了 on_reply 中间件，按链式顺序依次调用；
        否则直接执行 _reply_impl。
        """
        if not self._reply_middlewares:
            async for item in self._reply_impl(inputs=inputs):
                yield item
        else:

            async def execute_chain(
                index: int = 0,
                inputs: Msg
                | list[Msg]
                | UserConfirmResultEvent
                | ExternalExecutionResultEvent
                | None = inputs,
            ) -> AsyncGenerator[AgentEvent | Msg, None]:
                """递归执行 on_reply 中间件链。"""
                if index >= len(self._reply_middlewares):
                    # 链尾：执行实际逻辑
                    async for item in self._reply_impl(inputs=inputs):
                        yield item
                else:
                    mw = self._reply_middlewares[index]
                    input_kwargs = {"inputs": inputs}

                    async def next_handler(
                        **kwargs: Any,
                    ) -> AsyncGenerator[AgentEvent | Msg, None]:
                        async for item in execute_chain(index + 1, **kwargs):
                            yield item

                    async for item in mw.on_reply(
                        agent=self,
                        input_kwargs=input_kwargs,
                        next_handler=next_handler,
                    ):
                        yield item

            async for item in execute_chain():
                yield item

    async def _reply_impl(
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | ExternalExecutionResultEvent
        | None = None,
    ) -> AsyncGenerator[AgentEvent | Msg, None]:
        """回复的核心逻辑 —— ReAct 循环的主体。

        流程概览：
        1. 检查输入（事件 vs 新消息）
        2. 处理外部事件或保存新消息到上下文
        3. 进入 ReAct 循环：推理 → 工具调用批处理 → 循环
        4. 达到最大迭代次数时退出

        Args:
            inputs:
                触发本次回复的输入。可以是 Msg 列表、外部事件或 None
        """
        # 将统一输入按类型分发到局部变量
        event: (UserConfirmResultEvent | ExternalExecutionResultEvent | None)
        msgs: Msg | list[Msg] | None
        if isinstance(
            inputs,
            (UserConfirmResultEvent, ExternalExecutionResultEvent),
        ):
            event = inputs
            msgs = None
        else:
            event = None
            msgs = inputs

        # ===================================================================
        # 步骤 1：检查 agent 输入
        #  - 如果有传入事件，检查 agent 是否正在等待该事件
        #  - 如果事件为 None，检查 agent 是否不处于等待状态
        # ===================================================================
        is_awaiting = await self._check_incoming_event(event)

        # ===================================================================
        # 步骤 2：处理外部事件（如果适用）
        #  - 对于被拒绝的工具调用，产出工具结果事件
        #  - 或者更新回复状态，开始新的回复流程
        # ===================================================================
        if is_awaiting:
            async for evt in self._handle_incoming_event(event):
                yield evt
        else:
            # 将新消息保存到上下文
            await self._handle_incoming_messages(msgs)
            # 为新一轮回复重置 reply_id 和迭代计数
            self.state.reply_id = uuid.uuid4().hex
            self.state.cur_iter = 0

            yield ReplyStartEvent(
                session_id=self.state.session_id,
                reply_id=self.state.reply_id,
                name=self.name,
            )

        # ===================================================================
        # 步骤 3：进入 ReAct 推理-执行循环，直到达到 max_iters 或
        #  没有更多工具调用需要执行
        # ===================================================================
        while self.state.cur_iter < self.react_config.max_iters:
            # ===============================================================
            # 步骤 3.1：检查下一步动作 —— 退出 / 推理 / 执行
            # ===============================================================
            action, data = self._check_next_action()
            if action == "exit" and isinstance(data, Msg):
                yield data
                return

            # ===============================================================
            # 步骤 3.2：如果没有待执行的工具，则进行推理
            # ===============================================================
            if action == "reasoning":
                # 推理前先检查是否需要压缩上下文
                await self.compress_context()
                # 执行推理（调用模型）
                async for evt in self._reasoning():
                    # 如果模型没有生成工具调用，直接返回回复消息
                    if isinstance(evt, Msg):
                        yield ReplyEndEvent(
                            session_id=self.state.session_id,
                            reply_id=self.state.reply_id,
                        )
                        yield evt
                        return
                    yield evt

            # ===============================================================
            # 步骤 3.3：获取待执行的工具调用批次
            #  - 如果没有待执行的工具调用，结束循环
            #  - 否则按批次执行，然后继续循环
            # ===============================================================
            for batch in await self._batch_tool_calls():
                if batch.type == "sequential":
                    evt_generator = self._execute_sequential_tool_calls(
                        batch.tool_calls,
                    )

                elif batch.type == "concurrent":
                    evt_generator = self._execute_concurrent_tool_calls(
                        batch.tool_calls,
                    )

                else:
                    raise ValueError(
                        f"无效的批次类型: {batch.type}",
                    )

                break_execution = False
                async for evt in evt_generator:
                    yield evt
                    if isinstance(
                        evt,
                        (
                            RequireUserConfirmEvent,
                            RequireExternalExecutionEvent,
                        ),
                    ):
                        # 需要外部交互时中断后续批次的执行
                        break_execution = True

                # 如果需要外部交互，停止执行后续批次，
                # 产出中间消息供外部处理
                if break_execution:
                    yield AssistantMsg(
                        id=self.state.reply_id,
                        name=self.name,
                        content="等待工具调用被确认或从外部执行 ...",
                    )

                    return

            # 每轮推理-执行完成后，迭代计数加一
            self.state.cur_iter += 1

        # ===================================================================
        # 步骤 4：处理达到最大迭代次数的情况
        # ===================================================================
        yield ExceedMaxItersEvent(
            reply_id=self.state.reply_id,
            name=self.name,
        )
        logger.warning(
            "Agent %s 超过了最大迭代次数 %d。停止 ReAct 循环。",
            self.name,
            self.react_config.max_iters,
        )

        # 镜像正常退出路径，保证 SSE 等订阅方不会挂起
        yield ReplyEndEvent(
            session_id=self.state.session_id,
            reply_id=self.state.reply_id,
        )

        yield AssistantMsg(
            id=self.state.reply_id,
            name=self.name,
            content="已执行最大迭代次数的推理-执行循环，但未完成任务。",
        )

    async def _reasoning(
        self,
        tool_choice: ToolChoice | None = None,
    ) -> AsyncGenerator[
        ModelCallStartEvent
        | TextBlockStartEvent
        | TextBlockDeltaEvent
        | TextBlockEndEvent
        | ToolCallBlock
        | ToolCallDeltaEvent
        | ToolCallEndEvent
        | ThinkingBlockStartEvent
        | ThinkingBlockDeltaEvent
        | ThinkingBlockEndEvent
        | DataBlockStartEvent
        | DataBlockDeltaEvent
        | DataBlockEndEvent
        | ModelCallEndEvent
        | Msg,
        None,
    ]:
        """推理入口点（可能被中间件包装）。

        如果注册了 on_reasoning 中间件，按链式顺序调用；
        否则直接执行 _reasoning_impl。
        """
        if not self._reasoning_middlewares:
            async for item in self._reasoning_impl(tool_choice=tool_choice):
                yield item
        else:

            async def execute_chain(
                index: int = 0,
                tool_choice: ToolChoice = tool_choice,
            ) -> AsyncGenerator:
                """递归执行 on_reasoning 中间件链。"""
                if index >= len(self._reasoning_middlewares):
                    async for item in self._reasoning_impl(
                        tool_choice=tool_choice,
                    ):
                        yield item
                else:
                    mw = self._reasoning_middlewares[index]
                    input_kwargs = {"tool_choice": tool_choice}

                    async def next_handler(**kwargs: Any) -> AsyncGenerator:
                        async for item in execute_chain(index + 1, **kwargs):
                            yield item

                    async for item in mw.on_reasoning(
                        agent=self,
                        input_kwargs=input_kwargs,
                        next_handler=next_handler,
                    ):
                        yield item

            async for item in execute_chain():
                yield item

    async def _reasoning_impl(
        self,
        tool_choice: ToolChoice | None = None,
    ) -> AsyncGenerator[
        ModelCallStartEvent
        | TextBlockStartEvent
        | TextBlockDeltaEvent
        | TextBlockEndEvent
        | ToolCallBlock
        | ToolCallDeltaEvent
        | ToolCallEndEvent
        | ThinkingBlockStartEvent
        | ThinkingBlockDeltaEvent
        | ThinkingBlockEndEvent
        | DataBlockStartEvent
        | DataBlockDeltaEvent
        | DataBlockEndEvent
        | ModelCallEndEvent
        | Msg,
        None,
    ]:
        """推理的核心实现 —— 调用模型并产出流式事件。

        流程：
        1. 发送 ModelCallStartEvent
        2. 准备模型输入（消息 + 工具 schema）
        3. 调用模型（支持流式和非流式）
        4. 将模型响应转换为事件流
        5. 如果模型未生成工具调用，产出 AssistantMsg 作为最终结果

        Args:
            tool_choice:
                可选的工具选择策略，用于控制模型的工具调用行为
        """

        # 发送模型调用开始事件
        yield ModelCallStartEvent(
            reply_id=self.state.reply_id,
            model_name=self.model.model,
        )

        # 准备聊天模型的输入参数（消息列表和工具列表）
        kwargs = await self._prepare_model_input()

        # 调用聊天模型
        res = await self._call_model(
            tool_choice=tool_choice,
            **kwargs,
        )

        # 追踪各内容块的 ID，用于生成正确的 start/delta/end 事件序列
        block_ids: dict = {"text": None, "thinking": None, "tools": []}
        completed_response: ChatResponse | None = None

        # 检查是否为流式响应（async generator）
        if inspect.isasyncgen(res):
            async for chunk in res:
                # 最后一个 chunk 包含完整响应（含 usage 等元信息）
                if chunk.is_last:
                    completed_response = chunk

                else:
                    # 将流式 chunk 转换为事件
                    async for evt in self._convert_chat_response_to_event(
                        block_ids,
                        chunk,
                    ):
                        yield evt

        elif isinstance(res, ChatResponse):
            # 非流式响应：直接使用完整响应
            completed_response = res
            async for evt in self._convert_chat_response_to_event(
                block_ids,
                res,
            ):
                yield evt

        # 发送剩余活跃内容块的结束事件
        if block_ids["text"] is not None:
            yield TextBlockEndEvent(
                reply_id=self.state.reply_id,
                block_id=block_ids["text"],
            )
        if block_ids["thinking"] is not None:
            yield ThinkingBlockEndEvent(
                reply_id=self.state.reply_id,
                block_id=block_ids["thinking"],
            )
        for tool_call_id in block_ids["tools"]:
            yield ToolCallEndEvent(
                reply_id=self.state.reply_id,
                tool_call_id=tool_call_id,
            )

        # 发送模型调用结束事件（含 token 用量信息）
        yield ModelCallEndEvent(
            reply_id=self.state.reply_id,
            input_tokens=completed_response.usage.input_tokens
            if completed_response.usage
            else 0,
            output_tokens=completed_response.usage.output_tokens
            if completed_response.usage
            else 0,
        )

        # 将模型响应保存到上下文
        self._save_to_context(
            list(completed_response.content),
            completed_response.usage,
        )

        # 如果模型没有生成工具调用，直接返回最终消息
        if not any(
            isinstance(_, ToolCallBlock) for _ in completed_response.content
        ):
            last_ctx = self._get_last_msg()
            final_usage = (
                Usage(
                    input_tokens=last_ctx.usage.input_tokens,
                    output_tokens=last_ctx.usage.output_tokens,
                )
                if last_ctx is not None and last_ctx.usage is not None
                else None
            )
            yield AssistantMsg(
                id=self.state.reply_id,
                name=self.name,
                content=list(completed_response.content),
                usage=final_usage,
            )

    async def _check_incoming_event(
        self,
        event: UserConfirmResultEvent | ExternalExecutionResultEvent | None,
    ) -> bool:
        """检查 agent 是否正在等待传入的事件，如果不匹配则抛出错误。

        该方法会检查上下文中最新的 assistant 消息中的工具调用状态：
        - state=ASKING：等待用户确认
        - state=SUBMITTED 且无对应 tool_result：等待外部执行结果

        Args:
            event:
                待检查的传入事件

        Raises:
            ValueError:
                如果 agent 不需要等待事件但收到了事件，
                或者事件中的工具调用 ID 与等待的不匹配

        Returns:
            如果 agent 正在等待该事件（即本次调用是上一次回复的继续），
            返回 True；否则返回 False，表示需要开启新的回复流程
        """
        awaiting_confirmations = []
        awaiting_external_executions = []

        last_msg = self._get_last_msg()
        if last_msg:
            # 已完成的工具结果 ID 集合
            tool_result_ids = [
                _.id for _ in last_msg.get_content_blocks("tool_result")
            ]

            for tool_call in last_msg.get_content_blocks("tool_call"):
                if tool_call.state == ToolCallState.ASKING:
                    # 等待用户确认
                    awaiting_confirmations.append(tool_call.id)
                elif (
                    tool_call.state == ToolCallState.SUBMITTED
                    and tool_call.id not in tool_result_ids
                ):
                    # 已提交但还没有结果，即等待外部执行
                    awaiting_external_executions.append(tool_call.id)

        # 需要等待事件但没有收到
        if event is None and (
            awaiting_confirmations or awaiting_external_executions
        ):
            raise ValueError(
                f"Agent 正在等待 {len(awaiting_confirmations)} 个工具调用"
                f"的用户确认和 {len(awaiting_external_executions)} 个"
                f"工具调用的外部执行结果，但没有收到事件。",
            )

        if isinstance(event, UserConfirmResultEvent):
            if not awaiting_confirmations:
                raise ValueError(
                    f"Agent 没有在等待用户确认，"
                    f"但收到了 UserConfirmResultEvent: {event}",
                )

            # 检查事件中包含的工具调用 ID 是否与等待的匹配
            extra_ids = set(
                _.tool_call.id for _ in event.confirm_results
            ) - set(awaiting_confirmations)
            if extra_ids:
                raise ValueError(
                    f"收到的 UserConfirmResultEvent 包含不在等待确认列表"
                    f"中的工具调用 ID: {extra_ids}",
                )

        if isinstance(event, ExternalExecutionResultEvent):
            if not awaiting_external_executions:
                raise ValueError(
                    f"Agent 没有在等待外部执行结果，"
                    f"但收到了 ExternalExecutionResultEvent: {event}",
                )

            # 检查事件中包含的工具结果 ID 是否与等待的匹配
            extra_ids = set(_.id for _ in event.execution_results) - set(
                awaiting_external_executions,
            )
            if extra_ids:
                raise ValueError(
                    f"收到的 ExternalExecutionResultEvent 包含不在等待"
                    f"列表中的工具调用 ID: {extra_ids}",
                )

        return event is not None

    async def _handle_incoming_event(
        self,
        event: UserConfirmResultEvent | ExternalExecutionResultEvent | None,
    ) -> AsyncGenerator[
        ToolResultStartEvent
        | ToolResultTextDeltaEvent
        | ToolResultDataDeltaEvent
        | ToolResultEndEvent,
        None,
    ]:
        """处理传入的外部事件并更新上下文。

        支持两种事件类型：
        - UserConfirmResultEvent：处理用户对工具调用的确认/拒绝
        - ExternalExecutionResultEvent：处理外部执行返回的工具结果

        Args:
            event:
                待处理的传入事件

        Yields:
            处理过程中生成的事件（工具结果的各种事件）
        """
        # 没有事件或上下文为空，直接返回
        if event is None or len(self.state.context) == 0:
            return

        if isinstance(event, UserConfirmResultEvent):
            # 构建已确认工具调用的快速查找字典
            confirmed_tool_calls = {
                _.tool_call.id: _ for _ in event.confirm_results
            }

            # 遍历最新消息中的工具调用，更新状态
            last_msg = self.state.context[-1]
            for tool_call in last_msg.get_content_blocks("tool_call"):
                if len(confirmed_tool_calls) == 0:
                    break

                if tool_call.id in confirmed_tool_calls:
                    confirmation = confirmed_tool_calls[tool_call.id]
                    if confirmation.confirmed:
                        # 用户确认：更新状态为 ALLOWED，等待下一步执行
                        self._update_tool_call_state(
                            tool_call.id,
                            ToolCallState.ALLOWED,
                        )

                        # 如果允许用户修改，更新工具名称和输入参数
                        tool_call.name = confirmation.tool_call.name
                        tool_call.input = confirmation.tool_call.input

                        # 如果用户接受了建议的权限规则，添加到引擎中
                        if confirmation.rules:
                            for rule in confirmation.rules:
                                self._engine.add_rule(rule)

                    else:
                        # 用户拒绝：产出错误结果事件
                        async for evt in self._handle_error_tool_call(
                            tool_call,
                            message=(
                                "<system-reminder>工具 "
                                f'"{tool_call.name}" 的执行被用户拒绝！'
                                "</system-reminder>"
                            ),
                            state=ToolResultState.DENIED,
                        ):
                            yield evt

                    # 从待处理列表中移除
                    confirmed_tool_calls.pop(tool_call.id)

        elif isinstance(event, ExternalExecutionResultEvent):
            # 直接将外部执行结果追加到上下文
            for tool_result in event.execution_results:
                async for evt in self._convert_tool_chunk_to_event(
                    tool_result.id,
                    tool_result.output,
                ):
                    yield evt

                yield ToolResultEndEvent(
                    reply_id=self.state.reply_id,
                    tool_call_id=tool_result.id,
                    state=tool_result.state,
                )

                self._save_to_context([tool_result])

                # 更新工具调用状态为已完成
                self._update_tool_call_state(
                    tool_result.id,
                    ToolCallState.FINISHED,
                )

        else:
            raise ValueError(f"无效的事件类型: {event}")

    async def _handle_incoming_messages(
        self,
        msgs: Msg | list[Msg] | None,
    ) -> None:
        """在推理-执行循环开始前检查并处理传入的消息。

        校验规则：
        - 消息必须是 user 或 assistant 角色
        - 不能包含 tool_call、tool_result 或 thinking 内容块

        Args:
            msgs:
                待处理的传入消息

        Raises:
            ValueError:
                如果消息不符合上述规则
        """
        if msgs:
            copied_msgs: list = deepcopy(msgs)
            if isinstance(copied_msgs, Msg):
                copied_msgs = [copied_msgs]
            for msg in copied_msgs:
                if (
                    not isinstance(msg, Msg)
                    or msg.role == "system"
                    or msg.has_content_blocks(
                        ["tool_call", "tool_result", "thinking"],
                    )
                ):
                    raise ValueError(
                        f"输入中的消息无效: {msg}。"
                        f"消息必须是 Msg 对象，角色为 'user' 或 'assistant'，"
                        f"且不能包含工具调用、工具结果或思考块。",
                    )

                self.state.context.append(msg)

    async def _batch_tool_calls(self) -> list[_ToolCallBatch]:
        """将工具调用分成若干个按顺序执行或并发执行的批次。

        分批规则基于工具的 ``is_concurrency_safe`` 和 ``is_read_only`` 属性：
        - 并发安全的工具归入 "concurrent" 批次
        - 非并发安全的工具归入 "sequential" 批次
        - 未注册或不可用的工具视为并发安全（因为它们不会产生副作用并阻塞执行）

        Returns:
            ToolCallBatch 列表，每个批次指定了执行类型和包含的工具调用
        """
        # 获取所有尚未有对应结果且状态为 PENDING/ALLOWED 的工具调用
        tool_calls = self._get_executable_tool_calls()

        # 根据工具是否支持并发执行进行分批
        batches: list[_ToolCallBatch] = []
        for tool_call in tool_calls:
            tool = await self.toolkit.get_tool(tool_call.name)

            # 未注册或不可用的工具视为并发安全的，
            # 因为它们不会产生副作用
            if tool is None or tool.is_concurrency_safe:
                if len(batches) == 0 or batches[-1].type != "concurrent":
                    batches.append(
                        _ToolCallBatch(
                            type="concurrent",
                            tool_calls=[tool_call],
                        ),
                    )
                else:
                    batches[-1].tool_calls.append(tool_call)
            else:
                if len(batches) == 0 or batches[-1].type != "sequential":
                    batches.append(
                        _ToolCallBatch(
                            type="sequential",
                            tool_calls=[tool_call],
                        ),
                    )
                else:
                    batches[-1].tool_calls.append(tool_call)

        return batches

    async def _execute_sequential_tool_calls(
        self,
        tool_calls: list[ToolCallBlock],
    ) -> AsyncGenerator[
        RequireUserConfirmEvent
        | RequireExternalExecutionEvent
        | ToolResultStartEvent
        | ToolResultTextDeltaEvent
        | ToolResultDataDeltaEvent
        | ToolResultEndEvent,
        None,
    ]:
        """顺序执行给定的工具调用并产出事件。

        在顺序模式下，如果执行过程中产出了 RequireUserConfirmEvent 或
        RequireExternalExecutionEvent，执行会立即暂停，等待外部触发事件。

        Args:
            tool_calls:
                待顺序执行的工具调用列表

        Yields:
            工具调用执行过程中生成的事件
        """
        break_execution = False
        for tool_call in tool_calls:
            async for evt in self._execute_tool_call(tool_call):
                yield evt
                if isinstance(
                    evt,
                    (
                        RequireUserConfirmEvent,
                        RequireExternalExecutionEvent,
                    ),
                ):
                    # 遇到需要外部交互的工具调用时中断执行
                    break_execution = True
                    break
            if break_execution:
                break

    async def _execute_concurrent_tool_calls(
        self,
        tool_calls: list[ToolCallBlock],
    ) -> AsyncGenerator[
        RequireUserConfirmEvent
        | RequireExternalExecutionEvent
        | ToolResultStartEvent
        | ToolResultTextDeltaEvent
        | ToolResultDataDeltaEvent
        | ToolResultEndEvent,
        None,
    ]:
        """并发执行给定的工具调用并产出事件。

        所有工具调用会同时执行。如果其中一个或多个失败，其余的工具调用
        **不会**被取消，会继续运行到完成。所有工具调用完成后，所有异常
        会被收集为 :py:exc:`ExceptionGroup` 一起抛出，以便调用方逐个检查
        每个失败。

        事件流保证完整：循环只有在收到 gather 任务放置的哨兵值后才会退出，
        这意味着在生成器返回之前，所有 worker 的 ``queue.put`` 都已经完成。

        Args:
            tool_calls:
                待并发执行的工具调用列表

        Yields:
            工具调用执行过程中生成的事件

        Raises:
            ExceptionGroup:
                当至少一个工具调用抛出异常时，在所有调用完成后抛出
        """
        # 哨兵对象，用于标记所有 worker 任务已完成且所有事件已入队
        sentinel = object()

        # 创建异步队列，收集所有并发 worker 的事件
        queue: Queue = Queue()

        async def _run_all() -> list[BaseException | None]:
            """并发运行所有工具调用，完成后推送哨兵值。

            Returns:
                每个工具调用对应一个元素，None 表示成功，
                Exception 表示该工具调用抛出的异常
            """
            # return_exceptions=True 确保即使部分任务失败，
            # 其余任务仍继续运行，异常作为返回值而非重新抛出
            results = await asyncio.gather(
                *[self._into_queue(tc, queue) for tc in tool_calls],
                return_exceptions=True,
            )
            # 哨兵在 gather 返回后才放置，保证 _into_queue 中的
            # 所有 queue.put 都已经完成
            await queue.put(sentinel)
            return results  # type: ignore[return-value]

        gather_task = asyncio.create_task(_run_all())

        # 从队列中消费事件，直到遇到哨兵值
        while True:
            event = await queue.get()
            if event is sentinel:
                break
            yield event

        # 所有任务完成后，收集并重新抛出异常
        results = await gather_task
        exceptions = [r for r in results if isinstance(r, Exception)]
        if exceptions:
            raise ExceptionGroup(
                "一个或多个工具调用抛出了异常",
                exceptions,
            )

    async def _into_queue(
        self,
        tool_call: ToolCallBlock,
        queue: Queue,
    ) -> None:
        """执行单个工具调用并将所有事件转发到队列中。

        该方法是并发执行的入口，每个工具调用会作为独立的协程运行，
        并将产出的事件放入共享队列。

        Args:
            tool_call:
                待执行的工具调用
            queue:
                收集所有并发 worker 事件的共享异步队列
        """
        async for evt in self._execute_tool_call(tool_call):
            await queue.put(evt)

    async def _execute_tool_call(
        self,
        tool_call: ToolCallBlock,
    ) -> AsyncGenerator[
        RequireUserConfirmEvent
        | RequireExternalExecutionEvent
        | ToolResultStartEvent
        | ToolResultTextDeltaEvent
        | ToolResultDataDeltaEvent
        | ToolResultEndEvent,
        None,
    ]:
        """执行单个工具调用的完整生命周期，包含权限检查和上下文管理。

        生命周期流程：
        1. **输入验证**：检查工具可用性 → JSON 解析 → Schema 验证
        2. **权限检查**：通过 PermissionEngine 判断是否允许执行
        3. **权限处理**：
           - ASK/PASSTHROUGH：产出 RequireUserConfirmEvent，等待用户确认
           - DENY：产出错误结果
           - ALLOW：进入实际执行
        4. **实际执行**：委托给 _acting 方法（中间件钩子点）
        5. **结果截断**：如果结果超过 token 限制，进行截断并卸载

        Args:
            tool_call:
                待执行的工具调用块

        Yields:
            工具调用执行过程中生成的事件
        """
        # ===================================================================
        # 步骤 1：检查并解析工具调用输入
        #  - 失败：直接返回错误消息给 agent
        #  - 成功：继续权限检查和工具执行
        # ===================================================================
        try:
            # 检查工具是否可用（是否存在且属于已激活的工具组）
            tool = await self.toolkit.check_tool_available(
                tool_call.name,
                self.state.tool_context.activated_groups,
            )

            # 尝试用工具的 JSON Schema 解析输入
            parsed_input = _json_loads_with_repair(
                tool_call.input,
                tool.input_schema,
            )

            # 用 JSON Schema 验证解析后的输入
            # TODO: 或许可以在运行时混合验证错误逻辑
            try:
                jsonschema.validate(parsed_input, tool.input_schema)
            except jsonschema.ValidationError as e:
                raise AgentOrientedException(
                    f"工具 '{tool_call.name}' 的输入验证失败: "
                    f"{e.message}",
                ) from e

        # 以下异常表示：
        #  - 找不到工具
        #  - 工具不可用
        #  - 输入解析失败
        except AgentOrientedException as e:
            # 将错误包装为工具结果返回给 agent
            async for evt in self._handle_error_tool_call(
                tool_call,
                e.message,
                state=ToolResultState.ERROR,
            ):
                yield evt

            return

        # ===================================================================
        # 步骤 2：通过工具集和权限引擎进行权限检查
        # ===================================================================
        if tool_call.state == ToolCallState.ALLOWED:
            # 已经被用户确认允许，跳过权限检查
            decision = PermissionDecision(
                behavior=PermissionBehavior.ALLOW,
                message="已被用户确认允许。",
            )
        else:
            decision = await self._engine.check_permission(
                tool,
                parsed_input,
            )

        # ===================================================================
        # 步骤 3：根据权限决策处理并执行
        # ===================================================================

        # 情况 1：需要用户确认
        if decision.behavior in [
            PermissionBehavior.ASK,
            PermissionBehavior.PASSTHROUGH,
        ]:
            # 将工具调用状态设为"请求确认"
            # **注意**：状态更新必须在产出事件之前完成
            self._update_tool_call_state(
                tool_call.id,
                ToolCallState.ASKING,
            )

            tool_call.suggested_rules = decision.suggested_rules or []
            yield RequireUserConfirmEvent(
                reply_id=self.state.reply_id,
                tool_calls=[tool_call],
            )
            return

        # 情况 2：被权限系统拒绝
        if decision.behavior == PermissionBehavior.DENY:
            async for evt in self._handle_error_tool_call(
                tool_call,
                decision.message,
                state=ToolResultState.DENIED,
            ):
                yield evt

            return

        # 情况 3：被权限系统允许，执行工具调用并产出事件
        if decision.behavior == PermissionBehavior.ALLOW:
            self._update_tool_call_state(
                tool_call.id,
                ToolCallState.ALLOWED,
            )
            # 发送开始事件
            yield ToolResultStartEvent(
                reply_id=self.state.reply_id,
                tool_call_id=tool_call.id,
                tool_call_name=tool_call.name,
            )
            # 如果是外部工具，产出外部执行请求事件
            if tool.is_external_tool:
                # 在产出事件之前将状态更新为"已提交"，
                # 因为外部循环在收到此事件后会立即 break，
                # 阻止了 yield 之后代码的执行
                self._update_tool_call_state(
                    tool_call.id,
                    ToolCallState.SUBMITTED,
                )
                yield RequireExternalExecutionEvent(
                    reply_id=self.state.reply_id,
                    tool_calls=[tool_call],
                )
                return

            # ================================================================
            # 步骤 4：将原始执行委托给 _acting（中间件钩子点）
            # ================================================================
            async for chunk in self._acting(tool_call):
                # ToolResponse 是最后一个且完整的工具结果
                if isinstance(chunk, ToolResponse):
                    tool_result_block = ToolResultBlock(
                        id=tool_call.id,
                        name=tool_call.name,
                        output=[TextBlock(text=chunk.content)]
                        if isinstance(chunk.content, str)
                        else chunk.content,
                        state=chunk.state,
                    )

                    # ========================================================
                    # 步骤 5：如果工具结果超过 token 限制，进行截断
                    # ========================================================
                    (
                        reserved_tool_result_block,
                        offload_tool_result_block,
                    ) = await self._split_tool_result_for_compression(
                        tool_result_block,
                    )

                    # 如果有被卸载的部分，在保留的上下文中附加提醒信息
                    if offload_tool_result_block is not None:
                        reminder = (
                            "\n<<<已截断>>>\n<system-reminder>"
                            "由于上下文限制，剩余内容已被省略。"
                            "{offload_reminder}"
                            "</system-reminder>"
                        )

                        offload_reminder = ""
                        if self.offloader:
                            path = await self.offloader.offload_tool_result(
                                self.state.session_id,
                                offload_tool_result_block,
                            )

                            offload_reminder = (
                                f" 你可以引用 '{path}' 中的文件"
                                f"来获取被截断的内容。"
                            )

                        reminder = reminder.format(
                            offload_reminder=offload_reminder,
                        )

                        # 将提醒信息插入到工具结果输出的末尾
                        if isinstance(reserved_tool_result_block.output, str):
                            reserved_tool_result_block.output += reminder

                        elif len(
                            reserved_tool_result_block.output,
                        ) > 0 and isinstance(
                            reserved_tool_result_block.output[-1],
                            TextBlock,
                        ):
                            reserved_tool_result_block.output[
                                -1
                            ].text += reminder

                        else:
                            reserved_tool_result_block.output += [
                                TextBlock(text=reminder),
                            ]

                    # 保存到上下文，结束工具调用的生命周期
                    self._save_to_context([reserved_tool_result_block])
                    self._update_tool_call_state(
                        tool_call.id,
                        ToolCallState.FINISHED,
                    )
                    # 产出工具结果结束事件
                    yield ToolResultEndEvent(
                        reply_id=self.state.reply_id,
                        tool_call_id=tool_call.id,
                        state=chunk.state,
                    )

                else:
                    # 中间 ToolChunk —— 转换为流式事件
                    async for evt in self._convert_tool_chunk_to_event(
                        tool_call.id,
                        chunk.content,
                    ):
                        yield evt

            return

        raise ValueError(
            f"无效的权限决策行为: {decision.behavior}",
        )

    async def _acting(
        self,
        tool_call: ToolCallBlock,
    ) -> AsyncGenerator["ToolChunk | ToolResponse", None]:
        """原始工具执行入口点（可能被中间件包装）。

        此方法是 ``on_acting`` 中间件的钩子点。它会委托给
        :meth:`_acting_impl`，后者直接包装 ``toolkit.call_tool``。
        权限检查和上下文写入**不**在此方法中 —— 它们由
        :meth:`_execute_tool_call` 在此调用之前和之后处理。

        Args:
            tool_call:
                待执行的工具调用块

        Yields:
            中间的 :class:`~agentscope.tool.ToolChunk` 对象，
            最终以 :class:`~agentscope.tool.ToolResponse` 结尾
        """
        if not self._acting_middlewares:
            async for item in self._acting_impl(tool_call):
                yield item
        else:

            async def execute_chain(
                index: int = 0,
                tool_call: ToolCallBlock = tool_call,
            ) -> AsyncGenerator:
                """递归执行 on_acting 中间件链。"""
                if index >= len(self._acting_middlewares):
                    async for item in self._acting_impl(tool_call):
                        yield item
                else:
                    mw = self._acting_middlewares[index]
                    input_kwargs = {"tool_call": tool_call}

                    async def next_handler(**kwargs: Any) -> AsyncGenerator:
                        async for item in execute_chain(index + 1, **kwargs):
                            yield item

                    async for item in mw.on_acting(
                        agent=self,
                        input_kwargs=input_kwargs,
                        next_handler=next_handler,
                    ):
                        yield item

            async for item in execute_chain():
                yield item

    async def _acting_impl(
        self,
        tool_call: ToolCallBlock,
    ) -> AsyncGenerator["ToolChunk | ToolResponse", None]:
        """工具执行的核心逻辑。

        包装 :meth:`~agentscope.tool.Toolkit.call_tool` 并原样产出其输出。
        **不**执行权限检查或写入 agent 上下文 —— 这些职责属于
        :meth:`_execute_tool_call`。

        .. note::
            设置了 ``is_state_injected=True`` 的工具会接收到实时的
            ``agent.state`` 对象。通过 ``on_acting`` 中间件将此类工具
            卸载到后台任务可能导致并发状态修改。
            TODO: 阻止对注入状态的工具进行后台卸载。

        Args:
            tool_call:
                待执行的工具调用块

        Yields:
            中间的 :class:`~agentscope.tool.ToolChunk` 对象，
            最终以 :class:`~agentscope.tool.ToolResponse` 结尾
        """
        async for chunk in self.toolkit.call_tool(tool_call, self.state):
            yield chunk

    async def _handle_error_tool_call(
        self,
        tool_call: ToolCallBlock,
        message: str,
        state: ToolResultState,
    ) -> AsyncGenerator[
        ToolResultStartEvent
        | ToolResultTextDeltaEvent
        | ToolResultDataDeltaEvent
        | ToolResultEndEvent,
        None,
    ]:
        """快速处理非流式工具结果，并将工具调用的状态更新为"已完成"，
        结束其生命周期。

        适用于以下场景：
        - 工具输入验证失败（state=ERROR）
        - 工具调用被权限系统拒绝（state=DENIED）
        - 工具调用被用户拒绝（state=DENIED）

        Args:
            tool_call:
                出错的工具调用块
            message:
                返回的错误/拒绝消息
            state:
                工具结果的状态（error 或 denied）

        Yields:
            为错误工具调用生成的事件序列
        """

        yield ToolResultStartEvent(
            reply_id=self.state.reply_id,
            tool_call_id=tool_call.id,
            tool_call_name=tool_call.name,
        )

        result = ToolChunk(
            content=[TextBlock(text=message)],
            state=state,
        )

        # 将错误结果直接保存到上下文
        self._save_to_context(
            [
                ToolResultBlock(
                    id=tool_call.id,
                    name=tool_call.name,
                    output=message,
                    state=state,
                ),
            ],
        )

        # 将工具结果转换为流式事件
        async for evt in self._convert_tool_chunk_to_event(
            tool_call.id,
            result.content,
        ):
            yield evt

        yield ToolResultEndEvent(
            reply_id=self.state.reply_id,
            tool_call_id=tool_call.id,
            state=state,
        )

        # 更新工具调用状态为已完成
        self._update_tool_call_state(
            tool_call.id,
            ToolCallState.FINISHED,
        )

    # =======================================================================
    # 上下文管理相关方法
    # =======================================================================

    async def _split_context_for_compression(
        self,
        to_reserved_tokens: float,
        tools: list[dict],
    ) -> tuple[list[Msg], list[Msg]]:
        """将上下文分为"待压缩"和"保留"两部分。

        从最新的消息开始反向遍历，找到使保留部分 token 数不超过
        ``to_reserved_tokens`` 的最早位置作为分割点。
        边界消息会进一步按内容块粒度拆分，确保不会在配对的
        tool_call 和 tool_result 之间切断。

        Args:
            to_reserved_tokens:
                保留部分允许的最大 token 数
            tools:
                工具 JSON Schema 列表，用于 token 计数

        Returns:
            一个元组：(待压缩的消息列表, 保留的消息列表)
        """

        # 系统提示词
        system_msg = [
            SystemMsg(name="system", content=await self._get_system_prompt()),
        ]

        # 如果有当前摘要，追加到系统消息中
        if self.state.summary:
            system_msg.append(
                UserMsg("user", self.state.summary),
            )

        # 从最新的消息开始反向遍历，找到保留部分的分割点
        msg_index = len(self.state.context) - 1
        while msg_index >= 0:
            # 计算从 msg_index 之后的消息加上系统消息的 token 数
            reserved_tokens = await self.model.count_tokens(
                system_msg + self.state.context[msg_index:],
                tools,
            )
            # 如果保留部分的 token 数超过了限制
            if reserved_tokens >= to_reserved_tokens:
                break
            msg_index -= 1

        # 所有消息都在保留限制内，无需压缩
        if msg_index < 0:
            return [], deepcopy(self.state.context)

        # 分割上下文
        msgs_to_compress = self.state.context[:msg_index]
        msgs_to_reserve = self.state.context[msg_index + 1 :]
        boundary_msg = self.state.context[msg_index]

        # 处理边界消息 —— 尝试按内容块粒度进一步拆分
        boundary_msg_to_compress = deepcopy(boundary_msg)
        boundary_msg_to_reserve = deepcopy(boundary_msg)

        attempt_msg = deepcopy(boundary_msg)

        boundary_msg_content = boundary_msg.get_content_blocks()
        block_index = len(boundary_msg_content) - 1
        while block_index >= 0:
            attempt_msg.content = boundary_msg_content[block_index:]

            try_reserved = system_msg + [attempt_msg] + msgs_to_reserve
            reserved_tokens = await self.model.count_tokens(
                try_reserved,
                tools,
            )
            if reserved_tokens > to_reserved_tokens:
                break
            block_index -= 1

        # 调整 block_index，确保不会在配对的 tool_call 和
        # tool_result 之间切断

        # 检查保留部分是否有缺少对应 tool_call 的 tool_result
        remain_result_ids = {}
        for i in range(len(boundary_msg_content) - 1, block_index, -1):
            block = boundary_msg_content[i]
            if isinstance(block, ToolResultBlock):
                remain_result_ids[block.id] = i
            elif isinstance(block, ToolCallBlock):
                # 如果 tool_call 在保留部分，则对应的 tool_result
                # 不需要单独保留
                remain_result_ids.pop(block.id, None)

        # 找到保留部分中缺少对应 tool_call 的 tool_result 的最大索引，
        # 将其也保留
        if remain_result_ids:
            block_index = max(remain_result_ids.values())

        # 按内容块粒度拆分边界消息
        boundary_msg_to_compress.content = boundary_msg_content[
            : block_index + 1
        ]
        boundary_msg_to_reserve.content = boundary_msg_content[
            block_index + 1 :
        ]

        if len(boundary_msg_to_compress.content) > 0:
            msgs_to_compress += [boundary_msg_to_compress]

        if len(boundary_msg_to_reserve.content) > 0:
            msgs_to_reserve = [boundary_msg_to_reserve] + msgs_to_reserve

        return msgs_to_compress, msgs_to_reserve

    async def _clear_unreserved_read_cache(
        self,
        msgs_to_reserve: list[Msg],
    ) -> None:
        """清理未被保留的 Read 工具调用所引用的文件缓存。

        在上下文压缩后调用，释放那些不再被保留部分引用的已读文件缓存，
        以节省内存。

        Args:
            msgs_to_reserve:
                上下文压缩后保留的消息列表
        """
        reserved_paths: set[str] = set()
        for msg in msgs_to_reserve:
            for block in msg.get_content_blocks("tool_call"):
                if not (
                    isinstance(block, ToolCallBlock) and block.name == "Read"
                ):
                    continue

                try:
                    tool_input = _json_loads_with_repair(block.input)
                except Exception:  # pylint: disable=broad-exception-caught
                    continue

                file_path = tool_input.get("file_path")
                if isinstance(file_path, str):
                    reserved_paths.add(file_path)

        await self.state.tool_context.clean_file_cache(
            reserved_file_paths=reserved_paths,
        )

    async def _split_tool_result_for_compression(
        self,
        tool_result: ToolResultBlock,
    ) -> tuple[ToolResultBlock, ToolResultBlock | None]:
        """将工具结果按 token 限制进行截断拆分。

        如果工具结果的 token 数在限制范围内，不做拆分直接返回。
        否则，从末尾反向查找分割点，将结果分为"保留"和"卸载"两部分。

        Args:
            tool_result:
                待拆分的工具结果块

        Returns:
            一个元组：(保留在上下文中的部分, 要卸载的部分（如果有）)
        """
        n_tokens = await self.model.count_tokens(
            [AssistantMsg(self.name, content=tool_result.output)],
            None,
        )

        # 如果 token 数在限制范围内，直接返回原结果
        if n_tokens <= self.context_config.tool_result_limit:
            return tool_result, None

        # 使用副本进行 token 计数，避免修改原始数据
        copied_tool_result = deepcopy(tool_result)

        # 将字符串输出标准化为内容块列表
        if isinstance(copied_tool_result.output, str):
            copied_tool_result.output = [
                TextBlock(text=copied_tool_result.output),
            ]

        # 从末尾向前查找不会超过 token 限制的分割点
        boundary_index = 0
        for i in range(len(copied_tool_result.output) - 1, 0, -1):
            copied_tool_result.output = tool_result.output[:i]
            cur_tokens = await self.model.count_tokens(
                [
                    AssistantMsg(
                        self.name,
                        content=copied_tool_result.output,
                    ),
                ],
                None,
            )
            if cur_tokens < self.context_config.tool_result_limit:
                boundary_index = i
                break

        # 深拷贝保留和卸载的内容块
        reserved_blocks: list = [
            deepcopy(b) for b in tool_result.output[:boundary_index]
        ]
        offload_blocks: list = [
            deepcopy(b) for b in tool_result.output[boundary_index + 1 :]
        ]

        # 处理边界块：如果是文本块，可以按比例截断
        boundary_block = tool_result.output[boundary_index]
        if isinstance(boundary_block, TextBlock):
            truncated_text = boundary_block.text
            cur_tokens = await self.model.count_tokens(
                [AssistantMsg(self.name, content=reserved_blocks)],
                None,
            )
            cur_tokens_plus = await self.model.count_tokens(
                [
                    AssistantMsg(
                        self.name,
                        content=reserved_blocks + [boundary_block],
                    ),
                ],
                None,
            )
            # 按 token 比例截断文本
            token_delta = cur_tokens_plus - cur_tokens
            remaining_token_budget = (
                self.context_config.tool_result_limit - cur_tokens
            )
            if token_delta <= 0:
                reserved_tokens = (
                    len(truncated_text) if remaining_token_budget > 0 else 0
                )
            else:
                reserved_tokens = int(
                    remaining_token_budget / token_delta * len(truncated_text),
                )
            reserved_tokens = max(
                0,
                min(len(truncated_text), reserved_tokens),
            )

            reserved_text = truncated_text[:reserved_tokens]
            offload_text = truncated_text[reserved_tokens:]

            # 将保留的文本拼接到保留块列表的末尾
            if reserved_text:
                if (
                    len(reserved_blocks) > 0
                    and reserved_blocks[-1].type == "text"
                ):
                    reserved_blocks[-1].text += reserved_text

                else:
                    reserved_blocks.append(
                        TextBlock(text=reserved_text, id=boundary_block.id),
                    )

            # 将卸载的文本拼接到卸载块列表的开头
            if offload_text:
                if (
                    len(offload_blocks) > 0
                    and offload_blocks[0].type == "text"
                ):
                    offload_blocks[0].text = (
                        offload_text + offload_blocks[0].text
                    )

                else:
                    offload_blocks.insert(
                        0,
                        TextBlock(text=offload_text, id=boundary_block.id),
                    )

        else:
            # 非文本块（如 DataBlock）无法拆分，整体放入卸载部分
            offload_blocks.insert(0, boundary_block)

        if len(offload_blocks) == 0:
            return tool_result, None

        # 创建保留和卸载的 ToolResultBlock 实例
        reserved_tool_result = ToolResultBlock(
            id=tool_result.id,
            name=tool_result.name,
            output=reserved_blocks,
            state=tool_result.state,
        )
        offload_tool_result = ToolResultBlock(
            id=tool_result.id,
            name=tool_result.name,
            output=offload_blocks,
            state=tool_result.state,
        )

        return reserved_tool_result, offload_tool_result

    # ======================================================================
    # Agent 内部工具方法
    # ======================================================================
    async def _get_system_prompt(self) -> str:
        """获取 agent 的系统提示词。

        系统提示词由以下部分组成：
        1. 初始化时传入的 system_prompt
        2. 技能相关的指令（从 toolkit 中获取）
        3. 工作区 / offloader 相关的指令
        4. 应用 system_prompt 中间件的转换结果

        Returns:
            拼接并处理后的完整系统提示词字符串
        """
        prompt = [self._system_prompt]

        # 技能相关指令
        skill_instructions = await self.toolkit.get_skill_instructions(
            self.state.tool_context.activated_groups,
        )
        if skill_instructions:
            prompt.append(skill_instructions)

        # 工作区和卸载器指令
        if isinstance(self.offloader, WorkspaceBase):
            offload_instructions = await self.offloader.get_instructions()
            if offload_instructions:
                prompt.append(offload_instructions)

        result = "\n".join(prompt)

        # 顺序应用 system_prompt 中间件（转换器模式）
        for mw in self._system_prompt_middlewares:
            result = await mw.on_system_prompt(self, result)

        return result

    async def _prepare_model_input(self) -> dict[str, Any]:
        """根据当前上下文统一准备聊天模型的输入参数。

        Returns:
            包含 "messages" 和 "tools" 两个键的字典，
            可直接作为 ``**kwargs`` 传递给模型
        """
        # 系统提示词
        messages = [
            SystemMsg(name="system", content=await self._get_system_prompt()),
        ]
        # 压缩后的摘要（如果有）
        if self.state.summary:
            messages.append(
                UserMsg(name="user", content=self.state.summary),
            )
        # 对话上下文
        messages.extend(self.state.context)

        # 获取工具 schema 列表
        tools = await self.toolkit.get_tool_schemas(
            self.state.tool_context.activated_groups,
        )

        return {
            "messages": messages,
            "tools": tools,
        }

    async def _call_model(
        self,
        messages: list[Msg],
        tools: list[dict],
        tool_choice: ToolChoice | None = None,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        """执行模型推理，包含重试逻辑和中间件支持。

        重试策略：
        1. 优先使用主模型，按 ``max_retries`` 配置进行重试
        2. 主模型所有尝试都失败后，切换到 fallback 模型继续重试
        3. 所有模型均失败后，抛出最后一个异常

        Args:
            messages:
                输入给模型的消息列表
            tools:
                工具的函数 schema 列表
            tool_choice:
                可选的工具选择策略

        Returns:
            - 非流式模型：返回 ChatResponse
            - 流式模型：返回 AsyncGenerator，产出 ChatResponse chunk
        """
        models = [self.model]

        # 如果配置了 fallback 模型，添加到候补列表中
        if self.model_config.fallback_model:
            models.append(self.model_config.fallback_model)

        last_exception = None
        # max_retries 是初始调用之外的额外重试次数（映射
        # ChatModelBase.max_retries），因此每个模型的总尝试次数为
        # max_retries + 1
        for index, model in enumerate(models):
            if index > 0:
                logger.info(
                    "切换到 fallback 模型 '%s'",
                    model.model,
                )

            for attempt in range(self.model_config.max_retries + 1):
                try:
                    # 应用 on_model_call 中间件包装实际的模型调用
                    if not self._model_call_middlewares:
                        return await model(
                            messages=messages,
                            tools=tools,
                            tool_choice=tool_choice,
                        )
                    else:
                        # pylint: disable=cell-var-from-loop
                        async def execute_chain(
                            index: int = 0,
                            current_model: ChatModelBase = model,
                            messages: list[Msg] = messages,
                            tools: list[dict] = tools,
                            tool_choice: ToolChoice = tool_choice,
                        ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
                            """执行 on_model_call 中间件链。"""
                            if index >= len(self._model_call_middlewares):
                                return await current_model(
                                    messages=messages,
                                    tools=tools,
                                    tool_choice=tool_choice,
                                )
                            else:
                                mw = self._model_call_middlewares[index]
                                input_kwargs = {
                                    "current_model": current_model,
                                    "messages": messages,
                                    "tools": tools,
                                    "tool_choice": tool_choice,
                                }

                                async def next_handler(
                                    **kwargs: Any,
                                ) -> (
                                    ChatResponse
                                    | AsyncGenerator[ChatResponse, None]
                                ):
                                    # pylint: disable=cell-var-from-loop
                                    return await execute_chain(
                                        index + 1,
                                        **kwargs,
                                    )

                                return await mw.on_model_call(
                                    agent=self,
                                    input_kwargs=input_kwargs,
                                    next_handler=next_handler,
                                )

                        return await execute_chain()
                except Exception as e:
                    last_exception = e
                    # 只有当还有剩余重试次数时才记录 "Retrying" 日志。
                    # 当 max_retries=0 或最后一次重试已用完时，
                    # 外层循环要么切换到 fallback 模型，要么抛出异常
                    if attempt < self.model_config.max_retries:
                        logger.warning(
                            "Agent %s 调用模型 %s 失败。"
                            "正在重试 (%d/%d)...",
                            self.name,
                            model.model,
                            attempt + 1,
                            self.model_config.max_retries,
                        )
                    else:
                        logger.warning(
                            "Agent %s 的模型 %s 已耗尽全部 %d 次尝试。",
                            self.name,
                            model.model,
                            self.model_config.max_retries + 1,
                        )

        if last_exception:
            raise last_exception from None

        raise RuntimeError(
            "模型调用在重试后失败，但没有异常被抛出。",
        )

    def _update_tool_call_state(
        self,
        tool_call_id: str,
        state: ToolCallState,
    ) -> None:
        """更新工具调用的状态。

        此函数存在的原因是：由于代码中某些地方对内容块做了浅拷贝，
        直接修改可能不会反映到上下文中。此方法通过直接操作
        ``self.state.context`` 中的引用来确保状态更新生效。

        Args:
            tool_call_id:
                待更新状态的工具调用 ID
            state:
                工具调用的新状态
        """
        if len(self.state.context) == 0:
            return
        last_msg = self.state.context[-1]
        if last_msg.role != "assistant" or last_msg.name != self.name:
            return
        for block in last_msg.get_content_blocks():
            if isinstance(block, ToolCallBlock) and block.id == tool_call_id:
                block.state = state
                break

    def _save_to_context(
        self,
        blocks: Sequence[
            TextBlock
            | ThinkingBlock
            | ToolCallBlock
            | ToolResultBlock
            | DataBlock
        ],
        usage: ChatUsage | None = None,
    ) -> None:
        """将内容块保存到上下文。

        策略：
        - 如果上下文中最后一条消息也是当前 agent 的 assistant 消息，
          则追加到该消息中（合并多个回复片段）
        - 否则创建新的 AssistantMsg 并追加到上下文末尾

        新创建的 :class:`AssistantMsg` 使用 ``self.state.reply_id`` 作为
        其 id，确保一个回复对应一条消息，且消息 id 与流式事件中的
        ``reply_id`` 保持一致。

        Args:
            blocks:
                要保存的内容块序列
            usage:
                本次模型调用的 token 用量信息
        """
        msg_usage = (
            Usage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
            )
            if usage is not None
            else None
        )

        if len(self.state.context) == 0:
            self.state.context.append(
                AssistantMsg(
                    id=self.state.reply_id,
                    name=self.name,
                    content=list(blocks),
                    usage=msg_usage,
                ),
            )
        else:
            last_msg = self.state.context[-1]
            if last_msg.role == "assistant" and last_msg.name == self.name:
                # 与上一条 assistant 消息合并
                if isinstance(last_msg.content, str):
                    last_msg.content = [TextBlock(text=last_msg.content)]
                last_msg.content.extend(blocks)
                if msg_usage is not None:
                    if last_msg.usage is None:
                        last_msg.usage = msg_usage
                    else:
                        last_msg.usage.input_tokens += msg_usage.input_tokens
                        last_msg.usage.output_tokens += msg_usage.output_tokens
            else:
                self.state.context.append(
                    AssistantMsg(
                        id=self.state.reply_id,
                        name=self.name,
                        content=list(blocks),
                        usage=msg_usage,
                    ),
                )

    def _get_last_msg(self) -> Msg | None:
        """获取上下文中属于当前 agent 的最后一条消息。

        Returns:
            Agent 的最后一条 assistant 消息，如果没有则返回 None
        """
        if len(self.state.context) == 0:
            return None
        last_msg = self.state.context[-1]
        if last_msg.role == "assistant" and last_msg.name == self.name:
            return last_msg
        return None

    def _check_next_action(
        self,
    ) -> (
        tuple[Literal["exit"], Msg]
        | tuple[Literal["reasoning"], None]
        | tuple[Literal["acting"], None]
    ):
        """检查 agent 的下一步动作。

        定义了三种工具调用状态：
        - **等待中的工具调用**：等待外部事件（确认或外部执行结果），
          状态为 "asking" 或 "submitted"
        - **可执行的工具调用**：已被确认允许但尚未执行，状态为 "allowed"

        下一步动作决策矩阵：

        |                          | 有等待中的工具调用 | 无等待中的工具调用 |
        | ------------------------ | ----------------- | ----------------- |
        | 有可执行的工具调用       | 执行              | 执行              |
        | 无可执行的工具调用       | 退出 _reply      | 推理              |

        Returns:
            - ``("exit", Msg)``：有等待中的工具调用但无可执行的——
              agent 应退出 _reply 循环，等待外部事件
            - ``("reasoning", None)``：无等待中的也无可执行的——
              agent 应继续推理
            - ``("acting", None)``：有可执行的工具调用——agent 应执行它们
        """  # noqa: E501
        last_msg = self._get_last_msg()
        if last_msg is None:
            return "reasoning", None

        # 先根据已有结果过滤已完成的工具调用
        finished_ids = {
            _.id for _ in last_msg.get_content_blocks("tool_result")
        }
        unfinished_tool_calls = [
            _
            for _ in last_msg.get_content_blocks("tool_call")
            if _.id not in finished_ids
        ]

        # 分类：可执行的 vs 等待中的
        awaiting_tool_calls: list[ToolCallBlock] = []
        executable_tool_calls: list[ToolCallBlock] = []

        confirming_names, asking_names = [], []
        for _ in unfinished_tool_calls:
            if _.state in [ToolCallState.PENDING, ToolCallState.ALLOWED]:
                executable_tool_calls.append(_)

            elif _.state == ToolCallState.ASKING:
                asking_names.append(_.name)
                awaiting_tool_calls.append(_)

            elif _.state == ToolCallState.SUBMITTED:
                confirming_names.append(_.name)
                awaiting_tool_calls.append(_)

        # 有可执行的工具调用 → 执行
        if executable_tool_calls:
            return "acting", None

        # 等待中的工具调用 → 退出，生成等待提示消息
        if awaiting_tool_calls:
            evt = ["我正在等待 "]
            if asking_names:
                evt += [
                    f"对 {len(asking_names)} 个工具调用的用户确认",
                ]

            if confirming_names:
                if evt:
                    evt += ["，以及 "]
                evt += [
                    f"对 {len(confirming_names)} 个工具调用的外部执行结果",
                ]

            text = "".join(evt) + "。"

            return "exit", AssistantMsg(
                name=self.name,
                content=[TextBlock(text=text)],
            )

        # 既无可执行的也无等待中的 → 继续推理
        return "reasoning", None

    def _get_executable_tool_calls(self) -> list[ToolCallBlock]:
        """从最新消息中获取待执行的工具调用。

        排除条件：
        1. 已经有对应结果（tool_result）的工具调用
        2. 已经提交给外部执行且尚未返回的（state="submitted"）

        Returns:
            状态为 PENDING 或 ALLOWED 且无对应结果的工具调用列表
        """
        last_msg = self._get_last_msg()
        if last_msg is None:
            return []

        # 已有结果的工具调用 ID 集合
        result_ids = {_.id for _ in last_msg.get_content_blocks("tool_result")}
        # 没有对应结果的工具调用
        tool_calls_wo_results = [
            _
            for _ in last_msg.get_content_blocks("tool_call")
            if _.id not in result_ids
        ]

        # 过滤掉已提交外部执行的工具调用
        pending_tool_calls = [
            _
            for _ in tool_calls_wo_results
            if _.state
            in [
                ToolCallState.PENDING,
                ToolCallState.ALLOWED,
            ]
        ]
        return pending_tool_calls

    async def _convert_chat_response_to_event(
        self,
        block_ids: dict,
        chunk: ChatResponse,
    ) -> AsyncGenerator:
        """将 ChatResponse chunk 转换为 agent 事件序列。

        该方法使用 ``block_ids`` 字典追踪各内容块的 ID，确保正确生成
        start/delta/end 事件序列。对于同一个内容块：
        - 第一次出现时生成 StartEvent
        - 持续出现时生成 DeltaEvent
        - 不再出现时生成 EndEvent

        Args:
            block_ids:
                追踪内容块 ID 的字典：
                - "text"：文本块 ID
                - "thinking"：思考块 ID
                - "tools"：活跃工具调用 ID 列表
            chunk:
                待转换的 ChatResponse chunk
        """

        # 按类型分类内容块
        text_blocks, thinking_blocks, tool_call_blocks = [], [], []
        for block in chunk.content:
            if isinstance(block, TextBlock):
                text_blocks.append(block)
            elif isinstance(block, ThinkingBlock):
                thinking_blocks.append(block)
            elif isinstance(block, ToolCallBlock):
                tool_call_blocks.append(block)

        # 处理文本块
        if text_blocks:
            # 如果当前 chunk 有文本块但没有 text block id，
            # 生成 StartEvent 并分配新 ID
            if not block_ids.get("text"):
                block_ids["text"] = uuid.uuid4().hex
                yield TextBlockStartEvent(
                    reply_id=self.state.reply_id,
                    block_id=block_ids["text"],
                )
            # 使用已有的 text block id 生成 DeltaEvent
            yield TextBlockDeltaEvent(
                reply_id=self.state.reply_id,
                block_id=block_ids["text"],
                delta="".join([_.text for _ in text_blocks]),
            )

        elif block_ids.get("text"):
            # 之前有文本块但当前 chunk 没有 → 结束文本块
            yield TextBlockEndEvent(
                reply_id=self.state.reply_id,
                block_id=block_ids["text"],
            )
            block_ids["text"] = None

        # 处理思考块（逻辑同上）
        if thinking_blocks:
            if not block_ids.get("thinking"):
                block_ids["thinking"] = uuid.uuid4().hex
                yield ThinkingBlockStartEvent(
                    reply_id=self.state.reply_id,
                    block_id=block_ids["thinking"],
                )
            yield ThinkingBlockDeltaEvent(
                reply_id=self.state.reply_id,
                block_id=block_ids["thinking"],
                delta="".join([_.thinking for _ in thinking_blocks]),
            )

        elif block_ids.get("thinking"):
            yield ThinkingBlockEndEvent(
                reply_id=self.state.reply_id,
                block_id=block_ids["thinking"],
            )
            block_ids["thinking"] = None

        # 处理当前 chunk 中存在的工具调用
        for tool_call in tool_call_blocks:
            # 新出现的工具调用 → StartEvent
            if tool_call.id not in block_ids["tools"]:
                block_ids["tools"].append(tool_call.id)
                yield ToolCallStartEvent(
                    reply_id=self.state.reply_id,
                    tool_call_id=tool_call.id,
                    tool_call_name=tool_call.name,
                )
            # 持续存在的 → DeltaEvent
            yield ToolCallDeltaEvent(
                reply_id=self.state.reply_id,
                tool_call_id=tool_call.id,
                delta=tool_call.input,
            )

        # 处理在前一个 chunk 中存在但当前 chunk 中消失的工具调用 → EndEvent
        finished_ids = set(block_ids["tools"]) - set(
            _.id for _ in tool_call_blocks
        )
        for finished_id in finished_ids:
            yield ToolCallEndEvent(
                reply_id=self.state.reply_id,
                tool_call_id=finished_id,
            )
            block_ids["tools"].remove(finished_id)

    async def _convert_tool_chunk_to_event(
        self,
        tool_call_id: str,
        output_blocks: str | List[TextBlock | DataBlock],
    ) -> AsyncGenerator:
        """将 ToolChunk 的输出转换为 agent 事件序列。

        支持两种输出格式：
        - 字符串：直接产出 ToolResultTextDeltaEvent
        - 内容块列表：遍历每个 TextBlock/DataBlock 产出对应事件

        Args:
            tool_call_id:
                对应的工具调用 ID
            output_blocks:
                工具输出的内容（字符串或内容块列表）
        """
        if isinstance(output_blocks, str):
            yield ToolResultTextDeltaEvent(
                reply_id=self.state.reply_id,
                tool_call_id=tool_call_id,
                delta=output_blocks,
            )
            return

        for block in output_blocks:
            if isinstance(block, TextBlock):
                yield ToolResultTextDeltaEvent(
                    reply_id=self.state.reply_id,
                    tool_call_id=tool_call_id,
                    delta=block.text,
                )

            elif isinstance(block, DataBlock):
                if isinstance(block.source, Base64Source):
                    yield ToolResultDataDeltaEvent(
                        reply_id=self.state.reply_id,
                        tool_call_id=tool_call_id,
                        media_type=block.source.media_type,
                        data=block.source.data,
                    )
                elif isinstance(block.source, URLSource):
                    yield ToolResultDataDeltaEvent(
                        reply_id=self.state.reply_id,
                        tool_call_id=tool_call_id,
                        media_type=block.source.media_type,
                        url=str(block.source.url),
                    )
