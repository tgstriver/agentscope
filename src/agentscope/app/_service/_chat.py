# -*- coding: utf-8 -*-
"""聊天服务模块

封装智能体执行和持久化逻辑。

这是针对会话运行智能体的唯一真实来源。
HTTP 聊天端点和唤醒调度器都调用 :meth:`ChatService.run`，
保证消息持久化、中间件连接和状态处理完全一致。

智能体产生的事件不通过此方法返回 — 它们在运行中发布到消息总线，
任何需要这些事件的客户端通过 ``GET /sessions/{sid}/stream`` SSE 端点订阅。
"""
from fastapi import HTTPException

from ..message_bus import MessageBus
from ..storage import StorageBase
from .._manager import BackgroundTaskManager, SchedulerManager
from ..workspace_manager import WorkspaceManagerBase
from ..middleware import (
    InboxMiddleware,
    StateChangeMiddleware,
    ToolOffloadMiddleware,
)
from .._types import AgentMiddlewareFactory, AgentToolFactory
from ._model import get_model
from ._toolkit import get_toolkit

from ..._logging import logger
from ...agent import Agent, ModelConfig
from ...event import (
    ReplyStartEvent,
    UserConfirmResultEvent,
    ExternalExecutionResultEvent,
)
from ...message import AssistantMsg, Msg, ToolCallState


class ChatService:
    """聊天服务类

    针对会话运行智能体，持久化输入/回复消息和更新的智能体状态。

    被 HTTP 聊天端点和唤醒调度器共享，因此两条路径通过完全相同的
    验证、组装和持久化逻辑。

    会话序列化和事件扇出都由 :class:`MessageBus` 处理：
    :meth:`bus.session_run` 获取分布式锁（保证跨所有进程每个会话
    最多一个聊天运行），:meth:`bus.session_publish_event` 将每个事件
    同时写入重放日志（供后加入的订阅者）和实时 Pub/Sub 频道。
    """

    def __init__(
        self,
        storage: StorageBase,
        workspace_manager: WorkspaceManagerBase,
        scheduler_manager: SchedulerManager,
        background_task_manager: BackgroundTaskManager,
        message_bus: MessageBus,
        extra_agent_middlewares: AgentMiddlewareFactory | None = None,
        extra_agent_tools: AgentToolFactory | None = None,
    ) -> None:
        """初始化聊天服务

        Args:
            storage: 应用存储后端
            workspace_manager: 提供每会话工作空间（工具、MCP、技能），
                               用于智能体组装
            scheduler_manager: 应用调度器 — 传递给 :func:`get_toolkit`
                                以便智能体工具包获得四个 ``Schedule*`` 工具
            background_task_manager: 跟踪卸载的长时间运行工具任务。
                                     也通过 :func:`get_toolkit` 提供
                                     :class:`TaskStop` 工具
            message_bus: 应用级消息总线。提供会话级分布式锁
                       （通过 :meth:`session_run`）、事件重放 + 实时扇出
                       （通过 :meth:`session_publish_event`）和收件箱投递
                       （通过 :class:`InboxMiddleware`）
            extra_agent_middlewares: 异步工厂，在每个聊天回合调用以产生
                                   用户/会话特定的中间件附加到智能体
            extra_agent_tools: 异步工厂，在每个聊天回合调用以产生
                             用户/会话特定的工具注册到工具包
        """
        self._storage = storage
        self._workspace_manager = workspace_manager
        self._scheduler_manager = scheduler_manager
        self._background_task_manager = background_task_manager
        self._message_bus = message_bus
        self._extra_agent_middlewares = extra_agent_middlewares
        self._extra_agent_tools = extra_agent_tools

    async def run(
        self,
        user_id: str,
        session_id: str,
        agent_id: str,
        input_msg: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | ExternalExecutionResultEvent
        | None = None,
    ) -> None:
        """驱动聊天运行直到完成

        持久化输入消息（情况 A）或将传入的继续事件应用到现有回复（情况 B），
        运行智能体同时将每个产生的事件发布到消息总线，
        完成时持久化重建的回复 ``Msg`` + 更新的智能体状态。

        会话序列化由总线的分布式锁（:meth:`MessageBus.session_run`）处理；
        事件通过 :meth:`MessageBus.session_publish_event` 同时持久化到
        重放日志和实时频道。异常被记录并吞噬，以便单个失败不会导致
        其触发器（HTTP 请求任务、唤醒调度器等）崩溃。

        Args:
            user_id: 认证调用者的用户 ID
            session_id: 目标会话 ID
            agent_id: 要运行的智能体
            input_msg: 以下之一：
                - ``Msg`` / ``list[Msg]``: 新用户消息（情况 A）
                - ``None``: 从当前状态继续 — 唤醒调度器在无新用户输入
                  但有待处理的收件箱内容需要清空时使用（情况 A 无输入）
                - ``UserConfirmResultEvent`` / ``ExternalExecutionResultEvent``:
                  恢复等待中的工具调用（情况 B）
        """
        try:
            await self._run_impl(user_id, session_id, agent_id, input_msg)
        except Exception as e:
            logger.exception(
                "ChatService.run failed for user_id=%s session_id=%s "
                "agent_id=%s, error=%s",
                user_id,
                session_id,
                agent_id,
                str(e),
            )

    async def _run_impl(
        self,
        user_id: str,
        session_id: str,
        agent_id: str,
        input_msg: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | ExternalExecutionResultEvent
        | None,
    ) -> None:
        """聊天运行的实际主体；被 :meth:`run` 包装用于错误吞噬

        分离出来以便 try/except 不会将每步逻辑埋在额外缩进层级中。
        """

        # =====================================================================
        # 1. 加载记录 + 解析工作空间（仅一次，以下复用）
        # =====================================================================
        # 提前拒绝缺失的记录并提供清晰的错误，以便下游组装代码
        # 可以依赖非 None 值。
        # =====================================================================
        agent_record = await self._storage.get_agent(user_id, agent_id)
        if agent_record is None:
            raise HTTPException(
                status_code=404,
                detail=f"Agent {agent_id!r} not found.",
            )
        session_record = await self._storage.get_session(
            user_id,
            agent_id,
            session_id,
        )
        if session_record is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Session {session_id!r} not found for "
                    f"agent {agent_id!r}."
                ),
            )
        workspace = await self._workspace_manager.get_workspace(
            user_id,
            agent_id,
            session_id,
            session_record.config.workspace_id,
        )

        # =====================================================================
        # 2. 工具包（工作空间工具 + planning + TaskStop + schedule +
        # team + extras + skills + mcps）
        # =====================================================================
        toolkit = await get_toolkit(
            storage=self._storage,
            workspace=workspace,
            scheduler_manager=self._scheduler_manager,
            background_task_manager=self._background_task_manager,
            message_bus=self._message_bus,
            user_id=user_id,
            agent_record=agent_record,
            session_record=session_record,
            extra_factory=self._extra_agent_tools,
        )

        # =====================================================================
        # 3. 中间件 — 框架提供的中间件优先，然后是调用者的额外中间件
        # =====================================================================
        # 后台工具完成通过 ``message_bus.inbox_push + enqueue_wakeup``
        # 传递结果，因此调度器（任何进程）唤醒空闲会话 — 此处不需要
        # 进程内重新触发管道。
        # =====================================================================
        middlewares: list = [
            InboxMiddleware(self._message_bus),
            StateChangeMiddleware(
                message_bus=self._message_bus,
                session_id=session_id,
            ),
            ToolOffloadMiddleware(
                bg_manager=self._background_task_manager,
                message_bus=self._message_bus,
                user_id=user_id,
                agent_id=agent_id,
            ),
        ]
        if self._extra_agent_middlewares is not None:
            middlewares.extend(
                await self._extra_agent_middlewares(
                    user_id,
                    agent_id,
                    session_id,
                ),
            )

        # =====================================================================
        # 4. 模型 + 回退模型（从会话配置解析）
        # =====================================================================
        model_cfg = session_record.config.chat_model_config
        if not model_cfg:
            raise HTTPException(
                status_code=404,
                detail=f"No model configuration found for agent {agent_id}",
            )
        model = await get_model(user_id, model_cfg, self._storage)

        fallback_cfg = session_record.config.fallback_chat_model_config
        fallback_model = (
            await get_model(user_id, fallback_cfg, self._storage)
            if fallback_cfg is not None
            else None
        )

        # =====================================================================
        # 5. 组装智能体
        # =====================================================================
        agent_state = session_record.state
        agent_state.session_id = session_id
        agent = Agent(
            name=agent_record.data.name,
            system_prompt=agent_record.data.system_prompt,
            model=model,
            toolkit=toolkit,
            model_config=ModelConfig(fallback_model=fallback_model),
            context_config=agent_record.data.context_config,
            react_config=agent_record.data.react_config,
            state=agent_state,
            middlewares=middlewares,
            offloader=workspace,
        )

        # =====================================================================
        # 6. 守卫：当智能体暂停在等待工具调用时跳过唤醒驱动的运行
        # =====================================================================
        # 唤醒通过调度器运行会话并传入 ``input_msg=None`` 来传递
        # 待处理的收件箱内容（团队消息等）。
        #
        # 如果智能体当前暂停在 ``ASKING`` 或 ``SUBMITTED`` 工具调用上
        # （等待用户确认或外部执行结果），发起另一个 ``None`` 运行
        # 将触发 :meth:`Agent._check_incoming_event`，当有内容需要确认时
        # 它会正确拒绝 ``None`` — 并使运行失败。
        # 收件箱内容可以安全地保留在队列中：每当用户确认
        # （或外部结果到达）时，恢复运行的下一个推理步骤会让
        # :class:`InboxMiddleware` 自然地清空队列。
        # =====================================================================
        if input_msg is None and agent.state.context:
            last_msg = agent.state.context[-1]
            if last_msg.role == "assistant" and last_msg.name == agent.name:
                awaiting = [
                    tc
                    for tc in last_msg.get_content_blocks("tool_call")
                    if tc.state
                    in (ToolCallState.ASKING, ToolCallState.SUBMITTED)
                ]
                if awaiting:
                    logger.info(
                        "Skipping wake-up for session %s: agent is parked "
                        "on %d awaiting tool call(s); inbox messages will "
                        "be drained when the agent resumes.",
                        session_id,
                        len(awaiting),
                    )
                    return

        # =====================================================================
        # 7. 在总线分布式会话锁内运行智能体
        # =====================================================================
        async with self._message_bus.session_run(session_id):
            reply_msg: Msg | None = None

            if input_msg is None or isinstance(input_msg, (Msg, list)):
                # 情况 A: 新回复（用户消息，或使用空输入重新触发）
                if isinstance(input_msg, (Msg, list)):
                    input_msgs = (
                        [input_msg]
                        if isinstance(input_msg, Msg)
                        else input_msg
                    )
                    for msg in input_msgs:
                        await self._storage.upsert_message(
                            user_id,
                            session_id,
                            msg,
                        )

                async for event in agent.reply_stream(inputs=input_msg):
                    await self._message_bus.session_publish_event(
                        session_id,
                        event.model_dump(mode="json"),
                    )
                    if isinstance(event, ReplyStartEvent):
                        reply_msg = AssistantMsg(
                            id=event.reply_id,
                            name=event.name,
                            content=[],
                        )
                    elif reply_msg is not None:
                        reply_msg.append_event(event)

            else:
                # 情况 B: 继续（UserConfirmResult / ExternalExecResult）
                reply_msg = await self._storage.get_message(
                    user_id,
                    session_id,
                    agent.state.reply_id,
                )

                if reply_msg is None:
                    logger.warning(
                        "Reply message %r not found in storage for session "
                        "%r; tool-call state changes from the incoming event "
                        "will not be persisted.",
                        agent.state.reply_id,
                        session_id,
                    )
                elif input_msg:
                    reply_msg.append_event(input_msg)

                async for event in agent.reply_stream(inputs=input_msg):
                    await self._message_bus.session_publish_event(
                        session_id,
                        event.model_dump(mode="json"),
                    )
                    if reply_msg is not None:
                        reply_msg.append_event(event)

            # 持久化回复 Msg（upsert：相同 ID 则覆盖，新 ID 则追加）
            if reply_msg is not None:
                await self._storage.upsert_message(
                    user_id,
                    session_id,
                    reply_msg,
                )

            # 持久化更新的智能体状态。
            # 必须在会话锁内发生：如果我们先释放锁，另一个进程可能
            # 获取它并从存储加载过期状态，然后此写入才到达。
            await self._storage.update_session_state(
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                state=agent.state,
            )

        # ``session_run.__aexit__`` 在释放锁前修剪重放日志 —
        # 见 :meth:`MessageBus.session_run`。
