# -*- coding: utf-8 -*-
"""为一对 (agent, session) 组装工具集（Toolkit）。

本模块的唯一入口函数 :func:`get_toolkit` 会收集所有工具来源 ——
工作区内置工具、MCP、技能、规划工具（Task*）、后台任务控制工具（TaskStop）、
调度控制工具（Schedule*）、团队协作工具以及调用方提供的额外工具 ——
并整合成一个 :class:`Toolkit` 返回。
"""
from typing import Any

from .._manager import BackgroundTaskManager, SchedulerManager
from ..message_bus import MessageBus
from .._tools import AgentCreate, TeamCreate, TeamDelete, TeamSay
from .._types import AgentToolFactory
from ..storage import AgentRecord, SessionRecord, StorageBase
from ...tool import (
    TaskCreate,
    TaskGet,
    TaskList,
    TaskUpdate,
    Toolkit,
    ToolGroup,
)
from ...workspace import WorkspaceBase


async def get_toolkit(
    *,
    storage: StorageBase,
    workspace: WorkspaceBase,
    scheduler_manager: SchedulerManager,
    background_task_manager: BackgroundTaskManager,
    message_bus: MessageBus,
    user_id: str,
    agent_record: AgentRecord,
    session_record: SessionRecord,
    extra_factory: AgentToolFactory | None = None,
) -> Toolkit:
    """组装一次对话轮次所需的完整工具集（:class:`Toolkit`）。

    工具的挂载顺序如下：

    1. **工作区内置工具**（Bash / Read / Write / Grep 等）
    2. **规划工具**（:class:`TaskCreate` / :class:`TaskList` /
       :class:`TaskGet` / :class:`TaskUpdate`）—— 始终挂载
    3. **后台任务控制工具**（通过 :meth:`BackgroundTaskManager.list_tools`
       获取的 :class:`TaskStop`）
    4. **调度控制工具**（:class:`ScheduleCreate` / :class:`ScheduleView`
       / :class:`ScheduleDelete` / :class:`ScheduleList`，通过
       :meth:`SchedulerManager.list_tools` 获取）。只有当会话配置了模型
       时才会挂载（调度工具需要模型来触发新的对话）
    5. **团队工具** —— 根据 ``agent_record.source`` 选择：
       worker（来源为 ``"team"``）只会获得 ``TeamSay``；其他所有 agent
       会获得完整的 leader 工具集
       （``TeamCreate / AgentCreate / TeamSay / TeamDelete``）。
       每个工具在调用时都会根据最新的 storage 状态自行检查前置条件
       （我是否在团队中？我是不是 leader？），因此无需基于过时的
       team_id 快照来决定挂载哪些工具
    6. **调用方提供的额外工具**（通过 ``extra_factory`` 工厂函数生成）

    此外，工作区中的技能和 MCP 会被作为 ``skills_or_loaders`` 和
    ``mcps`` 参数传入 :class:`Toolkit`。

    Args:
        storage:
            应用的存储后端；团队工具在调用时需要读取最新的团队 / 会话状态，
            调度工具也需要持久化调度记录
        workspace:
            已解析的、与当前会话绑定的工作区（调用方通过
            :meth:`WorkspaceManagerBase.get_workspace` 解析）。
            这里用于工具 / 技能 / MCP 的发现
        scheduler_manager:
            应用的调度管理器。提供四个调度工具，并通过它将调度记录持久化
        background_task_manager:
            应用的后台任务注册表。提供绑定到实时任务字典的
            :class:`TaskStop` 工具
        message_bus:
            应用的消息总线；传递给团队工具，用于在发送跨会话消息时推送
            HintBlock 和唤醒通知
        user_id:
            当前用户的 ID
        agent_record:
            已预加载的 agent 记录（由调用方一次性加载）。其 ``source``
            字段决定挂载哪些团队工具
        session_record:
            已预加载的会话记录（由调用方一次性加载）。用于调度工具的
            模型配置获取
        extra_factory:
            可选的异步工厂函数，每次调用都会生成用户 / 会话专属的额外工具

    Returns:
        组装完成的 :class:`Toolkit`（包含工具 + 技能 + MCP）
    """

    # 所有工具组的列表，最终传入 Toolkit 的 tool_groups 参数
    tool_groups = []

    # 第一步：获取工作区内置的通用工具（Bash、Read、Write 等）
    tools = await workspace.list_tools()

    # 第二步：挂载规划工具 —— 始终可用
    tools += [TaskCreate(), TaskList(), TaskGet(), TaskUpdate()]

    # 第三步：挂载后台任务控制工具（TaskStop）
    tools += await background_task_manager.list_tools()

    # 第四步：挂载调度控制工具。仅当会话配置了 chat_model_config
    # 时才挂载，因为 ScheduleCreate 需要将模型配置持久化到
    # ScheduleRecord 中，以便后续触发新会话时使用
    if session_record.config.chat_model_config is not None:
        # 将调度工具包装为一个 ToolGroup，便于前端分组展示和描述
        tool_groups.append(
            ToolGroup(
                name="schedule_tools",
                description=(
                    """Tools for managing cron schedules. A cron schedule is \
a recurring task that fires at a specified time — at that point, a new \
session is created and an agent will be invoked to complete the given task \
autonomously.

## When to Use This Tool Group
- When you need to create a new cron schedule that triggers at a specific \
time or interval"
- When you're asked to list, inspect, stop, or delete existing cron schedules
"""
                ),
                tools=await scheduler_manager.list_tools(
                    user_id=user_id,
                    agent_id=agent_record.id,
                    chat_model_config=session_record.config.chat_model_config,
                ),
            ),
        )

    # 第五步：挂载团队协作工具。根据 agent 的来源决定挂载哪些工具：
    # - 如果是 team 创建的 worker agent，只能使用 TeamSay 向 leader 汇报
    # - 如果是用户直接创建的 agent，获得完整的 leader 工具集
    # 每个工具在调用时会自行校验前置条件（是否在团队中、是否为 leader），
    # 因此无需在此处查询当前 team_id —— 可以无条件挂载完整工具集
    team_tool_kwargs: dict[str, Any] = {
        "storage": storage,
        "message_bus": message_bus,
        "user_id": user_id,
        "session_id": session_record.id,
        "agent_id": agent_record.id,
    }
    if agent_record.source == "team":
        # team 创建的 worker agent：仅赋予汇报能力
        tools.append(TeamSay(**team_tool_kwargs, role="worker"))
    else:
        # 用户直接创建的 agent：赋予完整的团队管理能力
        tools += [
            TeamCreate(**team_tool_kwargs),
            AgentCreate(**team_tool_kwargs),
            TeamSay(**team_tool_kwargs, role="leader"),
            TeamDelete(**team_tool_kwargs),
        ]

    # 第六步：挂载调用方通过工厂函数提供的额外工具
    if extra_factory is not None:
        tools += await extra_factory(
            user_id,
            agent_record.id,
            session_record.id,
        )

    # 组装并返回完整的 Toolkit：工具列表 + 技能/MCP + 工具组
    return Toolkit(
        tools=tools,
        skills_or_loaders=await workspace.list_skills(),
        mcps=await workspace.list_mcps(),
        tool_groups=tool_groups,
    )
