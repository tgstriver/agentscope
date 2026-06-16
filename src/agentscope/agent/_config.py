# -*- coding: utf-8 -*-
"""智能体配置类

定义智能体相关的配置，包括模型配置、上下文配置和 ReAct 配置。
"""

from pydantic import BaseModel, Field

from ..model import ChatModelBase


class SummarySchema(BaseModel):
    """压缩内存模型

    用于生成旧内存的摘要，用于上下文压缩。
    """

    task_overview: str = Field(
        max_length=300,
        description=(
            "用户的核心请求和成功标准。\n"
            "用户指定的任何澄清或约束条件"
        ),
    )
    """任务概述：用户的核心需求和成功标准"""

    current_state: str = Field(
        max_length=300,
        description=(
            "目前已完成的工作。\n"
            "创建、修改或分析的文件（包含相关路径）。\n"
            "产生的主要输出或工件。"
        ),
    )
    """当前状态：任务进展和已完成的工作"""

    important_discoveries: str = Field(
        max_length=300,
        description=(
            "发现的技术约束或需求。\n"
            "做出的决策及其理由。\n"
            "遇到的错误及如何解决。\n"
            "尝试过但无效的方法（及原因）"
        ),
    )
    """重要发现：关键洞察和技术决策"""

    next_steps: str = Field(
        max_length=200,
        description=(
            "完成任务所需的具体行动。\n"
            "需要解决的任何阻碍或未决问题。\n"
            "若有多步骤剩余，按优先级排列"
        ),
    )
    """下一步：完成任务的行动计划"""

    context_to_preserve: str = Field(
        max_length=300,
        description=(
            "用户偏好或风格要求。\n"
            "非显而易见的领域特定细节。\n"
            "对用户的任何承诺"
        ),
    )
    """需保留的上下文：关键信息和约束"""


class ContextConfig(BaseModel):
    """AgentScope 上下文相关配置

    控制上下文压缩和工具结果压缩的行为。
    """

    model_config = {"arbitrary_types_allowed": True}
    """允许 pydantic 模型中使用任意类型"""

    trigger_ratio: float = Field(default=0.8, gt=0, lt=0.9)
    """触发上下文压缩的 Token 比例

    当 Token 超过最大上下文长度的此比例时，将压缩上下文。
    为保留上下文压缩的空间，最大比例限制为 0.9。
    """

    reserve_ratio: float = Field(default=0.1, gt=0, lt=0.9)
    """上下文压缩中保留的 Token 比例

    应小于 trigger_ratio。
    """

    compression_prompt: str = Field(
        default=(
            "<system-hint>You have been working on the task described above "
            "but have not yet completed it. "
            "Now write a continuation summary that will allow you to resume "
            "work efficiently in a future context window where the "
            "conversation history will be replaced with this summary. "
            "Your summary should be structured, concise, and actionable."
            "</system-hint>"
        ),
        # ``format: textarea`` 是一个提示，告诉模式驱动的 UI 渲染器
        # 使用多行输入。纯 JSON Schema 本身不表达此功能，
        # 因此我们借用 ``json_schema_extra``。
        json_schema_extra={"format": "textarea"},
    )
    """压缩提示词

    用于指导压缩模型生成压缩摘要的提示词，
    将被包装到用户消息中并附加到当前内存的末尾。
    """

    summary_template: str = Field(
        default=(
            "<system-info>Here is a summary of your previous work\n"
            "# Task Overview\n"
            "{task_overview}\n\n"
            "# Current State\n"
            "{current_state}\n\n"
            "# Important Discoveries\n"
            "{important_discoveries}\n\n"
            "# Next Steps\n"
            "{next_steps}\n\n"
            "# Context to Preserve\n"
            "{context_to_preserve}"
            "</system-info>"
        ),
        json_schema_extra={"format": "textarea"},
    )
    """摘要模板

    用于向智能体展示压缩摘要的字符串模板，
    将使用 `compression_summary_model` 中的字段进行格式化。
    """

    summary_schema: dict = Field(
        default_factory=SummarySchema.model_json_schema,
    )
    """摘要模式

    用于指导智能体生成结构化压缩摘要的结构化模式。
    """

    tool_result_limit: int = Field(
        title="Tool Result Limit",
        default=3000,
        description=(
            "The maximum length of the tool results in tokens. "
            "If exceeded, the tool result will be truncated."
        ),
    )
    """工具结果限制（以 Token 为单位）

    避免工具结果过长导致上下文膨胀。
    """


class ReActConfig(BaseModel):
    """推理相关配置

    控制推理-行动循环的行为。
    """

    max_iters: int = Field(
        title="Max Iterations",
        default=20,
        description="The maximum number of reasoning-acting iterations in "
        "one reply",
    )
    """推理-行动循环的最大迭代次数

    控制单次回复中推理-行动循环的最大迭代次数。
    """

    stop_on_reject: bool = Field(
        title="Rejection Handling",
        default=False,
        description="Whether to stop replying when being rejected to "
        "execute tools.",
    )
    """拒绝时是否停止

    如果为 True，当工具调用被拒绝时智能体将停止推理并等待用户交互。
    如果为 False，智能体将继续推理尝试其他方法。
    """


class ModelConfig(BaseModel):
    """模型相关配置

    控制智能体使用的模型行为，包括重试和回退机制。
    """

    # TODO: 在 PR #1564 合并后移除此行，届时 ChatModel 将成为 BaseModel 的子类
    model_config = {"arbitrary_types_allowed": True}

    max_retries: int = Field(
        default=0,
        ge=0,
        description=(
            "Number of retries on top of the initial call before falling "
            "over to the fallback model. ``0`` means call the model exactly "
            "once and immediately move to the fallback on failure. Same "
            "semantics as ``ChatModelBase.max_retries``. Defaults to 0 to "
            "avoid compounding with the model's own inner retry loop."
        ),
    )
    """最大重试次数

    在回退到备用模型之前，在初始调用基础上的重试次数。
    ``0`` 表示仅调用一次，失败时立即回退。
    语义与 ``ChatModelBase.max_retries`` 相同。
    默认为 0，避免与模型自身的内部重试循环叠加。
    """

    fallback_model: ChatModelBase | None = Field(
        default=None,
        description="The fallback model used when the main model fails.",
    )
    """备用模型

    当主模型失败时使用的备用模型。
    同样支持 max_retries 逻辑。
    """
