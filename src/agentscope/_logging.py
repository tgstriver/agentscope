# -*- coding: utf-8 -*-
"""AgentScope 日志模块

提供日志记录功能，用于追踪和调试 AgentScope 运行时的状态和问题。
"""

import logging

# 日志默认格式：时间戳 | 日志级别 | 模块:函数:行号 - 消息
_DEFAULT_FORMAT = (
    "%(asctime)s | %(levelname)-7s | "
    "%(module)s:%(funcName)s:%(lineno)s - %(message)s"
)

# 创建 AgentScope 专用日志记录器，名称为 "as"
logger = logging.getLogger("as")


def setup_logger(
    level: str,
    filepath: str | None = None,
) -> None:
    """配置 AgentScope 日志记录器

    设置日志级别、输出格式和输出位置。支持同时输出到控制台和文件。

    Args:
        level (str):
            日志级别，可选值: "INFO", "DEBUG", "WARNING", "ERROR", "CRITICAL"
        filepath (str | None, optional):
            日志文件路径。如果指定，日志将同时写入控制台和该文件。
            默认为 None，仅输出到控制台。

    Raises:
        ValueError: 当传入的日志级别无效时抛出

    Examples:
        >>> setup_logger("DEBUG")  # 仅控制台输出
        >>> setup_logger("INFO", "app.log")  # 同时输出到控制台和文件
    """
    # 验证日志级别是否有效
    if level not in ["INFO", "DEBUG", "WARNING", "ERROR", "CRITICAL"]:
        raise ValueError(
            f"Invalid logging level: {level}. Must be one of "
            f"'INFO', 'DEBUG', 'WARNING', 'ERROR', 'CRITICAL'.",
        )
    # 清除所有已存在的处理器，避免重复日志
    logger.handlers.clear()
    # 设置日志级别
    logger.setLevel(level)
    # 创建控制台处理器并设置格式
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT))
    logger.addHandler(handler)

    # 如果指定了文件路径，创建文件处理器
    if filepath:
        handler = logging.FileHandler(filepath)
        handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT))
        logger.addHandler(handler)

    # 禁止日志传播到父级日志记录器，避免重复记录
    logger.propagate = False


# 默认配置：INFO 级别
setup_logger("INFO")
