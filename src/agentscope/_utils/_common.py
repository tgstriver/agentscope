# -*- coding: utf-8 -*-
"""AgentScope 通用工具模块

提供项目中使用的通用工具函数，包括 JSON 解析、时间戳生成、
异步函数判断与执行、网络请求和 UUID 生成等功能。
"""
import asyncio
import base64
import functools
import inspect
import json
import os
import types
import uuid
from datetime import datetime
from typing import Any, Callable

import requests
from json_repair import repair_json

from .._logging import logger
from ..exception import ToolJSONDecodeError


def _json_loads_with_repair(
    json_str: str,
    schema: dict | None = None,
) -> dict:
    """解析 JSON 字符串，支持自动修复不完整的 JSON

    当模型输出不完整或格式错误的 JSON 时，尝试使用 json_repair 库修复。
    主要用于解析 `tool_use` 中参数字段的流式输出。

    .. note::
        该函数仅用于解析需要返回字典的 JSON 字符串（如工具调用参数）。

    Args:
        json_str (str):
            待解析的 JSON 字符串，可能是不完整或格式错误的
        schema (dict, optional):
            用于指导修复过程的 JSON schema，默认为 None

    Returns:
        dict:
            解析成功后返回的字典对象

    Raises:
        ToolJSONDecodeError: 当所有修复尝试都失败时抛出，包含详细的错误信息

    Examples:
        >>> _json_loads_with_repair('{"key": "value"}')
        {'key': 'value'}
        >>> _json_loads_with_repair('{"key": ')  # 不完整的 JSON，尝试修复
        {'key': ''}
    """
    try:
        # 直接解析
        res = json.loads(json_str)
        if isinstance(res, dict):
            return res

        error_message = (
            f"Error: Your argument string is decoded into a {type(res)} "
            f"object, but a dict object is expected!"
        )
    except json.JSONDecodeError as e:
        error_message = (
            f"Error: When decoding your tool arguments from JSON format "
            f"to a Python dictionary, a JSONDecodeError was raised with "
            f"message: {str(e)}."
        )

    try:
        # 尝试使用 json_repair 修复
        repaired = repair_json(json_str, stream_stable=True, schema=schema)
        res = json.loads(repaired)
        if isinstance(res, dict):
            return res

    except Exception:
        # 无论什么错误，都抛出原始错误信息给 Agent，这对调试更有帮助
        pass

    # 如果仍然失败，将原始错误信息抛出，而不是 json_repair 的错误
    if len(json_str) > 200:
        error_json_str = json_str[:100] + "[TRUNCATE]" + json_str[-100:]
        ellipsis_hint = (
            "(Because the JSON string is too long, a truncated label "
            '"[TRUNCATE]" is used here to indicate the truncation)'
        )
    else:
        error_json_str = json_str
        ellipsis_hint = ""

    raise ToolJSONDecodeError(
        f"""<system-reminder>{error_message}

Your argument string is decoded by the following code snippet{ellipsis_hint}:
```python
import json

your_tool_arguments = {repr(error_json_str)}
json.loads(your_tool_arguments)
```

**You should recorrect the arguments in JSON format.**</system-reminder>""",
    )


def _get_timestamp(add_random_suffix: bool = False) -> str:
    """获取当前时间戳

    返回格式为 YYYY-MM-DD HH:MM:SS.sss 的时间戳字符串。
    可选择添加随机后缀以避免时间戳冲突。

    Args:
        add_random_suffix (bool, optional):
            是否添加随机后缀，默认为 False

    Returns:
        str: 格式化的时间戳字符串

    Examples:
        >>> _get_timestamp()
        '2026-06-12 10:30:45.123'
        >>> _get_timestamp(add_random_suffix=True)
        '2026-06-12 10:30:45.123_a1b2c3'
    """
    # 获取当前时间并格式化，保留毫秒
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    if add_random_suffix:
        # 添加 3 字节随机十六进制后缀
        timestamp += f"_{os.urandom(3).hex()}"

    return timestamp


async def _is_async_func(func: Callable) -> bool:
    """判断函数是否为异步函数

    支持识别协程函数、异步生成器、协程对象和部分异步函数。

    Args:
        func (Callable): 待判断的函数对象

    Returns:
        bool: 如果是异步函数返回 True，否则返回 False
    """
    return (
        inspect.iscoroutinefunction(func)  # async def 函数
        or inspect.isasyncgenfunction(func)  # async def 生成器
        or isinstance(func, types.CoroutineType)  # 协程对象
        or isinstance(func, types.GeneratorType)
        and asyncio.iscoroutine(func)  # 异步生成器
        or isinstance(func, functools.partial)  # functools.partial 包装的函数
        and await _is_async_func(func.func)
    )


async def _execute_async_or_sync_func(
    func: Callable,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """执行同步或异步函数

    根据函数类型自动选择同步或异步执行方式。

    Args:
        func (Callable): 要执行的函数，可以是同步或异步的
        *args (Any): 传递给函数的位置参数
        **kwargs (Any): 传递给函数的关键字参数

    Returns:
        Any: 函数执行结果

    Examples:
        >>> def sync_func(): return "sync"
        >>> async def async_func(): return "async"
        >>> await _execute_async_or_sync_func(sync_func)
        'sync'
        >>> await _execute_async_or_sync_func(async_func)
        'async'
    """
    if await _is_async_func(func):
        return await func(*args, **kwargs)

    return func(*args, **kwargs)


def _get_bytes_from_web_url(
    url: str,
    max_retries: int = 3,
) -> str:
    """从 URL 获取字节内容

    支持重试机制，自动处理文本和二进制内容（二进制内容会转为 base64）。

    Args:
        url (str): 要获取内容的 URL
        max_retries (int, optional): 最大重试次数，默认为 3

    Returns:
        str: 获取到的内容，文本返回 UTF-8 解码后的字符串，
             二进制内容返回 base64 编码字符串

    Raises:
        RuntimeError: 当所有重试都失败时抛出

    Examples:
        >>> _get_bytes_from_web_url("https://example.com/data.txt")
        'content as text'
        >>> _get_bytes_from_web_url("https://example.com/image.png")
        'iVBORw0KGgoAAAANS...'  # base64 编码
    """
    for _ in range(max_retries):
        try:
            response = requests.get(url)
            response.raise_for_status()
            return response.content.decode("utf-8")

        except UnicodeDecodeError:
            # 二进制内容，转为 base64
            return base64.b64encode(response.content).decode("ascii")

        except Exception as e:
            logger.info(
                "Failed to fetch bytes from URL %s. Error %s. Retrying...",
                url,
                str(e),
            )

    raise RuntimeError(
        f"Failed to fetch bytes from URL `{url}` after {max_retries} retries.",
    )


def _map_text_to_uuid(text: str) -> str:
    """将文本映射为确定性 UUID

    使用 UUID3 (基于 MD5) 和 DNS 命名空间，确保相同的文本始终生成相同的 UUID。

    Args:
        text (str): 要映射的输入文本

    Returns:
        str: 由输入文本派生的确定性 UUID 字符串

    Examples:
        >>> _map_text_to_uuid("hello")
        '6ba7b810-9dad-11d1-80b4-00c04fd430c8'
        >>> _map_text_to_uuid("hello")  # 相同输入产生相同 UUID
        '6ba7b810-9dad-11d1-80b4-00c04fd430c8'
    """
    return str(uuid.uuid3(uuid.NAMESPACE_DNS, text))
