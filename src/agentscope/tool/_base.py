# -*- coding: utf-8 -*-
# pylint: disable=unused-argument
"""AgentScope 工具协议

定义工具的统一接口和相关类。
"""
import os
from abc import abstractmethod, ABC
from pathlib import Path
from typing import AsyncGenerator, Any, List

from pydantic import BaseModel

from ._constants import DEFAULT_DANGEROUS_FILES, DEFAULT_DANGEROUS_DIRECTORIES
from ..permission import (
    PermissionContext,
    PermissionDecision,
    PermissionRule,
    PermissionBehavior,
)
from ._response import ToolChunk
from ._utils import _remove_title_field


class ParamsBase(BaseModel):
    """工具参数基类

    从导出的 JSON schema 中移除 title 字段的工具参数基类。
    """

    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict:
        """重写实现以从导出的 schema 中移除 title 字段

        Returns:
            不包含 title 字段的 JSON schema
        """
        return _remove_title_field(super().model_json_schema(*args, **kwargs))


class ToolBase(ABC):
    """工具协议基类

    定义所有工具的统一接口。子类需要实现具体的工具逻辑。
    """

    name: str
    """工具名称（展示给智能体）"""

    description: str
    """面向智能体的工具描述"""

    input_schema: dict[str, Any]
    """工具的输入模式，遵循 JSON schema 格式"""

    is_concurrency_safe: bool
    """工具是否并发安全"""

    is_read_only: bool
    """工具是否为只读，用于权限检查"""

    is_external_tool: bool = False
    """是否为外部工具

    外部工具不需要实现 __call__ 方法，
    智能体会生成外部工具调用事件。
    """

    is_state_injected: bool = False
    """是否需要注入智能体状态

    如果为 True，状态将通过名为 `_agent_state` 的参数注入。
    注意工具必须能够接受此参数。
    """

    is_mcp: bool = False
    """是否为 MCP 工具

    用于权限检查。
    """

    mcp_name: str | None = None
    """MCP 服务器名称

    该工具所属的 MCP 服务器名称。
    如果是 MCP 工具则必须提供。
    """

    # 用于危险路径检查的类属性
    dangerous_files: list[str] = DEFAULT_DANGEROUS_FILES
    """危险文件列表

    应该被保护免受自动编辑的文件列表。
    """

    dangerous_directories: list[str] = DEFAULT_DANGEROUS_DIRECTORIES
    """危险目录列表

    应该被保护免受自动编辑的目录列表。
    """

    @abstractmethod
    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """检查工具使用的权限

        Args:
            tool_input: 工具输入数据
            context: 权限上下文

        Returns:
            权限决策结果
        """

    async def check_read_only(
        self,
        tool_input: dict[str, Any],
    ) -> bool:
        """判断特定调用是否为只读

        默认返回静态的 :attr:`is_read_only` 属性。
        具有输入相关语义的子类（如 ``Bash``）应重写此方法
        以检查 ``tool_input`` — 例如，``Bash`` 静态标记为非只读，
        但 ``ls -a`` 实际上是只读的。

        应该轻量执行 — 权限引擎可能在完整的 :meth:`check_permissions`
        流程之前调用此方法。

        Args:
            tool_input: 此调用的工具输入数据

        Returns:
            如果此调用为只读返回 True，否则返回 False
        """
        return self.is_read_only

    def match_rule(
        self,
        rule_content: str | None,
        tool_input: dict[str, Any],
    ) -> bool:
        """Check if a permission rule matches the tool input.

        .. note:: This is an optional method. A rule with no content (``None``)
        is a tool-name-level rule that matches every invocation; a rule
        with content requires the tool to override this method with its
        own matching logic, otherwise it returns ``False``.

        This means:
        - ``_FunctionTool`` and ``MCPTool`` (which do not override this)
          can still be controlled at the tool-name level via rules like
          ``{"tool_name": "my_tool", "rule_content": None}``.
        - Specific tools (Bash, Read, Write, Edit, Glob, Grep) override
          this method to support fine-grained pattern matching.

        Args:
            rule_content (`str | None`):
                The rule pattern to match. ``None`` means "match all
                invocations of this tool" (tool-name-level rule).
            tool_input (`dict[str, Any]`):
                The tool input data

        Returns:
            `bool`:
                True if the rule matches, False otherwise
        """
        # None rule_content = tool-name-level rule, matches everything
        return rule_content is None

    def generate_suggestions(
        self,
        tool_input: dict[str, Any],
    ) -> List[PermissionRule]:
        """Generate suggested permission rules for the tool input.

        .. note:: Suggest a single tool-name-level rule (``rule_content=None``)
        that allows all invocations of this tool. Tools can override this to
        provide finer-grained suggestions.

        For example:
        - File tools (Read/Write/Edit): suggest a glob pattern covering the
          parent directory (e.g., "src/main.py" -> "src/**")
        - Bash: suggest command prefix patterns (e.g., "git commit -m 'xxx'"
          -> "git commit:*")
        - Grep/Glob: suggest patterns based on search paths

        Args:
            tool_input (`dict[str, Any]`):
                The tool input data

        Returns:
            `List[PermissionRule]`:
                List of suggested permission rules (usually 1, max 5 for
                compound operations)
        """
        return [
            PermissionRule(
                tool_name=self.name,
                rule_content=None,
                behavior=PermissionBehavior.ALLOW,
                source="suggested",
            ),
        ]

    def _path_in_allowed_working_path(
        self,
        file_path: str,
        context: PermissionContext,
    ) -> bool:
        """Check if a file path is within any allowed working directory.

        A "working directory" is the process's current directory plus any
        entries in :attr:`PermissionContext.working_directories`. Paths
        are compared via :func:`os.path.realpath` so that aliases like
        macOS's ``/tmp`` → ``/private/tmp`` and symlinked working
        directories compare equal on both sides.

        Used by tools that conditionally auto-allow file operations in
        :attr:`PermissionMode.ACCEPT_EDITS` (e.g. Write, Edit, and the
        filesystem-command branch of Bash).

        Args:
            file_path (`str`):
                The file path to check.
            context (`PermissionContext`):
                The permission context containing the working directories.

        Returns:
            `bool`:
                True if ``file_path`` is within any allowed working
                directory.
        """
        current_dir = os.getcwd()
        additional_dirs = list(context.working_directories.keys())
        all_working_dirs = [current_dir] + additional_dirs

        abs_file_path = os.path.realpath(os.path.expanduser(file_path))

        for working_dir in all_working_dirs:
            abs_working_dir = os.path.realpath(
                os.path.expanduser(working_dir),
            )
            try:
                os.path.relpath(abs_file_path, abs_working_dir)
                if (
                    abs_file_path.startswith(abs_working_dir + os.sep)
                    or abs_file_path == abs_working_dir
                ):
                    return True
            except ValueError:
                # On Windows, relpath raises ValueError if paths are on
                # different drives.
                continue

        return False

    def _is_dangerous_path(self, file_path: str) -> bool:
        """Check if a file path is dangerous (sensitive file or directory).

        A path is considered dangerous if:
        1. The filename matches a dangerous file (e.g., .bashrc, .gitconfig)
        2. Any path segment matches a dangerous directory (e.g., .git, .ssh)

        Case-insensitive matching is used to prevent bypasses on
        case-insensitive filesystems (macOS, Windows).

        Args:
            file_path (`str`):
                The file path to check

        Returns:
            `bool`:
                True if the path is dangerous and should require explicit
                permission

        Example:
            >>> self._is_dangerous_path("/home/user/.bashrc")
            True
            >>> self._is_dangerous_path("/home/user/.git/config")
            True
            >>> self._is_dangerous_path("/home/user/project/main.py")
            False
        """

        # Normalize path
        abs_path = os.path.abspath(os.path.expanduser(file_path))

        # Split path into segments
        path_parts = Path(abs_path).parts
        path_parts_lower = [p.lower() for p in path_parts]

        # Check if filename matches dangerous files (case-insensitive)
        filename = os.path.basename(abs_path)
        filename_lower = filename.lower()
        for dangerous_file in self.dangerous_files:
            if filename_lower == dangerous_file.lower():
                return True

        # Check if any path segment matches dangerous directories
        # (case-insensitive)
        for dangerous_dir in self.dangerous_directories:
            dangerous_dir_lower = dangerous_dir.lower()
            if dangerous_dir_lower in path_parts_lower:
                return True

        return False

    async def __call__(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> ToolChunk | AsyncGenerator[ToolChunk, None]:
        """Invoke the tool with the given arguments."""
        if not self.is_external_tool:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not implement __call__",
            )

        raise RuntimeError(
            f"{self.__class__.__name__} is an external tool and should not "
            f"be called directly",
        )
