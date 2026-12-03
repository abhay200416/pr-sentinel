from __future__ import annotations

import posixpath
import re
import shlex
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain.agents.middleware.types import AgentMiddleware, AgentState, Runtime
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from src.logging import get_logger, redact_secrets

logger = get_logger(__name__)

_WORKSPACE_ROOT = "/workspace"
_TMP_ROOT = "/tmp"
_MAX_TOOL_OUTPUT_CHARS = 30_000

_READ_TOOLS = frozenset({"ls", "read_file", "glob", "grep"})
_WRITE_TOOLS = frozenset({"write_file", "edit_file", "delete"})
_BLOCKED_GIT_SUBCOMMANDS = frozenset({"commit", "push", "config", "filter-branch", "am"})
_BLOCKED_GIT_REMOTE_SUBCOMMANDS = frozenset({"add", "set-url", "remove", "rename"})
_GIT_FLAGS_WITH_ARG = frozenset({"-c", "-C", "--git-dir", "--work-tree", "--namespace", "--exec-path", "--super-prefix"})

_BLOCKED_COMMAND_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?i)\bgit\s+(?:commit|push|config|remote\s+(?:add|set-url|remove|rename))\b"),
        "git commit/push/config/remote modifications are restricted to the host orchestrator",
    ),
    (
        re.compile(r"(?i)(?:^|[\s/\"'=])\.git/(?:hooks|config|info|objects|refs)(?=$|[\s/\"'])"),
        "direct access to .git internals is blocked",
    ),
    (
        re.compile(r"(?i)\b(?:curl|wget|nc|ncat|netcat|socat|ssh|scp|sftp|rsync|ftp|telnet)\b"),
        "outbound network transfer and remote shell tools are blocked",
    ),
    (
        re.compile(r"/dev/(?:tcp|udp)/"),
        "raw socket device access is blocked",
    ),
    (
        re.compile(r"(?i)(?:\bprintenv\b|(?:^|[;&|]\s*)env(?:\s|$|[|;>&])|/proc/(?:self|\d+)/environ)"),
        "environment credential inspection is blocked",
    ),
    (
        re.compile(r"(?i)(?:/var/run/docker\.sock|/etc/shadow|/root/\.ssh)"),
        "access to host/system sensitive paths is blocked",
    ),
    (
        re.compile(r"(?i)(?:^|[\s/\"'])\.env(?:\.(?!(?:example|sample|template)\b)[A-Za-z0-9_-]+)?(?=$|[\s/\"'])"),
        "reading or modifying .env secret files via shell is blocked",
    ),
    (
        re.compile(r"(?i)\brm\s+-[A-Za-z]*[rf][A-Za-z]*\s+/(?:\*|\s|$)"),
        "destructive root filesystem deletion is blocked",
    ),
    (
        re.compile(r"(?i)\b(?:mkfs|shutdown|reboot|poweroff|halt|mount|umount|chroot|nsenter|unshare|docker|podman|sudo|su)\b"),
        "privileged or container-escape commands are blocked",
    ),
    (
        re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
        "fork bomb pattern detected",
    ),
)

_SENSITIVE_FILENAMES = frozenset({"id_rsa", "id_ed25519", "id_ecdsa", "id_dsa"})
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx")
_SAFE_ENV_FILES = frozenset({".env.example", ".env.sample", ".env.template"})


class GuardrailViolation(ValueError):
    """Raised when an agent tool call violates a sandbox security policy."""


def _is_within(path: str, root: str) -> bool:
    return path == root or path.startswith(f"{root}/")


def _is_sensitive_filename(name: str) -> bool:
    lower = name.lower()
    if lower in _SAFE_ENV_FILES:
        return False
    if lower == ".env" or lower.startswith(".env."):
        return True
    if lower in _SENSITIVE_FILENAMES or lower.endswith(_SENSITIVE_SUFFIXES):
        return True
    return False


def validate_path(raw_path: Any, *, operation: Literal["read", "write"]) -> str:
    """Validate and normalize a sandbox POSIX path for read or write operations."""
    if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
        raise GuardrailViolation("Path must be a non-empty string without null bytes.")

    cleaned = raw_path.replace("\\", "/").strip()
    joined = cleaned if cleaned.startswith("/") else posixpath.join(_WORKSPACE_ROOT, cleaned)
    resolved = posixpath.normpath(joined)

    if operation == "write":
        if not _is_within(resolved, _WORKSPACE_ROOT):
            raise GuardrailViolation(f"Write outside {_WORKSPACE_ROOT} is blocked: {resolved}")
        if resolved == _WORKSPACE_ROOT:
            raise GuardrailViolation(f"Modifying {_WORKSPACE_ROOT} root directly is blocked.")
        parts = resolved.split("/")
        if ".git" in parts:
            raise GuardrailViolation(f"Modifying .git internals is blocked: {resolved}")
    else:
        if not (_is_within(resolved, _WORKSPACE_ROOT) or _is_within(resolved, _TMP_ROOT)):
            raise GuardrailViolation(f"Read outside {_WORKSPACE_ROOT} or {_TMP_ROOT} is blocked: {resolved}")

    basename = posixpath.basename(resolved)
    if _is_sensitive_filename(basename):
        raise GuardrailViolation(f"Access to sensitive credential file is blocked: {basename}")

    return resolved


def _check_blocked_git_tokens(command: str) -> None:
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        return

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "git" or tok.endswith("/git"):
            j = i + 1
            while j < len(tokens) and tokens[j].startswith("-"):
                flag = tokens[j]
                j += 2 if flag in _GIT_FLAGS_WITH_ARG and "=" not in flag else 1
            if j < len(tokens):
                sub = tokens[j].lower()
                if sub in _BLOCKED_GIT_SUBCOMMANDS:
                    raise GuardrailViolation(
                        "Blocked shell command (git commit/push/config/remote modifications are restricted to the host orchestrator)."
                    )
                if sub == "remote" and j + 1 < len(tokens) and tokens[j + 1].lower() in _BLOCKED_GIT_REMOTE_SUBCOMMANDS:
                    raise GuardrailViolation(
                        "Blocked shell command (git commit/push/config/remote modifications are restricted to the host orchestrator)."
                    )
            i = j + 1
        else:
            i += 1


def validate_command(command: Any) -> str:
    """Validate a sandbox shell command against security policy rules."""
    if not isinstance(command, str) or not command.strip() or "\x00" in command:
        raise GuardrailViolation("Command must be a non-empty string without null bytes.")

    for pattern, reason in _BLOCKED_COMMAND_RULES:
        if pattern.search(command):
            raise GuardrailViolation(f"Blocked shell command ({reason}).")
    _check_blocked_git_tokens(command)
    return command


def _sanitize_text(text: str) -> str:
    scrubbed = redact_secrets(text)
    if len(scrubbed) > _MAX_TOOL_OUTPUT_CHARS:
        return f"{scrubbed[:_MAX_TOOL_OUTPUT_CHARS]}\n... [output truncated by guardrail]"
    return scrubbed


def _sanitize_tool_result(result: ToolMessage | Command[Any]) -> ToolMessage | Command[Any]:
    if not isinstance(result, ToolMessage):
        return result
    if isinstance(result.content, str):
        sanitized = _sanitize_text(result.content)
        if sanitized != result.content:
            return result.model_copy(update={"content": sanitized})
    return result


def _validate_tool_call(tool_name: str, args: dict[str, Any]) -> None:
    if tool_name == "execute":
        validate_command(args.get("command"))
        return

    if tool_name in _WRITE_TOOLS:
        target = args.get("file_path") if "file_path" in args else args.get("path")
        validate_path(target, operation="write")
        return

    if tool_name in _READ_TOOLS:
        target = args.get("file_path") if "file_path" in args else args.get("path")
        if target is not None:
            validate_path(target, operation="read")
        if tool_name == "glob":
            pattern = args.get("pattern")
            if isinstance(pattern, str) and (pattern.startswith("/") or ".." in pattern.replace("\\", "/").split("/")):
                raise GuardrailViolation(f"Glob pattern outside workspace is blocked: {pattern}")


class SentinelGuardrailMiddleware(AgentMiddleware):
    """Enforces sandbox tool/path/command policies, error containment, and output redaction."""

    def _guard_and_run_error(
        self,
        request: ToolCallRequest,
    ) -> tuple[str, str, ToolMessage | None]:
        tool_call = request.tool_call
        tool_name = str(tool_call.get("name") or "")
        tool_call_id = str(tool_call.get("id") or "")
        args = tool_call.get("args")
        if not isinstance(args, dict):
            logger.warning("Guardrail rejected malformed args for tool %s", tool_name)
            return tool_name, tool_call_id, ToolMessage(
                content=f"Guardrail blocked {tool_name}: tool arguments must be a dictionary.",
                tool_call_id=tool_call_id,
                name=tool_name,
                status="error",
            )

        try:
            _validate_tool_call(tool_name, args)
        except GuardrailViolation as exc:
            logger.warning("Guardrail blocked tool %s: %s", tool_name, exc)
            return tool_name, tool_call_id, ToolMessage(
                content=f"Guardrail blocked {tool_name}: {exc}",
                tool_call_id=tool_call_id,
                name=tool_name,
                status="error",
            )
        return tool_name, tool_call_id, None

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        tool_name, tool_call_id, blocked = self._guard_and_run_error(request)
        if blocked is not None:
            return blocked

        try:
            result = handler(request)
        except Exception as exc:
            logger.exception("Tool '%s' raised an unhandled error", tool_name)
            return ToolMessage(
                content=f"Tool '{tool_name}' failed: {redact_secrets(str(exc))}",
                tool_call_id=tool_call_id,
                name=tool_name,
                status="error",
            )
        return _sanitize_tool_result(result)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        tool_name, tool_call_id, blocked = self._guard_and_run_error(request)
        if blocked is not None:
            return blocked

        try:
            result = await handler(request)
        except Exception as exc:
            logger.exception("Async tool '%s' raised an unhandled error", tool_name)
            return ToolMessage(
                content=f"Tool '{tool_name}' failed: {redact_secrets(str(exc))}",
                tool_call_id=tool_call_id,
                name=tool_name,
                status="error",
            )
        return _sanitize_tool_result(result)

    def after_model(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        messages = state.get("messages") if isinstance(state, dict) else None
        if not messages:
            return None
        last = messages[-1]
        if not isinstance(last, AIMessage):
            return None

        if isinstance(last.content, str):
            redacted = redact_secrets(last.content)
            if redacted != last.content:
                logger.warning("Redacted secret pattern from model output")
                return {"messages": [last.model_copy(update={"content": redacted})]}
        elif isinstance(last.content, list):
            changed = False
            new_blocks: list[Any] = []
            for block in last.content:
                if isinstance(block, str):
                    scrubbed = redact_secrets(block)
                    changed = changed or scrubbed != block
                    new_blocks.append(scrubbed)
                elif isinstance(block, dict) and isinstance(block.get("text"), str):
                    scrubbed = redact_secrets(block["text"])
                    changed = changed or scrubbed != block["text"]
                    new_blocks.append({**block, "text": scrubbed} if scrubbed != block["text"] else block)
                else:
                    new_blocks.append(block)
            if changed:
                logger.warning("Redacted secret pattern from structured model output")
                return {"messages": [last.model_copy(update={"content": new_blocks})]}
        return None


def build_agent_guardrails(
    *,
    max_model_calls: int = 25,
    max_execute_calls: int = 20,
) -> list[AgentMiddleware]:
    """Build the ordered guardrail middleware stack for PR Sentinel."""
    return [
        SentinelGuardrailMiddleware(),
        ModelCallLimitMiddleware(run_limit=max_model_calls, exit_behavior="end"),
        ToolCallLimitMiddleware(tool_name="execute", run_limit=max_execute_calls, exit_behavior="continue"),
    ]
