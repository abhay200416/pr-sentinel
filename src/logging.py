from __future__ import annotations

import logging
import os
import re
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Iterable

_MAX_BYTES = 10 * 1024 * 1024
_BACKUP_COUNT = 5
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"
_MANAGED_ATTR = "_pr_sentinel_handler"
_UNSET: Any = object()

_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Known provider token formats
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{16,}|github_pat_[A-Za-z0-9_]{20,})\b"), "[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED]"),
    (re.compile(r"\bgsk_[0-9A-Za-z]{20,}\b"), "[REDACTED]"),
    (re.compile(r"\bsk-(?:lf-|proj-)?[A-Za-z0-9_-]{16,}\b"), "[REDACTED]"),
    # Auth headers and schemes
    (
        re.compile(r"(?i)\b(Authorization\s*[:=]\s*)(?:Bearer|Basic|Token)\s+[^\s,'\";]+"),
        r"\1[REDACTED]",
    ),
    (re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}"), r"\1 [REDACTED]"),
    # URL embedded credentials
    (re.compile(r"(https?://[^:\s/@]+:)([^@\s/]+)(@)"), r"\1[REDACTED]\3"),
    # Key/value credential fields (text, query strings, JSON)
    (
        re.compile(
            r"(?i)(?<![A-Za-z0-9_])"
            r"([\"']?(?:google_api_key|groq_api_key|langfuse_secret_key|"
            r"api[-_]?key|secret[-_]?key|access[-_]?token|refresh[-_]?token|"
            r"github[-_]?token|x-api-key|token|secret|password|passwd)\b[\"']?"
            r"\s*[:=]\s*[\"']?)"
            r"(?!\[REDACTED\])([^\"'\s,}&;]+)([\"']?)"
        ),
        r"\1[REDACTED]\3",
    ),
)

_lock = threading.Lock()
_configured = False


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Mask known credential patterns and explicit runtime secret values."""
    for secret in sorted((s for s in extra_secrets if len(s) >= 8), key=len, reverse=True):
        if secret in text:
            text = text.replace(secret, "[REDACTED]")
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def _sanitize_text(text: str, *, escape_newlines: bool) -> str:
    """Strip terminal escape sequences and control characters to prevent log injection."""
    text = _ANSI_ESCAPE_RE.sub("", text)
    if escape_newlines:
        text = text.replace("\r", "\\r").replace("\n", "\\n")
    else:
        text = text.replace("\r", "")
    return _CONTROL_CHARS_RE.sub("", text)


class _SecureFormatter(logging.Formatter):
    def __init__(self, secrets: tuple[str, ...] = ()) -> None:
        super().__init__(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)
        self._secrets = secrets

    def formatMessage(self, record: logging.LogRecord) -> str:
        record.message = _sanitize_text(
            redact_secrets(record.message, self._secrets),
            escape_newlines=True,
        )
        return super().formatMessage(record)

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        if record.exc_text:
            record.exc_text = redact_secrets(
                _sanitize_text(record.exc_text, escape_newlines=False),
                self._secrets,
            )
        return redact_secrets(
            _sanitize_text(formatted, escape_newlines=False),
            self._secrets,
        )


def _resolve_level(level: int | str) -> int:
    if isinstance(level, int) and not isinstance(level, bool):
        return level
    if isinstance(level, str):
        mapping = logging.getLevelNamesMapping()
        normalized = level.strip().upper()
        if normalized in mapping:
            return mapping[normalized]
    raise ValueError(f"Invalid log level: {level!r}")


def _load_runtime_config() -> tuple[str | None, tuple[str, ...]]:
    """Read log path and secret values lazily so tests work without a full `.env`."""
    try:
        from src.config import settings
    except Exception:
        return None, ()

    secrets = tuple(
        value
        for value in (
            settings.google_api_key,
            settings.groq_api_key,
            settings.langfuse_secret_key,
            settings.github_token,
        )
        if isinstance(value, str) and len(value) >= 8
    )
    return getattr(settings, "log_file_path", None), secrets


def _build_file_handler(raw_path: str | Path, formatter: logging.Formatter) -> RotatingFileHandler:
    path = Path(raw_path).expanduser().resolve()
    if path.exists() and path.is_dir():
        raise ValueError(f"log_file_path must point to a file, got directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        path,
        maxBytes=_MAX_BYTES,
        backupCount=_BACKUP_COUNT,
        encoding="utf-8",
    )
    if os.name != "nt":
        os.chmod(path, 0o600)
    handler.setFormatter(formatter)
    setattr(handler, _MANAGED_ATTR, True)
    return handler


def configure_logging(
    level: int | str = logging.INFO,
    log_file_path: str | Path | None = _UNSET,
) -> logging.Logger:
    """Configure root logging to stderr (MCP-safe) and an optional rotating log file."""
    global _configured
    resolved_level = _resolve_level(level)
    runtime_path, secrets = _load_runtime_config()

    effective_path: str | Path | None = runtime_path if log_file_path is _UNSET else log_file_path
    if isinstance(effective_path, str) and not effective_path.strip():
        effective_path = None
    if effective_path is not None:
        resolved_file = Path(effective_path).expanduser().resolve()
        if resolved_file.exists() and resolved_file.is_dir():
            raise ValueError(f"log_file_path must point to a file, got directory: {resolved_file}")
        effective_path = resolved_file

    formatter = _SecureFormatter(secrets=secrets)
    root = logging.getLogger()

    with _lock:
        for existing in list(root.handlers):
            if getattr(existing, _MANAGED_ATTR, False):
                root.removeHandler(existing)
                existing.close()

        root.setLevel(resolved_level)

        # Always use stderr so stdio transports (e.g. FastMCP) stay uncorrupted.
        stderr_handler = logging.StreamHandler(sys.stderr)
        stderr_handler.setFormatter(formatter)
        setattr(stderr_handler, _MANAGED_ATTR, True)
        root.addHandler(stderr_handler)

        if effective_path is not None:
            root.addHandler(_build_file_handler(effective_path, formatter))

        _configured = True

    return root


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a project logger, initializing default configuration once if needed."""
    if not _configured:
        configure_logging()
    return logging.getLogger(name or "pr_sentinel")
