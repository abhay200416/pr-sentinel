from __future__ import annotations

import base64
from collections import deque
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
import os
import re
import shlex
import threading
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from deepagents import create_deep_agent
from langchain.agents.middleware import ModelFallbackMiddleware
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver

from src.agents import prompts
from src.config import settings
from src.guardrails import build_agent_guardrails
from src.logging import get_logger
from src.sandbox_server import DockerSandbox

logger = get_logger(__name__)

_REPO_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_GIT_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
_FINAL_STATUS_RE = re.compile(r"(?im)^\s*FINAL_STATUS:\s*(PASSED|FAILED)\b")
_FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_ALLOWED_GIT_HOST = "github.com"
_EXCLUDED_STAGE_PATHS = (
    ".pytest_cache",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    "*.egg-info",
    "*.pyc",
    ".env",
    ".env.*",
)
_GIT_STAGE_PATHSPECS = ". " + " ".join(shlex.quote(f":(exclude){p}") for p in _EXCLUDED_STAGE_PATHS)

# shortcut: in-memory set of pushed commit SHAs; multi-worker servers need shared storage
_RECENT_PUSHED_SHAS: deque[str] = deque(maxlen=200)
_RECENT_PUSHED_SHAS_LOCK = threading.Lock()


def record_pushed_sha(sha: str) -> None:
    if _FULL_SHA_RE.fullmatch(sha):
        with _RECENT_PUSHED_SHAS_LOCK:
            if sha not in _RECENT_PUSHED_SHAS:
                _RECENT_PUSHED_SHAS.append(sha)


def is_recent_pushed_sha(sha: str | None) -> bool:
    if not isinstance(sha, str):
        return False
    with _RECENT_PUSHED_SHAS_LOCK:
        return sha.lower() in _RECENT_PUSHED_SHAS


def validate_git_ref(ref: str, label: str) -> str:
    if (
        not isinstance(ref, str)
        or not _GIT_REF_RE.fullmatch(ref)
        or ".." in ref
        or "//" in ref
        or ref.endswith(("/", ".", ".lock"))
    ):
        raise ValueError(f"Invalid {label}: {ref!r}")
    return ref


def validate_clone_url(clone_url: str) -> str:
    parsed = urlsplit(clone_url.strip())
    if (
        parsed.scheme != "https"
        or parsed.hostname != _ALLOWED_GIT_HOST
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or not parsed.path.strip("/")
    ):
        raise ValueError(f"Invalid or disallowed clone_url: {clone_url!r}")
    return f"https://{parsed.hostname}{parsed.path}"


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return str(content)


def _scrub(text: str, *secrets: str) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    return text


@contextmanager
def _postgres_checkpointer(conn_string: str) -> Iterator[PostgresSaver]:
    with PostgresSaver.from_conn_string(conn_string) as saver:
        saver.setup()
        yield saver


def _open_checkpointer(db_uri: str) -> AbstractContextManager[BaseCheckpointSaver]:
    uri = db_uri.strip()
    if not uri or uri == ":memory:":
        return nullcontext(InMemorySaver())
    if uri.startswith(("postgresql://", "postgres://")):
        return _postgres_checkpointer(uri)
    scheme = urlsplit(uri).scheme or "<none>"
    raise ValueError(f"Unsupported checkpointer_db scheme: {scheme!r}")


def run_pr_sentinel(
    repo_full_name: str,
    clone_url: str,
    branch: str,
    pr_number: int,
    base_branch: str = "main",
) -> dict[str, Any]:
    """Boot a Docker sandbox, run the Deep Agent to test/fix a PR, and push fixes if tests pass."""
    if isinstance(pr_number, bool) or not isinstance(pr_number, int) or pr_number <= 0:
        raise ValueError(f"Invalid pr_number: {pr_number!r}")
    if not _REPO_NAME_RE.fullmatch(repo_full_name) or ".." in repo_full_name:
        raise ValueError(f"Invalid repo_full_name: {repo_full_name!r}")

    safe_branch = validate_git_ref(branch, "branch")
    safe_base = validate_git_ref(base_branch, "base_branch")
    safe_clone_url = validate_clone_url(clone_url)

    github_token = (os.getenv("GITHUB_TOKEN") or settings.github_token).strip()
    google_api_key = settings.google_api_key.strip()
    google_model = settings.google_model.strip()
    groq_api_key = settings.groq_api_key.strip()
    groq_model = settings.groq_model.strip()

    missing = [
        name
        for name, val in (
            ("github_token", github_token),
            ("google_api_key", google_api_key),
            ("google_model", google_model),
            ("groq_api_key", groq_api_key),
            ("groq_model", groq_model),
        )
        if not val
    ]
    if missing:
        raise ValueError(f"Missing required settings: {', '.join(missing)}")

    basic_auth = base64.b64encode(f"x-access-token:{github_token}".encode("utf-8")).decode("ascii")
    auth_header = f"AUTHORIZATION: basic {basic_auth}"
    git_auth_flag = f"-c http.https://{_ALLOWED_GIT_HOST}/.extraheader={shlex.quote(auth_header)}"

    sandbox: DockerSandbox | None = None
    langfuse_client: Langfuse | None = None
    try:
        sandbox = DockerSandbox()

        # Clone from trusted host code so `github_token` never enters the LLM prompt or `.git/config`.
        clone_cmd = (
            f"git {git_auth_flag} clone --branch {shlex.quote(safe_branch)} "
            f"-- {shlex.quote(safe_clone_url)} ."
        )
        clone_res = sandbox.execute(clone_cmd, timeout=120)
        if clone_res.exit_code != 0:
            err = _scrub(clone_res.output, github_token, basic_auth)
            raise RuntimeError(f"Failed to clone repository: {err}")

        google_llm = ChatGoogleGenerativeAI(
            model=google_model,
            google_api_key=google_api_key,
            temperature=0,
        )
        groq_llm = ChatGroq(
            model=groq_model,
            groq_api_key=groq_api_key,
            temperature=0,
        )

        task_prompt = prompts.build_task_prompt(
            pr_number=pr_number,
            repo_full_name=repo_full_name,
            branch=safe_branch,
            base_branch=safe_base,
            clone_url=safe_clone_url,
        )

        thread_id = f"{repo_full_name}:pr-{pr_number}:{uuid4().hex[:8]}"
        invoke_config: dict[str, Any] = {
            "recursion_limit": 100,
            "configurable": {"thread_id": thread_id},
            "metadata": {
                "repo_full_name": repo_full_name,
                "pr_number": pr_number,
                "branch": safe_branch,
                "base_branch": safe_base,
            },
        }

        langfuse_public_key = settings.langfuse_public_key.strip()
        langfuse_secret_key = settings.langfuse_secret_key.strip()
        langfuse_base_url = settings.langfuse_base_url.strip() or None
        if langfuse_public_key and langfuse_secret_key:
            langfuse_client = Langfuse(
                public_key=langfuse_public_key,
                secret_key=langfuse_secret_key,
                base_url=langfuse_base_url,
            )
            invoke_config["callbacks"] = [CallbackHandler(public_key=langfuse_public_key)]
            invoke_config["metadata"]["langfuse_session_id"] = f"{repo_full_name}#pr-{pr_number}"
            invoke_config["metadata"]["langfuse_trace_name"] = f"pr-sentinel:{repo_full_name}#pr-{pr_number}"

        with _open_checkpointer(settings.checkpointer_db) as checkpointer:
            agent = create_deep_agent(
                model=google_llm,
                backend=sandbox,
                middleware=[*build_agent_guardrails(), ModelFallbackMiddleware(groq_llm)],
                system_prompt=prompts.agent_system_prompt,
                checkpointer=checkpointer,
            )

            logger.info("[PR #%d] Waking up PR Sentinel (%s, fallback=%s)...", pr_number, google_model, groq_model)
            result = agent.invoke(
                {"messages": [{"role": "user", "content": task_prompt}]},
                config=invoke_config,
            )
        messages = result.get("messages") or []
        ai_report = _extract_text(messages[-1].content) if messages else ""

        status_res = sandbox.execute(f"git status --porcelain -- {_GIT_STAGE_PATHSPECS}")
        has_changes = status_res.exit_code == 0 and bool(status_res.output.strip())
        status_matches = _FINAL_STATUS_RE.findall(ai_report)
        passed = bool(status_matches and status_matches[-1].upper() == "PASSED")

        commit_sha: str | None = None
        if passed and has_changes:
            logger.info("[PR #%d] Tests passed with fixes; committing and pushing to %s...", pr_number, safe_branch)
            commit_cmd = (
                'git config user.name "pr-sentinel[bot]" && '
                'git config user.email "pr-sentinel[bot]@users.noreply.github.com" && '
                f"git add -A -- {_GIT_STAGE_PATHSPECS} && "
                'git -c core.hooksPath=/dev/null commit -m "fix: resolve failing tests via PR Sentinel" && '
                "git rev-parse HEAD"
            )
            commit_res = sandbox.execute(commit_cmd, timeout=60)
            if commit_res.exit_code != 0:
                logger.error("[PR #%d] Git commit failed: %s", pr_number, commit_res.output)
            else:
                last_line = commit_res.output.strip().splitlines()[-1].strip() if commit_res.output.strip() else ""
                if _FULL_SHA_RE.fullmatch(last_line):
                    record_pushed_sha(last_line)
                push_cmd = (
                    f"git {git_auth_flag} push origin "
                    f"HEAD:{shlex.quote(safe_branch)}"
                )
                push_res = sandbox.execute(push_cmd, timeout=60)
                if push_res.exit_code == 0:
                    sha_res = sandbox.execute("git rev-parse --short HEAD")
                    commit_sha = sha_res.output.strip() if sha_res.exit_code == 0 else None
                    logger.info("[PR #%d] Pushed fix commit %s", pr_number, commit_sha)
                else:
                    logger.error(
                        "[PR #%d] Git push failed: %s",
                        pr_number,
                        _scrub(push_res.output, github_token, basic_auth),
                    )

        return {
            "passed": passed,
            "has_changes": has_changes,
            "commit_sha": commit_sha,
            "report": ai_report,
        }
    finally:
        try:
            if langfuse_client is not None:
                langfuse_client.flush()
        finally:
            if sandbox is not None:
                sandbox.terminate()
