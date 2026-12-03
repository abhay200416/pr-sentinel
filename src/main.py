from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import threading
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request

from src.agents.agent import (
    is_recent_pushed_sha,
    run_pr_sentinel,
    validate_clone_url,
    validate_git_ref,
)
from src.config import settings
from src.logging import configure_logging, get_logger, redact_secrets

logger = get_logger(__name__)

_REPO_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_PR_ACTIONS = frozenset({"opened", "synchronize", "reopened"})

# shortcut: in-process PR dedup and concurrency cap; multi-worker deploys need a shared queue
_CONTAINER_SLOTS = threading.BoundedSemaphore(2)
_ACTIVE_PRS: set[tuple[str, int]] = set()
_ACTIVE_PRS_LOCK = threading.Lock()


def _get_github_token() -> str:
    return (os.getenv("GITHUB_TOKEN") or settings.github_token).strip()


def _get_webhook_secret() -> str:
    return (os.getenv("GITHUB_WEBHOOK_SECRET") or settings.GITHUB_WEBHOOK_SECRET).strip()


def _get_allowed_accounts() -> set[str]:
    raw = os.getenv("ALLOWED_GITHUB_ACCOUNTS") or settings.ALLOWED_GITHUB_ACCOUNTS or "abhay200416"
    return {account.strip().lower() for account in raw.split(",") if account.strip()}


def _verify_signature(raw_body: bytes, signature_header: str, secret: str) -> bool:
    if not signature_header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature_header)


def post_pr_comment(repo_full_name: str, pr_number: int, body: str) -> None:
    """Post a Markdown comment on a GitHub pull request via the Issues Comments API."""
    if not _REPO_NAME_RE.fullmatch(repo_full_name) or ".." in repo_full_name:
        raise ValueError(f"Invalid repo_full_name: {repo_full_name!r}")
    if isinstance(pr_number, bool) or not isinstance(pr_number, int) or pr_number <= 0:
        raise ValueError(f"Invalid pr_number: {pr_number!r}")

    token = _get_github_token()
    if not token:
        raise ValueError("Missing GITHUB_TOKEN for posting PR comments.")

    url = f"https://api.github.com/repos/{repo_full_name}/issues/{pr_number}/comments"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    response = httpx.post(url, json={"body": body}, headers=headers, timeout=15.0)
    response.raise_for_status()
    logger.info("[PR #%d] Posted PR Sentinel comment to %s", pr_number, repo_full_name)


def handle_pr_in_background(
    repo_full_name: str,
    clone_url: str,
    branch: str,
    pr_number: int,
    base_branch: str,
) -> None:
    """Run PR Sentinel on the PR and post the outcome as a PR comment."""
    pr_key = (repo_full_name.lower(), pr_number)
    with _ACTIVE_PRS_LOCK:
        if pr_key in _ACTIVE_PRS:
            logger.info("[PR #%d] Skipping duplicate run while already active for %s", pr_number, repo_full_name)
            return
        _ACTIVE_PRS.add(pr_key)

    try:
        with _CONTAINER_SLOTS:
            try:
                result = run_pr_sentinel(
                    repo_full_name=repo_full_name,
                    clone_url=clone_url,
                    branch=branch,
                    pr_number=pr_number,
                    base_branch=base_branch,
                )
            except Exception:
                logger.exception("[PR #%d] Background PR Sentinel run failed for %s", pr_number, repo_full_name)
                return
    finally:
        with _ACTIVE_PRS_LOCK:
            _ACTIVE_PRS.discard(pr_key)

    report = redact_secrets(str(result.get("report") or ""))
    if result.get("passed"):
        commit_sha = result.get("commit_sha")
        if commit_sha:
            status_note = f"An automated fix commit (`{commit_sha}`) was pushed to `{branch}`."
        elif result.get("has_changes"):
            status_note = "Fixes were generated, but pushing the commit failed (check server logs)."
        else:
            status_note = "No code changes were needed."
        comment_body = f"## PR Sentinel: All Tests Passed\n\n{status_note}\n\n{report}"
    else:
        comment_body = (
            "## PR Sentinel: Tests Failing (Human Review Needed)\n\n"
            "No broken code was pushed after 5 attempts.\n\n"
            f"{report}"
        )

    try:
        post_pr_comment(repo_full_name=repo_full_name, pr_number=pr_number, body=comment_body)
    except Exception:
        logger.exception("[PR #%d] Failed to post comment to %s", pr_number, repo_full_name)


@asynccontextmanager
async def _lifespan(_: FastAPI):
    configure_logging()
    logger.info("Starting PR Sentinel FastAPI service")
    yield


app = FastAPI(title="PR Sentinel", lifespan=_lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "pr-sentinel"}


@app.post("/webhook/github")
async def github_webhook(request: Request, background_tasks: BackgroundTasks) -> dict[str, Any]:
    secret = _get_webhook_secret()
    if not secret:
        logger.error("GITHUB_WEBHOOK_SECRET is not configured")
        raise HTTPException(status_code=500, detail="Webhook secret is not configured.")

    raw_body = await request.body()
    signature = request.headers.get("X-Hub-Signature-256", "")
    if not _verify_signature(raw_body, signature, secret):
        logger.warning("Rejected GitHub webhook with invalid signature")
        raise HTTPException(status_code=401, detail="Invalid signature.")

    event = request.headers.get("X-GitHub-Event", "")
    if event != "pull_request":
        return {"status": "ignored", "reason": "unsupported_event"}

    try:
        payload = json.loads(raw_body)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON payload.") from exc

    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Invalid webhook payload.")

    if payload.get("action") not in _PR_ACTIONS:
        return {"status": "ignored", "reason": "unsupported_action"}

    sender_login = str(((payload.get("sender") or {}).get("login")) or "")
    if sender_login == "pr-sentinel[bot]" or "[bot]" in sender_login:
        logger.info("Ignoring bot-triggered webhook from %s", sender_login)
        return {"status": "ignored", "reason": "bot_sender"}

    repository = payload.get("repository") or {}
    owner_login = str(((repository.get("owner") or {}).get("login")) or "")
    if not owner_login or owner_login.lower() not in _get_allowed_accounts():
        logger.warning("Rejected webhook for disallowed repository owner: %s", owner_login or "<missing>")
        raise HTTPException(status_code=403, detail="Repository owner is not allowed.")

    pull_request = payload.get("pull_request") or {}
    repo_full_name = repository.get("full_name")
    clone_url = repository.get("clone_url")
    branch = (pull_request.get("head") or {}).get("ref")
    base_branch = (pull_request.get("base") or {}).get("ref")
    pr_number = payload.get("number") or pull_request.get("number")

    if not all(
        isinstance(val, str) and val.strip()
        for val in (repo_full_name, clone_url, branch, base_branch)
    ) or isinstance(pr_number, bool) or not isinstance(pr_number, int) or pr_number <= 0:
        raise HTTPException(status_code=400, detail="Missing required pull_request payload fields.")

    head_sha = str((pull_request.get("head") or {}).get("sha") or "")
    if is_recent_pushed_sha(head_sha):
        logger.info("[PR #%d] Ignoring webhook for PR Sentinel commit %s", pr_number, head_sha[:7])
        return {"status": "ignored", "reason": "sentinel_commit"}

    try:
        if not _REPO_NAME_RE.fullmatch(repo_full_name) or ".." in repo_full_name:
            raise ValueError(f"Invalid repo_full_name: {repo_full_name!r}")
        clone_url = validate_clone_url(clone_url)
        branch = validate_git_ref(branch, "branch")
        base_branch = validate_git_ref(base_branch, "base_branch")
    except ValueError as exc:
        logger.warning("[PR #%d] Rejected invalid pull_request fields: %s", pr_number, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    background_tasks.add_task(
        handle_pr_in_background,
        repo_full_name,
        clone_url,
        branch,
        pr_number,
        base_branch,
    )
    logger.info("[PR #%d] Accepted webhook for %s (%s -> %s)", pr_number, repo_full_name, branch, base_branch)
    return {"status": "accepted", "pr": pr_number}
