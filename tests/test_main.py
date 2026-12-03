from __future__ import annotations

import hashlib
import hmac
import json
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from src import main


def _sign(body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


def _pr_payload(
    *,
    action: str = "opened",
    owner: str = "abhay200416",
    sender: str = "abhay200416",
    number: int = 12,
) -> dict:
    return {
        "action": action,
        "number": number,
        "sender": {"login": sender},
        "repository": {
            "full_name": f"{owner}/demo-repo",
            "clone_url": f"https://github.com/{owner}/demo-repo.git",
            "owner": {"login": owner},
        },
        "pull_request": {
            "number": number,
            "head": {"ref": "fix/tests"},
            "base": {"ref": "main"},
        },
    }


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "top-secret-webhook")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test_token_12345678")
    monkeypatch.setenv("ALLOWED_GITHUB_ACCOUNTS", "abhay200416,octocat")
    return TestClient(main.app)


def test_health_endpoint(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "service": "pr-sentinel"}


def test_webhook_rejects_bad_or_missing_signature(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.dumps(_pr_payload()).encode("utf-8")

    bad = client.post(
        "/webhook/github",
        content=body,
        headers={"X-GitHub-Event": "pull_request", "X-Hub-Signature-256": "sha256=deadbeef"},
    )
    assert bad.status_code == 401

    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "")
    monkeypatch.setattr(main.settings, "GITHUB_WEBHOOK_SECRET", "")
    no_secret = client.post(
        "/webhook/github",
        content=body,
        headers={"X-GitHub-Event": "pull_request", "X-Hub-Signature-256": "sha256=deadbeef"},
    )
    assert no_secret.status_code == 500


def test_webhook_filters_events_actions_bots_and_owners(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = MagicMock()
    monkeypatch.setattr(main, "handle_pr_in_background", worker)

    def post(payload: dict, *, event: str = "pull_request") -> object:
        body = json.dumps(payload).encode("utf-8")
        return client.post(
            "/webhook/github",
            content=body,
            headers={"X-GitHub-Event": event, "X-Hub-Signature-256": _sign(body, "top-secret-webhook")},
        )

    assert post(_pr_payload(), event="push").json()["status"] == "ignored"
    assert post(_pr_payload(action="closed")).json()["status"] == "ignored"
    assert post(_pr_payload(sender="pr-sentinel[bot]")).json()["status"] == "ignored"
    assert post(_pr_payload(sender="dependabot[bot]")).json()["status"] == "ignored"
    assert post(_pr_payload(owner="stranger")).status_code == 403
    worker.assert_not_called()

    accepted = post(_pr_payload(action="synchronize", owner="Abhay200416", number=99))
    assert accepted.status_code == 200
    assert accepted.json() == {"status": "accepted", "pr": 99}
    worker.assert_called_once_with(
        "Abhay200416/demo-repo",
        "https://github.com/Abhay200416/demo-repo.git",
        "fix/tests",
        99,
        "main",
    )


def test_handle_pr_in_background_posts_pass_and_fail_comments(monkeypatch: pytest.MonkeyPatch) -> None:
    posted: list[tuple[str, int, str]] = []
    monkeypatch.setattr(
        main,
        "post_pr_comment",
        lambda repo_full_name, pr_number, body: posted.append((repo_full_name, pr_number, body)),
    )

    monkeypatch.setattr(
        main,
        "run_pr_sentinel",
        lambda *args, **kwargs: {"passed": True, "has_changes": True, "commit_sha": "abc1234", "report": "All good"},
    )
    main.handle_pr_in_background("abhay200416/r", "https://github.com/abhay200416/r.git", "b", 1, "main")
    assert "## PR Sentinel: All Tests Passed" in posted[-1][2]
    assert "abc1234" in posted[-1][2]

    monkeypatch.setattr(
        main,
        "run_pr_sentinel",
        lambda *args, **kwargs: {"passed": True, "has_changes": False, "commit_sha": None, "report": "Clean"},
    )
    main.handle_pr_in_background("abhay200416/r", "https://github.com/abhay200416/r.git", "b", 1, "main")
    assert "No code changes were needed" in posted[-1][2]

    monkeypatch.setattr(
        main,
        "run_pr_sentinel",
        lambda *args, **kwargs: {"passed": False, "has_changes": True, "commit_sha": None, "report": "Still failing"},
    )
    main.handle_pr_in_background("abhay200416/r", "https://github.com/abhay200416/r.git", "b", 1, "main")
    assert "## PR Sentinel: Tests Failing (Human Review Needed)" in posted[-1][2]
    assert "No broken code was pushed after 5 attempts" in posted[-1][2]


def test_post_pr_comment_calls_github_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test_token_12345678")
    fake_resp = MagicMock()
    mock_post = MagicMock(return_value=fake_resp)
    monkeypatch.setattr(main.httpx, "post", mock_post)

    main.post_pr_comment("abhay200416/demo", 5, "Hello PR")

    mock_post.assert_called_once()
    url = mock_post.call_args.args[0]
    kwargs = mock_post.call_args.kwargs
    assert url == "https://api.github.com/repos/abhay200416/demo/issues/5/comments"
    assert kwargs["headers"]["Authorization"] == "Bearer ghp_test_token_12345678"
    assert kwargs["headers"]["Accept"] == "application/vnd.github+json"
    assert kwargs["json"] == {"body": "Hello PR"}
    fake_resp.raise_for_status.assert_called_once()


def test_webhook_rejects_invalid_repo_fields_and_ignores_sentinel_commit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.agents.agent import record_pushed_sha

    worker = MagicMock()
    monkeypatch.setattr(main, "handle_pr_in_background", worker)

    def post(payload: dict) -> object:
        body = json.dumps(payload).encode("utf-8")
        return client.post(
            "/webhook/github",
            content=body,
            headers={"X-GitHub-Event": "pull_request", "X-Hub-Signature-256": _sign(body, "top-secret-webhook")},
        )

    bad_url = _pr_payload()
    bad_url["repository"]["clone_url"] = "https://evil.com/abhay200416/demo-repo.git"
    assert post(bad_url).status_code == 400

    bad_branch = _pr_payload()
    bad_branch["pull_request"]["head"]["ref"] = "main; id"
    assert post(bad_branch).status_code == 400

    sentinel_sha = "b" * 40
    record_pushed_sha(sentinel_sha)
    loop_payload = _pr_payload(action="synchronize")
    loop_payload["pull_request"]["head"]["sha"] = sentinel_sha
    res = post(loop_payload)
    assert res.status_code == 200
    assert res.json() == {"status": "ignored", "reason": "sentinel_commit"}
    worker.assert_not_called()


def test_handle_pr_in_background_skips_duplicate_active_pr(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    started = threading.Event()
    release = threading.Event()
    calls: list[int] = []

    def slow_run(**kwargs):
        calls.append(kwargs["pr_number"])
        started.set()
        release.wait(timeout=5)
        return {"passed": True, "has_changes": False, "commit_sha": None, "report": "ok"}

    monkeypatch.setattr(main, "run_pr_sentinel", slow_run)
    monkeypatch.setattr(main, "post_pr_comment", MagicMock())

    t1 = threading.Thread(
        target=main.handle_pr_in_background,
        args=("abhay200416/demo", "https://github.com/abhay200416/demo.git", "b", 77, "main"),
    )
    t1.start()
    assert started.wait(timeout=2)

    main.handle_pr_in_background("abhay200416/demo", "https://github.com/abhay200416/demo.git", "b", 77, "main")
    release.set()
    t1.join(timeout=2)

    assert calls == [77]
