from __future__ import annotations

import base64
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from deepagents.backends.protocol import ExecuteResponse

from src.agents import agent as state, prompts


@pytest.fixture
def _mock_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(state.settings, "github_token", "ghp_secret_token_12345678")
    monkeypatch.setattr(state.settings, "google_api_key", "AIzaSyFakeKeyForTests123456")
    monkeypatch.setattr(state.settings, "google_model", "gemini-2.5-pro")
    monkeypatch.setattr(state.settings, "groq_api_key", "gsk_fake_groq_key_12345678")
    monkeypatch.setattr(state.settings, "groq_model", "llama-3.3-70b-versatile")
    monkeypatch.setattr(state.settings, "checkpointer_db", ":memory:")
    monkeypatch.setattr(state.settings, "langfuse_public_key", "")
    monkeypatch.setattr(state.settings, "langfuse_secret_key", "")


def test_run_pr_sentinel_rejects_unsafe_inputs_before_booting_docker(
    monkeypatch: pytest.MonkeyPatch, _mock_settings: None
) -> None:
    booted = MagicMock()
    monkeypatch.setattr(state, "DockerSandbox", booted)

    with pytest.raises(ValueError, match="pr_number"):
        state.run_pr_sentinel("org/repo", "https://github.com/org/repo.git", "fix-1", 0)

    with pytest.raises(ValueError, match="repo_full_name"):
        state.run_pr_sentinel("org/../evil", "https://github.com/org/repo.git", "fix-1", 1)

    with pytest.raises(ValueError, match="branch"):
        state.run_pr_sentinel("org/repo", "https://github.com/org/repo.git", "main; rm -rf /", 1)

    with pytest.raises(ValueError, match="branch"):
        state.run_pr_sentinel("org/repo", "https://github.com/org/repo.git", "--upload-pack=evil", 1)

    with pytest.raises(ValueError, match="clone_url"):
        state.run_pr_sentinel("org/repo", "https://evil.com/org/repo.git", "fix-1", 1)

    with pytest.raises(ValueError, match="clone_url"):
        state.run_pr_sentinel("org/repo", "http://github.com/org/repo.git", "fix-1", 1)

    monkeypatch.setattr(state.settings, "groq_api_key", "")
    with pytest.raises(ValueError, match="groq_api_key"):
        state.run_pr_sentinel("org/repo", "https://github.com/org/repo.git", "fix-1", 1)

    booted.assert_not_called()


def test_run_pr_sentinel_uses_prompts_fallback_and_pushes_on_pass(
    monkeypatch: pytest.MonkeyPatch, _mock_settings: None
) -> None:
    fake_sandbox = MagicMock()
    fake_sandbox.execute.side_effect = [
        ExecuteResponse(output="", exit_code=0),  # git clone
        ExecuteResponse(output=" M src/app.py\n", exit_code=0),  # git status
        ExecuteResponse(output="[fix-1 abc1234] fix", exit_code=0),  # git commit
        ExecuteResponse(output="", exit_code=0),  # git push
        ExecuteResponse(output="abc1234\n", exit_code=0),  # rev-parse
    ]
    monkeypatch.setattr(state, "DockerSandbox", lambda: fake_sandbox)
    monkeypatch.setattr(state, "ChatGoogleGenerativeAI", lambda **kwargs: MagicMock(**kwargs))
    monkeypatch.setattr(state, "ChatGroq", lambda **kwargs: MagicMock(**kwargs))

    captured_prompts: list[str] = []
    captured_configs: list[dict] = []
    captured_agent_kwargs: list[dict] = []

    fake_lf_client = MagicMock()
    fake_lf_handler = MagicMock()
    monkeypatch.setattr(state.settings, "langfuse_public_key", "pk-lf-test-1234")
    monkeypatch.setattr(state.settings, "langfuse_secret_key", "sk-lf-test-1234")
    monkeypatch.setattr(state.settings, "langfuse_base_url", "https://cloud.langfuse.com")
    monkeypatch.setattr(state, "Langfuse", lambda **kwargs: fake_lf_client)
    monkeypatch.setattr(state, "CallbackHandler", lambda **kwargs: fake_lf_handler)

    class FakeAgent:
        def invoke(self, payload: dict, config: dict) -> dict:
            captured_prompts.append(payload["messages"][0]["content"])
            captured_configs.append(config)
            return {
                "messages": [
                    SimpleNamespace(
                        content=[{"type": "text", "text": "Fixed bug.\nFINAL_STATUS: PASSED\nTEST_COMMAND: pytest"}]
                    )
                ]
            }

    def fake_create_deep_agent(**kwargs):
        captured_agent_kwargs.append(kwargs)
        return FakeAgent()

    monkeypatch.setattr(state, "create_deep_agent", fake_create_deep_agent)

    res = state.run_pr_sentinel(
        repo_full_name="org/repo",
        clone_url="https://github.com/org/repo.git",
        branch="feature/fix-1",
        pr_number=42,
        base_branch="main",
    )

    assert res["passed"] is True
    assert res["has_changes"] is True
    assert res["commit_sha"] == "abc1234"
    assert captured_agent_kwargs[0]["system_prompt"] == prompts.agent_system_prompt
    assert captured_agent_kwargs[0]["checkpointer"] is not None
    assert captured_configs[0]["configurable"]["thread_id"].startswith("org/repo:pr-42:")
    assert captured_configs[0]["callbacks"] == [fake_lf_handler]
    assert captured_configs[0]["metadata"]["langfuse_session_id"] == "org/repo#pr-42"
    fake_lf_client.flush.assert_called_once()
    middleware = captured_agent_kwargs[0]["middleware"]
    assert any(isinstance(m, state.ModelFallbackMiddleware) for m in middleware)
    assert any(type(m).__name__ == "SentinelGuardrailMiddleware" for m in middleware)
    assert "ghp_secret_token_12345678" not in captured_prompts[0]
    assert "x-access-token" not in captured_prompts[0]
    fake_sandbox.terminate.assert_called_once()


def test_run_pr_sentinel_uses_last_final_status_and_scrubs_clone_error(
    monkeypatch: pytest.MonkeyPatch, _mock_settings: None
) -> None:
    basic_auth = base64.b64encode(b"x-access-token:ghp_secret_token_12345678").decode("ascii")
    fake_sandbox = MagicMock()
    fake_sandbox.execute.return_value = ExecuteResponse(
        output=f"fatal: auth failed for {basic_auth}", exit_code=128
    )
    monkeypatch.setattr(state, "DockerSandbox", lambda: fake_sandbox)

    with pytest.raises(RuntimeError, match="\\[REDACTED\\]") as exc_info:
        state.run_pr_sentinel("org/repo", "https://github.com/org/repo.git", "fix-1", 7)

    assert basic_auth not in str(exc_info.value)
    fake_sandbox.terminate.assert_called_once()

    fake_sandbox.execute.side_effect = [
        ExecuteResponse(output="", exit_code=0),  # git clone
        ExecuteResponse(output=" M src/app.py\n", exit_code=0),  # git status
    ]
    monkeypatch.setattr(state, "ChatGoogleGenerativeAI", lambda **kwargs: MagicMock())
    monkeypatch.setattr(state, "ChatGroq", lambda **kwargs: MagicMock())
    monkeypatch.setattr(
        state,
        "create_deep_agent",
        lambda **kwargs: SimpleNamespace(
            invoke=lambda payload, config: {
                "messages": [
                    SimpleNamespace(
                        content="Earlier note:\nFINAL_STATUS: PASSED\nActual result:\nFINAL_STATUS: FAILED"
                    )
                ]
            }
        ),
    )

    res = state.run_pr_sentinel("org/repo", "https://github.com/org/repo.git", "fix-1", 7)
    assert res["passed"] is False
    assert res["commit_sha"] is None


def test_run_pr_sentinel_uses_postgres_checkpointer_from_settings(
    monkeypatch: pytest.MonkeyPatch, _mock_settings: None
) -> None:
    from contextlib import contextmanager

    fake_saver = MagicMock()
    seen_conn_strings: list[str] = []

    @contextmanager
    def fake_from_conn_string(conn_string: str):
        seen_conn_strings.append(conn_string)
        yield fake_saver

    fake_sandbox = MagicMock()
    fake_sandbox.execute.side_effect = [
        ExecuteResponse(output="", exit_code=0),  # git clone
        ExecuteResponse(output="", exit_code=0),  # git status
    ]
    captured_checkpointers: list[object] = []

    monkeypatch.setattr(state.settings, "checkpointer_db", "postgresql://user:pass@localhost:5432/pr_sentinel")
    monkeypatch.setattr(state.PostgresSaver, "from_conn_string", fake_from_conn_string)
    monkeypatch.setattr(state, "DockerSandbox", lambda: fake_sandbox)
    monkeypatch.setattr(state, "ChatGoogleGenerativeAI", lambda **kwargs: MagicMock())
    monkeypatch.setattr(state, "ChatGroq", lambda **kwargs: MagicMock())
    monkeypatch.setattr(
        state,
        "create_deep_agent",
        lambda **kwargs: (
            captured_checkpointers.append(kwargs["checkpointer"])
            or SimpleNamespace(
                invoke=lambda payload, config: {
                    "messages": [SimpleNamespace(content="FINAL_STATUS: PASSED\nTEST_COMMAND: pytest")]
                }
            )
        ),
    )

    res = state.run_pr_sentinel("org/repo", "https://github.com/org/repo.git", "fix-1", 8)
    assert res["passed"] is True
    assert seen_conn_strings == ["postgresql://user:pass@localhost:5432/pr_sentinel"]
    fake_saver.setup.assert_called_once()
    assert captured_checkpointers == [fake_saver]
    fake_sandbox.terminate.assert_called_once()


def test_run_pr_sentinel_terminates_sandbox_on_flush_error_and_records_pushed_sha(
    monkeypatch: pytest.MonkeyPatch, _mock_settings: None
) -> None:
    full_sha = "a" * 40
    fake_sandbox = MagicMock()
    fake_sandbox.execute.side_effect = [
        ExecuteResponse(output="", exit_code=0),  # git clone
        ExecuteResponse(output=" M src/app.py\n", exit_code=0),  # git status
        ExecuteResponse(output=f"[fix-1 {full_sha[:7]}] fix\n{full_sha}\n", exit_code=0),  # commit + rev-parse
        ExecuteResponse(output="", exit_code=0),  # git push
        ExecuteResponse(output=f"{full_sha[:7]}\n", exit_code=0),  # rev-parse --short
    ]
    fake_lf_client = MagicMock()
    fake_lf_client.flush.side_effect = RuntimeError("langfuse unreachable")

    monkeypatch.setattr(state.settings, "langfuse_public_key", "pk-lf-test-1234")
    monkeypatch.setattr(state.settings, "langfuse_secret_key", "sk-lf-test-1234")
    monkeypatch.setattr(state, "Langfuse", lambda **kwargs: fake_lf_client)
    monkeypatch.setattr(state, "CallbackHandler", lambda **kwargs: MagicMock())
    monkeypatch.setattr(state, "DockerSandbox", lambda: fake_sandbox)
    monkeypatch.setattr(state, "ChatGoogleGenerativeAI", lambda **kwargs: MagicMock())
    monkeypatch.setattr(state, "ChatGroq", lambda **kwargs: MagicMock())
    monkeypatch.setattr(
        state,
        "create_deep_agent",
        lambda **kwargs: SimpleNamespace(
            invoke=lambda payload, config: {
                "messages": [SimpleNamespace(content="FINAL_STATUS: PASSED\nTEST_COMMAND: pytest")]
            }
        ),
    )

    with pytest.raises(RuntimeError, match="langfuse unreachable"):
        state.run_pr_sentinel("org/repo", "https://github.com/org/repo.git", "fix-1", 11)

    fake_sandbox.terminate.assert_called_once()
    assert state.is_recent_pushed_sha(full_sha)
    status_cmd = fake_sandbox.execute.call_args_list[1].args[0]
    assert ":(exclude).pytest_cache" in status_cmd
    commit_cmd = fake_sandbox.execute.call_args_list[2].args[0]
    assert "core.hooksPath=/dev/null" in commit_cmd


def test_settings_allows_empty_env_defaults() -> None:
    from src.config import Settings

    empty = Settings(_env_file=None)
    assert empty.checkpointer_db == ""
    assert empty.google_api_key == ""
