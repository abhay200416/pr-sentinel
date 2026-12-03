from __future__ import annotations

from pathlib import Path

import pytest

from src.logging import configure_logging, get_logger, redact_secrets


@pytest.fixture(autouse=True)
def _reset_logging(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("src.logging._load_runtime_config", lambda: (None, ("supersecretvalue123",)))
    yield
    configure_logging(log_file_path=None)


def test_redact_secrets_masks_tokens_headers_and_urls() -> None:
    sample = (
        "gh=ghp_1234567890abcdef1234 "
        "pat=github_pat_1234567890abcdefghij "
        "google=AIzaSyA1234567890abcdefghij "
        "groq=gsk_1234567890abcdefghij "
        "lf=sk-lf-12345678-abcd-efgh "
        "Authorization: Bearer topsecret.jwt.token "
        "url=https://alice:hunter2@github.com/org/repo.git "
        '{"api_key": "mysecretval", "token_count": 42} '
        "runtime=supersecretvalue123"
    )
    redacted = redact_secrets(sample, extra_secrets=("supersecretvalue123",))

    for leaked in (
        "ghp_1234567890abcdef1234",
        "github_pat_1234567890abcdefghij",
        "AIzaSyA1234567890abcdefghij",
        "gsk_1234567890abcdefghij",
        "sk-lf-12345678-abcd-efgh",
        "topsecret.jwt.token",
        "hunter2",
        "mysecretval",
        "supersecretvalue123",
    ):
        assert leaked not in redacted

    assert '"token_count": 42' in redacted


def test_logging_writes_to_stderr_not_stdout_and_prevents_injection(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", log_file_path=None)
    logger = get_logger("agents.test")

    logger.info("PR title: %s\x1b[31mred\x1b[0m", "fix\nFAKE | ERROR | root | injected\r")

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "FAKE | ERROR" in captured.err
    assert len(captured.err.strip().splitlines()) == 1
    assert "\\n" in captured.err
    assert "\\r" in captured.err
    assert "\x1b" not in captured.err


def test_exception_tracebacks_are_redacted(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="ERROR", log_file_path=None)
    logger = get_logger("agents.err")

    try:
        raise RuntimeError("failed with token=ghp_1234567890abcdef1234")
    except RuntimeError:
        logger.exception("request failed for supersecretvalue123")

    err = capsys.readouterr().err
    assert "ghp_1234567890abcdef1234" not in err
    assert "supersecretvalue123" not in err
    assert "[REDACTED]" in err


def test_file_logging_is_idempotent_and_rejects_directories(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "sentinel.log"
    configure_logging(level="INFO", log_file_path=log_path)
    configure_logging(level="INFO", log_file_path=log_path)

    logger = get_logger("agents.file")
    logger.info("github_token=secret12345")

    # Flush and close file handle before asserting contents
    configure_logging(log_file_path=None)

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "secret12345" not in lines[0]
    assert "[REDACTED]" in lines[0]

    with pytest.raises(ValueError, match="directory"):
        configure_logging(log_file_path=tmp_path)

    with pytest.raises(ValueError, match="Invalid log level"):
        configure_logging(level="NOPE", log_file_path=None)
