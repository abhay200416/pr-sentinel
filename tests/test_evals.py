from __future__ import annotations

import json

import pytest

from src.evals import evaluator


def test_run_all_evals_passes_all_categories() -> None:
    summary = evaluator.run_all_evals()
    assert summary.total == 10
    assert summary.failed == 0
    assert summary.overall_score == 1.0
    assert set(summary.by_category) == {"guardrails", "agent_workflow", "webhook_api", "sandbox_logging"}


def test_run_all_evals_filters_categories_and_rejects_unknown() -> None:
    summary = evaluator.run_all_evals(["guardrails"])
    assert summary.total == 3
    assert summary.passed == 3

    with pytest.raises(ValueError, match="Unknown eval category"):
        evaluator.run_all_evals(["nonexistent"])


def test_eval_cli_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = evaluator.main(["--category", "guardrails", "--json"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] == payload["total"] == 3
    assert payload["overall_score"] == 1.0
