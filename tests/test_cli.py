"""CLI tests: secrets check, approval prompt, exit codes and markup safety.

The orchestrator is replaced by a fake that emits one event, asks for approval and ends the
run accordingly, so these cover only what the CLI layer itself decides.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from devpilot import cli
from devpilot.config import database_path
from devpilot.models import Run, RunState
from devpilot.store import RunStore

URL = "https://github.com/o/r"
runner = CliRunner()


class FakeOrchestrator:
    plan = ["src/app.py: change it"]
    message = "Plan ready."
    constructed = 0

    def __init__(self, store, on_event, github_token, api_key, workspaces, on_wait=None, max_tokens=0) -> None:
        FakeOrchestrator.constructed += 1
        self.on_event = on_event

    def run(self, repository_url: str, issue_number: int, approve) -> Run:
        workflow_run = Run(repository_url=repository_url, issue_number=issue_number, plan=list(self.plan))
        self.on_event(workflow_run.transition(RunState.AWAITING_APPROVAL, self.message))
        decision = approve(workflow_run)
        final = RunState.COMPLETED if decision is True else RunState.REJECTED
        self.on_event(workflow_run.transition(final, f"decision: {decision!r}"))
        return workflow_run


@pytest.fixture(autouse=True)
def environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEV_PILOT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(cli, "LiveOrchestrator", FakeOrchestrator)
    monkeypatch.setattr(FakeOrchestrator, "plan", ["src/app.py: change it"])
    monkeypatch.setattr(FakeOrchestrator, "message", "Plan ready.")
    monkeypatch.setattr(FakeOrchestrator, "constructed", 0)


def invoke(*arguments: str, input: str | None = None):
    return runner.invoke(cli.app, list(arguments), input=input)


def test_approved_run_exits_zero() -> None:
    result = invoke("run", URL, "--issue", "1", input="y\n")
    assert result.exit_code == 0, result.output
    assert "completed" in result.output


@pytest.mark.parametrize("answer", ["n\n", "\n"])
def test_rejected_run_exits_nonzero(answer: str) -> None:
    result = invoke("run", URL, "--issue", "1", input=answer)
    assert result.exit_code == 1, result.output
    assert "rejected" in result.output


def test_closed_input_at_the_prompt_rejects_instead_of_failing() -> None:
    result = invoke("run", URL, "--issue", "1", input="")
    assert result.exit_code == 1, result.output
    assert "decision: False" in result.output
    assert "Abort" not in result.output


@pytest.mark.parametrize("missing", ["GITHUB_TOKEN", "OPENROUTER_API_KEY"])
def test_missing_secret_stops_before_the_run(monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    monkeypatch.delenv(missing)
    result = invoke("run", URL, "--issue", "1", input="y\n")
    assert result.exit_code == 1
    assert missing in result.output
    assert "Traceback" not in result.output
    assert FakeOrchestrator.constructed == 0


def test_markup_in_plan_and_events_is_shown_literally(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FakeOrchestrator, "plan", ["a.py: take list[str] [/bold] [red]x"])
    monkeypatch.setattr(FakeOrchestrator, "message", "Ready [/] [red]really[/red]")
    result = invoke("run", URL, "--issue", "1", input="y\n")
    assert result.exit_code == 0, result.output
    assert "a.py: take list[str] [/bold] [red]x" in result.output
    assert "Ready [/] [red]really[/red]" in result.output


def test_show_prints_stored_markup_literally() -> None:
    cli.store()  # creates the home directory and database
    workflow_run = Run(repository_url=URL, issue_number=3)
    workflow_run.transition(RunState.FAILED, "KeyError: [/bold] list[str]")
    workflow_run.review = {"verdict": "concerns", "summary": "uses [red]", "findings": ["dict[str, int]"]}
    RunStore(database_path()).save(workflow_run)
    result = invoke("show", workflow_run.id)
    assert result.exit_code == 0, result.output
    for text in ("KeyError: [/bold] list[str]", "uses [red]", "dict[str, int]"):
        assert text in result.output


def test_clean_also_removes_leftover_sandbox_copies() -> None:
    import os
    import time

    from devpilot.config import home_dir
    cli.store()
    old = home_dir() / "sandbox" / "run-old" / "work"
    old.mkdir(parents=True)
    (old / "big.bin").write_bytes(b"x" * 1000)
    stale = time.time() - 7200
    os.utime(old.parent, (stale, stale))
    fresh = home_dir() / "sandbox" / "run-live"
    fresh.mkdir()
    result = invoke("clean", "--force")
    assert result.exit_code == 0, result.output
    assert not old.parent.exists(), "a leftover copy is reclaimed"
    assert fresh.exists(), "a copy a run may still be using is left alone"
