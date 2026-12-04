"""Token counting and the per-run limit: counted from every reply, stopped without retrying."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from devpilot import cli, llm
from devpilot import orchestrator as orchestrator_module
from devpilot.agent import run_agent
from devpilot.llm import BudgetExceeded, Usage
from devpilot.models import RunState
from test_agent import FINISH, Model, call, turn
from test_flow import build


def reply(content: str = '{"plan":["a"]}', prompt: int = 100, completion: int = 20) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}


def test_usage_adds_up_each_reply() -> None:
    usage = Usage()
    usage.add(reply(prompt=100, completion=20))
    usage.add(reply(prompt=250, completion=30))
    assert (usage.prompt, usage.completion, usage.total) == (350, 50, 400)


@pytest.mark.parametrize("response", [{}, {"usage": None}, {"usage": {"prompt_tokens": "x"}}, "not a dict"])
def test_a_reply_without_usable_counts_adds_nothing(response) -> None:
    usage = Usage()
    usage.add(response)
    assert usage.total == 0


def test_passing_the_limit_stops_with_a_clear_reason() -> None:
    usage = Usage(limit=300)
    usage.add(reply(prompt=200, completion=50))
    with pytest.raises(BudgetExceeded, match="used 360 tokens, over its limit of 300.*DEVPILOT_MAX_TOKENS"):
        usage.add(reply(prompt=100, completion=10))


def test_a_limit_of_zero_means_no_limit() -> None:
    usage = Usage(limit=0)
    usage.add(reply(prompt=10**9, completion=0))


def test_the_limit_is_not_a_retryable_model_error() -> None:
    """Every retry loop retries LLMError; retrying here would spend more of the budget."""
    assert not issubclass(BudgetExceeded, llm.LLMError)


def test_both_kinds_of_call_are_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "post", lambda request, deadline, **_: reply(prompt=70, completion=7))
    usage = Usage()
    llm.complete("k", "s", "p", usage=usage)
    llm.chat("k", [{"role": "user", "content": "hi"}], [], usage=usage)
    assert usage.total == 154


def test_json_call_stops_at_the_limit_instead_of_retrying(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(llm, "post", lambda request, deadline, **_: calls.append(1) or reply("not json", prompt=500))
    with pytest.raises(BudgetExceeded):
        llm.json_call("k", "s", "p", usage=Usage(limit=100))
    assert len(calls) == 1


def test_the_agent_loop_stops_at_the_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def chat(api_key, messages, tools, deadline=0, tick=None, usage=None):
        usage.add(reply(prompt=600))
        return turn(call("list_files", {}))

    monkeypatch.setattr(llm, "chat", chat)
    usage = Usage(limit=1000)
    with pytest.raises(BudgetExceeded):
        run_agent("k", tmp_path, "s", "t", FINISH, usage=usage)
    assert usage.total == 1240  # stopped on the second reply, the first past the limit


def test_a_run_over_its_limit_fails_and_records_what_it_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, github, _ = build(tmp_path, monkeypatch)
    agent.max_tokens = 1000

    def implement(*args, **kwargs):
        agent.usage.add(reply(prompt=1500, completion=0))

    monkeypatch.setattr(agent, "_implement", implement)
    run = agent.run("https://github.com/o/r", 1, lambda _: True)
    assert run.state is RunState.FAILED
    assert "BudgetExceeded" in run.events[-1].message and "limit of 1,000" in run.events[-1].message
    assert github.created == []
    assert agent.store.get(run.id).usage == {"prompt": 1500, "completion": 0}


def test_running_out_during_the_review_still_opens_the_verified_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The change already passed its tests; discarding it would waste what the limit protects."""
    def review(issue, patch, verification, **k):
        raise BudgetExceeded("over")

    agent, github, _ = build(tmp_path, monkeypatch, review=review)
    revisions = []
    monkeypatch.setattr(agent, "_implement", lambda *a, **k: revisions.append(k) or ["LICENSE"])
    run = agent.run("https://github.com/o/r", 1, lambda _: True)
    assert run.state is RunState.COMPLETED and len(github.created) == 1
    assert run.review["verdict"] == "skipped"
    assert "Automated review — Skipped." in github.created[0][1] and "DEVPILOT_MAX_TOKENS" in github.created[0][1]
    assert len(revisions) == 1, "no revision after the limit: nothing more asks the model"


def test_a_revision_cut_short_by_the_limit_is_undone_and_the_reviewed_change_ships(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    reviews = iter([{"verdict": "concerns", "summary": "Missing a case.", "findings": ["x"]}])
    agent, github, _ = build(tmp_path, monkeypatch, review=lambda *a, **k: next(reviews))

    def implement(workspace, issue, plan, feedback="", already=frozenset(), changed=None):
        if not feedback:
            (workspace / "LICENSE").write_text("MIT\n")
            return ["LICENSE"]
        (workspace / "LICENSE").write_text("half-revised\n")
        (workspace / "EXTRA.md").write_text("new\n")
        changed.update({"LICENSE": None, "EXTRA.md": None})
        raise BudgetExceeded("over")

    monkeypatch.setattr(agent, "_implement", implement)
    committed = []
    monkeypatch.setattr(orchestrator_module, "commit_and_push", lambda ws, branch, msg, token, paths: committed.append(paths))
    run = agent.run("https://github.com/o/r", 1, lambda _: True)
    workspace = agent.workspaces / run.id
    assert run.state is RunState.COMPLETED
    assert (workspace / "LICENSE").read_text() == "MIT\n" and not (workspace / "EXTRA.md").exists()
    assert committed == [["LICENSE"]], "only the reviewed change is committed"
    assert "cut short by the token limit" in github.created[0][1]


def test_running_out_while_implementing_still_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Before anything is verified there is nothing worth shipping."""
    agent, github, _ = build(tmp_path, monkeypatch)
    monkeypatch.setattr(agent, "_implement", lambda *a, **k: (_ for _ in ()).throw(BudgetExceeded("over")))
    run = agent.run("https://github.com/o/r", 1, lambda _: True)
    assert run.state is RunState.FAILED and github.created == []


def test_each_run_starts_counting_from_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, _, _ = build(tmp_path, monkeypatch)
    monkeypatch.setattr(agent, "_implement", lambda *a, **k: agent.usage.add(reply(prompt=40, completion=2)) or ["LICENSE"])
    first = agent.run("https://github.com/o/r", 1, lambda _: True)
    second = agent.run("https://github.com/o/r", 2, lambda _: True)
    assert first.usage == second.usage == {"prompt": 40, "completion": 2}


# CLI

runner = CliRunner()


@pytest.fixture
def cli_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list:
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    limits: list = []

    class Fake:
        def __init__(self, *args, max_tokens=None, **kwargs) -> None:
            limits.append(max_tokens)

        def run(self, repository_url, issue_number, approve):
            from devpilot.models import Run
            run = Run(repository_url=repository_url, issue_number=issue_number, usage={"prompt": 45900, "completion": 2310})
            run.transition(RunState.COMPLETED, "done")
            return run

    monkeypatch.setattr(cli, "LiveOrchestrator", Fake)
    return limits


def test_the_cli_passes_the_limit_and_shows_tokens(cli_environment: list, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEVPILOT_MAX_TOKENS", "50000")
    result = runner.invoke(cli.app, ["run", "https://github.com/o/r", "--issue", "1"])
    assert result.exit_code == 0, result.output
    assert cli_environment == [50000]
    assert "Tokens: 48,210 (45,900 in, 2,310 out)" in result.output


def test_the_cli_uses_the_default_limit_when_unset(cli_environment: list) -> None:
    runner.invoke(cli.app, ["run", "https://github.com/o/r", "--issue", "1"])
    assert cli_environment == [llm.MAX_TOKENS]


@pytest.mark.parametrize("value", ["lots", "-5", "1.5"])
def test_an_invalid_limit_stops_before_the_run(cli_environment: list, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("DEVPILOT_MAX_TOKENS", value)
    result = runner.invoke(cli.app, ["run", "https://github.com/o/r", "--issue", "1"])
    assert result.exit_code == 1 and "DEVPILOT_MAX_TOKENS" in result.output
    assert cli_environment == []
