"""Planning through the agent loop: the model explores, then submits a plan that is checked."""

from __future__ import annotations

from pathlib import Path

import pytest

from devpilot import llm
from devpilot.github import Issue
from devpilot.orchestrator import AlreadyResolved, LiveOrchestrator, plan_problems
from devpilot.workspace import command
from test_agent import Model, call, turn

ISSUE = Issue(title="Add a Solarized theme", body="Like nord.", url="https://example.invalid/1")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "themes").mkdir()
    (tmp_path / "themes" / "nord.tcss").write_text("Screen { background: #2e3440; }\n")
    (tmp_path / "screens.py").write_text("THEMES = ['nord']\n")
    command(["git", "init", "--initial-branch", "main"], tmp_path)  # search runs git grep, as in a real clone
    return tmp_path


def planner() -> tuple[LiveOrchestrator, list[str]]:
    lines: list[str] = []
    orchestrator = LiveOrchestrator.__new__(LiveOrchestrator)
    orchestrator.api_key = "k"
    orchestrator._progress = lines.append
    return orchestrator, lines


def test_the_planner_explores_and_returns_the_submitted_plan(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = ["themes/solarized.tcss: create the theme", "screens.py: add 'solarized' to THEMES"]
    model = Model(
        turn(call("search", {"pattern": "THEMES"})),
        turn(call("submit_plan", {"plan": plan})),
    )
    monkeypatch.setattr(llm, "chat", model)
    orchestrator, lines = planner()
    assert orchestrator._plan(workspace, ISSUE, "Files:\nscreens.py") == plan
    assert "screens.py:1:THEMES = ['nord']" in model.requests[1]["messages"][-1]["content"]
    assert lines[0] == ' 1/15  searched "THEMES" → 1 match'
    task = model.requests[0]["messages"][1]["content"]
    assert "Add a Solarized theme" in task and "Files:\nscreens.py" in task


def test_a_guessed_path_is_sent_back_and_corrected(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = Model(
        turn(call("submit_plan", {"plan": ["src/screens.py: add solarized"]})),
        turn(call("submit_plan", {"plan": ["screens.py: add solarized"]})),
    )
    monkeypatch.setattr(llm, "chat", model)
    orchestrator, _ = planner()
    assert orchestrator._plan(workspace, ISSUE, "") == ["screens.py: add solarized"]
    assert "src/screens.py, which does not exist" in model.requests[1]["messages"][-1]["content"]


def test_a_rejected_plan_and_its_reason_reach_the_next_attempt(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = Model(turn(call("submit_plan", {"plan": ["screens.py: change it"]})))
    monkeypatch.setattr(llm, "chat", model)
    orchestrator, _ = planner()
    orchestrator._plan(workspace, ISSUE, "", rejected=[(["themes/nord.tcss: edit nord"], "do not touch nord")])
    task = model.requests[0]["messages"][1]["content"]
    assert "do not touch nord" in task and "genuinely different approach" in task


@pytest.mark.parametrize("plan", [
    ["screens.py: add solarized"],
    ["`screens.py`: add solarized"],
    ["./screens.py: add solarized"],
    ["themes/solarized.tcss: create the theme file"],
])
def test_good_plans_pass(workspace: Path, plan: list[str]) -> None:
    plan_problems(workspace, {"plan": plan})


@pytest.mark.parametrize("plan, reason", [
    ([], "1–5 steps"),
    (["a.py: x"] * 6, "1–5 steps"),
    (["Update the theme list"], "must start with a file path"),
    (["missing.py: tweak it"], "missing.py, which does not exist"),
    (["src/screens.py: add solarized to THEMES"], "src/screens.py, which does not exist"),
    (["../outside.py: create it"], "outside the repository"),
    ([".git/config: create a hook"], "outside the repository"),
])
def test_bad_plans_are_rejected_with_a_reason(workspace: Path, plan: list[str], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        plan_problems(workspace, {"plan": plan})


# Already resolved

def test_an_already_resolved_answer_needs_no_steps(workspace: Path) -> None:
    plan_problems(workspace, {"plan": [], "already_resolved": "screens.py already lists nord"})


def test_steps_and_already_resolved_together_are_rejected(workspace: Path) -> None:
    with pytest.raises(ValueError, match="not both"):
        plan_problems(workspace, {"plan": ["screens.py: x"], "already_resolved": "done"})


def test_an_empty_plan_without_an_explanation_is_rejected(workspace: Path) -> None:
    with pytest.raises(ValueError, match="1–5 steps"):
        plan_problems(workspace, {"plan": [], "already_resolved": "  "})


def test_the_planner_reports_an_already_resolved_issue(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "chat", Model(
        turn(call("submit_plan", {"plan": [], "already_resolved": "themes/nord.tcss exists"})),
    ))
    orchestrator, _ = planner()
    with pytest.raises(AlreadyResolved, match="themes/nord.tcss exists"):
        orchestrator._plan(workspace, ISSUE, "")


# Bugs found in the second review

@pytest.mark.parametrize("value", [True, 1, ["done"]])
def test_already_resolved_that_is_not_text_is_rejected_not_crashed_on(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, value,
) -> None:
    model = Model(
        turn(call("submit_plan", {"plan": ["screens.py: change it"], "already_resolved": value})),
        turn(call("submit_plan", {"plan": ["screens.py: change it"]})),
    )
    monkeypatch.setattr(llm, "chat", model)
    orchestrator, _ = planner()
    assert orchestrator._plan(workspace, ISSUE, "") == ["screens.py: change it"]
    assert "already_resolved must be text" in model.requests[1]["messages"][-1]["content"]


@pytest.mark.parametrize("plan, reason", [
    (["src/made_up.py: add a new theme to THEMES"], "does not exist"),
    (["themes/solarized.tcss: add a new theme"], "does not exist"),
    (["themes: create a helper"], "is a directory"),
    (["src\\\\b.py: create it"], "forward slashes"),
])
def test_guessed_paths_and_directories_are_rejected(workspace: Path, plan: list[str], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        plan_problems(workspace, {"plan": plan})


@pytest.mark.parametrize("plan", [
    ["themes/solarized dark.tcss: create the theme"],
    ["new/folder/file.py: new file holding the helper"],
])
def test_new_files_are_still_accepted_when_the_step_says_so(workspace: Path, plan: list[str]) -> None:
    plan_problems(workspace, {"plan": plan})


def test_after_a_rejection_already_resolved_is_not_accepted(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The user just said work is needed; the run must not end as a success without asking."""
    model = Model(
        turn(call("submit_plan", {"plan": [], "already_resolved": "nothing to do"})),
        turn(call("submit_plan", {"plan": ["screens.py: change it differently"]})),
    )
    monkeypatch.setattr(llm, "chat", model)
    orchestrator, _ = planner()
    plan = orchestrator._plan(workspace, ISSUE, "", rejected=[(["screens.py: x"], "do it differently")])
    assert plan == ["screens.py: change it differently"]
    assert "rejected" in model.requests[1]["messages"][-1]["content"]


def test_a_root_level_file_in_the_plan_must_be_changed() -> None:
    from devpilot.orchestrator import uncovered
    assert "README.md" in uncovered(["README.md: document the flag"], {"src/a.py"})
    assert uncovered(["README.md: document the flag"], {"README.md"}) is None


def test_a_verb_before_the_path_gets_a_clear_reason(workspace: Path) -> None:
    with pytest.raises(ValueError, match='start with the path, then a colon: "themes/x.tcss: create'):
        plan_problems(workspace, {"plan": ["create themes/x.tcss: the light theme"]})


# The first evaluation: "shown next to the score" was answered with "the level is shown somewhere"

def test_already_resolved_must_meet_every_specific_of_the_issue(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from devpilot.orchestrator import SUBMIT_PLAN
    model = Model(turn(call("submit_plan", {"plan": ["screens.py: change it"]})))
    monkeypatch.setattr(llm, "chat", model)
    orchestrator, _ = planner()
    orchestrator._plan(workspace, ISSUE, "")
    task = " ".join(model.requests[0]["messages"][-1]["content"].split())
    assert "for each part of the issue where it is already met" in task
    assert "what it sits next to" in task and "the issue is not resolved: plan the change for that detail" in task
    described = SUBMIT_PLAN["function"]["parameters"]["properties"]["already_resolved"]["description"]
    assert "every specific it names" in described and "any detail differs, the work is needed" in described


def test_after_a_rejection_the_resolved_wording_is_left_out(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = Model(turn(call("submit_plan", {"plan": ["screens.py: change it"]})))
    monkeypatch.setattr(llm, "chat", model)
    orchestrator, _ = planner()
    orchestrator._plan(workspace, ISSUE, "", rejected=[(["screens.py: x"], "wrong file")])
    assert "already met" not in model.requests[0]["messages"][-1]["content"]
