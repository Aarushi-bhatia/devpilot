"""Implementing through the agent loop: the model reads and edits, and finishing is checked."""

from __future__ import annotations

from pathlib import Path

import pytest

from devpilot import llm
from devpilot import orchestrator as orchestrator_module
from devpilot.github import Issue
from devpilot.models import RunState
from devpilot.orchestrator import LiveOrchestrator
from devpilot.workspace import command
from test_agent import Model, call, turn
from test_flow import build

ISSUE = Issue(title="Add a Solarized theme", body="Like nord.", url="https://example.invalid/1")
PLAN = ["themes/solarized.tcss: create the theme", "screens.py: add 'solarized' to THEMES"]


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "clone"
    (root / "themes").mkdir(parents=True)
    (root / "themes" / "nord.tcss").write_text("Screen { background: #2e3440; }\n")
    (root / "screens.py").write_text("THEMES = ['nord']\n")
    command(["git", "init", "--initial-branch", "main"], root)
    command(["git", "add", "--all"], root)
    return root


def implementer(monkeypatch: pytest.MonkeyPatch, *turns) -> tuple[LiveOrchestrator, Model, list[str]]:
    model = Model(*turns)
    monkeypatch.setattr(llm, "chat", model)
    lines: list[str] = []
    orchestrator = LiveOrchestrator.__new__(LiveOrchestrator)
    orchestrator.api_key = "k"
    orchestrator._progress = lines.append
    return orchestrator, model, lines


CREATE = call("create_file", {"path": "./themes/solarized.tcss", "content": "Screen { background: #002b36; }"}, "c")
EDIT = call("edit_file", {"path": "screens.py", "old_code": "THEMES = ['nord']",
                          "new_code": "THEMES = ['nord', 'solarized']"}, "e")
FINISH = call("finish", {"summary": "Added the theme."}, "f")


def test_the_model_edits_and_the_changed_files_are_returned(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orchestrator, model, lines = implementer(monkeypatch,
        turn(call("read_file", {"path": "screens.py"})), turn(CREATE, EDIT), turn(FINISH))
    assert orchestrator._implement(workspace, ISSUE, PLAN) == ["themes/solarized.tcss", "screens.py"]
    assert (workspace / "screens.py").read_text() == "THEMES = ['nord', 'solarized']\n"
    assert (workspace / "themes/solarized.tcss").exists()
    assert model.requests[0]["tools"] == ["list_files", "search", "read_file", "edit_file", "create_file", "finish"]
    assert "1. themes/solarized.tcss: create the theme" in model.requests[0]["messages"][1]["content"]


def test_finishing_before_changing_anything_is_refused(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orchestrator, model, _ = implementer(monkeypatch, turn(FINISH), turn(CREATE, EDIT), turn(FINISH))
    orchestrator._implement(workspace, ISSUE, PLAN)
    assert "no file has been changed yet" in model.requests[1]["messages"][-1]["content"]


def test_skipping_a_planned_file_is_refused(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orchestrator, model, _ = implementer(monkeypatch, turn(CREATE), turn(FINISH), turn(EDIT), turn(FINISH))
    assert orchestrator._implement(workspace, ISSUE, PLAN) == ["themes/solarized.tcss", "screens.py"]
    assert "step 2 of the approved plan changes screens.py" in model.requests[2]["messages"][-1]["content"]


def test_a_failed_edit_is_not_counted_as_a_change(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = call("edit_file", {"path": "screens.py", "old_code": "THEMES = ['dracula']", "new_code": "x"}, "b")
    orchestrator, model, _ = implementer(monkeypatch, turn(CREATE, bad), turn(FINISH), turn(EDIT), turn(FINISH))
    orchestrator._implement(workspace, ISSUE, PLAN)
    assert "screens.py" in model.requests[2]["messages"][-1]["content"]  # finish refused: screens.py untouched


def test_a_later_pass_counts_files_changed_earlier(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A debug pass that fixes one file must not be made to touch every planned file again."""
    orchestrator, _, _ = implementer(monkeypatch, turn(EDIT), turn(FINISH))
    changed = orchestrator._implement(workspace, ISSUE, PLAN, feedback="tests failed: x",
                                      already=frozenset({"themes/solarized.tcss"}))
    assert changed == ["screens.py"]


def test_feedback_reaches_the_model(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orchestrator, model, _ = implementer(monkeypatch, turn(EDIT), turn(FINISH))
    orchestrator._implement(workspace, ISSUE, PLAN, feedback="Fix only the cause: NameError in screens.py",
                            already=frozenset({"themes/solarized.tcss"}))
    assert "NameError in screens.py" in model.requests[0]["messages"][1]["content"]


def test_undo_restores_saved_files_and_removes_new_ones(workspace: Path) -> None:
    (workspace / "screens.py").write_text("THEMES = ['nord', 'mine']\n")  # an earlier, verified change
    saved = {"screens.py": (workspace / "screens.py").read_bytes()}
    (workspace / "screens.py").write_text("half a revision\n")
    (workspace / "themes/nord.tcss").write_text("also touched\n")  # tracked, unchanged before
    (workspace / "new.txt").write_text("created by the revision\n")
    LiveOrchestrator._undo(workspace, saved, ["screens.py", "themes/nord.tcss", "new.txt"])
    assert (workspace / "screens.py").read_text() == "THEMES = ['nord', 'mine']\n"
    assert (workspace / "themes/nord.tcss").read_text() == "Screen { background: #2e3440; }\n"
    assert not (workspace / "new.txt").exists()


def test_a_revision_that_fails_part_way_is_undone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The pull request must carry the change that was verified and reviewed, not half a revision."""
    reviews = iter([{"verdict": "concerns", "summary": "x", "findings": ["x"]}])
    agent, github, _ = build(tmp_path, monkeypatch, review=lambda *a: next(reviews, {
        "verdict": "approve", "summary": "", "findings": []}))

    def git_clone(url, destination, token):
        destination.mkdir(parents=True)
        (destination / "README.md").write_text("seed\n")
        command(["git", "init", "--initial-branch", "main"], destination)
        command(["git", "add", "--all"], destination)

    monkeypatch.setattr(orchestrator_module, "clone", git_clone)
    passes = []

    def implement(workspace, issue, plan, feedback="", already=frozenset(), changed=None):
        passes.append(feedback)
        if not feedback:
            (workspace / "LICENSE").write_text("MIT\n")
            return ["LICENSE"]
        (workspace / "LICENSE").write_text("half-revised\n")
        (workspace / "NOTES.md").write_text("stray\n")
        changed.update({"LICENSE": None, "NOTES.md": None})
        raise llm.LLMError("model went away")

    monkeypatch.setattr(agent, "_implement", implement)
    run = agent.run("https://github.com/o/r", 1, lambda _: True)
    workspace = agent.workspaces / run.id
    assert run.state is RunState.COMPLETED and len(passes) == 2
    assert (workspace / "LICENSE").read_text() == "MIT\n"
    assert not (workspace / "NOTES.md").exists()


# Third review

def test_a_planned_path_through_a_symlink_counts_as_covered(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (workspace / "src").mkdir()
    (workspace / "src" / "real.py").write_text("x = 1\n")
    (workspace / "lib").symlink_to("src")
    edit = call("edit_file", {"path": "lib/real.py", "old_code": "x = 1", "new_code": "x = 2"}, "e")
    orchestrator, _, _ = implementer(monkeypatch, turn(edit), turn(FINISH))
    assert orchestrator._implement(workspace, ISSUE, ["lib/real.py: set x to 2"]) == ["src/real.py"]


def test_writes_are_recorded_before_a_failure_ends_the_pass(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The revision undo depends on `changed` being filled as edits land, not on success."""
    from devpilot import agent
    orchestrator, _, _ = implementer(monkeypatch, turn(EDIT), *[llm.LLMError("gone")] * (agent.RETRIES + 1))
    changed: dict[str, None] = {}
    with pytest.raises(llm.LLMError):
        orchestrator._implement(workspace, ISSUE, PLAN, changed=changed)
    assert list(changed) == ["screens.py"]


# Fifth review

def test_undo_finds_a_saved_file_under_another_spelling(workspace: Path) -> None:
    """lib links to src here; on a case-insensitive disk SRC/x.py and src/x.py are the same file."""
    (workspace / "src").mkdir()
    (workspace / "src" / "x.py").write_text("reviewed\n")
    (workspace / "lib").symlink_to("src")
    saved = {"src/x.py": b"reviewed\n"}
    (workspace / "lib" / "x.py").write_text("half-revised\n")
    LiveOrchestrator._undo(workspace, saved, ["lib/x.py"])
    assert (workspace / "src" / "x.py").read_text() == "reviewed\n"


def revision_flow(tmp_path, monkeypatch, verify_results):
    reviews = iter([{"verdict": "concerns", "summary": "Missing a case.", "findings": ["x"]}])
    agent, github, _ = build(tmp_path, monkeypatch, review=lambda *a: next(reviews, {
        "verdict": "approve", "summary": "", "findings": []}))
    results = iter(verify_results)

    def verify(workspace, cache_key=None):
        result = next(results)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(orchestrator_module, "verify", verify)

    def implement(workspace, issue, plan, feedback="", already=frozenset(), changed=None):
        if not feedback:
            (workspace / "LICENSE").write_text("MIT\n")
            return ["LICENSE"]
        (workspace / "LICENSE").write_text("broken\n")
        if changed is not None:
            changed["LICENSE"] = None
        return ["LICENSE"]

    monkeypatch.setattr(agent, "_implement", implement)
    committed = []
    monkeypatch.setattr(orchestrator_module, "commit_and_push", lambda ws, b, m, t, paths: committed.append(
        (ws / "LICENSE").read_text()))
    return agent, github, committed


def test_a_revision_that_breaks_the_tests_is_undone_and_the_reviewed_change_ships(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, github, committed = revision_flow(tmp_path, monkeypatch, [
        "Sandboxed tests passed",                    # the reviewed change
        RuntimeError("tests failed after revision"),  # the revision
        RuntimeError("still failing"),               # its debug pass
    ])
    run = agent.run("https://github.com/o/r", 1, lambda _: True)
    assert run.state is RunState.COMPLETED, run.events[-1].message
    assert committed == ["MIT\n"]
    assert "failed" not in [event.state.value for event in run.events]
    assert "revision did not pass" in github.created[0][1]


def test_a_failing_undo_fails_the_run_rather_than_shipping_an_unknown_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, github, committed = revision_flow(tmp_path, monkeypatch, [
        "Sandboxed tests passed", RuntimeError("broke"), RuntimeError("still"),
    ])
    from devpilot.workspace import WorkspaceError

    def broken_undo(workspace, saved, touched):
        raise WorkspaceError("disk full")

    monkeypatch.setattr(LiveOrchestrator, "_undo", staticmethod(broken_undo))
    run = agent.run("https://github.com/o/r", 1, lambda _: True)
    assert run.state is RunState.FAILED and committed == []
    assert "could not undo the revision" in run.events[-1].message and "disk full" in run.events[-1].message


def test_a_git_failure_before_the_review_gives_an_unclear_review_not_a_failed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, github, _ = build(tmp_path, monkeypatch)
    monkeypatch.setattr(orchestrator_module, "changed_files", lambda *a, **k: (_ for _ in ()).throw(OSError("git gone")))
    run = agent.run("https://github.com/o/r", 1, lambda _: True)
    assert run.state is RunState.COMPLETED and run.review["verdict"] == "unclear"


def test_why_a_revision_failed_is_kept_in_the_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, github, _ = revision_flow(tmp_path, monkeypatch, [
        "Sandboxed tests passed", RuntimeError("AssertionError in test_theme"), RuntimeError("still: test_theme"),
    ])
    run = agent.run("https://github.com/o/r", 1, lambda _: True)
    assert any(event.detail and "still: test_theme" in event.message for event in run.events)
