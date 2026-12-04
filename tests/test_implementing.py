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


READ_NORD = call("read_file", {"path": "themes/nord.tcss"}, "n")  # create_file needs a sibling read first
CREATE = call("create_file", {"path": "./themes/solarized.tcss", "content": "Screen { background: #002b36; }"}, "c")
EDIT = call("edit_file", {"path": "screens.py", "old_code": "THEMES = ['nord']",
                          "new_code": "THEMES = ['nord', 'solarized']"}, "e")
FINISH = call("finish", {"summary": "Added the theme."}, "f")


def test_the_model_edits_and_the_changed_files_are_returned(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orchestrator, model, lines = implementer(monkeypatch,
        turn(call("read_file", {"path": "screens.py"})), turn(READ_NORD, CREATE, EDIT), turn(FINISH))
    assert orchestrator._implement(workspace, ISSUE, PLAN) == ["themes/solarized.tcss", "screens.py"]
    assert (workspace / "screens.py").read_text() == "THEMES = ['nord', 'solarized']\n"
    assert (workspace / "themes/solarized.tcss").exists()
    assert model.requests[0]["tools"] == ["list_files", "search", "read_file", "edit_file", "create_file", "finish"]
    assert "1. themes/solarized.tcss: create the theme" in model.requests[0]["messages"][1]["content"]


def test_finishing_before_changing_anything_is_refused(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orchestrator, model, _ = implementer(monkeypatch, turn(FINISH), turn(READ_NORD, CREATE, EDIT), turn(FINISH))
    orchestrator._implement(workspace, ISSUE, PLAN)
    assert "no file has been changed yet" in model.requests[1]["messages"][-1]["content"]


def test_skipping_a_planned_file_is_refused(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orchestrator, model, _ = implementer(monkeypatch, turn(READ_NORD, CREATE), turn(FINISH), turn(EDIT), turn(FINISH))
    assert orchestrator._implement(workspace, ISSUE, PLAN) == ["themes/solarized.tcss", "screens.py"]
    assert "step 2 of the approved plan changes screens.py" in model.requests[2]["messages"][-1]["content"]


def test_a_failed_edit_is_not_counted_as_a_change(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = call("edit_file", {"path": "screens.py", "old_code": "THEMES = ['dracula']", "new_code": "x"}, "b")
    orchestrator, model, _ = implementer(monkeypatch, turn(READ_NORD, CREATE, bad), turn(FINISH), turn(EDIT), turn(FINISH))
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
    agent, github, _ = build(tmp_path, monkeypatch, review=lambda *a, **k: next(reviews, {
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
    agent, github, _ = build(tmp_path, monkeypatch, review=lambda *a, **k: next(reviews, {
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


# A planned step that turns out to need no change is skipped with a reason, not met by a filler edit

PLAN_WITH_EXTRA = [*PLAN, "config.py: allow 'solarized' as a theme"]
REASON = "config.py loads any theme file by its name, so it needs no change"
READ_CONFIG = call("read_file", {"path": "config.py"}, "rc")
SKIP_3 = call("finish", {"summary": "Added.", "skipped": [{"step": 3, "reason": REASON}]}, "s3")


def with_config(workspace: Path) -> Path:
    (workspace / "config.py").write_text("def load(name):\n    return f'themes/{name}.tcss'\n")
    return workspace


def test_a_step_that_needs_no_change_can_be_skipped_with_a_reason(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orchestrator, model, lines = implementer(monkeypatch, turn(READ_NORD, CREATE, EDIT, READ_CONFIG), turn(SKIP_3))
    orchestrator._skips = {}
    assert orchestrator._implement(with_config(workspace), ISSUE, PLAN_WITH_EXTRA) == ["themes/solarized.tcss", "screens.py"]
    assert orchestrator._skips == {3: REASON}
    assert (workspace / "config.py").read_text().startswith("def load")  # untouched


def test_the_skip_is_reported_after_finish(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orchestrator, _, lines = implementer(monkeypatch, turn(READ_NORD, CREATE, EDIT, READ_CONFIG), turn(SKIP_3))
    orchestrator._implement(with_config(workspace), ISSUE, PLAN_WITH_EXTRA)
    finished = next(index for index, line in enumerate(lines) if "finish ✓" in line)
    assert lines.index(f"skipped step 3: {REASON}") > finished


def test_leaving_a_step_undone_without_skipping_it_is_refused_and_says_how_to_skip(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, model, _ = implementer(monkeypatch, turn(READ_NORD, CREATE, EDIT, READ_CONFIG), turn(FINISH), turn(SKIP_3))
    orchestrator._implement(with_config(workspace), ISSUE, PLAN_WITH_EXTRA)
    refusal = model.requests[2]["messages"][-1]["content"]
    assert "step 3 of the approved plan changes config.py" in refusal and "list it in skipped" in refusal


def test_a_file_cannot_be_skipped_without_being_read(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The hard-file loophole: finish without opening screens.py, with a plausible sentence."""
    skip_2 = call("finish", {"summary": "Added.", "skipped": [{"step": 2, "reason": "screens.py lists themes dynamically"}]})
    orchestrator, model, _ = implementer(monkeypatch, turn(READ_NORD, CREATE), turn(skip_2), turn(EDIT), turn(FINISH))
    orchestrator._implement(workspace, ISSUE, PLAN)
    refusal = model.requests[2]["messages"][-1]["content"]
    assert "read screens.py (at least 40 lines, or all of it if shorter) before saying" in refusal
    assert (workspace / "screens.py").read_text() == "THEMES = ['nord', 'solarized']\n"


def test_a_file_whose_edit_failed_cannot_be_skipped(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = call("edit_file", {"path": "screens.py", "old_code": "THEMES = ['dracula']", "new_code": "x"}, "bad")
    skip_2 = call("finish", {"summary": "Added.", "skipped": [{"step": 2, "reason": "screens.py lists themes dynamically"}]})
    orchestrator, model, _ = implementer(monkeypatch,
        turn(READ_NORD, CREATE, call("read_file", {"path": "screens.py"}), bad), turn(skip_2), turn(EDIT), turn(FINISH))
    orchestrator._implement(workspace, ISSUE, PLAN)
    assert "an edit to screens.py could not find its old_code" in model.requests[2]["messages"][-1]["content"]


def test_a_second_finish_in_the_same_turn_changes_nothing(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    other = call("finish", {"summary": "x", "skipped": [{"step": 3, "reason": "OTHER " + REASON}]}, "s3b")
    orchestrator, _, _ = implementer(monkeypatch, turn(READ_NORD, CREATE, EDIT, READ_CONFIG), turn(SKIP_3, other))
    orchestrator._skips = {}
    orchestrator._implement(with_config(workspace), ISSUE, PLAN_WITH_EXTRA)
    assert orchestrator._skips == {3: REASON}


def test_a_rejected_finish_leaves_no_skips_behind(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    both = call("finish", {"summary": "x", "skipped": [{"step": 3, "reason": REASON}, {"step": 9, "reason": REASON}]})
    orchestrator, _, _ = implementer(monkeypatch, turn(READ_NORD, CREATE, EDIT, READ_CONFIG), turn(both), turn(SKIP_3))
    orchestrator._skips = {}
    seen = []
    original = orchestrator_module.skip_problems

    def spy(*args, **kwargs):
        seen.append(dict(orchestrator._skips))
        return original(*args, **kwargs)

    monkeypatch.setattr(orchestrator_module, "skip_problems", spy)
    orchestrator._implement(with_config(workspace), ISSUE, PLAN_WITH_EXTRA)
    assert seen == [{}, {}]  # nothing from the rejected answer survived into the next check
    assert orchestrator._skips == {3: REASON}


def problems(workspace: Path, skipped, paths=frozenset({"screens.py"}), read=frozenset({"config.py"}), failed=frozenset()):
    return orchestrator_module.skip_problems(workspace, PLAN_WITH_EXTRA, skipped, set(paths), set(read), set(failed))


@pytest.mark.parametrize("skipped, reason", [
    ([{"step": 3, "reason": "not needed"}], "needs a reason"),
    ([{"step": 3, "reason": "  \n\t "}], "needs a reason"),
    ([{"step": 9, "reason": REASON}], "step number from 1 to 3"),
    ([{"step": True, "reason": REASON}], "step number from 1 to 3"),
    ([{"step": 3.0, "reason": REASON}], "step number from 1 to 3"),
    ([{"step": "3", "reason": REASON}], "step number from 1 to 3"),
    ([{}], "step number from 1 to 3"),
    (["step 3"], "step number from 1 to 3"),
    ([{"step": 3, "reason": REASON}, {"step": 3, "reason": REASON}], "listed in skipped twice"),
    ([{"step": 1, "reason": REASON}], "makes a file that does not exist yet"),
    ("step 3", "must be a list"),
    ({"step": 3}, "must be a list"),
])
def test_skips_are_checked(workspace: Path, skipped, reason) -> None:
    with pytest.raises(ValueError, match=reason):
        problems(with_config(workspace), skipped)


def test_a_skip_needs_the_file_read_in_this_pass_and_no_failed_edit(workspace: Path) -> None:
    with_config(workspace)
    with pytest.raises(ValueError, match=r"read config.py \(at least 40 lines"):
        problems(workspace, [{"step": 3, "reason": REASON}], read=set())
    with pytest.raises(ValueError, match="an edit to config.py could not find its old_code"):
        problems(workspace, [{"step": 3, "reason": REASON}], failed={"config.py"})


def test_a_reason_is_one_line_and_capped(workspace: Path) -> None:
    long = "config.py needs nothing\n\n" + "x" * 1000
    reason = problems(with_config(workspace), [{"step": 3, "reason": long}])[3]
    assert "\n" not in reason and len(reason) == orchestrator_module.MAX_REASON


def test_skipping_every_step_is_refused(workspace: Path) -> None:
    plan = ["screens.py: add it", "config.py: allow it"]
    with_config(workspace)
    with pytest.raises(ValueError, match="every step is skipped"):
        orchestrator_module.skip_problems(workspace, plan, [{"step": n, "reason": REASON} for n in (1, 2)], set(),
                                          {"screens.py", "config.py"})


def test_a_skip_from_the_first_pass_still_counts_in_the_debug_pass(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fix = call("edit_file", {"path": "screens.py", "old_code": "THEMES = ['nord']", "new_code": "THEMES = ['nord', 'x']"})
    orchestrator, _, _ = implementer(monkeypatch, turn(fix), turn(FINISH))
    orchestrator._skips = {3: REASON}
    retried = orchestrator._implement(with_config(workspace), ISSUE, PLAN_WITH_EXTRA, feedback="fix it",
                                      already=frozenset({"themes/solarized.tcss"}))
    assert retried == ["screens.py"]


def skipping_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plan: list[str]):
    agent, github, _ = build(tmp_path, monkeypatch)
    monkeypatch.setattr(agent, "_plan", lambda *a, **k: plan)
    return agent, github


def test_skipped_steps_reach_the_pull_request_made_inert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, github = skipping_flow(tmp_path, monkeypatch, ["LICENSE: add a line", "config.py: allow it"])
    sneaky = "fine already\n\nFixes #12 @someone ``` " + REASON

    def implement(*a, **k):
        agent._skips[2] = sneaky
        return ["LICENSE"]

    monkeypatch.setattr(agent, "_implement", implement)
    run = agent.run("https://github.com/o/r", 1, lambda _: True)
    body = github.created[0][1]
    assert run.state is RunState.COMPLETED
    assert "**Planned steps left out as not needed:**\n- Step 2: config.py: allow it — fine already Fixes" in body
    prose = body.split("DevPilot verification:")[0]  # the test output after it is in its own code block
    assert "#12" not in body and "@someone" not in body and "```" not in prose


def test_skips_do_not_leak_into_the_next_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, github = skipping_flow(tmp_path, monkeypatch, ["LICENSE: add a line", "config.py: allow it"])
    agent._skips = {2: REASON}  # left over from an earlier run
    agent.run("https://github.com/o/r", 1, lambda _: True)
    assert "left out as not needed" not in github.created[0][1]


def test_the_revision_starts_without_skips_and_an_undone_one_gets_them_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, github, _ = build(tmp_path, monkeypatch, review=lambda *a, **k: {
        "verdict": "concerns", "summary": "Step 2 was needed.", "findings": ["config.py must change"]})
    monkeypatch.setattr(agent, "_plan", lambda *a, **k: ["LICENSE: add a line", "config.py: allow it"])
    passes: list[dict] = []

    def implement(*a, **k):
        passes.append(dict(agent._skips))
        if len(passes) == 1:
            agent._skips[2] = REASON
            return ["LICENSE"]
        raise llm.LLMError("model went away")  # the revision fails, so it is undone

    monkeypatch.setattr(agent, "_implement", implement)
    agent.run("https://github.com/o/r", 1, lambda _: True)
    assert passes == [{}, {}]  # the revision did not inherit the skip
    assert f"- Step 2: config.py: allow it — {REASON}" in github.created[0][1]  # restored with the reviewed change


def test_a_skipped_step_a_later_pass_changed_is_not_reported(tmp_path: Path) -> None:
    """Matched as files: the plan says lib/x.py, the change was recorded as src/x.py, lib links to src."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "x.py").write_text("x = 1\n")
    (tmp_path / "lib").symlink_to("src")
    plan = ["lib/x.py: change it", "README.md: mention it"]
    assert orchestrator_module.skipped_steps(tmp_path, plan, {1: REASON}, {"src/x.py"}) == ""
    assert orchestrator_module.skipped_steps(tmp_path, plan, {1: REASON}, {"README.md"}).startswith("- Step 1")


def test_the_reviewer_judges_skips_comment_only_edits_and_weakened_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []
    orchestrator = LiveOrchestrator.__new__(LiveOrchestrator)
    monkeypatch.setattr(orchestrator, "_ask", lambda prompt, **k: prompts.append(prompt) or
                        {"verdict": "approve", "summary": "Fine.", "findings": []})
    orchestrator._review(ISSUE, "+x", "passed", skipped=f"- Step 3: config.py: allow it — {REASON}")
    orchestrator._review(ISSUE, "+x", "passed")
    assert REASON in prompts[0] and "If a step was needed for the issue after all" in prompts[0]
    assert "Judge the diff and the skipped steps, nothing else" in prompts[0]
    assert "left out" not in prompts[1] and "Judge the diff, nothing else" in prompts[1]
    assert "an edit that changes no\nbehaviour" in prompts[1] and "no longer checks what it" in prompts[1]


def test_the_reviewer_sees_the_skipped_file_itself(tmp_path: Path) -> None:
    (tmp_path / "config.py").write_text("def load(name): ...\n")
    shown = orchestrator_module.skipped_files(tmp_path, PLAN_WITH_EXTRA, [3])
    assert shown == "--- config.py (step 3, left unchanged) ---\ndef load(name): ...\n"


# The read must be of the step's own file, and only an edit that missed its anchor blocks a skip

LIKE_NORD = ["themes/solarized.tcss: create the theme", "screens.py: add 'solarized' like themes/nord.tcss"]
SKIP_2 = call("finish", {"summary": "Added.", "skipped": [{"step": 2, "reason": "screens.py lists themes dynamically"}]})


def test_reading_another_file_the_step_mentions_does_not_allow_skipping_it(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """nord.tcss is named in step 2 and was read (to copy its format); screens.py never was."""
    orchestrator, model, _ = implementer(monkeypatch, turn(READ_NORD, CREATE), turn(SKIP_2), turn(EDIT), turn(FINISH))
    orchestrator._implement(workspace, ISSUE, LIKE_NORD)
    assert "read screens.py (at least 40 lines, or all of it if shorter) before saying" in model.requests[2]["messages"][-1]["content"]
    assert (workspace / "screens.py").read_text() == "THEMES = ['nord', 'solarized']\n"


def test_reading_the_steps_own_file_allows_the_skip(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orchestrator, _, _ = implementer(monkeypatch,
        turn(READ_NORD, CREATE, call("read_file", {"path": "./screens.py"})), turn(SKIP_2))
    orchestrator._skips = {}
    assert orchestrator._implement(workspace, ISSUE, LIKE_NORD) == ["themes/solarized.tcss"]
    assert list(orchestrator._skips) == [2]


@pytest.mark.parametrize("arguments", [
    {"old_code": "THEMES = ['nord']", "new_code": "THEMES = ['nord']"},  # same text: nothing would change
    {"old_code": "  THEMES = ['nord']  ", "new_code": "THEMES = ['nord']"},  # loose anchor, file's own text
    {"old_code": "THEMES = ['nord']"},  # new_code missing: a malformed call says nothing about the file
    {"old_code": "   ", "new_code": "x"},  # empty anchor
])
def test_an_edit_that_shows_no_change_is_needed_does_not_block_the_skip(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, arguments: dict,
) -> None:
    """Otherwise the only way out would be the filler edit skipping exists to prevent."""
    edit = call("edit_file", {"path": "screens.py", **arguments}, "noop")
    orchestrator, model, _ = implementer(monkeypatch,
        turn(READ_NORD, CREATE, call("read_file", {"path": "screens.py"}), edit), turn(SKIP_2))
    orchestrator._skips = {}
    orchestrator._implement(workspace, ISSUE, LIKE_NORD)
    refusal = model.requests[1]["messages"][-1]["content"]
    assert refusal.startswith("Error:") and "could not find" not in refusal  # refused, but not a miss
    assert list(orchestrator._skips) == [2]
    assert (workspace / "screens.py").read_text() == "THEMES = ['nord']\n"


@pytest.mark.parametrize("old_code", ["THEMES = ['dracula']", "'"])  # not in the file / in it twice
def test_an_edit_that_missed_its_anchor_blocks_the_skip(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, old_code: str,
) -> None:
    (workspace / "screens.py").write_text("THEMES = ['nord']\n")
    missed = call("edit_file", {"path": "screens.py", "old_code": old_code, "new_code": "x"}, "miss")
    orchestrator, model, _ = implementer(monkeypatch,
        turn(READ_NORD, CREATE, call("read_file", {"path": "screens.py"}), missed), turn(SKIP_2), turn(EDIT), turn(FINISH))
    orchestrator._implement(workspace, ISSUE, LIKE_NORD)
    assert "could not find its old_code" in model.requests[2]["messages"][-1]["content"]


def test_anchor_missed_recognises_only_edit_files_anchor_refusals(workspace: Path) -> None:
    from devpilot.tools import anchor_missed, run_tool

    def result(old_code: str, new_code: str = "x") -> str:
        return run_tool(workspace, "edit_file", {"path": "screens.py", "old_code": old_code, "new_code": new_code})

    (workspace / "screens.py").write_text("a = 1\na = 1\nb = 2\n")
    assert anchor_missed(result("not there"))
    assert anchor_missed(result("a = 1"))  # twice
    assert not anchor_missed(result("b = 2", "b = 2"))  # same text
    assert not anchor_missed(result("   "))  # empty
    assert not anchor_missed(run_tool(workspace, "edit_file", {"path": "missing.py", "old_code": "a", "new_code": "b"}))
    assert not anchor_missed(result("b = 2", "b = 3"))  # succeeded


# The rest of the third review: HTML and links in the PR, fenced test output, the revision told
# about skips, enough of a file read, odd arguments

def test_inert_leaves_nothing_github_would_act_on() -> None:
    text = orchestrator_module.inert(
        "ok <!-- hide <details> [click](https://evil.example) ![x](y) Fixes GH-12 #4 @bob https://github.com/o/r/issues/5")
    assert "<" not in text and "&lt;!-- hide &lt;details>" in text
    assert "[click]" not in text and "\\[click\\](https://evil.example)" in text and "![" not in text
    assert "GH-12" not in text and "#4" not in text and "@bob" not in text and "github.com/o" not in text
    assert text.replace("​", "").replace("\\", "").replace("&lt;", "<") == (
        "ok <!-- hide <details> [click](https://evil.example) ![x](y) Fixes GH-12 #4 @bob https://github.com/o/r/issues/5")


def test_fenced_output_cannot_close_its_own_block() -> None:
    assert orchestrator_module.fenced("1 passed") == "```text\n1 passed\n```"
    assert orchestrator_module.fenced("a ```` b").startswith("`````text\n")


def test_the_test_output_is_fenced_and_the_real_closes_line_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, github, _ = build(tmp_path, monkeypatch)
    monkeypatch.setattr(orchestrator_module, "verify",
                        lambda *a, **k: "Sandboxed tests passed:\n``` @bob Fixes #9 <!--\n1 passed")
    agent.run("https://github.com/o/r", 1, lambda _: True)
    body = github.created[0][1]
    assert body.startswith("Closes #1\n")
    assert "DevPilot verification:\n````text\nSandboxed tests passed:\n``` @bob Fixes #9 <!--\n1 passed\n````" in body


def test_the_revision_is_told_which_steps_were_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, github, _ = build(tmp_path, monkeypatch, review=lambda *a, **k: {
        "verdict": "concerns", "summary": "A typo.", "findings": ["fix the typo in LICENSE"]})
    monkeypatch.setattr(agent, "_plan", lambda *a, **k: ["LICENSE: add a line", "config.py: allow it"])
    feedback: list[str] = []

    def implement(*a, **k):
        feedback.append(k.get("feedback", ""))
        if len(feedback) == 1:
            agent._skips[2] = REASON
        else:
            agent._skips[2] = REASON  # the revision re-declares it, having been told
        return ["LICENSE"]

    monkeypatch.setattr(agent, "_implement", implement)
    agent.run("https://github.com/o/r", 1, lambda _: True)
    assert f"left these steps out as needing no change:\n- Step 2: {REASON}" in feedback[1]
    assert "list it in skipped again; do not edit it to satisfy the plan" in feedback[1]
    assert f"- Step 2: config.py: allow it — {REASON}" in github.created[0][1]


def long_screens(workspace: Path) -> Path:
    (workspace / "screens.py").write_text("".join(f"OPTION_{n} = {n}\n" for n in range(100)) + "THEMES = ['nord']\n")
    return workspace


def read(path: str, start: int, end: int, ident: str) -> dict:
    return call("read_file", {"path": path, "start": start, "end": end}, ident)


def test_one_line_of_a_long_file_is_not_enough_to_skip_it(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    edit = call("edit_file", {"path": "screens.py", "old_code": "THEMES = ['nord']", "new_code": "THEMES = ['nord', 's']"})
    orchestrator, model, _ = implementer(monkeypatch,
        turn(READ_NORD, CREATE, read("screens.py", 101, 101, "one")), turn(SKIP_2), turn(edit), turn(FINISH))
    orchestrator._implement(long_screens(workspace), ISSUE, LIKE_NORD)
    assert "read screens.py (at least 40 lines" in model.requests[2]["messages"][-1]["content"]


def test_reads_add_up_and_a_short_file_needs_only_reading_whole(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orchestrator, _, _ = implementer(monkeypatch,
        turn(READ_NORD, CREATE, read("screens.py", 1, 20, "a"), read("screens.py", 21, 40, "b")), turn(SKIP_2))
    orchestrator._skips = {}
    orchestrator._implement(long_screens(workspace), ISSUE, LIKE_NORD)
    assert list(orchestrator._skips) == [2]  # 20 + 20 distinct lines of a 101-line file


def test_odd_tool_arguments_are_answered_not_crashed_on(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    odd = [call("read_file", {"path": 5}, "o1"), call("edit_file", {"path": {}, "old_code": "a", "new_code": "b"}, "o2"),
           call("create_file", {"path": None, "content": "x"}, "o3"), call("list_files", {"path": 5}, "o4"),
           call("search", {"pattern": "x", "path": None}, "o5"), call("read_file", {"path": "a\0b"}, "o6")]
    orchestrator, model, _ = implementer(monkeypatch, turn(*odd), turn(READ_NORD, CREATE, EDIT), turn(FINISH))
    assert orchestrator._implement(workspace, ISSUE, PLAN) == ["themes/solarized.tcss", "screens.py"]
    replies = [m["content"] for m in model.requests[1]["messages"] if m["role"] == "tool"]
    assert len(replies) == 6 and all(reply.startswith("Error:") for reply in replies)


def test_skipped_files_never_reads_outside_the_clone(tmp_path: Path) -> None:
    clone = tmp_path / "clone"
    clone.mkdir()
    (tmp_path / "secret.env").write_text("TOKEN=x\n")
    plan = ["../secret.env: nothing", ".git/config: nothing", "README.md: x"]
    assert orchestrator_module.skipped_files(clone, plan, [1, 2]) == ""


def test_edits_that_change_no_behaviour_are_ruled_out_for_implementer_and_reviewer(monkeypatch: pytest.MonkeyPatch) -> None:
    """PR #14: two independent assignments swapped, plus a comment, to have touched a planned file."""
    implementer_prompt = " ".join(orchestrator_module.IMPLEMENTER.split())
    assert "Never make an edit that changes no behaviour just to have touched a file" in implementer_prompt
    assert "not reordering lines whose order does not matter" in implementer_prompt
    assert "already passes the value along" in implementer_prompt
    prompts: list[str] = []
    orchestrator = LiveOrchestrator.__new__(LiveOrchestrator)
    monkeypatch.setattr(orchestrator, "_ask", lambda prompt, **k: prompts.append(prompt) or
                        {"verdict": "approve", "summary": "Fine.", "findings": []})
    orchestrator._review(ISSUE, "+x", "passed")
    review_prompt = " ".join(prompts[0].split())
    assert "reorders lines whose order does not matter, such as independent assignments" in review_prompt


# The second evaluation: level-in-header, three runs

def test_a_changed_step_listed_as_skipped_is_ignored_not_refused(workspace: Path) -> None:
    """Five refusals in three runs, each a turn resending the whole conversation."""
    with_config(workspace)
    assert problems(workspace, [{"step": 2, "reason": "done"}, {"step": 3, "reason": REASON}]) == {3: REASON}
    assert problems(workspace, [{"step": 2}]) == {}  # no reason needed for an entry that is ignored
    with pytest.raises(ValueError, match="listed in skipped twice"):
        problems(workspace, [{"step": 2}, {"step": 2}])


def test_finish_listing_a_changed_step_is_accepted_first_time(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    both = call("finish", {"summary": "Added.", "skipped": [{"step": 1, "reason": "x"}, {"step": 2, "reason": "x"}]}, "b")
    orchestrator, model, lines = implementer(monkeypatch, turn(READ_NORD, CREATE, EDIT), turn(both))
    assert orchestrator._implement(workspace, ISSUE, PLAN) == ["themes/solarized.tcss", "screens.py"]
    assert len(model.requests) == 2 and orchestrator._skips == {}
    assert not any(line.startswith("skipped step") for line in lines)


def test_only_the_new_files_the_plan_names_can_be_created(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The plan said to add a test to an existing file; the model made a new test file instead."""
    other = call("create_file", {"path": "themes/extra.tcss", "content": "Screen { background: #000; }"}, "x")
    orchestrator, model, _ = implementer(monkeypatch, turn(READ_NORD, other), turn(CREATE, EDIT), turn(FINISH))
    assert orchestrator._implement(workspace, ISSUE, PLAN) == ["themes/solarized.tcss", "screens.py"]
    refusal = model.requests[1]["messages"][-1]["content"]
    assert "the approved plan does not create themes/extra.tcss" in refusal
    assert "New files: screens.py, themes/solarized.tcss" in refusal
    assert not (workspace / "themes" / "extra.tcss").exists()


def test_the_plan_rule_names_none_when_the_plan_creates_nothing(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    other = call("create_file", {"path": "tests/test_new.py", "content": "x"}, "x")
    orchestrator, model, _ = implementer(monkeypatch, turn(EDIT, other), turn(FINISH))
    orchestrator._implement(workspace, ISSUE, ["screens.py: add 'solarized' to THEMES"])
    assert "does not create tests/test_new.py. New files: screens.py." in model.requests[1]["messages"][-1]["content"]


def test_without_a_plan_any_new_file_may_be_made(tmp_path: Path) -> None:
    from devpilot.agent import Seen, call_tool
    (tmp_path / "a.txt").write_text("x")
    command(["git", "init", "--initial-branch", "main"], tmp_path)  # create_file checks .gitignore with git
    seen = Seen(files={"a.txt"})
    result = call_tool(tmp_path, "create_file", {"path": "b.txt", "content": "y"}, {"create_file"}, 1, seen)
    assert result.startswith("Created")


FAILED_OWN = """    assert label.renderable == "SCORE"
/work/tests/test_header.py:21: AttributeError
=========================== short test summary info ============================
FAILED tests/test_header.py::test_level - AttributeError: 'Label' object has no attribute 'renderable'
ERROR tests/test_app.py - ImportError
1 failed, 381 passed in 43.26s"""


def test_failing_tests_the_change_wrote_are_pointed_out() -> None:
    hint = orchestrator_module.own_tests_hint(FAILED_OWN, ["header.py", "tests/test_header.py"])
    assert "The failing tests are in tests/test_header.py, which this change wrote" in hint
    assert "the mistake may be in the test" in hint
    assert orchestrator_module.own_tests_hint(FAILED_OWN, ["header.py"]) == ""  # failures in existing tests
    assert orchestrator_module.own_tests_hint("FAILED tests/test_app.py::t", ["tests/test_app.py"]) != ""


def test_the_debug_pass_gets_the_hint_and_the_first_failure_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from devpilot.workspace import WorkspaceError
    results = iter([WorkspaceError("x" * 6000 + FAILED_OWN), "Sandboxed tests passed in python:3.12-slim — 382 passed"])

    def verify(workspace, cache_key=None):
        result = next(results)
        if isinstance(result, Exception):
            raise result
        return result

    agent, _, _ = build(tmp_path, monkeypatch, verify=verify)
    feedback = []
    monkeypatch.setattr(agent, "_implement", lambda *a, **k: feedback.append(k.get("feedback", "")) or ["tests/test_header.py"])
    run = agent.run("https://github.com/o/r", 1, lambda _: True)
    assert run.state is RunState.COMPLETED
    sent = feedback[1]
    assert sent.startswith("The previous attempt failed verification") and len(sent) <= 5000
    assert sent.rstrip().endswith("do the same.") and "tests/test_header.py, which this change wrote" in sent
    kept = [event.message for event in run.events if event.detail and event.message.startswith("Tests failed:")]
    assert len(kept) == 1 and "FAILED tests/test_header.py::test_level" in kept[0]


# The fourth evaluation: a comment added to app.py to have touched a planned file

COMMENT_CONFIG = call("edit_file", {"path": "config.py", "old_code": "def load(name):",
                                    "new_code": "# Any theme file can be loaded by name.\ndef load(name):"}, "cc")
ORIGINAL_CONFIG = "def load(name):\n    return f'themes/{name}.tcss'\n"


def committed(workspace: Path) -> Path:
    with_config(workspace)
    command(["git", "add", "--all"], workspace)
    command(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "--quiet", "-m", "seed"], workspace)
    return workspace


def test_a_comment_only_edit_is_undone_and_finishing_refused(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orchestrator, model, lines = implementer(monkeypatch,
        turn(READ_NORD, CREATE, EDIT, READ_CONFIG, COMMENT_CONFIG), turn(FINISH), turn(SKIP_3))
    changed = orchestrator._implement(committed(workspace), ISSUE, PLAN_WITH_EXTRA)
    refusal = model.requests[2]["messages"][-1]["content"]
    assert "the only change to config.py was a comment, which changes no behaviour, so DevPilot undid it" in refusal
    assert "Make the change step 3 asks for, or, if config.py needs no change, list that step in skipped" in refusal
    assert (workspace / "config.py").read_text() == ORIGINAL_CONFIG
    assert changed == ["themes/solarized.tcss", "screens.py"] and orchestrator._skips == {3: REASON}
    assert any(line.startswith(" 6/40  finish ✗ the only change to config.py was a comment") for line in lines)


def test_a_comment_is_fine_when_the_issue_asks_for_documentation(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    issue = Issue(title="Add a Solarized theme", body="Document how themes are loaded.", url="")
    orchestrator, model, _ = implementer(monkeypatch, turn(READ_NORD, CREATE, EDIT, READ_CONFIG, COMMENT_CONFIG), turn(FINISH))
    assert orchestrator._implement(committed(workspace), issue, PLAN_WITH_EXTRA)[-1] == "config.py"
    assert len(model.requests) == 2


def test_a_comment_is_fine_when_its_step_asks_for_one(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = [*PLAN, "config.py: add a comment listing where themes are loaded from"]
    orchestrator, model, _ = implementer(monkeypatch, turn(READ_NORD, CREATE, EDIT, READ_CONFIG, COMMENT_CONFIG), turn(FINISH))
    assert orchestrator._implement(committed(workspace), ISSUE, plan)[-1] == "config.py"
    assert len(model.requests) == 2


def comments(workspace: Path, written, earlier=(), plan=PLAN_WITH_EXTRA, issue=ISSUE):
    return orchestrator_module.comment_only_edits(workspace, issue, plan, written, earlier)


def test_comment_only_edits_need_a_real_change_elsewhere(workspace: Path) -> None:
    committed(workspace)
    (workspace / "config.py").write_text("# note\n" + ORIGINAL_CONFIG)
    assert comments(workspace, ["config.py"]) == {}  # the only change: not this pattern, left to the review
    (workspace / "screens.py").write_text("THEMES = ['nord', 'solarized']\n")
    assert comments(workspace, ["config.py", "screens.py"]) == {"config.py": [3]}
    assert comments(workspace, ["config.py"], earlier=["screens.py"]) == {"config.py": [3]}  # an earlier pass's change


def test_a_new_file_counts_as_the_real_change(workspace: Path) -> None:
    committed(workspace)
    (workspace / "config.py").write_text("# note\n" + ORIGINAL_CONFIG)
    (workspace / "themes" / "solarized.tcss").write_text("Screen { background: #002b36; }\n")
    assert comments(workspace, ["themes/solarized.tcss", "config.py"]) == {"config.py": [3]}


@pytest.mark.parametrize("content", [
    "def load(name):  # by name\n    return f'themes/{name}.json'\n",  # a comment and a real change
    "    return f'themes/{name}.tcss'\ndef load(name):\n",  # reordered: can be what an issue asks for
    "def load(name):\n    return f'themes/{name}.tcss'\n",  # unchanged
])
def test_only_pure_comment_changes_are_found(workspace: Path, content: str) -> None:
    committed(workspace)
    (workspace / "screens.py").write_text("THEMES = ['nord', 'solarized']\n")
    (workspace / "config.py").write_text(content)
    assert comments(workspace, ["config.py", "screens.py"]) == {}


def test_an_earlier_passes_comment_is_not_this_passes_to_undo(workspace: Path) -> None:
    committed(workspace)
    (workspace / "config.py").write_text("# note\n" + ORIGINAL_CONFIG)
    (workspace / "screens.py").write_text("THEMES = ['nord', 'solarized']\n")
    assert comments(workspace, ["screens.py"], earlier=["config.py"]) == {}


def test_a_git_failure_means_no_finding(workspace: Path) -> None:
    with_config(workspace)  # a repository with no commit: there is no HEAD to compare with
    (workspace / "screens.py").write_text("THEMES = ['nord', 'solarized']\n")
    (workspace / "config.py").write_text("# note\n" + ORIGINAL_CONFIG)
    assert comments(workspace, ["config.py", "screens.py"]) == {}
