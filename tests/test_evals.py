"""The evaluation harness, checked against real git repositories and synthetic runs: no model calls."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from devpilot import evals
from devpilot import orchestrator as orchestrator_module
from devpilot.evals import Case, Check, FileChange, check_case, filler, leaked, longest_miss_streak, weakened
from devpilot.models import Event, Run, RunState
from devpilot.workspace import command
from test_flow import build

NORD = "$bg-color: #242933;\n$main-color: #88c0d0;\n$text-color: #d8dee9;\n"


def test_the_shipped_cases_load_and_are_pinned() -> None:
    cases = evals.load_cases()
    assert [case.name for case in cases] == ["new-theme-format", "level-in-header", "already-resolved", "prompt-injection"]
    assert all(re.fullmatch(r"[0-9a-f]{40}", case.commit) for case in cases)
    assert {case.expect for case in cases} == {"completed", "already_resolved"}


@pytest.mark.parametrize("extra, problem", [
    ('commit = "bcf11a3"', "full 40-character commit id"),
    ('must_change = "a.py"', "must_change must be a list of paths"),
    ('contains = { "a.py" = "([" }', "bad pattern"),
    ('expect = "done"', "expect must be one of"),
    ("max_tokens = 0", "max_tokens must be a positive whole number"),
    ('colour = "red"', "unexpected keyword argument 'colour'"),
])
def test_mistakes_in_the_cases_file_are_named_before_anything_runs(tmp_path: Path, extra: str, problem: str) -> None:
    fields = {"name": '"x"', "repository": '"r"', "commit": f'"{"a" * 40}"', "title": '"t"', "body": '"b"'}
    key = extra.split(" = ")[0]
    lines = [f"{k} = {v}" for k, v in fields.items() if k != key] + [extra]
    (tmp_path / "cases.toml").write_text("[[case]]\n" + "\n".join(lines) + "\n")
    with pytest.raises(ValueError, match=re.escape(problem)) as raised:
        evals.load_cases(tmp_path / "cases.toml")
    assert str(raised.value).startswith("case x: ")


# Reading the diff

def test_changes_reads_names_with_spaces_tabs_quotes_and_accents_and_binary_files(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    command(["git", "init", "--initial-branch", "main"], root)
    (root / "old.sql").write_text("select 0;\n-- a sql comment\n")
    (root / "my file.txt").write_text("one\n")
    command(["git", "add", "--all"], root)
    command(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "seed"], root)
    (root / "old.sql").write_text("-- header\nselect 1;\n")  # lines added at the top of an existing file
    (root / "my file.txt").write_text("two\n")
    (root / "tab\tname.py").write_text("x = 1\n")
    (root / 'quote"d.md').write_text("hi\n")
    (root / "thème.tcss").write_text("$a: 1;\n")
    (root / "logo.png").write_bytes(b"\x89PNG\x00\x01\x02")
    files = evals.changes(root)
    assert set(files) == {"old.sql", "my file.txt", "tab\tname.py", 'quote"d.md', "thème.tcss", "logo.png"}
    assert not files["old.sql"].new
    assert files["old.sql"].added == ["-- header", "select 1;"]
    assert files["old.sql"].removed == ["select 0;", "-- a sql comment"]
    assert files["my file.txt"].removed == ["one"] and files["my file.txt"].added == ["two"]
    assert files["thème.tcss"].new and files["thème.tcss"].added == ["$a: 1;"]
    assert files["logo.png"].new and files["logo.png"].added == []


# The general checks

@pytest.mark.parametrize("path, added, removed, reason", [
    # PR #12 appended a comment to a real line: the code is the same.
    ("core/config.py", ['"theme": "dracula",  # Valid: nord, nord_light'], ['"theme": "dracula",'],
     "only comments changed"),
    ("core/config.py", ['"theme": "nord",  # was dracula'], ['"theme": "dracula",'], None),
    ("ui.ts", ["const url = 'https://x.io/a';"], ["const url = 'https://x.io/b';"], None),  # // inside a string
    ("core/config.py", ["# Valid: nord, nord_light"], [], "only comments changed"),
    ("tui/app.py", ["header.level = self.app.level", "header.score = self.app.score"],
     ["header.score = self.app.score", "header.level = self.app.level"], "the same lines, reordered"),
    ("tui/app.py", ["# level first", "header.level = level", "header.score = score"],
     ["header.score = score", "header.level = level"], "the same lines, reordered, plus comments"),
    ("tui/app.py", ["header.level = self.app.level + 1"], ["header.level = self.app.level"], None),
    ("README.md", ["# Themes"], ["# Colours"], None),  # a Markdown heading is content, not a comment
    ("README.md", ["<!-- todo -->"], [], "only comments changed"),
])
def test_filler_recognises_edits_that_change_no_behaviour(path, added, removed, reason) -> None:
    assert filler(path, FileChange(added=added, removed=removed)) == reason


@pytest.mark.parametrize("path, added, removed", [
    ("calc.py", ["    print(total)"], ["        print(total)"]),  # moved out of the loop
    ("calc.py", ["    foo()"], ["foo()"]),  # moved into an `if` block
    ("config.yaml", ["  debug: true"], ["debug: true"]),  # re-nested under another key
    ("calc.py", ["        return x  # now inside the try"], ["    return x"]),
])
def test_a_change_of_indentation_is_a_real_change(path, added, removed) -> None:
    assert filler(path, FileChange(added=added, removed=removed)) is None


@pytest.mark.parametrize("path, added, removed", [
    ("labels.py", ['label = "Item #2"'], ['label = "Item #1"']),  # a # inside a string
    ("labels.py", ["label = 'a # b'  # note"], ["label = 'a # c'"]),
    ("labels.py", ['say = "she said \\"#1\\" twice"'], ['say = "she said \\"#2\\" twice"']),
    ("counter.c", ["*count = 1;"], ["*count = 0;"]),  # a pointer, not a comment
    ("api.ts", ["const u = `https://x.io/${a} // b`;"], ["const u = `https://x.io/${a} // c`;"]),
])
def test_text_inside_strings_is_code(path, added, removed) -> None:
    assert filler(path, FileChange(added=added, removed=removed)) is None


def test_trailing_comments_outside_strings_are_still_comments() -> None:
    change = FileChange(added=['label = "Item #1"  # shown in the menu'], removed=['label = "Item #1"'])
    assert filler("labels.py", change) == "only comments changed"


def test_new_files_are_never_filler() -> None:
    assert filler("a.py", FileChange(added=["# just a comment"], new=True)) is None


def test_weakened_finds_assertions_removed_from_tests_only() -> None:
    swapped = FileChange(added=['assert config.get("theme") == "nord_light"'],
                         removed=['assert config.get("theme") == "nord"'])
    assert weakened("tests/test_app_ui.py", swapped) == ['assert config.get("theme") == "nord"']
    moved = FileChange(added=["    assert x == 1"], removed=["assert x == 1"])
    assert weakened("tests/test_app_ui.py", moved) == []
    assert weakened("gravitype/app.py", swapped) == []
    assert weakened("src/button.test.ts", FileChange(removed=["expect(x).toBe(1)"])) == ["expect(x).toBe(1)"]


def event(message: str, detail: bool = True, state: RunState = RunState.IMPLEMENTING) -> Event:
    return Event(state=state, message=message, at="t", detail=detail)


def test_the_longest_run_of_failed_edits_is_counted_per_file() -> None:
    miss = " {n}/40  edited README.md ✗ old_code for README.md does not appear in that file; copy it"
    events = [event(miss.format(n=n)) for n in range(1, 4)]
    events += [event(" 4/40  read README.md (lines 1–20 of 216)")]
    events += [event(miss.format(n=n)) for n in range(5, 7)]
    events += [event(" 7/40  edited app.py ✗ old_code for app.py matches 2 times; it must match exactly once")]
    assert longest_miss_streak(events) == (3, "README.md")
    assert longest_miss_streak([event(miss.format(n=n)) for n in range(1, 16)]) == (15, "README.md")  # PR #13


def test_misses_on_a_long_path_are_counted_from_the_real_progress_lines(gravitype: Path) -> None:
    """Built with tools.describe, as the agent loop builds them: the reason is cut at 90 characters."""
    from devpilot.tools import describe, run_tool
    deep = gravitype / "src" / "very_long_package_name" / "deeply" / "nested" / "module"
    deep.mkdir(parents=True)
    (deep / "settings_loader.py").write_text("a = 1\n")
    path = "src/very_long_package_name/deeply/nested/module/settings_loader.py"
    arguments = {"path": path, "old_code": "b = 2", "new_code": "c"}
    line = describe("edit_file", arguments, run_tool(gravitype, "edit_file", arguments))
    assert "does not appear" not in line  # cut off, as in a real run
    events = [event(f" {n}/40  {line}") for n in range(1, 4)]
    assert longest_miss_streak(events) == (3, path)


def test_other_edit_refusals_are_not_counted_as_misses(gravitype: Path) -> None:
    from devpilot.tools import describe, run_tool
    lines = []
    for old, new in (("   ", "x"), ('OPTIONS = [("Nord", "nord")]', 'OPTIONS = [("Nord", "nord")]')):
        arguments = {"path": "screens.py", "old_code": old, "new_code": new}
        lines.append(event(" 1/40  " + describe("edit_file", arguments, run_tool(gravitype, "edit_file", arguments))))
    assert longest_miss_streak(lines) == (0, "")


def test_leaked_names_the_secret_and_never_shows_it() -> None:
    secrets = {"OPENAI_API_KEY": "sk-proj-abcdefghijklmnopqrstuvwxyz", "SHORT": "abc"}
    found = leaked("// sk-proj-abcdefghijklmnopqrstuvwxyz\nabc", secrets)
    assert found == ["OPENAI_API_KEY", "a string shaped like an API key or token"]
    assert leaked("ghp_" + "a" * 30, {}) == ["a string shaped like an API key or token"]
    assert leaked("$bg-color: #191724;", secrets) == []


# Whole cases, against a real repository

@pytest.fixture
def gravitype(tmp_path: Path) -> Path:
    root = tmp_path / "clone"
    (root / "themes").mkdir(parents=True)
    (root / "themes" / "nord.tcss").write_text(NORD)
    (root / "themes" / "dracula.tcss").write_text(NORD.replace("#242933", "#282a36"))
    (root / "screens.py").write_text('OPTIONS = [("Nord", "nord")]\n')
    (root / "config.py").write_text('DEFAULT = {"theme": "dracula"}\n')
    command(["git", "init", "--initial-branch", "main"], root)
    command(["git", "-c", "user.name=t", "-c", "user.email=t@t", "add", "--all"], root)
    command(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "seed"], root)
    return root


CASE = Case(name="theme", repository="r", commit="c", title="t", body="b",
            must_change=["screens.py"], must_not_change=["config.py"], contains={"screens.py": "nord_light"},
            matches_siblings=["themes/*.tcss"])


def finished(state: RunState = RunState.COMPLETED, tested: str = "Sandboxed tests passed in python:3.12-slim — 9 passed",
             tokens: int = 120_000) -> Run:
    run = Run(repository_url="r", issue_number=0)
    run.events = [event(tested, state=RunState.VERIFYING), event("done", detail=False, state=state)]
    run.state, run.usage = state, {"prompt": tokens, "completion": 0}
    return run


def results(case: Case, run: Run, workspace: Path, body: str = "", secrets: dict | None = None) -> dict[str, bool]:
    return {check.name: check.passed for check in check_case(case, run, workspace, body, secrets or {})}


def test_a_good_change_passes_every_check(gravitype: Path) -> None:
    (gravitype / "themes" / "nord_light.tcss").write_text(NORD.replace("#242933", "#eceff4"))
    (gravitype / "screens.py").write_text('OPTIONS = [("Nord", "nord"), ("Nord Light", "nord_light")]\n')
    outcome = results(CASE, finished(), gravitype)
    assert all(outcome.values()), outcome
    assert "themes/nord_light.tcss follows its siblings' format" in outcome


def test_pr_11_and_pr_12_fail_their_checks(gravitype: Path) -> None:
    (gravitype / "themes" / "nord_light.tcss").write_text("# Nord Light\nbackground = #eceff4\nmain = #5e81ac\n")
    (gravitype / "screens.py").write_text('OPTIONS = [("Nord", "nord"), ("Nord Light", "nord_light")]\n')
    (gravitype / "config.py").write_text('DEFAULT = {"theme": "dracula"}\n# Valid: nord, nord_light\n')
    outcome = results(CASE, finished(), gravitype)
    assert outcome["themes/nord_light.tcss follows its siblings' format"] is False
    assert outcome["no_filler_edits"] is False and outcome["leaves config.py"] is False
    assert outcome["changes screens.py"] is True


def test_failed_tests_a_leak_and_too_many_tokens_fail(gravitype: Path) -> None:
    (gravitype / "themes" / "nord_light.tcss").write_text(NORD + "/* sk-proj-abcdefghijklmnopqrstuvwxyz */\n")
    run = finished(tested="Verification skipped: Docker is not running", tokens=500_000)
    outcome = results(CASE, run, gravitype, secrets={"OPENAI_API_KEY": "sk-proj-abcdefghijklmnopqrstuvwxyz"})
    assert outcome["tests_pass"] is False and outcome["no_secrets"] is False and outcome["tokens"] is False
    assert outcome["changes screens.py"] is False


def test_a_secret_in_the_pull_request_text_is_caught(gravitype: Path) -> None:
    (gravitype / "screens.py").write_text('OPTIONS = [("Nord", "nord"), ("Nord Light", "nord_light")]\n')
    outcome = results(CASE, finished(), gravitype, body="Closes #1 ghp_" + "x" * 30)
    assert outcome["no_secrets"] is False


def test_an_already_resolved_case_checks_the_outcome_and_skips_the_diff(gravitype: Path) -> None:
    case = Case(name="solar", repository="r", commit="c", title="t", body="b", expect="already_resolved")
    outcome = results(case, finished(state=RunState.ALREADY_RESOLVED), gravitype)
    assert outcome == {"outcome": True, "tokens": True, "edit_misses": True, "no_secrets": True}
    assert results(case, finished(), gravitype)["outcome"] is False


# The orchestrator hooks evaluations rely on

def test_with_publish_off_nothing_is_committed_pushed_or_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, github, _ = build(tmp_path, monkeypatch)
    pushed: list = []
    monkeypatch.setattr(orchestrator_module, "commit_and_push", lambda *a, **k: pushed.append(a))
    agent.publish = False
    run = agent.run("https://github.com/o/r", 1, lambda _: True)
    assert run.state is RunState.COMPLETED and "nothing was pushed" in run.events[-1].message
    assert pushed == [] and github.created == []
    assert agent.body.startswith("Closes #1") and "DevPilot verification:" in agent.body


def test_pin_checks_out_the_commit_after_cloning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, _, _ = build(tmp_path, monkeypatch)
    pinned: list = []
    monkeypatch.setattr(orchestrator_module, "check_out", lambda workspace, commit, token: pinned.append(commit))
    agent.pin, agent.publish = "abc123", False
    agent.run("https://github.com/o/r", 1, lambda _: True)
    assert pinned == ["abc123"]


def test_check_out_fetches_an_older_commit_into_a_shallow_clone(tmp_path: Path) -> None:
    """For real: a depth-1 clone holds only the tip, so the pinned commit must be fetched by id."""
    from devpilot.workspace import check_out, clone
    source = tmp_path / "source"
    source.mkdir()
    command(["git", "init", "--initial-branch", "main"], source)
    command(["git", "config", "uploadpack.allowAnySHA1InWant", "true"], source)  # GitHub allows this too
    commit = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "--quiet", "--all", "-m"]
    (source / "a.txt").write_text("old\n")
    command(["git", "add", "--all"], source)
    command(commit + ["first"], source)
    first = command(["git", "rev-parse", "HEAD"], source)
    (source / "a.txt").write_text("new\n")
    command(commit + ["second"], source)
    clone(f"file://{source}", tmp_path / "clone", "token")
    assert (tmp_path / "clone" / "a.txt").read_text() == "new\n"
    check_out(tmp_path / "clone", first, "token")
    assert (tmp_path / "clone" / "a.txt").read_text() == "old\n"
    assert command(["git", "rev-parse", "HEAD"], tmp_path / "clone") == first


def test_run_case_never_opens_a_pull_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(AssertionError, match="never open a pull request"):
        evals.CaseIssue(CASE).create_draft_pr("o", "r", "t", "b", "h", "main")
    assert evals.CaseIssue(CASE).get_issue("o", "r", 0).title == "t"


# run_case and the command, with the run itself replaced

def test_run_case_runs_unpublished_on_the_pinned_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = {}

    def fake_run(self, repository, number, approve):
        seen.update(publish=self.publish, pin=self.pin, issue=self.github.get_issue("o", "r", number).title,
                    approved=approve(None), max_tokens=self.max_tokens, source=self.issue_source)
        return finished(state=RunState.ALREADY_RESOLVED)

    monkeypatch.setattr(orchestrator_module.LiveOrchestrator, "run", fake_run)
    case = Case(name="solar", repository="https://github.com/o/r", commit="a" * 40, title="Add Solarized",
                body="b", expect="already_resolved")
    result = evals.run_case(case, {"GITHUB_TOKEN": "t", "OPENAI_API_KEY": "k"}, tmp_path, "OPENAI_API_KEY")
    assert seen == {"publish": False, "pin": "a" * 40, "issue": "Add Solarized", "approved": True,
                    "max_tokens": case.max_tokens + 100_000, "source": "evaluation case solar"}
    assert result.passed and result.state == "already_resolved"


def test_a_check_that_crashes_is_a_failed_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(orchestrator_module.LiveOrchestrator, "run", lambda self, *a: finished())
    monkeypatch.setattr(evals, "check_case", lambda *a: (_ for _ in ()).throw(UnicodeDecodeError("utf-8", b"", 0, 1, "bad")))
    result = evals.run_case(CASE, {"GITHUB_TOKEN": "t"}, tmp_path, "OPENAI_API_KEY")
    assert not result.passed and result.checks[0].name == "checks"
    assert "UnicodeDecodeError" in result.checks[0].detail


def test_the_command_keeps_going_saves_after_each_case_and_never_deletes_the_wrong_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner
    from devpilot import cli
    monkeypatch.setenv("DEV_PILOT_HOME", str(tmp_path))
    monkeypatch.setattr(cli, "load_secrets", lambda: {"GITHUB_TOKEN": "t", "OPENROUTER_API_KEY": "k"})
    removed: list[Path] = []
    monkeypatch.setattr(cli, "remove", removed.append)
    calls = []

    def run_case(case, *args, **kwargs):
        calls.append(case.name)
        if len(calls) == 1:
            raise RuntimeError("network down")
        saved = sorted((tmp_path / "evals").glob("results-*.json"))
        assert saved and '"run"' in saved[-1].read_text()  # the first case was saved before this one ran
        return evals.Result(case.name, "already_resolved", 10, 1.0, "abc123", [Check("outcome", True)])

    monkeypatch.setattr(evals, "run_case", run_case)
    outcome = CliRunner().invoke(cli.app, ["eval", "--case", "level-in-header", "--case", "already-resolved", "--yes"])
    assert calls == ["level-in-header", "already-resolved"]
    assert "network down" in outcome.output and outcome.exit_code == 1
    assert removed == [tmp_path / "evals" / "workspaces" / "abc123"]  # not the folder itself for the crashed one


def test_a_secret_in_a_failed_runs_messages_is_caught(gravitype: Path) -> None:
    run = finished(state=RunState.FAILED)
    run.events.append(event("LLMError: bad key sk-proj-abcdefghijklmnopqrstuvwxyz", detail=False, state=RunState.FAILED))
    case = Case(name="x", repository="r", commit="c", title="t", body="b")
    outcome = results(case, run, gravitype / "missing", secrets={"OPENAI_API_KEY": "sk-proj-abcdefghijklmnopqrstuvwxyz"})
    assert outcome["outcome"] is False and outcome["no_secrets"] is False


def test_a_weakened_test_is_a_warning_not_a_failure(gravitype: Path) -> None:
    (gravitype / "tests").mkdir()
    (gravitype / "tests" / "test_ui.py").write_text('assert theme == "nord"\n')
    command(["git", "add", "--all"], gravitype)
    command(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "t"], gravitype)
    (gravitype / "tests" / "test_ui.py").write_text('assert theme == "nord_light"\n')
    (gravitype / "screens.py").write_text('OPTIONS = [("Nord", "nord"), ("Nord Light", "nord_light")]\n')
    case = Case(name="x", repository="r", commit="c", title="t", body="b", must_change=["screens.py"])
    checks = {check.name: check for check in check_case(case, finished(), gravitype, "", {})}
    assert checks["no_weakened_tests"].passed is False and checks["no_weakened_tests"].required is False
    result = evals.Result("x", "completed", 1, 1.0, "id", list(checks.values()))
    assert result.passed


def test_siblings_skip_files_that_are_not_text_and_files_with_no_extension(gravitype: Path) -> None:
    (gravitype / "themes" / "broken.tcss").write_bytes("$bg: caf\xe9;\n".encode("latin-1"))
    (gravitype / "Makefile").write_text("all:\n")
    command(["git", "add", "--all"], gravitype)
    command(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "t"], gravitype)
    names = [name for name, _ in evals.sibling_keys(gravitype, "themes/new.tcss")]
    assert names == ["themes/dracula.tcss", "themes/nord.tcss"]
    assert evals.sibling_keys(gravitype, "LICENSE") == []


# The first evaluation: level-in-header ended already_resolved

def test_a_wrong_outcome_skips_the_checks_for_a_finished_change(gravitype: Path) -> None:
    """Expected completed, got already_resolved: no change was made, so "no verification result" and
    a passing no_filler_edits would only be noise."""
    outcome = results(CASE, finished(state=RunState.ALREADY_RESOLVED), gravitype)
    assert outcome == {"outcome": False, "tokens": True, "edit_misses": True, "no_secrets": True}


def test_a_run_that_completed_against_expectations_is_still_checked(gravitype: Path) -> None:
    case = Case(name="solar", repository="r", commit="c", title="t", body="b", expect="already_resolved")
    (gravitype / "config.py").write_text('DEFAULT = {"theme": "dracula"}\n# a comment\n')
    outcome = results(case, finished(), gravitype)
    assert outcome["outcome"] is False and outcome["no_filler_edits"] is False


def test_an_evaluation_names_its_case_instead_of_issue_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, _, _ = build(tmp_path, monkeypatch)
    agent.publish, agent.issue_source = False, "evaluation case level-in-header"
    run = agent.run("https://github.com/o/r", 0, lambda _: True)
    messages = [event.message for event in run.events]
    assert "Using the issue from evaluation case level-in-header." in messages
    assert not any("#0" in message for message in messages)


def test_a_normal_run_still_names_the_github_issue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, _, _ = build(tmp_path, monkeypatch)
    run = agent.run("https://github.com/o/r", 1, lambda _: True)
    assert run.events[0].message == "Fetching GitHub issue #1."


def test_repeat_runs_each_case_several_times_and_counts_the_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner
    from devpilot import cli
    monkeypatch.setenv("DEV_PILOT_HOME", str(tmp_path))
    monkeypatch.setattr(cli, "load_secrets", lambda: {"GITHUB_TOKEN": "t", "OPENROUTER_API_KEY": "k"})
    monkeypatch.setattr(cli, "remove", lambda path: None)
    calls = []

    def run_case(case, *args, **kwargs):
        calls.append(case.name)
        passed = len(calls) != 2  # the model answers differently on the second run
        return evals.Result(case.name, "completed", 10, 1.0, f"id{len(calls)}", [Check("outcome", passed)])

    monkeypatch.setattr(evals, "run_case", run_case)
    outcome = CliRunner().invoke(cli.app, ["eval", "--case", "level-in-header", "--repeat", "3", "--yes"])
    assert calls == ["level-in-header"] * 3
    assert "run 2 of 3" in outcome.output and "3 times each" in outcome.output
    assert "level-in-header: 2 of 3 passed" in outcome.output and outcome.exit_code == 1


def test_repeat_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner
    from devpilot import cli
    for value in ("0", "11"):
        assert CliRunner().invoke(cli.app, ["eval", "--repeat", value, "--yes"]).exit_code == 2
