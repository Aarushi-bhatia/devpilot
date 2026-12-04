"""Fixes for problems a live run on gravitype exposed (issue #7, PR #11).

The implementer created a theme without reading one and wrote it in a format the app cannot
load; the reviewer, shown only the diff, approved it. Planning re-read the same lines of a file
four times. The PR body carried the sandbox's internal marker and pytest's progress rows, and the
review line printed raw `git status` codes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from devpilot import sandbox
from devpilot.agent import run_agent
from devpilot.github import Issue
from devpilot.orchestrator import LiveOrchestrator, examples
from devpilot.tools import EDIT_TOOLS, TOOLS, describe, siblings, unread_example
from devpilot.workspace import changed_files, command
from test_agent import FINISH, call, install, turn
from test_host_safety import Container, python_repo, repo  # noqa: F401  (repo is a fixture)
from test_orchestrator import repository

ALL_TOOLS = [*TOOLS, *EDIT_TOOLS]
NEW_THEME = {"path": "themes/light.tcss", "content": "$bg-color: #eceff4;\n"}


@pytest.fixture
def themes(tmp_path: Path) -> Path:
    (tmp_path / "themes").mkdir()
    (tmp_path / "themes" / "nord.tcss").write_text("$bg-color: #242933;\n")
    (tmp_path / "themes" / "dracula.tcss").write_text("$bg-color: #282a36;\n")
    (tmp_path / "themes" / "README.md").write_text("Themes.\n")
    command(["git", "init", "--initial-branch", "main"], tmp_path)  # writes check .gitignore through git
    return tmp_path


def tool_results(model) -> list[str]:
    return [message["content"] for message in model.requests[-1]["messages"] if message["role"] == "tool"]


# A new file must follow a file of its kind that the model has read

def test_siblings_are_files_of_the_same_kind_in_the_same_folder(themes: Path) -> None:
    assert siblings(themes, "themes/light.tcss") == ["themes/dracula.tcss", "themes/nord.tcss"]
    assert siblings(themes, "themes/NOTES") == []  # no extension, nothing to compare
    assert siblings(themes, "elsewhere/new.tcss") == []  # the folder does not exist yet
    assert siblings(themes, "../outside.tcss") == []


def test_reading_any_one_sibling_is_enough(themes: Path) -> None:
    assert unread_example(themes, "themes/light.tcss", set()) == "themes/dracula.tcss"
    assert unread_example(themes, "themes/light.tcss", {"themes/nord.tcss"}) is None
    assert unread_example(themes, "themes/notes.txt", set()) is None


def test_creating_a_file_without_reading_one_of_its_kind_is_refused(themes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = install(monkeypatch,
        turn(call("create_file", NEW_THEME, "c1")),
        turn(call("read_file", {"path": "themes/nord.tcss"}, "r"), call("create_file", NEW_THEME, "c2")),
        turn(call("submit_plan", {"plan": ["done"]})),
    )
    lines: list[str] = []
    run_agent("k", themes, "s", "t", FINISH, tools=ALL_TOOLS, progress=lines.append)
    refused, _, created = tool_results(model)
    assert refused.startswith("Error: before creating themes/light.tcss, read themes/dracula.tcss")
    assert "exactly its format" in refused
    assert created.startswith("Created themes/light.tcss")
    assert (themes / "themes" / "light.tcss").read_text() == "$bg-color: #eceff4;\n"
    assert lines[0] == " 1/25  created themes/light.tcss ✗ before creating themes/light.tcss, read themes/dracula.tcss, an existing .tcss file in the"


def test_a_file_with_nothing_of_its_kind_beside_it_is_created_straight_away(
    themes: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = install(monkeypatch,
        turn(call("create_file", {"path": "docs/guide.md", "content": "# Guide\n"})),
        turn(call("submit_plan", {"plan": ["done"]})),
    )
    run_agent("k", themes, "s", "t", FINISH, tools=ALL_TOOLS)
    assert tool_results(model)[0].startswith("Created docs/guide.md")


def test_a_file_the_model_created_counts_as_read_for_the_next_one(themes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    second = {"path": "themes/light2.tcss", "content": "$bg-color: #ffffff;\n"}
    model = install(monkeypatch,
        turn(call("read_file", {"path": "themes/nord.tcss"}, "r"), call("create_file", NEW_THEME, "a")),
        turn(call("create_file", second, "b")),
        turn(call("submit_plan", {"plan": ["done"]})),
    )
    run_agent("k", themes, "s", "t", FINISH, tools=ALL_TOOLS)
    assert tool_results(model)[-1].startswith("Created themes/light2.tcss")


def test_a_failed_read_does_not_count_as_having_seen_the_format(themes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = install(monkeypatch,
        turn(call("read_file", {"path": "themes/nord.tcss", "start": 50}, "r"), call("create_file", NEW_THEME, "c")),
        turn(call("submit_plan", {"plan": ["done"]})),
    )
    run_agent("k", themes, "s", "t", FINISH, tools=ALL_TOOLS)
    failed_read, refused = tool_results(model)[:2]
    assert failed_read.startswith("Error:") and refused.startswith("Error: before creating")


def test_create_file_is_still_refused_during_planning_whatever_was_read(themes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = install(monkeypatch,
        turn(call("create_file", NEW_THEME)),
        turn(call("submit_plan", {"plan": ["done"]})),
    )
    run_agent("k", themes, "s", "t", FINISH)  # read-only tools
    assert tool_results(model)[0].startswith("Error: there is no tool named 'create_file'")
    assert not (themes / "themes" / "light.tcss").exists()


# Reading the same lines again

def test_reading_the_same_lines_again_gets_a_short_note(themes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    read = {"path": "themes/nord.tcss"}
    model = install(monkeypatch,
        turn(call("read_file", read, "a")),
        turn(call("read_file", {"path": "./themes/nord.tcss"}, "b")),
        turn(call("submit_plan", {"plan": ["done"]})),
    )
    lines: list[str] = []
    run_agent("k", themes, "s", "t", FINISH, progress=lines.append)
    first, again = tool_results(model)
    assert "$bg-color: #242933;" in first
    assert again.startswith("Already read at step 1: ./themes/nord.tcss (lines 1–1 of 1).")
    assert "#242933" not in again
    assert lines[1] == " 2/25  read ./themes/nord.tcss again — already read at step 1"


def test_a_file_that_changed_since_it_was_read_is_shown_again(themes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = install(monkeypatch,
        turn(call("read_file", {"path": "themes/nord.tcss"}, "a")),
        turn(call("edit_file", {"path": "themes/nord.tcss", "old_code": "#242933", "new_code": "#000000"}, "e")),
        turn(call("read_file", {"path": "themes/nord.tcss"}, "b")),
        turn(call("submit_plan", {"plan": ["done"]})),
    )
    run_agent("k", themes, "s", "t", FINISH, tools=ALL_TOOLS)
    assert "$bg-color: #000000;" in tool_results(model)[-1]


def test_a_different_range_of_the_same_file_is_read_normally(themes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (themes / "long.py").write_text("".join(f"line_{n} = {n}\n" for n in range(1, 21)))
    model = install(monkeypatch,
        turn(call("read_file", {"path": "long.py", "start": 1, "end": 10}, "a")),
        turn(call("read_file", {"path": "long.py", "start": 11, "end": 20}, "b")),
        turn(call("submit_plan", {"plan": ["done"]})),
    )
    run_agent("k", themes, "s", "t", FINISH)
    assert "line_15 = 15" in tool_results(model)[1]


def test_describe_marks_a_repeated_read() -> None:
    note = "Already read at step 4: a.py (lines 1–9 of 9). Nothing in those lines has changed."
    assert describe("read_file", {"path": "a.py"}, note) == "read a.py again — already read at step 4"


# The reviewer sees a file of the same kind beside each new file

def test_the_reviewer_is_shown_a_committed_sibling_of_each_new_file(tmp_path: Path) -> None:
    workspace = repository(tmp_path)
    (workspace / "themes").mkdir()
    (workspace / "themes" / "nord.tcss").write_text("$bg-color: #242933;\n")
    command(["git", "add", "--all"], workspace)
    command(["git", "commit", "-m", "theme"], workspace)
    (workspace / "themes" / "light.tcss").write_text("background = #eceff4\n")
    (workspace / "themes" / "other.tcss").write_text("also new\n")  # new too: never shown as the example
    (workspace / "README.md").write_text("changed\n")
    shown = examples(workspace, ["themes/light.tcss", "README.md"])
    assert shown == "--- themes/nord.tcss (beside the new themes/light.tcss) ---\n$bg-color: #242933;"


def test_examples_are_left_out_rather_than_failing_the_review(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    assert examples(tmp_path, ["b.py"]) == ""  # not a git repository


def test_the_review_prompt_carries_the_examples(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []
    orchestrator = LiveOrchestrator.__new__(LiveOrchestrator)
    monkeypatch.setattr(orchestrator, "_ask", lambda prompt, **k: prompts.append(prompt) or
                        {"verdict": "concerns", "summary": "Wrong format.", "findings": []})
    issue = Issue(title="Add a theme", body="", url="")
    orchestrator._review(issue, "+background = #eceff4", "passed", examples="--- themes/nord.tcss ---\n$bg-color: #242933;")
    orchestrator._review(issue, "+x", "passed")
    assert "$bg-color: #242933;" in prompts[0] and "differs from the existing files" in prompts[0]
    assert "Existing files of the same kind" not in prompts[1]


# Readable output

def test_the_review_line_names_each_file_and_how_it_changed(tmp_path: Path) -> None:
    workspace = repository(tmp_path)
    (workspace / "README.md").write_text("changed\n")  # " M README.md": its leading space is stripped
    (workspace / "themes").mkdir()
    (workspace / "themes" / "new theme.tcss").write_text("x\n")
    line = changed_files(workspace, ["README.md", "themes/new theme.tcss"])
    assert line == "README.md (modified), themes/new theme.tcss (new)"
    assert "\n" not in line


def test_a_passing_result_keeps_the_tally_without_the_marker_or_progress_rows(
    repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = (f"Collecting textual\nSuccessfully installed textual\n{sandbox.TESTS_STARTED}\n"
              "........................ [ 50%]\n........................ [100%]\n48 passed in 2.10s\n")
    monkeypatch.setattr(sandbox, "run_container", Container(0, output))
    result = sandbox.verify(python_repo(repo), 501, 20)
    assert result == "Sandboxed tests passed in python:3.12-slim:\n48 passed in 2.10s"


def test_a_failing_result_keeps_its_failures_and_the_end_of_the_install_log(
    repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An install that failed quietly is often why the tests fail: npm ERR! comes before the marker."""
    output = (f"npm ERR! 404 Not Found - left-pad\n{sandbox.TESTS_STARTED}\n"
              "sh: 1: jest: not found\n")
    monkeypatch.setattr(sandbox, "run_container", Container(1, output))
    with pytest.raises(sandbox.SandboxError) as raised:
        sandbox.verify(python_repo(repo), 501, 20)
    message = str(raised.value)
    assert "Install log (end):\nnpm ERR! 404 Not Found - left-pad" in message
    assert message.endswith("Test output:\nsh: 1: jest: not found")
    assert sandbox.TESTS_STARTED not in message


def test_progress_rows_are_dropped_in_pytests_default_format_too() -> None:
    output = ("tests/test_app.py ........................   [ 50%]\n"
              "tests/test_theme.py .....s..................  [100%]\n\n48 passed, 1 skipped in 2.10s")
    assert sandbox.without_progress(output) == "48 passed, 1 skipped in 2.10s"
    assert sandbox.without_progress("tests/test_a.py::test_x PASSED  [ 50%]") != ""  # -v rows are not dots


def test_an_unreadable_sibling_does_not_block_the_new_file(themes: Path) -> None:
    (themes / "data").mkdir()
    (themes / "data" / "a.csv").write_bytes("caf\xe9,1\n".encode("latin-1"))
    assert unread_example(themes, "data/b.csv", set()) is None  # nothing readable to compare with
    (themes / "data" / "z.csv").write_text("name,count\n")
    assert unread_example(themes, "data/b.csv", set()) == "data/z.csv"  # the readable one is suggested


def test_reading_a_sibling_under_another_letter_case_counts(themes: Path) -> None:
    assert unread_example(themes, "themes/light.tcss", {"Themes/Nord.tcss"}) is None


def test_creating_an_existing_file_says_to_edit_it(themes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = install(monkeypatch,
        turn(call("create_file", {"path": "themes/nord.tcss", "content": "x"})),
        turn(call("submit_plan", {"plan": ["done"]})),
    )
    run_agent("k", themes, "s", "t", FINISH, tools=ALL_TOOLS)
    assert "already exists; change it with edit_file" in tool_results(model)[0]


def test_after_an_edit_is_undone_the_text_is_shown_again(themes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read A, edit to B, read B, edit back to A: the last read must show A, not say "unchanged"."""
    path = "themes/nord.tcss"
    model = install(monkeypatch,
        turn(call("read_file", {"path": path}, "1")),
        turn(call("edit_file", {"path": path, "old_code": "#242933", "new_code": "#000000"}, "2")),
        turn(call("read_file", {"path": path}, "3")),
        turn(call("edit_file", {"path": path, "old_code": "#000000", "new_code": "#242933"}, "4")),
        turn(call("read_file", {"path": path}, "5")),
        turn(call("submit_plan", {"plan": ["done"]})),
    )
    run_agent("k", themes, "s", "t", FINISH, tools=ALL_TOOLS)
    assert "$bg-color: #242933;" in tool_results(model)[-1]


def test_a_rename_is_one_entry_with_its_new_name(tmp_path: Path) -> None:
    workspace = repository(tmp_path)
    command(["git", "mv", "README.md", "old notes.md"], workspace)
    assert changed_files(workspace, ["README.md", "old notes.md"]) == "old notes.md (renamed)"


def test_a_first_entry_keeps_its_name_whole(tmp_path: Path) -> None:
    workspace = repository(tmp_path)
    (workspace / " lead.py").write_text("x\n")
    (workspace / "README.md").write_text("changed\n")
    assert changed_files(workspace, [" lead.py", "README.md"]) == "README.md (modified),  lead.py (new)"


def test_the_example_is_the_committed_text_and_skips_files_that_are_not_text(tmp_path: Path) -> None:
    workspace = repository(tmp_path)
    (workspace / "data").mkdir()
    (workspace / "data" / "a.csv").write_bytes("caf\xe9,1\n".encode("latin-1"))
    (workspace / "data" / "b.csv").write_text("name,count\n")
    command(["git", "add", "--all"], workspace)
    command(["git", "commit", "-m", "data"], workspace)
    (workspace / "data" / "b.csv").write_text("edited in this run\n")
    (workspace / "data" / "new.csv").write_text("x\n")
    assert examples(workspace, ["data/new.csv"]) == "--- data/b.csv (beside the new data/new.csv) ---\nname,count"


# A failed edit points at real text, and three misses in a row require a re-read (PR #13)

README = ("# Game\n\n- Falling words\n- 7 colour themes (Dracula, Nord, Tokyo Night)\n- Lives\n\n"
          "## Themes\nDrop a .tcss file in.\n")


@pytest.fixture
def readme(themes: Path) -> Path:
    (themes / "README.md").write_text(README)
    return themes


def edit(workspace: Path, old_code: str, path: str = "README.md") -> str:
    from devpilot.tools import run_tool
    return run_tool(workspace, "edit_file", {"path": path, "old_code": old_code, "new_code": "x"})


def test_a_near_miss_is_shown_the_real_lines_to_copy(readme: Path) -> None:
    result = edit(readme, "- 7 color themes (Dracula, Nord, Tokyo Night)\n- Lives")
    assert result.startswith("Error: old_code for README.md does not appear in that file; copy it exactly "
                             "from the contents shown. The closest text in the file is lines 4–5:")
    assert ("4\t- 7 colour themes (Dracula, Nord, Tokyo Night)\n5\t- Lives\n"
            "Copy old_code from these lines, without the line numbers and the tab after them.") in result


def test_text_that_is_nowhere_near_says_so_instead_of_offering_a_guess(readme: Path) -> None:
    result = edit(readme, "## Included themes\n- Dracula\n- Nord\n- Nord Light")
    assert "Nothing in README.md is close to it: the text may not exist" in result
    assert "closest text" not in result


def test_an_ambiguous_anchor_is_told_where_it_matched(readme: Path) -> None:
    (readme / "README.md").write_text("a = 1\nb = 2\na = 1\n")
    assert "It appears 2 times, starting at lines 1, 3; add a neighbouring line" in edit(readme, "a = 1")


def test_the_hint_does_not_change_how_the_miss_is_classified(readme: Path) -> None:
    from devpilot.tools import anchor_missed
    assert anchor_missed(edit(readme, "- 7 color themes"))
    assert anchor_missed(edit(readme, "nowhere near anything at all in here"))


def test_huge_files_are_not_scanned(readme: Path) -> None:
    from devpilot import tools
    (readme / "big.txt").write_text("line\n" * (tools.SCAN_LINES + 1))
    result = edit(readme, "lime", path="big.txt")
    assert result.endswith("copy it exactly from the contents shown")


def test_three_misses_in_a_row_require_reading_the_file_again(readme: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    miss = {"path": "README.md", "old_code": "## Included themes", "new_code": "x"}
    good = {"path": "README.md", "old_code": "- Lives", "new_code": "- Lives (3, 5 or 8)"}
    model = install(monkeypatch,
        turn(*(call("edit_file", miss, f"m{n}") for n in range(4))),
        turn(call("read_file", {"path": "README.md"}, "r"), call("edit_file", good, "g")),
        turn(call("submit_plan", {"plan": ["done"]})),
    )
    lines: list[str] = []
    run_agent("k", readme, "s", "t", FINISH, tools=ALL_TOOLS, progress=lines.append)
    results = tool_results(model)
    assert all(result.startswith("Error: old_code for README.md") for result in results[:3])
    assert results[3].startswith("Error: 3 edits to README.md in a row could not find their old_code. Read the part")
    assert results[5].startswith("Edited README.md")  # reading it again lifted the block
    assert lines[3].startswith(" 4/25  edited README.md ✗ 3 edits to README.md in a row could not find their old_code")


def test_a_successful_or_harmless_edit_resets_the_count(readme: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    miss = {"path": "README.md", "old_code": "## Included themes", "new_code": "x"}
    same = {"path": "README.md", "old_code": "- Lives", "new_code": "- Lives"}  # refused, but not a miss
    model = install(monkeypatch,
        turn(call("edit_file", miss, "a"), call("edit_file", miss, "b"), call("edit_file", same, "c"),
             call("edit_file", miss, "d"), call("edit_file", miss, "e")),
        turn(call("submit_plan", {"plan": ["done"]})),
    )
    run_agent("k", readme, "s", "t", FINISH, tools=ALL_TOOLS)
    assert all("in a row" not in result for result in tool_results(model))


def test_the_count_is_kept_per_file(readme: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (readme / "notes.md").write_text("notes\n")
    misses = [call("edit_file", {"path": "README.md", "old_code": "## Nope", "new_code": "x"}, f"r{n}") for n in range(3)]
    other = call("edit_file", {"path": "notes.md", "old_code": "notes", "new_code": "more notes"}, "n")
    model = install(monkeypatch, turn(*misses, other), turn(call("submit_plan", {"plan": ["done"]})))
    run_agent("k", readme, "s", "t", FINISH, tools=ALL_TOOLS)
    assert tool_results(model)[3].startswith("Edited notes.md")


def test_the_prompts_rule_out_unrequested_sections(monkeypatch: pytest.MonkeyPatch) -> None:
    from devpilot import orchestrator as orchestrator_module
    assert "Add no section, heading or list the plan does not ask for" in orchestrator_module.IMPLEMENTER
    prompts: list[str] = []
    orchestrator = LiveOrchestrator.__new__(LiveOrchestrator)
    monkeypatch.setattr(orchestrator, "_ask", lambda prompt, **k: prompts.append(prompt) or
                        {"verdict": "approve", "summary": "Fine.", "findings": []})
    orchestrator._review(Issue(title="t", body="", url=""), "+x", "passed")
    assert "a new section, heading or list that repeats what the file already says" in " ".join(prompts[0].split())


# The hint, after review: bounded work, and never advice that fails again

def test_a_long_anchor_in_a_long_file_is_answered_quickly(readme: Path) -> None:
    """The window-by-window comparison took 52 s for 50 lines of a 1,000-line file; minutes for more."""
    import time
    code = [f"    result_{n} = compute(value_{n}, factor={n % 7}, label='item {n}')" for n in range(5_000)]
    (readme / "big.py").write_text("\n".join(code) + "\n")
    guess = "\n".join(line.replace("compute", "calculate") for line in code[2_000:2_200])
    started = time.monotonic()
    result = edit(readme, guess, path="big.py")
    assert time.monotonic() - started < 2
    assert "The closest text in the file is lines 2001–2012:" in result


def test_a_multi_line_anchor_found_twice_is_told_where_not_to_copy_it_again(readme: Path) -> None:
    (readme / "README.md").write_text("alpha\nbeta\ngamma\nalpha\nbeta\n")
    result = edit(readme, "alpha\nbeta")
    assert "It appears 2 times, starting at lines 1, 4" in result
    assert "closest text" not in result and "Copy old_code from these lines" not in result


def test_two_matches_on_one_line_are_two(readme: Path) -> None:
    (readme / "README.md").write_text("x = foo + foo\n")
    result = edit(readme, "foo")
    assert "It appears 2 times, starting at lines 1, 1" in result and "may not exist" not in result


def test_a_spacing_difference_is_named_as_one(readme: Path) -> None:
    (readme / "README.md").write_text("def a():\n    return 1\n\ndef b():\n    return 1\n")
    result = edit(readme, "\treturn 1")
    assert "Ignoring spacing it appears at lines 2, 5, more than once" in result


def test_copied_line_numbers_are_called_out(readme: Path) -> None:
    result = edit(readme, "4\t- 7 colour themes (Dracula, Nord, Tokyo Night)\n5\t- Lives")
    assert "old_code includes read_file's line numbers; leave them out" in result


def test_long_lines_are_shown_whole_so_they_can_be_copied(readme: Path) -> None:
    paragraph = "Gravitype is a typing game. " * 20  # 560 characters, like the README's long lines
    (readme / "README.md").write_text(f"# Title\n\n{paragraph}\n\nEnd.\n")
    result = edit(readme, paragraph.replace("typing", "typin"))
    assert f"3\t{paragraph}\n" in result


def test_a_line_too_long_for_the_hint_says_how_to_get_it(readme: Path) -> None:
    from devpilot import tools
    huge = "x = '" + "a" * (tools.HINT_LIMIT + 10) + "'"
    (readme / "data.py").write_text(f"{huge}\ny = 2\n")
    result = edit(readme, huge[:-1] + "b'", path="data.py")
    assert "too long to show here; read_file it to copy it whole" in result
    assert "a" * (tools.HINT_LIMIT + 10) not in result


def test_many_matches_say_how_many_more(readme: Path) -> None:
    (readme / "README.md").write_text("item\n" * 14)
    assert "starting at lines 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 and 4 more" in edit(readme, "item")


# Third review of the hint

def test_a_tiny_anchor_found_a_million_times_is_answered_quickly(readme: Path) -> None:
    """Locating every match from the start of the file took 126 s for 1 MB of "x"."""
    import time
    (readme / "data.txt").write_text(("y" * 50 + "\n") * 20_000)
    started = time.monotonic()
    result = edit(readme, "y", path="data.txt")
    assert time.monotonic() - started < 1
    assert "It appears 1000000 times, starting at lines 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 and 999990 more" in result


def test_overlapping_text_is_counted_as_the_edit_counts_it(readme: Path) -> None:
    (readme / "README.md").write_text("aaaa\n")
    result = edit(readme, "aa")
    assert "matches 2 times" in result and "It appears 2 times" in result


def test_line_numbers_are_right_across_several_matches(readme: Path) -> None:
    (readme / "README.md").write_text("a\nkey\nb\nc\nkey key\nd\nkey\n")
    assert "It appears 4 times, starting at lines 2, 5, 5, 7;" in edit(readme, "key")


def test_a_data_file_with_numbered_lines_is_not_blamed_on_read_files_numbers(readme: Path) -> None:
    (readme / "people.tsv").write_text("1\talice\n2\tbob\n3\tcarol\n")
    result = edit(readme, "1\talice\n2\tbobby", path="people.tsv")
    assert "line numbers" not in result.split("Copy old_code")[0]
    assert "The closest text in the file is lines 1–2" in result


def test_copied_numbers_are_named_when_leaving_them_out_would_match(readme: Path) -> None:
    assert "includes read_file's line numbers" in edit(readme, "4\t- 7 colour themes (Dracula, Nord, Tokyo Night)")
    assert "includes read_file's line numbers" in edit(readme, "4\t   - 7 colour themes (Dracula, Nord, Tokyo Night)  ")


def test_closest_lines_that_repeat_say_to_add_a_neighbour(readme: Path) -> None:
    (readme / "conf.py").write_text("x = 1\ny = 2\nz = 3\n\nx = 1\ny = 2\nz = 3\n")
    result = edit(readme, "x = 1\ny = 22\nz = 3", path="conf.py")
    assert "The closest text in the file is lines 1–3" in result
    assert "These lines appear more than once in the file; include a neighbouring line" in result


def test_a_long_anchor_matched_by_its_last_line_shows_that_line(readme: Path) -> None:
    lines = [f"setting_{n} = {n}" for n in range(40)]
    (readme / "conf.py").write_text("\n".join(lines) + "\n")
    guess = "\n".join(f"wrong_{n} = nothing like it" for n in range(19)) + "\nsetting_30 = 30"
    result = edit(readme, guess, path="conf.py")
    assert "31\tsetting_30 = 30" in result


def test_a_first_line_too_long_to_show_says_so_plainly(readme: Path) -> None:
    from devpilot import tools
    huge = "x = '" + "a" * (tools.HINT_LIMIT + 10) + "'"
    (readme / "data.py").write_text(f"{huge}\ny = 2\n")
    result = edit(readme, huge[:-1] + "b'", path="data.py")
    assert "at line 1, which is too long to show here" in result and "lines 1–0" not in result


def test_a_long_anchor_with_spacing_differences_is_found_in_one_pass(readme: Path) -> None:
    import time
    code = [f"value_{n} = {n}" for n in range(3_000)]
    (readme / "big.py").write_text("\n".join(code + code[:1_500]) + "\n")  # 4,500 lines, under SCAN_LINES
    started = time.monotonic()
    result = edit(readme, "\n".join("  " + line for line in code[:1_500]), path="big.py")
    assert time.monotonic() - started < 1
    assert "Ignoring spacing it appears at lines 1, 3001, more than once" in result


def test_resolves_wording_is_what_the_hint_and_the_miss_counter_look_for(readme: Path) -> None:
    """edit_file picks the hint by resolve's wording, and anchor_missed counts by it: change one, see this fail."""
    from devpilot.tools import ANCHOR_MISSED
    from devpilot.workspace import WorkspaceError, resolve
    (readme / "README.md").write_text("a\na\n")
    messages = []
    for find in ("zzz", "a"):
        with pytest.raises(WorkspaceError) as raised:
            resolve(readme, {"path": "README.md", "find": find, "replace": "b"})
        messages.append(str(raised.value).replace("the find text", "old_code").replace("the anchor", "old_code"))
    missing, ambiguous = messages
    assert "does not appear" in missing and "times; it must match" in ambiguous
    assert all(ANCHOR_MISSED.match("Error: " + message) for message in messages)


# The third and fourth evaluations: planning re-read the same files after every note

def test_a_second_repeat_read_says_plainly_to_stop_and_submit(themes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    read = call("read_file", {"path": "themes/nord.tcss"}, "r")
    model = install(monkeypatch, turn(read), turn(read), turn(read), turn(read),
                    turn(call("submit_plan", {"plan": ["done"]})))
    lines: list[str] = []
    run_agent("k", themes, "s", "t", FINISH, progress=lines.append)  # no stop: the notes alone
    first, once, twice, thrice = tool_results(model)
    assert "Use it, read a different range, or move on." in once  # the first repeat keeps the short note
    assert "That is 2 repeat reads of files you already have" in twice and "That is 3 repeat reads" in thrice
    assert "nothing in themes/nord.tcss has changed" in twice
    assert "Do not read it again" in twice and "call submit_plan if you have enough" in twice
    assert "#242933" not in twice
    assert lines[2] == " 3/25  read themes/nord.tcss again — already read at step 1"  # same progress line


def test_the_firm_note_names_the_conversations_own_finish_tool(themes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from devpilot.orchestrator import FINISH as IMPLEMENT_FINISH
    read = call("read_file", {"path": "themes/nord.tcss"}, "r")
    model = install(monkeypatch, turn(read), turn(read), turn(read),
                    turn(call("finish", {"summary": "nothing"})))
    run_agent("k", themes, "s", "t", IMPLEMENT_FINISH, tools=ALL_TOOLS)
    assert "call finish if you have enough" in tool_results(model)[2]


def test_repeats_are_counted_across_files(themes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A live run alternated between two files, which a per-file count let go on twice as long."""
    (themes / "README.md").write_text("# Themes\n")
    nord, other = call("read_file", {"path": "themes/nord.tcss"}, "n"), call("read_file", {"path": "README.md"}, "o")
    model = install(monkeypatch, turn(nord), turn(other), turn(nord), turn(other),
                    turn(call("submit_plan", {"plan": ["done"]})))
    run_agent("k", themes, "s", "t", FINISH)
    results = tool_results(model)
    assert "Use it, read a different range" in results[2]
    assert "That is 2 repeat reads of files you already have, and nothing in README.md has changed" in results[3]


def test_a_write_starts_the_count_again(themes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    nord = call("read_file", {"path": "themes/nord.tcss"}, "n")
    edit = call("edit_file", {"path": "themes/nord.tcss", "old_code": "#242933", "new_code": "#000000"}, "e")
    model = install(monkeypatch, turn(nord), turn(nord), turn(edit), turn(nord), turn(nord),
                    turn(call("submit_plan", {"plan": ["done"]})))
    run_agent("k", themes, "s", "t", FINISH, tools=ALL_TOOLS)
    results = tool_results(model)
    assert "Use it, read a different range" in results[1]
    assert "#000000" in results[3]  # changed by the edit, so shown in full
    assert "Use it, read a different range" in results[4]  # the short note again, not the firm one


def test_three_repeats_end_the_investigation(themes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    read = call("read_file", {"path": "themes/nord.tcss"}, "r")
    model = install(monkeypatch, turn(read), turn(read), turn(read), turn(read),
                    turn(call("submit_plan", {"plan": ["the plan"]})))
    lines: list[str] = []
    answer = run_agent("k", themes, "s", "t", FINISH, progress=lines.append, stop_after_repeats=3)
    assert answer == {"plan": ["the plan"]}
    assert model.turns == []  # the stall turn took the answer: no more reads
    stall = model.requests[4]
    assert stall["tools"] == ["submit_plan"]
    assert stall["messages"][-1]["content"].startswith("You have asked 3 times for file text you already have")
    assert "3 repeat reads of files already read: asking for the answer now" in lines
    assert lines[-1] == " 5/25  submit_plan ✓"


def test_reads_on_the_stall_turn_are_not_run(themes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    read = call("read_file", {"path": "themes/nord.tcss"}, "r")
    other = call("read_file", {"path": "themes/nord.tcss", "start": 1, "end": 1}, "x")
    install(monkeypatch, turn(read), turn(read), turn(read), turn(read),
            turn(other, call("submit_plan", {"plan": ["p"]})))
    lines: list[str] = []
    run_agent("k", themes, "s", "t", FINISH, progress=lines.append, stop_after_repeats=3)
    assert "skipped 1 call: the investigation is over" in lines


def test_a_rejected_answer_on_the_stall_turn_may_use_the_tools_to_correct_it(
    themes: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    read = call("read_file", {"path": "themes/nord.tcss"}, "r")
    listing = call("list_files", {"path": "themes"}, "l")

    def check(answer):
        if answer["plan"] == ["wrong"]:
            raise ValueError("that path does not exist")

    model = install(monkeypatch, turn(read), turn(read), turn(read), turn(read),
                    turn(call("submit_plan", {"plan": ["wrong"]})),  # the stall turn: rejected
                    turn(listing, read),  # tools again, and a fourth repeat does not stall it a second time
                    turn(listing),
                    turn(call("submit_plan", {"plan": ["right"]})))
    answer = run_agent("k", themes, "s", "t", FINISH, check=check, stop_after_repeats=3)
    assert answer == {"plan": ["right"]}
    assert model.requests[5]["tools"] != ["submit_plan"] and model.requests[6]["tools"] != ["submit_plan"]
    assert "nord.tcss" in tool_results(model)[5]  # the listing ran


def test_no_answer_on_the_stall_turn_returns_to_the_tools(themes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    read = call("read_file", {"path": "themes/nord.tcss"}, "r")
    model = install(monkeypatch, turn(read), turn(read), turn(read), turn(read),
                    {"role": "assistant", "content": "Let me think."},  # no tool call at all
                    turn(call("submit_plan", {"plan": ["p"]})))
    assert run_agent("k", themes, "s", "t", FINISH, stop_after_repeats=3) == {"plan": ["p"]}
    assert model.requests[5]["tools"] != ["submit_plan"]


def test_the_planner_stops_after_three_repeats_and_the_implementer_does_not(
    themes: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from devpilot import orchestrator as orchestrator_module
    seen = {}
    real = orchestrator_module.run_agent

    def spy(*args, **kwargs):
        seen[args[4]["function"]["name"]] = kwargs.get("stop_after_repeats")
        raise RuntimeError("stop here")

    monkeypatch.setattr(orchestrator_module, "run_agent", spy)
    agent = LiveOrchestrator.__new__(LiveOrchestrator)
    agent.api_key, agent._progress, agent.on_wait, agent.usage, agent._skips = "k", print, None, None, None
    issue = Issue(title="t", body="b", url="")
    for attempt in (lambda: agent._plan(themes, issue, ""), lambda: agent._implement(themes, issue, ["themes/nord.tcss: x"])):
        with pytest.raises(RuntimeError):
            attempt()
    assert seen == {"submit_plan": 3, "finish": None}
    assert real is run_agent
