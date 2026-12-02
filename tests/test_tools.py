"""The model's read-only tools: what they show, and everything they must refuse to show."""

from __future__ import annotations

from pathlib import Path

import pytest

from devpilot import tools
from devpilot.tools import EDIT_TOOLS, TOOLS, create_file, edit_file, list_files, read_file, run_tool, search
from devpilot.workspace import command


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    (root / "src" / "themes").mkdir(parents=True)
    command(["git", "init", "--initial-branch", "main"], root)
    (root / ".gitignore").write_text("node_modules/\n")
    (root / "README.md").write_text("# Demo\nThemes live in src/themes.\n")
    (root / "src" / "app.py").write_text("THEMES = ['nord']\n\ndef load_theme(name):\n    return name\n")
    (root / "src" / "themes" / "nord.tcss").write_text("Screen { background: #2e3440; }\n")
    command(["git", "add", "--all"], root)
    return root


@pytest.fixture
def secret(tmp_path: Path) -> Path:
    """A file outside the clone standing in for ~/.dev-pilot/.env."""
    path = tmp_path / "secret.env"
    path.write_text("OPENAI_API_KEY=sk-should-never-be-read\n")
    return path


# list_files

def test_list_files_shows_tracked_and_new_files_but_not_ignored_ones(workspace: Path) -> None:
    (workspace / "src" / "new.py").write_text("x = 1\n")  # created during a run, not yet tracked
    (workspace / "node_modules").mkdir()
    (workspace / "node_modules" / "dep.js").write_text("installed by verification\n")
    listing = list_files(workspace).splitlines()
    assert {"README.md", "src/app.py", "src/themes/nord.tcss", "src/new.py"} <= set(listing)
    assert not any(name.startswith("node_modules") for name in listing)


def test_list_files_omits_a_tracked_file_deleted_from_disk(workspace: Path) -> None:
    (workspace / "README.md").unlink()
    assert "README.md" not in list_files(workspace).splitlines()


def test_list_files_can_be_limited_to_a_directory(workspace: Path) -> None:
    assert list_files(workspace, "src/themes") == "src/themes/nord.tcss"


@pytest.mark.parametrize("path", ["..", "../..", ".git", "/etc"])
def test_list_files_refuses_paths_outside_the_clone(workspace: Path, path: str) -> None:
    assert run_tool(workspace, "list_files", {"path": path}).startswith("Error:")


# search

def test_search_returns_paths_and_line_numbers(workspace: Path) -> None:
    assert search(workspace, "def load_theme") == "src/app.py:3:def load_theme(name):"


def test_search_supports_alternation_case_and_a_directory(workspace: Path) -> None:
    assert set(search(workspace, "load_theme|background").splitlines()) == {
        "src/app.py:3:def load_theme(name):", "src/themes/nord.tcss:1:Screen { background: #2e3440; }",
    }
    assert "README.md:2:" in search(workspace, "THEMES LIVE", ignore_case=True)
    assert search(workspace, "THEMES", path="src") == "src/app.py:1:THEMES = ['nord']"


def test_search_with_no_match_says_so_rather_than_failing(workspace: Path) -> None:
    assert search(workspace, "solarized") == "No matches for 'solarized'."


def test_a_pattern_that_looks_like_an_option_is_searched_for_not_obeyed(workspace: Path) -> None:
    (workspace / "flags.txt").write_text("run with --output now\n")
    assert search(workspace, "--output") == "flags.txt:1:run with --output now"


def test_an_invalid_pattern_is_reported_to_the_model(workspace: Path) -> None:
    assert run_tool(workspace, "search", {"pattern": "load_theme("}).startswith("Error: the search failed")


@pytest.mark.parametrize("path", ["..", ".git"])
def test_search_refuses_paths_outside_the_clone(workspace: Path, path: str) -> None:
    assert run_tool(workspace, "search", {"pattern": "sk-", "path": path}).startswith("Error:")


def test_search_results_are_capped(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "LIMIT", 200)
    (workspace / "many.txt").write_text("match\n" * 500)
    result = search(workspace, "match")
    assert len(result) < 300
    assert result.endswith("narrow the path or pattern.")


# read_file

def test_read_file_numbers_lines_and_reads_a_range(workspace: Path) -> None:
    assert read_file(workspace, "src/app.py", start=3, end=4) == (
        "src/app.py (lines 3–4 of 4)\n3\tdef load_theme(name):\n4\t    return name"
    )


def test_a_long_file_is_read_in_pages(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "READ_LINES", 10)
    (workspace / "long.txt").write_text("".join(f"line {n}\n" for n in range(1, 26)))
    first = read_file(workspace, "long.txt")
    assert first.startswith("long.txt (lines 1–10 of 25)")
    assert first.endswith("… use start=11 to read further.")
    assert read_file(workspace, "long.txt", start=21).startswith("long.txt (lines 21–25 of 25)")


def test_a_page_also_stops_at_the_character_limit(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "LIMIT", 100)
    (workspace / "wide.txt").write_text(("x" * 40 + "\n") * 10)
    result = read_file(workspace, "wide.txt")
    assert result.startswith("wide.txt (lines 1–2 of 10)")
    assert result.endswith("use start=3 to read further.")


@pytest.mark.parametrize("path", ["../secret.env", ".git/config", "src/../../secret.env"])
def test_read_file_refuses_paths_outside_the_clone(workspace: Path, secret: Path, path: str) -> None:
    result = run_tool(workspace, "read_file", {"path": path})
    assert result.startswith("Error:") and "sk-should-never-be-read" not in result


def test_read_file_refuses_an_absolute_path(workspace: Path, secret: Path) -> None:
    result = run_tool(workspace, "read_file", {"path": str(secret)})
    assert result.startswith("Error:") and "sk-should-never-be-read" not in result


def test_a_symlink_out_of_the_clone_is_refused(workspace: Path, secret: Path) -> None:
    """A hostile repository can commit a link pointing at the host's secrets."""
    (workspace / "innocent.txt").symlink_to(secret)
    result = run_tool(workspace, "read_file", {"path": "innocent.txt"})
    assert result.startswith("Error:") and "sk-should-never-be-read" not in result
    assert "sk-should-never-be-read" not in search(workspace, "sk-")


def test_binary_and_missing_files_are_explained(workspace: Path) -> None:
    (workspace / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe")
    assert run_tool(workspace, "read_file", {"path": "logo.png"}) == "Error: logo.png is not a text file"
    assert "does not exist" in run_tool(workspace, "read_file", {"path": "nope.py"})


# run_tool

def test_unknown_tools_and_bad_arguments_become_messages_not_crashes(workspace: Path) -> None:
    assert run_tool(workspace, "delete_file", {"path": "README.md"}).startswith("Error: there is no tool")
    assert run_tool(workspace, "read_file", "README.md").startswith("Error: the arguments")
    assert run_tool(workspace, "read_file", {"file": "README.md"}).startswith("Error: wrong arguments")
    assert (workspace / "README.md").exists()


def test_every_defined_tool_has_a_handler() -> None:
    assert [tool["function"]["name"] for tool in TOOLS + EDIT_TOOLS] == list(tools.HANDLERS)


def test_the_read_only_tools_cannot_write() -> None:
    assert {tool["function"]["name"] for tool in TOOLS} == {"list_files", "search", "read_file"}


# Bugs found in review

@pytest.mark.parametrize("path", [".GIT/config", ".Git/HEAD", "src/../.gIt/config"])
def test_git_cannot_be_reached_by_changing_case(workspace: Path, path: str) -> None:
    """macOS filesystems ignore case, so .GIT opens the real .git."""
    assert run_tool(workspace, "read_file", {"path": path}).startswith("Error:")
    assert run_tool(workspace, "list_files", {"path": ".GIT"}).startswith("Error:")


@pytest.mark.parametrize("name, arguments", [
    ("read_file", {"path": "a\x00b"}),
    ("read_file", {"path": "x" * 5000}),
    ("search", {"pattern": "a\x00"}),
    ("list_files", {"path": "a\x00b"}),
])
def test_odd_inputs_become_errors_instead_of_crashing(workspace: Path, name: str, arguments: dict) -> None:
    assert run_tool(workspace, name, arguments).startswith("Error:")


def test_an_unreadable_file_becomes_an_error(workspace: Path) -> None:
    locked = workspace / "locked.txt"
    locked.write_text("secret\n")
    locked.chmod(0)
    try:
        assert run_tool(workspace, "read_file", {"path": "locked.txt"}).startswith("Error:")
    finally:
        locked.chmod(0o644)


def test_read_file_numbers_lines_the_way_search_does(workspace: Path) -> None:
    """splitlines() also breaks on form feeds and similar; git grep counts only newlines."""
    (workspace / "ff.py").write_text("a\x0cb\nc\nd\n")
    assert search(workspace, "^c$") == "ff.py:2:c"
    result = read_file(workspace, "ff.py")
    assert result.startswith("ff.py (lines 1–3 of 3)")
    assert "\n2\tc\n" in result


# edit_file and create_file

def test_an_edit_replaces_the_one_match_and_previews_it(workspace: Path) -> None:
    result = edit_file(workspace, "src/app.py", "THEMES = ['nord']", "THEMES = ['nord', 'solarized']")
    assert (workspace / "src/app.py").read_text().startswith("THEMES = ['nord', 'solarized']\n")
    assert result.startswith("Edited src/app.py (+1 −1 lines):\n1\tTHEMES = ['nord', 'solarized']")


def test_an_edit_tolerates_wrong_indentation_and_fixes_it(workspace: Path) -> None:
    edit_file(workspace, "src/app.py", "return name", "return name.lower()")
    assert "    return name.lower()\n" in (workspace / "src/app.py").read_text()
    # The usual model mistake: the whole block copied two columns too deep, replacement included.
    edit_file(workspace, "src/app.py", "  def load_theme(name):\n      return name.lower()",
              "  def load_theme(name):\n      return name.strip().lower()")
    assert "def load_theme(name):\n    return name.strip().lower()\n" in (workspace / "src/app.py").read_text()


@pytest.mark.parametrize("old_code, reason", [
    ("THEMES = ['dracula']", "does not appear"),
    ("", "old_code is empty"),
])
def test_a_failed_edit_explains_why_and_changes_nothing(workspace: Path, old_code: str, reason: str) -> None:
    before = (workspace / "src/app.py").read_text()
    result = run_tool(workspace, "edit_file", {"path": "src/app.py", "old_code": old_code, "new_code": "x"})
    assert result.startswith("Error:") and reason in result
    assert (workspace / "src/app.py").read_text() == before


def test_an_edit_matching_twice_is_refused(workspace: Path) -> None:
    (workspace / "twice.py").write_text("x = 1\nx = 1\n")
    result = run_tool(workspace, "edit_file", {"path": "twice.py", "old_code": "x = 1", "new_code": "x = 2"})
    assert "old_code for twice.py matches 2 times" in result
    assert (workspace / "twice.py").read_text() == "x = 1\nx = 1\n"


def test_an_edit_that_changes_nothing_is_refused(workspace: Path) -> None:
    result = run_tool(workspace, "edit_file", {"path": "src/app.py", "old_code": "THEMES", "new_code": "THEMES"})
    assert "same as old_code" in result


@pytest.mark.parametrize("path", ["../secret.env", "missing.py"])
def test_edits_outside_the_clone_or_to_missing_files_are_refused(workspace: Path, secret: Path, path: str) -> None:
    result = run_tool(workspace, "edit_file", {"path": path, "old_code": "OPENAI", "new_code": "x"})
    assert result.startswith("Error:")
    assert "sk-should-never-be-read" in secret.read_text()


@pytest.mark.parametrize("path", [".git/config", ".GIT/config"])
def test_edits_to_git_are_refused_even_when_old_code_matches(workspace: Path, path: str) -> None:
    before = (workspace / ".git" / "config").read_text()
    result = run_tool(workspace, "edit_file", {"path": path, "old_code": "[core]", "new_code": "[hacked]"})
    assert result.startswith("Error:") and "Unsafe" in result
    assert (workspace / ".git" / "config").read_text() == before


def test_create_file_makes_a_new_file_with_its_folders(workspace: Path) -> None:
    assert create_file(workspace, "src/themes/solarized.tcss", "Screen { background: #002b36; }") == (
        "Created src/themes/solarized.tcss (1 lines)."
    )
    assert (workspace / "src/themes/solarized.tcss").read_text() == "Screen { background: #002b36; }\n"


def test_create_file_refuses_to_overwrite(workspace: Path) -> None:
    result = run_tool(workspace, "create_file", {"path": "src/app.py", "content": "print('replaced')"})
    assert "already exists; change it with edit_file" in result
    assert "THEMES" in (workspace / "src/app.py").read_text()


@pytest.mark.parametrize("path", ["../escaped.py", ".git/hooks/pre-commit", ".Git/hooks/pre-commit"])
def test_create_file_refuses_paths_outside_the_clone(workspace: Path, path: str) -> None:
    assert run_tool(workspace, "create_file", {"path": path, "content": "x"}).startswith("Error:")
    assert not (workspace.parent / "escaped.py").exists()
    assert not (workspace / ".git" / "hooks" / "pre-commit").exists()


def test_a_tool_not_offered_cannot_be_run(workspace: Path) -> None:
    result = run_tool(workspace, "create_file", {"path": "new.py", "content": "x"}, allowed={"read_file"})
    assert result == "Error: there is no tool named 'create_file'. Available: read_file."
    assert not (workspace / "new.py").exists()


# Bugs found in the second review

@pytest.mark.parametrize("arguments", [
    {"path": "src/app.py", "old_code": None, "new_code": "x"},
    {"path": "src/app.py", "old_code": "THEMES", "new_code": 5},
    {"path": None, "old_code": "THEMES", "new_code": "x"},
])
def test_edit_arguments_of_the_wrong_type_become_errors(workspace: Path, arguments: dict) -> None:
    assert run_tool(workspace, "edit_file", arguments).startswith("Error:")


def test_create_file_content_of_the_wrong_type_becomes_an_error(workspace: Path) -> None:
    assert run_tool(workspace, "create_file", {"path": "n.py", "content": None}).startswith("Error:")


def test_an_edit_keeps_windows_line_endings(workspace: Path) -> None:
    (workspace / "crlf.txt").write_bytes(b"a\r\nb\r\nc\r\n")
    edit_file(workspace, "crlf.txt", "b", "B")
    assert (workspace / "crlf.txt").read_bytes() == b"a\r\nB\r\nc\r\n"


def test_an_edit_that_would_change_nothing_says_so(workspace: Path) -> None:
    (workspace / "a.py").write_text("x = 1\n")
    result = run_tool(workspace, "edit_file", {"path": "a.py", "old_code": "x = 1   ", "new_code": "x = 1"})
    assert result.startswith("Error:") and "unchanged" in result


def test_the_preview_has_no_phantom_line_and_marks_a_cut(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (workspace / "two.txt").write_text("one\ntwo\n")
    assert edit_file(workspace, "two.txt", "two", "TWO") == "Edited two.txt (+1 −1 lines):\n1\tone\n2\tTWO"
    monkeypatch.setattr(tools, "PREVIEW_LINES", 3)
    (workspace / "long.txt").write_text("start\n")
    result = edit_file(workspace, "long.txt", "start", "\n".join(f"line {n}" for n in range(10)))
    assert result.endswith("… 7 more changed lines not shown.")


def test_create_file_refuses_backslash_paths(workspace: Path) -> None:
    assert "forward slashes" in run_tool(workspace, "create_file", {"path": "src\\b.py", "content": "x"})


def test_a_trailing_newline_only_in_new_code_adds_no_blank_line(workspace: Path) -> None:
    (workspace / "t.txt").write_text("a\nb\nc\n")
    edit_file(workspace, "t.txt", "b", "B\n")
    assert (workspace / "t.txt").read_text() == "a\nB\nc\n"


# Third review

def test_writes_to_ignored_paths_are_refused(workspace: Path) -> None:
    """Git refuses to commit them, so accepting the write only fails the run at the very end."""
    (workspace / "node_modules").mkdir()
    (workspace / "node_modules" / "dep.js").write_text("x = 1\n")
    result = run_tool(workspace, "create_file", {"path": "node_modules/new.js", "content": "y"})
    assert result.startswith("Error:") and ".gitignore" in result
    result = run_tool(workspace, "edit_file", {"path": "node_modules/dep.js", "old_code": "x = 1", "new_code": "x = 2"})
    assert result.startswith("Error:") and ".gitignore" in result
    assert (workspace / "node_modules" / "dep.js").read_text() == "x = 1\n"


# Progress lines

@pytest.mark.parametrize("name, arguments, result, line", [
    ("list_files", {}, "a.py\nb.py", "listed the repository → 2 files"),
    ("list_files", {"path": "src"}, "No files under src.", "listed src → no files"),
    ("list_files", {}, "a.py\n… 40 more files not shown; narrow the path or pattern.", "listed the repository → 41 files"),
    ("search", {"pattern": "THEMES"}, "a.py:1:THEMES", 'searched "THEMES" → 1 match'),
    ("search", {"pattern": "x", "path": "src"}, "a:1:x\nb:2:x", 'searched "x" in src → 2 matches'),
    ("search", {"pattern": "zzz"}, "No matches for 'zzz'.", 'searched "zzz" → no matches'),
    ("read_file", {"path": "a.py"}, "a.py (lines 1–40 of 251)\n1\tx", "read a.py (lines 1–40 of 251)"),
    ("read_file", {"path": "e.py"}, "e.py is empty.", "read e.py (empty)"),
    ("edit_file", {"path": "a.py", "old_code": "x = 1", "new_code": "x = 1\ny = 2"},
     "Edited a.py (+1 −0 lines):\n1\tx = 1", "edited a.py (+1 −0 lines)"),
    ("create_file", {"path": "n.tcss", "content": "a\nb"}, "Created n.tcss (2 lines).", "created n.tcss (2 lines)"),
    ("create_file", {"path": "a.py", "content": "x"}, "Error: a.py already exists; change it with edit_file instead",
     "created a.py ✗ a.py already exists; change it with edit_file instead"),
    ("delete_file", {}, "Error: there is no tool named 'delete_file'. Available: read_file.",
     "delete_file ✗ there is no tool named 'delete_file'. Available: read_file."),
])
def test_each_tool_call_is_described_with_its_outcome(name, arguments, result, line) -> None:
    from devpilot.tools import describe
    assert describe(name, arguments, result) == line


def test_reading_a_directory_points_to_list_files(workspace: Path) -> None:
    assert run_tool(workspace, "read_file", {"path": "src"}) == "Error: src is a directory; use list_files to see what is in it"


# Sixth review

def test_non_ascii_file_names_are_listed_and_searchable_by_their_real_names(workspace: Path) -> None:
    (workspace / "café.py").write_text("hello = 1\n")
    (workspace / "日本.txt").write_text("hello again\n")
    listing = list_files(workspace).splitlines()
    assert "café.py" in listing and "日本.txt" in listing
    found = search(workspace, "hello").splitlines()
    assert "café.py:1:hello = 1" in found
    path = found[0].split(":", 1)[0]
    assert read_file(workspace, path).startswith(path)


@pytest.mark.parametrize("name, arguments, result", [
    (["list_files"], {}, "a.py"),
    ("search", {"pattern": "hi"}, "… x not shown.txt:1: hi"),
    ("read_file", "not a dict", "x (lines 1–1 of 1)"),
    ("edit_file", {"old_code": 5, "new_code": None}, "Edited x:"),
])
def test_describe_never_raises(name, arguments, result) -> None:
    from devpilot.tools import describe
    assert isinstance(describe(name, arguments, result), str)


def test_a_line_that_only_looks_like_the_cap_note_is_counted_as_a_match() -> None:
    from devpilot.tools import describe
    assert describe("search", {"pattern": "hi"}, "a:1:hi\n… 3 more files not shown:1: hi") == 'searched "hi" → 2 matches'


@pytest.mark.parametrize("name, arguments, result, line", [
    ("read_file", {"path": "a(b).py"}, "a(b).py (lines 1–1 of 1)\n1\tx", "read a(b).py (lines 1–1 of 1)"),
    ("create_file", {"path": "n(1).py", "content": "a\nb"}, "Created n(1).py (2 lines).", "created n(1).py (2 lines)"),
])
def test_brackets_in_a_path_do_not_garble_the_line(name, arguments, result, line) -> None:
    from devpilot.tools import describe
    assert describe(name, arguments, result) == line


def test_edit_counts_are_the_lines_that_changed_not_the_context_sent(workspace: Path) -> None:
    from devpilot.tools import describe
    (workspace / "c.py").write_text("a = 1\nb = 2\nc = 3\n")
    arguments = {"path": "c.py", "old_code": "a = 1\nb = 2\nc = 3", "new_code": "a = 1\nb = 20\nc = 3"}
    result = run_tool(workspace, "edit_file", arguments)
    assert describe("edit_file", arguments, result) == "edited c.py (+1 −1 lines)"


def test_search_can_look_inside_a_single_file(workspace: Path) -> None:
    assert search(workspace, "THEMES", path="src/app.py") == "src/app.py:1:THEMES = ['nord']"
    assert search(workspace, "THEMES", path="README.md") == "No matches for 'THEMES'."


def test_a_new_file_over_100_kb_is_refused(workspace: Path) -> None:
    result = run_tool(workspace, "create_file", {"path": "big.txt", "content": "x" * 100_001})
    assert result.startswith("Error:") and "100 KB" in result
    assert not (workspace / "big.txt").exists()


def test_an_empty_file_with_brackets_in_its_name_is_labelled_cleanly() -> None:
    from devpilot.tools import describe
    assert describe("read_file", {"path": "w (1).py"}, "w (1).py is empty.") == "read w (1).py (empty)"
