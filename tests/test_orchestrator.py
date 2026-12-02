from pathlib import Path

import pytest

from devpilot import sandbox
from devpilot.llm import LLMError, json_response
from devpilot.orchestrator import LiveOrchestrator
from devpilot.tools import edit_file
from devpilot.workspace import changed_files, command, diff, keywords, relevant_paths, verify


def repository(tmp_path: Path) -> Path:
    """Create a minimal committed git repository to run workspace helpers against."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    command(["git", "init", "--initial-branch", "main"], workspace)
    command(["git", "config", "user.name", "DevPilot Test"], workspace)
    command(["git", "config", "user.email", "test@example.com"], workspace)
    (workspace / "README.md").write_text("seed\n")
    command(["git", "add", "--all"], workspace)
    command(["git", "commit", "-m", "seed"], workspace)
    return workspace


def test_verify_skips_instead_of_failing_when_dependencies_are_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing toolchain must not be reported as a failing verification."""
    monkeypatch.setattr(sandbox, "available", lambda: False)
    workspace = repository(tmp_path)
    (workspace / "package.json").write_text('{"name":"x","scripts":{"test":"jest"}}\n')
    assert "Verification skipped" in verify(workspace)


def test_changed_files_reports_newly_added_files(tmp_path: Path) -> None:
    """git diff --stat omits untracked additions, which are most of what DevPilot writes."""
    workspace = repository(tmp_path)
    (workspace / "LICENSE").write_text("MIT\n")
    assert "LICENSE" in changed_files(workspace)


def test_json_response_extracts_object_from_surrounding_prose() -> None:
    """Some free models wrap the object in commentary or a Markdown fence."""
    assert json_response('Sure!\n```json\n{"plan":["a","b"]}\n```\nHope that helps.') == {"plan": ["a", "b"]}


def test_json_response_rejects_a_non_json_reply() -> None:
    """The free router sometimes answers with a safety classifier instead of a chat model."""
    with pytest.raises(LLMError):
        json_response("User Safety: safe")


def test_a_path_named_in_the_issue_comes_first_in_the_hint(tmp_path: Path) -> None:
    workspace = repository(tmp_path)
    (workspace / "src").mkdir()
    (workspace / "src/utils.js").write_text("function existing() { return 1; }\n")
    (workspace / "src/other.js").write_text("function other() { return 2; }\n")
    command(["git", "add", "--all"], workspace)
    command(["git", "commit", "-m", "sources"], workspace)
    assert relevant_paths(workspace, "Add a helper to src/utils.js please")[0] == "src/utils.js"


def test_sandbox_selects_the_ecosystem_matching_the_repository(tmp_path: Path) -> None:
    workspace = repository(tmp_path)
    assert sandbox.recipe(workspace) is None
    (workspace / "package.json").write_text("{}\n")
    image, script = sandbox.recipe(workspace)
    assert "node" in image and "npm test" in script


def test_sandbox_never_exposes_the_host_environment_or_filesystem(tmp_path: Path) -> None:
    """The container must not inherit host env vars, which is where the GitHub token lives."""
    cache = tmp_path / "cache"
    argv = sandbox.arguments(tmp_path, "node:22-slim", "npm test", 501, 20, cache=cache)
    passed = [argv[i + 1] for i, item in enumerate(argv) if item == "--env"]
    assert passed == ["HOME=/tmp", "CI=true", *sandbox.PACKAGE_ENV]
    assert not any("TOKEN" in value or "KEY" in value for value in passed)
    mounts = [argv[i + 1] for i, item in enumerate(argv) if item == "--volume"]
    assert mounts == [f"{tmp_path}:/work", f"{cache}:/cache"]
    assert "--cap-drop" in argv and "no-new-privileges" in argv
    assert argv[argv.index("--user") + 1] == "501:20"


def test_commit_stages_only_generated_paths(tmp_path: Path) -> None:
    """Verification installs dependencies into the clone; they must not enter the commit."""
    workspace = repository(tmp_path)
    (workspace / "LICENSE").write_text("MIT\n")
    (workspace / "node_modules").mkdir()
    (workspace / "node_modules/big.js").write_text("// installed during verification\n")
    command(["git", "add", "--", "LICENSE"], workspace)
    command(["git", "commit", "-m", "generated"], workspace)
    committed = command(["git", "show", "--name-only", "--format=", "HEAD"], workspace).split()
    assert committed == ["LICENSE"]


def test_sandbox_distinguishes_a_failing_suite_from_a_broken_container() -> None:
    """A container that never started says nothing about the generated change."""
    assert not issubclass(sandbox.SandboxUnavailable, sandbox.SandboxError)


def test_sandbox_finds_docker_desktop_when_it_is_not_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox.shutil, "which", lambda _: None)
    monkeypatch.setattr(sandbox, "FALLBACK_BINARIES", (Path(__file__),))
    assert sandbox.executable() == str(Path(__file__))
    assert sandbox.installed()


def test_diff_includes_files_that_are_not_yet_tracked(tmp_path: Path) -> None:
    """Most of what DevPilot writes is new, and plain git diff would show none of it."""
    workspace = repository(tmp_path)
    (workspace / "LICENSE").write_text("MIT License\n")
    patch = diff(workspace, ["LICENSE"])
    assert "LICENSE" in patch and "+MIT License" in patch


def test_review_body_marks_a_self_review_as_unreliable() -> None:
    """The reviewer is the author, so the pull request must say so."""
    body = LiveOrchestrator._review_body(
        {"verdict": "concerns", "summary": "Removes an export.", "findings": ["isPalindrome dropped"]}
    )
    assert "Concerns raised" in body and "isPalindrome dropped" in body
    assert "same model that wrote the change" in body


def test_relevance_beats_alphabetical_order(tmp_path: Path) -> None:
    """A natural issue names no paths, so ranking is what puts the right files in context."""
    workspace = repository(tmp_path)
    (workspace / "themes").mkdir()
    (workspace / "themes/nord.tcss").write_text("$bg-color: #242933;\n")
    (workspace / "aaa_unrelated.py").write_text("# " + "filler " * 200 + "\n")
    (workspace / "settings.py").write_text("THEMES = ['nord']\n")
    command(["git", "add", "--all"], workspace)
    command(["git", "commit", "-m", "sources"], workspace)

    hint = relevant_paths(workspace, "Add a Solarized Dark theme")
    assert hint[0] == "themes/nord.tcss"
    assert "aaa_unrelated.py" not in hint, "a file that matches nothing is not suggested"


def test_an_explicitly_named_file_outranks_everything(tmp_path: Path) -> None:
    workspace = repository(tmp_path)
    (workspace / "one.py").write_text("# theme theme theme\n")
    (workspace / "two.py").write_text("# unrelated\n")
    command(["git", "add", "--all"], workspace)
    command(["git", "commit", "-m", "sources"], workspace)
    assert relevant_paths(workspace, "Fix the bug in two.py, something about theme handling")[0] == "two.py"


def test_common_words_do_not_drive_the_ranking() -> None:
    assert keywords("Add a new file to the project") == {"project"}


def test_an_anchored_edit_leaves_the_rest_of_the_file_untouched(tmp_path: Path) -> None:
    """The whole point: the model sends only the fragment it changes, so it cannot mangle the rest."""
    workspace = repository(tmp_path)
    original = "import os\n\nOPTIONS = [\n    'a',\n    'b',\n]\n\ndef untouched():\n    return 1\n"
    (workspace / "settings.py").write_text(original)
    edit_file(workspace, "settings.py", "    'b',\n", "    'b',\n    'c',\n")
    updated = (workspace / "settings.py").read_text()
    assert "'c'," in updated
    assert "import os" in updated and "def untouched():" in updated
    assert len(updated) == len(original) + len("    'c',\n")


def test_an_anchor_that_is_not_unique_is_rejected(tmp_path: Path) -> None:
    workspace = repository(tmp_path)
    (workspace / "dup.py").write_text("x = 1\nx = 1\n")
    with pytest.raises(Exception, match="matches 2 times"):
        edit_file(workspace, "dup.py", "x = 1\n", "x = 2\n")


def test_an_anchor_that_is_missing_is_rejected(tmp_path: Path) -> None:
    workspace = repository(tmp_path)
    (workspace / "a.py").write_text("real content\n")
    with pytest.raises(Exception, match="does not appear"):
        edit_file(workspace, "a.py", "invented", "x")
    edit_file(workspace, "a.py", "real", "x")


def test_an_anchor_with_the_wrong_indentation_still_lands_correctly(tmp_path: Path) -> None:
    """Models mis-copy indentation constantly; rejecting that drove replies to skip the file."""
    workspace = repository(tmp_path)
    (workspace / "screens.py").write_text("OPTIONS = [\n        ('Nord', 'nord'),\n    ]\n")
    edit_file(workspace, "screens.py",
              "    ('Nord', 'nord'),\n",                       # 4 spaces; the file has 8
              "    ('Nord', 'nord'),\n    ('Solarized', 'solarized'),\n")
    assert (workspace / "screens.py").read_text() == (
        "OPTIONS = [\n        ('Nord', 'nord'),\n        ('Solarized', 'solarized'),\n    ]\n"
    )


def test_a_correctly_indented_replacement_is_not_shifted(tmp_path: Path) -> None:
    """The PR #5 regression: anchor 4 spaces short, replacement already right. Shifting it
    anyway re-indented every existing option in the diff."""
    workspace = repository(tmp_path)
    original = (
        "        options=[\n"
        '            ("Dracula", "dracula"),\n'
        '            ("Nord", "nord"),\n'
        "        ],\n"
    )
    (workspace / "screens.py").write_text(original)
    edit_file(workspace, "screens.py",
              '        ("Dracula", "dracula"),\n        ("Nord", "nord"),\n    ],\n',       # 4 short
              '            ("Dracula", "dracula"),\n'                                      # correct
              '            ("Nord", "nord"),\n'
              '            ("Solarized", "solarized_dark"),\n'
              "        ],\n")
    updated = (workspace / "screens.py").read_text()
    assert updated == original.replace(
        '            ("Nord", "nord"),\n', '            ("Nord", "nord"),\n            ("Solarized", "solarized_dark"),\n'
    )
    removed = [line for line in original.splitlines() if line not in updated.splitlines()]
    assert removed == [], "no existing line may be re-indented"


def test_each_repository_gets_its_own_download_cache(tmp_path: Path) -> None:
    """A hostile repository may write to its cache, so caches must never be shared."""
    assert sandbox.cache_dir("https://github.com/o/one") != sandbox.cache_dir("https://github.com/o/two")
    assert sandbox.cache_dir("https://github.com/o/one") == sandbox.cache_dir("https://github.com/o/one")
    assert sandbox.cache_dir("https://github.com/o/one").parent == tmp_path / "home" / "cache"


def test_the_test_summary_drops_pytests_padding() -> None:
    from devpilot.orchestrator import outcome
    padded = "Sandboxed tests passed in python:3.12-slim:\n...\n========== 381 passed in 42.19s =========="
    assert outcome(padded) == "Sandboxed tests passed in python:3.12-slim — 381 passed in 42.19s"


def test_the_hint_skips_huge_files_and_symlinks(tmp_path: Path) -> None:
    workspace = repository(tmp_path)
    (workspace / "theme.py").write_text("theme = 1\n")
    (workspace / "data.json").write_text('{"theme": 1}' + " " * 2_000_000)
    outside = tmp_path / "outside.py"
    outside.write_text("theme theme theme\n")
    (workspace / "link.py").symlink_to(outside)
    command(["git", "add", "--all"], workspace)
    assert relevant_paths(workspace, "theme") == ["theme.py"]


def test_the_hint_reads_only_the_start_of_each_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = repository(tmp_path)
    (workspace / "late.py").write_text("x = 1\n" * 20_000 + "theme\n")  # past the first 50,000 characters
    command(["git", "add", "--all"], workspace)
    assert relevant_paths(workspace, "theme") == []
