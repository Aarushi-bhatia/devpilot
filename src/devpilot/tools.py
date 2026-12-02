"""Tools the model uses to look around a cloned repository and, once a plan is approved, change it.

TOOLS only read; EDIT_TOOLS write, and are offered only after approval. Nothing runs through a
shell: git is invoked with a fixed argument list, the model's pattern is passed after -e and its
path after --, so neither can be read as an option. Every path goes through safe_target, so the
clone is the only thing visible — not the host, not .git, and not ~/.dev-pilot/.env. Results are
capped, because a tool result is sent back to the model whole and one broad search must not
crowd out everything else.
"""

from __future__ import annotations

import difflib
import os
import re
import subprocess
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any

from .workspace import GIT_ENV, WorkspaceError, host_git, resolve, safe_target

LIMIT = 12_000  # characters in any one result
READ_LINES = 400  # lines returned by one read_file call
LINE_WIDTH = 300  # a minified line must not fill a search result on its own


class ToolError(WorkspaceError):
    pass


def directory(workspace: Path, path: str, files: bool = False) -> str:
    """Return `path` relative to the clone for git, or "" for the whole repository.

    With `files`, a single file is accepted too: models routinely search inside one file, and
    refusing that only cost them a call.
    """
    if path.strip() in {"", ".", "./"}:
        return ""
    target = safe_target(workspace, path)
    if not (target.is_dir() or (files and target.is_file())):
        raise ToolError(f"{path} is not a directory" + ("" if files else "; use read_file for a file"))
    return str(target.relative_to(workspace.resolve()))


def git(workspace: Path, arguments: list[str], literal: bool = True) -> subprocess.CompletedProcess:
    """Run host git. `literal` makes paths file names rather than patterns; check-ignore is the
    one command that refuses that setting, and it only ever tests the exact path it is given."""
    try:
        return subprocess.run(
            host_git(["git", *arguments]), cwd=workspace, text=True, capture_output=True, timeout=30, check=False,
            env={**os.environ, **(GIT_ENV if literal else {}), "GIT_PAGER": "cat"},
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ToolError(f"git {arguments[0]} could not run: {error}") from error


def capped(lines: list[str], what: str) -> str:
    """Join lines up to LIMIT, saying how many were left out so the model can narrow its query."""
    kept, used = [], 0
    for line in lines:
        if used + len(line) + 1 > LIMIT:
            break
        kept.append(line)
        used += len(line) + 1
    if len(kept) < len(lines):
        kept.append(f"… {len(lines) - len(kept)} more {what} not shown; narrow the path or pattern.")
    return "\n".join(kept)


def list_files(workspace: Path, path: str = "") -> str:
    """List files under `path`: tracked ones, plus new files not ignored by .gitignore.

    New files count because the model creates some during a run; ignored ones do not, because
    verification installs dependencies into the clone and node_modules is not the repository.
    """
    where = directory(workspace, path)
    result = git(workspace, ["ls-files", "--cached", "--others", "--exclude-standard", "--", where or "."])
    if result.returncode:
        raise ToolError(f"listing files failed: {result.stderr.strip()[:300]}")
    # The index still lists a tracked file deleted from disk until the deletion is committed.
    names = sorted(name for name in set(result.stdout.splitlines()) if (workspace / name).exists())
    return capped(names, "files") if names else f"No files under {path or 'the repository'}."


def search(workspace: Path, pattern: str, path: str = "", ignore_case: bool = False) -> str:
    """Find lines matching a regular expression, as `path:line: text`."""
    if not pattern:
        raise ToolError("the search pattern is empty")
    where = directory(workspace, path, files=True)
    flags = ["-i"] if ignore_case else []
    # -I skips binary files; --untracked includes files the model created, still honouring .gitignore.
    result = git(workspace, ["grep", "-n", "-I", "-E", "--untracked", "--no-color", *flags,
                             "-e", pattern, "--", where or "."])
    if result.returncode == 1 and not result.stderr:
        return f"No matches for {pattern!r}."
    if result.returncode:
        raise ToolError(f"the search failed: {result.stderr.strip()[:300]}")
    lines = [line[:LINE_WIDTH] for line in result.stdout.splitlines()]
    return capped(lines, "matches")


def read_file(workspace: Path, path: str, start: int = 1, end: int | None = None) -> str:
    """Return lines `start`–`end` of a file, numbered, at most READ_LINES at a time.

    Numbers are separated from the text by a tab so the model can tell them apart when it
    copies text into an edit anchor.
    """
    target = safe_target(workspace, path)
    if target.is_dir():
        raise ToolError(f"{path} is a directory; use list_files to see what is in it")
    if not target.is_file():
        raise ToolError(f"{path} does not exist or is not a file")
    try:
        text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ToolError(f"{path} is not a text file") from error
    # Split on newlines only, as git grep -n counts them; splitlines() also breaks on form
    # feeds and similar, which would number lines differently from search.
    lines = text.removesuffix("\n").split("\n") if text else []
    total = len(lines)
    if total == 0:
        return f"{path} is empty."
    start, wanted = max(1, start), min(total, end or total)
    if start > total:
        raise ToolError(f"{path} has {total} lines; start={start} is past the end")
    if wanted < start:
        raise ToolError(f"end={end} is before start={start}")
    shown, used = [], 0
    for number in range(start, min(wanted, start + READ_LINES - 1) + 1):
        line = f"{number}\t{lines[number - 1][:LIMIT]}"
        if shown and used + len(line) + 1 > LIMIT:
            break
        shown.append(line)
        used += len(line) + 1
    last = start + len(shown) - 1
    more = f"\n… use start={last + 1} to read further." if last < wanted else ""
    return f"{path} (lines {start}–{last} of {total})\n" + "\n".join(shown) + more


PREVIEW_CONTEXT = 2  # unchanged lines shown around an edit
PREVIEW_LINES = 30


def file_lines(text: str) -> list[str]:
    """Split on newlines only, as git does, without a phantom empty line after a final newline."""
    return text.removesuffix("\n").split("\n") if text else []


def preview(before: str, after: str) -> str:
    """Show the edited region of `after`, numbered, so the model can see the edit landed right."""
    old, new = file_lines(before), file_lines(after)
    top = 0
    while top < min(len(old), len(new)) and old[top] == new[top]:
        top += 1
    bottom = 0
    while bottom < min(len(old), len(new)) - top and old[-1 - bottom] == new[-1 - bottom]:
        bottom += 1
    changed_end = len(new) - bottom
    first = max(0, top - PREVIEW_CONTEXT)
    last = min(len(new), changed_end + PREVIEW_CONTEXT, first + PREVIEW_LINES)
    shown = "\n".join(f"{number + 1}\t{new[number]}" for number in range(first, last))
    if not shown:
        shown = f"(the edited region is now empty; the file has {len(new)} lines)"
    hidden = changed_end - last
    return f"{shown}\n… {hidden} more changed lines not shown." if hidden > 0 else shown


def strings(**values: object) -> None:
    """Reject arguments that are not text, before anything calls a string method on them."""
    for name, value in values.items():
        if not isinstance(value, str):
            raise ToolError(f"{name} must be text, not {type(value).__name__}")


def refuse_ignored(workspace: Path, target: Path) -> None:
    """Refuse a write git would refuse to commit, rather than fail the run at the very end."""
    relative = str(target.relative_to(workspace.resolve()))
    result = git(workspace, ["check-ignore", "-q", "--", relative], literal=False)
    if result.returncode == 0:
        raise ToolError(f"{relative} is ignored by .gitignore, so it could not be committed; "
                        "change the source file it comes from instead")
    if result.returncode != 1:  # 1 means "not ignored"; anything else is an error, so refuse
        raise ToolError(f"could not check whether {relative} is ignored: {result.stderr.strip()[:200]}")


def uses_crlf(target: Path) -> bool:
    """Whether every line of the file ends in \\r\\n, so an edit can keep it that way."""
    raw = target.read_bytes()
    return b"\r\n" in raw and raw.count(b"\r\n") == raw.count(b"\n")


def edit_file(workspace: Path, path: str, old_code: str, new_code: str) -> str:
    """Replace the one place `old_code` appears in an existing file with `new_code`.

    The checks are those of an anchored edit (workspace.resolve): old_code must identify exactly
    one place, a near-miss in indentation is tolerated and corrected, and the path is confined
    to the clone. Nothing is written unless every check passes.
    """
    strings(path=path, old_code=old_code, new_code=new_code)
    if not old_code.strip():
        raise ToolError("old_code is empty; copy the lines you are changing from read_file")
    if old_code == new_code:
        raise ToolError("new_code is the same as old_code, so nothing would change")
    if new_code.endswith("\n") and not old_code.endswith("\n"):
        # A trailing newline the model added to new_code alone would leave a stray blank line.
        new_code = new_code[:-1]
    target = safe_target(workspace, path)
    refuse_ignored(workspace, target)
    try:
        name, text = resolve(workspace, {"path": path, "find": old_code, "replace": new_code})
    except WorkspaceError as error:
        # resolve() words its reasons for its own find/replace reply format.
        raise ToolError(str(error).replace("the find text", "old_code").replace("the anchor", "old_code")) from error
    before = target.read_text(encoding="utf-8")
    if text == before:
        # old_code differed from the file only in whitespace, and new_code is that same text.
        raise ToolError(f"the edit would leave {name} unchanged; read the lines again and change what is needed")
    # Reading turns \r\n into \n; writing it back as \n would change every line of the file.
    target.write_text(text, encoding="utf-8", newline="\r\n" if uses_crlf(target) else "\n")
    # Counted from the file, not from the text sent: old_code and new_code carry context lines.
    changes = list(difflib.unified_diff(file_lines(before), file_lines(text), lineterm="", n=0))[2:]
    added = sum(1 for line in changes if line.startswith("+"))
    removed = sum(1 for line in changes if line.startswith("-"))
    return f"Edited {name} (+{added} −{removed} lines):\n{preview(before, text)}"


def create_file(workspace: Path, path: str, content: str) -> str:
    """Create a file that does not exist yet.

    An existing file is refused rather than overwritten: rewriting a whole file to change a few
    lines is where models drop imports and truncate code, so existing files go through edit_file.
    """
    strings(path=path, content=content)
    if "\\" in path:
        raise ToolError(f"{path} contains a backslash; write paths with forward slashes")
    target = safe_target(workspace, path)
    if target.exists():
        raise ToolError(f"{path} already exists; change it with edit_file instead")
    refuse_ignored(workspace, target)
    name, text = resolve(workspace, {"path": path, "content": content})
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return f"Created {name} ({text.count(chr(10))} lines)."


def plural(count: int, word: str, many: str = "") -> str:
    return f"{count} {word if count == 1 else many or word + 's'}"


# Exactly the note capped() appends, so a file or match that merely resembles it is counted as
# one, not read as a number.
CAP_NOTE = re.compile(r"… (\d+) more \w+ not shown; narrow the path or pattern\.")


def shown_and_hidden(result: str) -> int:
    """Count the lines a capped result listed, plus the ones its cap note says it left out."""
    lines = result.splitlines()
    if lines and (note := CAP_NOTE.fullmatch(lines[-1])):
        lines.pop()
        return len(lines) + int(note.group(1))
    return len(lines)


def parenthetical(line: str) -> str:
    """The text in a line's final brackets: "a(b).py (lines 1–3 of 9)" gives "lines 1–3 of 9"."""
    return line.rstrip(".").rstrip(")").rsplit(" (", 1)[1] if " (" in line else ""


def describe(name: str, arguments: object, result: str) -> str:
    """Describe a tool call and its outcome in one line a person watching the run can follow.

    Written after the call, so it says what happened — how many matches, which lines were read,
    how much an edit changed — and marks a failure with ✗ and its reason.
    """
    name = name if isinstance(name, str) else str(name)
    args = arguments if isinstance(arguments, dict) else {}
    path = str(args.get("path") or "")
    pattern = str(args.get("pattern", ""))
    action = {
        "list_files": f"listed {path or 'the repository'}",
        "search": f'searched "{pattern[:60]}"' + (f" in {path}" if path else ""),
        "read_file": f"read {path}",
        "edit_file": f"edited {path}",
        "create_file": f"created {path}",
    }.get(name, name)
    if result.startswith(("Error:", "Not run:")):
        reason = result.split(":", 1)[1].strip().splitlines()[0] if ":" in result else result
        return f"{action} ✗ {reason[:90]}"
    if name == "list_files":
        return f"{action} → " + ("no files" if result.startswith("No files") else plural(shown_and_hidden(result), "file"))
    if name == "search":
        return f"{action} → " + ("no matches" if result.startswith("No matches") else
                                 plural(shown_and_hidden(result), "match", "matches"))
    first = result.splitlines()[0] if result else ""
    if name == "read_file":
        return f"{action} (empty)" if first.endswith(" is empty.") else f"{action} ({parenthetical(first)})"
    if name in {"edit_file", "create_file"} and (detail := parenthetical(first.removesuffix(":"))):
        return f"{action} ({detail})"
    return action


# The tool definitions sent to the model, in the chat-completions format both providers accept.
TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "list_files",
        "description": "List the files in the repository, or under one directory of it.",
        "parameters": {"type": "object", "additionalProperties": False, "properties": {
            "path": {"type": "string", "description": "Directory relative to the repository root. Omit for all files."},
        }},
    }},
    {"type": "function", "function": {
        "name": "search",
        "description": "Search file contents with a regular expression. Returns matching lines as path:line: text.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["pattern"], "properties": {
            "pattern": {"type": "string", "description": "Extended regular expression, e.g. 'def load_theme|THEMES'."},
            "path": {"type": "string", "description": "Directory or file to search in. Omit for the whole repository."},
            "ignore_case": {"type": "boolean", "description": "Match regardless of case."},
        }},
    }},
    {"type": "function", "function": {
        "name": "read_file",
        "description": f"Read a file with line numbers, up to {READ_LINES} lines per call.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["path"], "properties": {
            "path": {"type": "string", "description": "File path relative to the repository root."},
            "start": {"type": "integer", "description": "First line to read, from 1."},
            "end": {"type": "integer", "description": "Last line to read."},
        }},
    }},
]

EDIT_TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "edit_file",
        "description": "Change an existing file: replace old_code, which must appear exactly once, with new_code.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["path", "old_code", "new_code"],
                       "properties": {
            "path": {"type": "string", "description": "File path relative to the repository root."},
            "old_code": {"type": "string", "description": "The exact lines being changed, copied from read_file "
                         "without line numbers, plus enough surrounding lines to appear only once."},
            "new_code": {"type": "string", "description": "The lines that replace old_code."},
        }},
    }},
    {"type": "function", "function": {
        "name": "create_file",
        "description": "Create a new file. Fails if the file already exists; use edit_file for existing files.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["path", "content"],
                       "properties": {
            "path": {"type": "string", "description": "File path relative to the repository root."},
            "content": {"type": "string", "description": "The complete content of the new file."},
        }},
    }},
]

HANDLERS: dict[str, Callable[..., str]] = {
    "list_files": list_files, "search": search, "read_file": read_file,
    "edit_file": edit_file, "create_file": create_file,
}


def run_tool(workspace: Path, name: str, arguments: object, allowed: Collection[str] | None = None) -> str:
    """Run one tool call and return its result, or the reason it failed, as text for the model.

    A failure is an answer, not a crash: the model reads why and tries again differently.
    `allowed` names the tools offered at this point, so a model that names an edit tool during
    planning cannot run it just because the handler exists.
    """
    names = [tool for tool in HANDLERS if allowed is None or tool in allowed]
    handler = HANDLERS.get(name) if name in names else None
    if handler is None:
        return f"Error: there is no tool named {name!r}. Available: {', '.join(names)}."
    if not isinstance(arguments, dict):
        return f"Error: the arguments to {name} must be a JSON object."
    try:
        return handler(workspace, **arguments)
    except TypeError as error:
        return f"Error: wrong arguments for {name}: {error}"
    except WorkspaceError as error:
        return f"Error: {error}"
    except (OSError, ValueError) as error:  # unreadable file, NUL byte in a pattern, and similar
        return f"Error: {name} failed: {error}"
