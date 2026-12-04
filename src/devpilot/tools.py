"""Tools the model uses to look around a cloned repository and, once a plan is approved, change it.

TOOLS only read; EDIT_TOOLS write, and are offered only after approval. Nothing runs through a
shell: git is invoked with a fixed argument list, the model's pattern is passed after -e and its
path after --, so neither can be read as an option. Every path goes through safe_target, so the
clone is the only thing visible — not the host, not .git, and not ~/.dev-pilot/.env. Results are
capped, because a tool result is sent back to the model whole and one broad search must not
crowd out everything else.
"""

from __future__ import annotations

import codecs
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
    strings(path=path)
    where = directory(workspace, path)
    result = git(workspace, ["ls-files", "--cached", "--others", "--exclude-standard", "--", where or "."])
    if result.returncode:
        raise ToolError(f"listing files failed: {result.stderr.strip()[:300]}")
    # The index still lists a tracked file deleted from disk until the deletion is committed.
    names = sorted(name for name in set(result.stdout.splitlines()) if (workspace / name).exists())
    return capped(names, "files") if names else f"No files under {path or 'the repository'}."


def search(workspace: Path, pattern: str, path: str = "", ignore_case: bool = False) -> str:
    """Find lines matching a regular expression, as `path:line: text`."""
    strings(pattern=pattern, path=path)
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
        reason = str(error).replace("the find text", "old_code").replace("the anchor", "old_code")
        kind = "ambiguous" if "times; it must match" in reason else "missing" if "does not appear" in reason else ""
        if kind and target.is_file():
            if hint := where_instead(target, old_code, kind):
                reason = reason.rstrip(".") + "." + hint
        raise ToolError(reason) from error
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


READ_SPAN = re.compile(r"\(lines (\d+)–(\d+) of (\d+)\)")


def read_span(result: str) -> tuple[range, int] | None:
    """The lines a read_file result showed and the file's length, or None for an error or empty file.

    Taken from the header, "a.py (lines 3–40 of 120)", which a repeated read's note quotes too.
    """
    match = READ_SPAN.search(result.split("\n", 1)[0])
    if match is None:
        return None
    first, last, total = (int(group) for group in match.groups())
    return range(first, last + 1), total


# edit_file's refusals when old_code does not identify one place in the file (workspace.resolve's
# wording, with "the find text"/"the anchor" turned into "old_code"). Only these show the model was
# trying to change text it could not find; "nothing would change" shows the opposite.
ANCHOR_MISSED = re.compile(r"^Error: old_code for .+ (does not appear in that file|matches \d+ times; it must match exactly once)")


def anchor_missed(result: str) -> bool:
    """Whether an edit_file result is a refusal because old_code was not found exactly once."""
    return bool(ANCHOR_MISSED.match(result))


MISS_LIMIT = 3  # edits in a row that miss their anchor in one file before it must be read again
CLOSEST_LINES = 12  # lines of the nearest match shown when old_code is not found
CLOSE_ENOUGH = 0.6  # similarity below which nothing in the file is offered as "closest"
SCAN_LINES = 5_000  # files longer than this are not scanned for a near match
COMPARE_WIDTH = 200  # characters of each line compared when looking for a near match
HINT_LIMIT = 4_000  # characters of file text one hint may show
NUMBERED = re.compile(r"^\s*\d+\t")


def line_of(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


SHOWN_STARTS = 10  # places listed for an old_code found more than once


def listed(numbers: list[int], total: int | None = None) -> str:
    """The first few line numbers, and how many more there are of `total` (default: all of them)."""
    total = len(numbers) if total is None else total
    shown = ", ".join(map(str, numbers[:SHOWN_STARTS]))
    return shown + (f" and {total - SHOWN_STARTS} more" if total > SHOWN_STARTS else "")


def where_instead(target: Path, old_code: str, kind: str) -> str:
    """Point a failed anchor at real text, so the next attempt is not another guess.

    "Copy it exactly" alone sent a model round fifteen times in a live run, until it gave up and
    added a new section instead. `kind` is "ambiguous" (old_code is in the file more than once)
    or "missing" (it is not). The work is bounded: an exact search, a whitespace-blind line
    search, and a fuzzy search for old_code's first and last lines only, never a comparison of
    every window of the file, which took minutes on long anchors.
    """
    try:
        text = target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""
    if kind == "ambiguous":
        # Counted the way the edit counts them (str.count: in the text, not overlapping), so two
        # on one line are two and "aa" in "aaaa" is two. Only the first few are located, with the
        # line counted on from the previous match: locating a million matches from the start of
        # the file each time took minutes.
        total = text.count(old_code) if old_code else 0
        if total < 2:
            return ""
        starts, line, previous, index = [], 1, 0, text.find(old_code)
        while index != -1 and len(starts) < SHOWN_STARTS:
            line += text.count("\n", previous, index)
            starts.append(line)
            previous, index = index, text.find(old_code, index + len(old_code))
        return (f" It appears {total} times, starting at lines {listed(starts, total)}; add a neighbouring line "
                "to old_code so it matches only one.")
    raw = old_code.strip("\n").split("\n")
    lines = text.removesuffix("\n").split("\n")
    if len(lines) > SCAN_LINES:
        return ""
    bare = [line.strip() for line in lines]
    # Only blamed on read_file's numbers when leaving them out would have matched: a data file
    # can hold "1<tab>alice" lines of its own.
    unnumbered = [NUMBERED.sub("", line, count=1) for line in raw]
    if unnumbered != raw and (("\n".join(unnumbered) in text) or places(bare, [line.strip() for line in unnumbered])):
        return " old_code includes read_file's line numbers; leave them out and copy only the text after the tab."
    want = [line.strip() for line in raw]
    # The text is there apart from spacing, more than once (once would have been accepted).
    if same := places(bare, want):
        return (f" Ignoring spacing it appears at lines {listed(same)}, more than once; copy it exactly from one "
                "place, with a neighbouring line so it matches only one.")
    found = nearest(bare, want)
    if found is None:
        return (f" Nothing in {target.name} is close to it: the text may not exist. Search for it, or read the file, "
                "rather than guessing again.")
    start, matched = found
    count = min(len(want), CLOSEST_LINES)
    start = max(start, matched - count + 1)  # a long anchor matched by its last line: keep that line in view
    hint = " The closest text in the file is " + shown(lines, start, count)
    block = "\n".join(lines[start:start + count])
    if block and text.count(block) > 1:
        # Copying lines that are in the file twice would fail again as "matches 2 times".
        hint += " These lines appear more than once in the file; include a neighbouring line so old_code matches one."
    return hint


def places(bare: list[str], want: list[str]) -> list[int]:
    """Line numbers where `want` starts, comparing lines without their spacing.

    Only lines equal to want's first line are tried, so a long old_code costs one pass, not one
    comparison of its whole length at every line of the file.
    """
    if not want:
        return []
    size, first = len(want), want[0]
    return [start + 1 for start, line in enumerate(bare[:len(bare) - size + 1])
            if line == first and bare[start:start + size] == want]


def nearest(bare: list[str], want: list[str]) -> tuple[int, int] | None:
    """Where old_code most likely starts and the line that matched, from its first or last
    non-blank line; None if nowhere is close."""
    keys = [(offset, line) for offset, line in enumerate(want) if line]
    if not keys:
        return None
    candidates = [line[:COMPARE_WIDTH] for line in bare]
    for offset, key in (keys[0], keys[-1]):
        if (index := closest_line(key[:COMPARE_WIDTH], candidates)) is not None:
            return max(0, index - offset), index
    return None


def closest_line(key: str, candidates: list[str]) -> int | None:
    """The index of the line most like `key`, if any reaches CLOSE_ENOUGH.

    difflib.get_close_matches is not used: its matcher treats characters frequent in a line of
    200 or more as junk, so a repetitive paragraph never matches itself with one word changed.
    The cheap upper bounds skip most lines before the full comparison.
    """
    matcher = difflib.SequenceMatcher(autojunk=False)
    matcher.set_seq2(key)
    best, score = None, CLOSE_ENOUGH
    for index, candidate in enumerate(candidates):
        matcher.set_seq1(candidate)
        if matcher.real_quick_ratio() >= score and matcher.quick_ratio() >= score and (ratio := matcher.ratio()) > score:
            best, score = index, ratio
            if ratio == 1.0:
                break
    return best


def shown(lines: list[str], start: int, count: int) -> str:
    """Lines numbered as read_file numbers them, whole, so they can be copied; cut short, said so."""
    out, used = [], 0
    for number in range(start + 1, min(len(lines), start + count) + 1):
        line = lines[number - 1]
        if used + len(line) > HINT_LIMIT:
            out.append(f"… line {number} is too long to show here; read_file it to copy it whole.")
            break
        out.append(f"{number}\t{line}")
        used += len(line)
    last = start + len([line for line in out if not line.startswith("…")])
    if last == start:  # not even the first line fits
        return f"at line {start + 1}, which is too long to show here; read_file it to copy it whole."
    return (f"lines {start + 1}–{last}:\n" + "\n".join(out) +
            "\nCopy old_code from these lines, without the line numbers and the tab after them.")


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


def relative(workspace: Path, path: object) -> str | None:
    """The repository-relative form of a path the model gave, or None if it is unsafe."""
    try:
        return safe_target(workspace, path).relative_to(workspace.resolve()).as_posix()
    except (WorkspaceError, ValueError):
        return None


def siblings(workspace: Path, path: str) -> list[str]:
    """Files of the same kind beside `path` (same folder, same extension), as relative paths.

    A new file is far more often wrong in format than in content: a theme written as `key = value`
    where every other theme uses `$name: value;`. Its siblings are the format to copy.
    """
    try:
        target = safe_target(workspace, path)
    except WorkspaceError:
        return []
    if not target.suffix or not target.parent.is_dir():
        return []
    root = workspace.resolve()
    try:
        found = [entry for entry in target.parent.iterdir()
                 if entry != target and not entry.name.startswith(".") and not entry.is_symlink()
                 and entry.suffix.lower() == target.suffix.lower() and entry.is_file()]
    except OSError:
        return []
    return sorted(entry.relative_to(root).as_posix() for entry in found)


def unread_example(workspace: Path, path: str, read: Collection[str]) -> str | None:
    """A sibling the model should read before creating `path`, or None if it has read one already.

    Enforced rather than asked for: a prompt saying "read a file of the same kind first" was
    skipped in a live run, and the new theme came out in a format the app cannot load.
    """
    # Only files read_file can show: a sibling it refuses (latin-1, binary) would otherwise
    # block the new file for the whole run, since a failed read never counts as reading it.
    found = [sibling for sibling in siblings(workspace, path) if is_text(workspace / sibling)]
    if not found or any(sibling.lower() in {name.lower() for name in read} for sibling in found):
        return None
    return found[0]


def is_text(target: Path, sample: int = 8_192) -> bool:
    """Whether a file decodes as UTF-8, judged on its start; a character cut at the end is fine."""
    try:
        with target.open("rb") as handle:
            data = handle.read(sample)
        codecs.getincrementaldecoder("utf-8")().decode(data, final=False)
    except (OSError, UnicodeDecodeError):
        return False
    return True


def plural(count: int, word: str, many: str = "") -> str:
    return f"{count} {word if count == 1 else many or word + 's'}"


# Exactly the note capped() appends, so a file or match that merely resembles it is counted as
# one, not read as a number.
ALREADY_READ = "Already read at step"
REREAD = (ALREADY_READ + " {step}: {header}. Nothing in those lines has changed, and that text is still above "
          "in this conversation. Use it, read a different range, or move on.")
# From the second repeat read in a conversation on. Live planning runs re-read one 45-line file four to six
# times after the note above, each a turn that resent the whole conversation, until the tool calls
# ran out. Starts like REREAD, so the progress line reads the same.
REREAD_AGAIN = (ALREADY_READ + " {step}: {header}. That is {count} repeat reads of files you already have, and "
                "nothing in {path} has changed: that text is still above. Do not read it again. Act on what you "
                "know: read a file you have not seen yet, or call {finish} if you have enough.")
REREAD_FIRST = ("Error: {count} edits to {path} in a row could not find their old_code. Read the part of {path} "
                "you are changing with read_file before editing it again; do not add new text elsewhere instead.")
# In a live run the plan said "add a test to tests/test_app_ui.py"; the model made a new test file
# instead, was sent back to the planned one, and added the same test there too.
NOT_PLANNED = ("Error: the approved plan does not create {path}. New files: {allowed}. Put this change in "
               "the file the plan names for it, with edit_file.")

CREATE_FIRST = ("Error: before creating {path}, read {example}, an existing {suffix} file in the same folder, "
                "and write the new file in exactly its format: the same syntax, structure and naming.")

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
    if result.startswith(ALREADY_READ):
        return f"{action} again — {result.split(':', 1)[0].lower()}"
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
