"""Reading a change: which lines a diff adds and removes, and whether they change any behaviour.

Shared by the implementer, which refuses an edit that only adds comments, and by the evaluations,
which report one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .workspace import command

# Line comments by file extension; a changed line that is one of these is not behaviour.
COMMENTS = {
    **dict.fromkeys(["py", "sh", "toml", "yaml", "yml", "rb", "cfg", "ini"], ("#",)),
    # Not "*": the middle lines of a /* */ block start with it, but so does `*count = 0;` in C.
    **dict.fromkeys(["js", "ts", "jsx", "tsx", "go", "rs", "java", "c", "h", "cpp", "css", "tcss", "scss"],
                    ("//", "/*")),
    **dict.fromkeys(["md", "html", "xml"], ("<!--",)),
}


@dataclass
class FileChange:
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    new: bool = False


def hunk_lines(patch: str) -> tuple[list[str], list[str]]:
    """The added and removed lines of a one-file diff."""
    added: list[str] = []
    removed: list[str] = []
    body = False
    for line in patch.splitlines():
        if line.startswith("@@"):
            body = True  # every +/- line from here is content, even a removed "-- comment"
        elif body and line.startswith("+"):
            added.append(line[1:])
        elif body and line.startswith("-"):
            removed.append(line[1:])
    return added, removed


def is_comment(path: str, line: str) -> bool:
    markers = COMMENTS.get(path.rsplit(".", 1)[-1].lower(), ())
    return bool(markers) and line.strip().startswith(markers)


def code_part(path: str, line: str) -> str:
    """A line without a trailing comment: `x = 1  # note` gives `x = 1`.

    A marker counts only outside quotes and after a space, so `label = "Item #1"` and
    `url = "https://x"` keep their text and an edit to it is not mistaken for a comment change.
    """
    markers = [marker for marker in COMMENTS.get(path.rsplit(".", 1)[-1].lower(), ()) if marker in {"#", "//"}]
    if not markers:
        return line.rstrip()
    quote, escaped = "", False
    for index, character in enumerate(line):
        if escaped:
            escaped = False
        elif character == "\\" and quote:
            escaped = True
        elif quote:
            quote = "" if character == quote else quote
        elif character in "'\"`":
            quote = character
        elif index and line[index - 1].isspace() and any(line.startswith(marker, index) for marker in markers):
            return line[:index].rstrip()
    return line.rstrip()  # leading spaces kept, as in filler()


def filler(path: str, change: FileChange) -> str | None:
    """Why an edit to an existing file changes no behaviour, or None if it does something.

    Compared as code with comments taken out, so all of these count: a comment line added (or a
    comment appended to a real line, PR #12), and lines whose order changed (PR #14).
    """
    if change.new:
        return None
    # Leading spaces kept: moving `print(total)` out of a loop, or a key into a YAML block, is a
    # real change that only shows in the indentation.
    added = sorted(line.rstrip() for line in change.added if line.strip())
    removed = sorted(line.rstrip() for line in change.removed if line.strip())
    if not added and not removed:
        return None
    code_added = sorted(code for line in added if not is_comment(path, line) and (code := code_part(path, line)))
    code_removed = sorted(code for line in removed if not is_comment(path, line) and (code := code_part(path, line)))
    if code_added != code_removed:
        return None  # the code itself changed
    if added == removed:
        return "the same lines, reordered"
    if not code_added:
        return "only comments changed"
    reordered = [code_part(path, line) for line in change.added if line.strip() and not is_comment(path, line)] != \
                [code_part(path, line) for line in change.removed if line.strip() and not is_comment(path, line)]
    return "the same lines, reordered, plus comments" if reordered else "only comments changed"


def file_change(workspace: Path, path: str) -> FileChange:
    """The lines a tracked file gained and lost against the commit the run started from."""
    patch = command(["git", "diff", "--no-color", "--no-ext-diff", "--no-renames", "-U0", "HEAD", "--", path], workspace)
    added, removed = hunk_lines(patch)
    return FileChange(added=added, removed=removed)
