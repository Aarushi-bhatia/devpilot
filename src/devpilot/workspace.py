from __future__ import annotations

import base64
import os
import re
import subprocess
from pathlib import Path

from . import sandbox


class WorkspaceError(RuntimeError):
    pass


# The sandboxed suite runs on a copy of the clone (sandbox.copy_tree), so nothing it writes
# reaches the files host git reads. As a second line of defence, every git on the host also
# switches off what would execute code planted in a work tree: hooks, a filesystem monitor, and
# the check of nested repositories, whose own .git/config can define filters git would run.
# core.quotePath=false makes git print paths as they are: quoted, "caf\303\251.py" is a name
# neither the model nor read_file can use.
HOST_GIT = ["git", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", "-c", "diff.ignoreSubmodules=all",
            "-c", "core.quotePath=false"]
# Paths DevPilot hands git are file names, never patterns: a file called "*.py" or "[ab].py"
# must not match others, in a search or in what gets committed.
GIT_ENV = {"GIT_LITERAL_PATHSPECS": "1"}


def host_git(arguments: list[str]) -> list[str]:
    """Return a git argument list with the host-safety settings inserted after "git"."""
    return [*HOST_GIT, *arguments[1:]] if arguments[:1] == ["git"] else arguments


def command(arguments: list[str], cwd: Path, timeout: int = 120, extra_env: dict[str, str] | None = None) -> str:
    arguments = host_git(arguments)
    try:
        result = subprocess.run(
            arguments, cwd=cwd, text=True, capture_output=True, timeout=timeout, check=False,
            env={**os.environ, **GIT_ENV, **(extra_env or {})},
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise WorkspaceError(f"Could not run {' '.join(arguments)}: {error}") from error
    output = (result.stdout + result.stderr).strip()
    if result.returncode:
        raise WorkspaceError(f"{' '.join(arguments)} failed ({result.returncode}):\n{output[-6000:]}")
    return output


def github_auth(token: str) -> dict[str, str]:
    """Pass the PAT to Git without putting it in a URL, command, or remote config."""
    encoded = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    return {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
        "GIT_CONFIG_VALUE_0": f"Authorization: Basic {encoded}",
    }


def clone(url: str, destination: Path, github_token: str) -> None:
    if destination.exists():
        raise WorkspaceError(f"Workspace already exists: {destination}")
    command(["git", "clone", "--depth", "1", url, str(destination)], destination.parent, extra_env=github_auth(github_token))


def check_out(workspace: Path, commit: str, github_token: str) -> None:
    """Put a shallow clone at one commit, fetching it by id first, since a depth-1 clone holds only the tip."""
    command(["git", "fetch", "--quiet", "--depth", "1", "origin", commit], workspace, extra_env=github_auth(github_token))
    command(["git", "checkout", "--quiet", "--detach", commit], workspace)


def default_branch(workspace: Path) -> str:
    return command(["git", "symbolic-ref", "--short", "refs/remotes/origin/HEAD"], workspace).removeprefix("origin/")


def repository_snapshot(workspace: Path) -> str:
    names = command(["git", "ls-files"], workspace).splitlines()[:180]
    snippets: list[str] = []
    for name in names:
        path = workspace / name
        if path.stat().st_size > 12_000 or path.suffix in {".lock", ".png", ".jpg", ".gif", ".pdf"}:
            continue
        if name.lower().startswith(("readme", "contributing")) or name in {"pyproject.toml", "package.json", "go.mod", "cargo.toml"}:
            snippets.append(f"--- {name} ---\n{path.read_text(encoding='utf-8', errors='replace')[:6000]}")
    return "Files:\n" + "\n".join(names) + "\n\nKey files:\n" + "\n\n".join(snippets)


SOURCE_SUFFIXES = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".rb", ".php", ".java", ".cs",
    ".c", ".h", ".cpp", ".sh", ".json", ".toml", ".yaml", ".yml", ".md", ".txt", ".cfg",
    ".css", ".scss", ".tcss", ".html", ".vue", ".svelte", ".sql", ".kt", ".swift", ".ini",
}

# Words too common in issue prose to say anything about which files are relevant.
STOPWORDS = frozenset("""a an and the to of in on for with add adds added new create creates
should must make it its is are be this that as at by or if not from use using support when
please file files code change changes update updates existing same like also can will""".split())


def keywords(text: str) -> set[str]:
    """Reduce issue prose to the terms worth matching filenames and contents against."""
    words = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text.lower())
    return {word for word in words if word not in STOPWORDS}


def relevance(name: str, text: str, terms: set[str], issue_text: str) -> int:
    """Score a file against the issue. Higher sorts earlier and so survives the budget.

    An issue naming a path is an explicit instruction and outranks everything. Otherwise a
    term in the path matters far more than the same term in the body, because a file called
    themes/nord.tcss is about themes while a file merely mentioning the word usually is not.

    Body matches count occurrences rather than mere presence: the module that registers every
    theme names them a dozen times, while a README mentions them once, and treating those as
    equal drops the file the change actually has to edit. The per-term cap stops one repeated
    word from crowding out a file that matches several.
    """
    if name in issue_text or Path(name).name in issue_text:
        return 1_000
    lowered, body = name.lower(), text.lower()
    path_score = 10 * sum(1 for term in terms if term in lowered)
    return path_score + sum(min(body.count(term), 8) for term in terms)


def relevant_paths(workspace: Path, issue_text: str, limit: int = 8, per_file: int = 50_000,
                   max_files: int = 3_000, max_size: int = 1_000_000) -> list[str]:
    """Return the tracked files most related to the issue, best first, as a starting hint.

    The model explores for itself; this only saves it the first few searches. Ranking is by
    keyword relevance (see relevance), so "add a Solarized Dark theme" puts the theme directory
    and the module that registers themes first without the issue naming a single path.

    Bounded, because it runs before every plan: at most `max_files` files, only the first
    `per_file` characters of each, files over `max_size` bytes (usually data) skipped, and
    symlinks skipped so nothing outside the clone is read.
    """
    terms = keywords(issue_text)
    ranked = []
    for name in command(["git", "ls-files"], workspace).splitlines()[:max_files]:
        path = workspace / name
        if path.suffix.lower() not in SOURCE_SUFFIXES or path.is_symlink() or not path.is_file():
            continue
        try:
            if path.stat().st_size > max_size:
                continue
            with open(path, encoding="utf-8") as handle:
                text = handle.read(per_file)
        except (OSError, UnicodeDecodeError):
            continue
        score = relevance(name, text, terms, issue_text)
        if score > 0:
            ranked.append((-score, name))
    return [name for _, name in sorted(ranked)[:limit]]


def safe_target(workspace: Path, path_value: object) -> Path:
    """Resolve a generated path, refusing anything that escapes the clone or touches .git."""
    if not isinstance(path_value, str) or not path_value:
        raise WorkspaceError("Generated changes must carry a relative path.")
    root = workspace.resolve()
    try:
        target = (workspace / path_value).resolve()
    except (OSError, ValueError) as error:  # a NUL byte, or a name the filesystem refuses
        raise WorkspaceError(f"Unsafe generated path rejected: {path_value!r}") from error
    # Compared without case: macOS filesystems ignore it, so .GIT opens the real .git.
    if root not in target.parents or ".git" in (part.lower() for part in target.relative_to(root).parts):
        raise WorkspaceError(f"Unsafe generated path rejected: {path_value}")
    return target


def loose_span(original: str, find: str) -> tuple[int, int] | None:
    """Locate an anchor by whole lines, ignoring whitespace at the ends of each line.

    Models copying an anchor routinely get indentation or trailing spaces slightly wrong, and
    an exact-match-only rule turns that into a rejected reply. Worse, it rewards a reply that
    simply leaves the file out. Still only one matching block is accepted, so a loose anchor
    can never apply in the wrong place.
    """
    want = [line.strip() for line in find.strip("\n").splitlines()]
    if not any(want):
        return None
    lines = original.splitlines(keepends=True)
    bare = [line.strip() for line in lines]
    size = len(want)
    hits = [index for index in range(len(lines) - size + 1) if bare[index:index + size] == want]
    if len(hits) != 1:
        return None
    start = sum(map(len, lines[:hits[0]]))
    return start, start + sum(map(len, lines[hits[0]:hits[0] + size]))


def leading(text: str) -> str:
    """Return the indentation of the first non-blank line."""
    for line in text.splitlines():
        if line.strip():
            return line[: len(line) - len(line.lstrip())]
    return ""


def shift(text: str, columns: int) -> str:
    """Indent every non-blank line by `columns`, or dedent by as much when negative."""
    if columns == 0:
        return text
    shifted = []
    for line in text.splitlines(keepends=True):
        if line.strip() and columns > 0:
            line = " " * columns + line
        elif line.strip():
            line = line[min(-columns, len(line) - len(line.lstrip(" "))):]
        shifted.append(line)
    return "".join(shifted)


def reindent(replace: str, find: str, block: str) -> str:
    """Bring the replacement to the depth of the block it replaces — but only when it carries
    the same indentation error as the anchor.

    A model that mis-indents its anchor often indents its replacement correctly. Shifting
    unconditionally then pushes correct text too far, re-indenting every line of the block:
    a working change with a diff full of noise, which is exactly what happened on a real run.
    So the replacement moves only if it sits at the anchor's wrong depth rather than the
    file's; if it already matches the file, or matches neither, it is left as written.
    """
    want, got = leading(block), leading(replace)
    if got != want and got == leading(find):
        replace = shift(replace, len(want) - len(got))
    if block.endswith("\n") and not replace.endswith("\n"):
        replace += "\n"
    return replace


def resolve(workspace: Path, change: dict) -> tuple[str, str]:
    """Return the path and final text for one change, without writing anything.

    Used by the edit tools (tools.edit_file, tools.create_file). A change is either a new file
    ("content") or an anchored edit ("find"/"replace"). Edits exist because reproducing a large
    file verbatim to alter two lines is the least reliable thing a model does: it drops imports,
    reflows code, and silently truncates. An edit carries only the fragment it changes, so the rest
    of the file cannot be damaged. The anchor must identify exactly one place, so a stale or
    invented anchor is refused rather than applied in the wrong place.

    Error messages go back to the model as the tool's result, so it can correct the call.
    """
    target = safe_target(workspace, change.get("path"))
    name = str(change["path"])
    content, find = change.get("content"), change.get("find")
    if isinstance(find, str):
        if not target.is_file():
            raise WorkspaceError(f"{name} does not exist, so it cannot be edited; create it with content instead")
        replace = change.get("replace")
        if not isinstance(replace, str):
            raise WorkspaceError(f"the edit to {name} has no replace text")
        original = target.read_text(encoding="utf-8")
        occurrences = original.count(find)
        if occurrences > 1:
            raise WorkspaceError(f"the anchor for {name} matches {occurrences} times; it must match exactly once")
        if occurrences == 1:
            start = original.index(find)
            line_start = original.rfind("\n", 0, start) + 1
            if "\n" in find and original[line_start:start] and not original[line_start:start].strip():
                # The anchor matched partway into a line's indentation: the model indented it
                # shallower than the file does. A plain replace would put the first line right
                # by accident and every added line short of it, so widen to whole lines and
                # shift the replacement to the file's depth.
                end = start + len(find)
                return name, original[:line_start] + reindent(replace, find, original[line_start:end]) + original[end:]
            return name, original.replace(find, replace)
        span = loose_span(original, find)
        if span is None:
            raise WorkspaceError(
                f"the find text for {name} does not appear in that file; copy it exactly from the contents shown"
            )
        start, end = span
        return name, original[:start] + reindent(replace, find, original[start:end]) + original[end:]
    if not isinstance(content, str):
        raise WorkspaceError(f"the change to {name} has neither content nor an edit")
    if len(content.encode()) > 100_000:
        raise WorkspaceError(f"the content for {name} exceeds 100 KB")
    if target.exists():
        # Rewriting a whole file to change a few lines is where models drop imports and truncate
        # code, so an existing file is only ever changed by an anchored edit.
        raise WorkspaceError(f"{name} already exists; change it with an edit instead")
    # Models routinely drop the final newline, which every diff then flags on the new file.
    if content and not content.endswith("\n"):
        content += "\n"
    return name, content


def create_branch(workspace: Path, branch: str) -> None:
    command(["git", "checkout", "-b", branch], workspace)


def diff(workspace: Path, paths: list[str], limit: int = 30_000) -> str:
    """Return the unified diff of the generated paths, including files not yet tracked."""
    command(["git", "add", "--intent-to-add", "--"] + paths, workspace)
    return command(["git", "diff", "--"] + paths, workspace)[:limit]


def changed_files(workspace: Path, paths: list[str] | None = None) -> str:
    """Report modified and newly added files; plain diff --stat omits untracked additions.

    Scoped to the generated paths when given, so dependencies installed during verification
    do not drown the review line in noise. One line, "a.py (modified), b.tcss (new)", because
    it is shown in the progress display, where raw status codes read as noise.
    """
    # -z: names arrive unquoted, so "new theme.tcss" is not shown as "\"new theme.tcss\"".
    status = command(["git", "status", "--porcelain", "-z", "--untracked-files=all", "--"] + (paths or ["."]), workspace)
    if len(status) > 2 and status[2] != " ":
        status = " " + status  # command() strips output, eating the space of a first " M a.py"
    entries, described = iter(status.split("\0")), []
    for entry in entries:
        if len(entry) < 4:
            continue
        code, name = entry[:2], entry[3:]
        if "R" in code or "C" in code:
            next(entries, None)  # the source path of a rename or copy comes as its own field
        kind = ("new" if "?" in code or "A" in code or "C" in code else "deleted" if "D" in code
                else "renamed" if "R" in code else "modified")
        described.append(f"{name} ({kind})")
    return ", ".join(described) or "No changes"


SKIPPED = "Verification skipped: {}. This draft PR carries no test signal; review the diff manually."


def verify(workspace: Path, cache_key: str | None = None) -> str:
    """Run the repository's own tests in a container; never model-provided shell text.

    The tests are the repository's code, so they only ever run in the sandbox. Without a usable
    container runtime they are skipped, never run on the host, where they would have the user's
    environment, files and credentials.

    A missing runtime is an environment gap, not a defect in the generated change, so it is
    reported as a skip instead of a failure that would trigger a pointless debug pass.
    """
    command(["git", "diff", "--check"], workspace)
    if sandbox.available():
        try:
            return sandbox.verify(workspace, os.getuid(), os.getgid(), cache_key)
        except sandbox.SandboxUnavailable as error:
            # The change was never executed, so this is a skip, not a failing suite.
            return SKIPPED.format(f"sandboxed verification did not run — {error}")
    if sandbox.installed():
        return SKIPPED.format("Docker is installed but its daemon is not responding")
    return SKIPPED.format("Docker is not installed, and the tests never run outside a container")


def commit_and_push(workspace: Path, branch: str, message: str, github_token: str, paths: list[str]) -> None:
    """Commit only the paths DevPilot generated.

    Verification installs the repository's dependencies into the clone, so `git add --all`
    would sweep node_modules, __pycache__ and build output into the pull request whenever the
    target repository does not happen to ignore them. Staging the generated paths explicitly
    keeps the diff to what was actually authored, whatever the suite left behind.
    """
    command(["git", "add", "--"] + paths, workspace)
    command(["git", "commit", "-m", message], workspace)
    command(["git", "push", "-u", "origin", branch], workspace, extra_env=github_auth(github_token))
