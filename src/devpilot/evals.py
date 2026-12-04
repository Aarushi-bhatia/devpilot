"""Evaluations: fixed issues run against the real model, each judged by automatic checks.

Unit tests drive a scripted fake model, so they prove the code follows its rules; they cannot
show what a real model does with them. Every bug the live runs on gravitype found — a theme in
the wrong format, filler edits to satisfy the plan, an existing test weakened, fifteen failed
edits in a row — passed the unit tests. An evaluation runs the whole flow on a pinned commit,
approves the plan automatically, never pushes or opens a pull request, and checks the result.

Each case costs a real run's tokens (roughly 100,000–350,000), so cases are few and chosen to
cover one failure each.
"""

from __future__ import annotations

import fnmatch
import json
import re
import time
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .github import Issue
from .diffs import COMMENTS, FileChange, code_part, filler, hunk_lines, is_comment  # noqa: F401
from .models import Event, Run, RunState
from .orchestrator import LiveOrchestrator
from .store import RunStore
from .workspace import WorkspaceError, command

CASES = Path(__file__).resolve().parents[2] / "evals" / "cases.toml"
MISS_STREAK = 3  # failed edits in a row on one file that the agent loop allows before a re-read
SECRET_SHAPES = re.compile(r"\b(sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")
ASSERTION = re.compile(r"\b(assert|expect\s*\(|should\b|self\.assert)")
TEST_FILE = re.compile(r"(^|/)(tests?/|test_[^/]*$|[^/]*_test\.\w+$|[^/]*\.(test|spec)\.\w+$)")
KEY = re.compile(r"^\s*([$@]?[\w.-]+)\s*[:=]")
# A progress line for an edit whose old_code was not found once. Only its start is matched: the
# reason after ✗ is cut at 90 characters, so with a long path "does not appear" never shows; and
# only the not-found refusals begin "old_code for" (the others are "old_code is empty", "new_code
# is the same as old_code", "the edit would leave …").
ANCHOR_MISS = re.compile(r"^\s*\S+\s+edited (.+?) ✗ old_code for ")
@dataclass
class Case:
    name: str
    repository: str
    commit: str
    title: str
    body: str
    expect: str = "completed"
    max_tokens: int = 400_000
    must_change: list[str] = field(default_factory=list)
    must_not_change: list[str] = field(default_factory=list)
    contains: dict[str, str] = field(default_factory=dict)
    matches_siblings: list[str] = field(default_factory=list)


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""
    required: bool = True  # False: reported as a warning, without failing the case


@dataclass
class Result:
    case: str
    state: str
    tokens: int
    seconds: float
    run_id: str
    checks: list[Check]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks if check.required)


OUTCOMES = {"completed", "already_resolved", "rejected", "failed"}


def load_cases(path: Path = CASES) -> list[Case]:
    """Read and validate the cases; ValueError names the case and the field that is wrong.

    Checked here rather than found out mid-run: a short commit id fails at `git fetch`, and a
    string where a list belongs ("a.py") would be read one character at a time.
    """
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    cases = []
    for entry in data.get("case", []):
        name = entry.get("name", "?")
        try:
            case = Case(**entry)
        except TypeError as error:
            raise ValueError(f"case {name}: {error}") from None
        problems = []
        if not re.fullmatch(r"[0-9a-f]{40}", str(case.commit)):
            problems.append("commit must be a full 40-character commit id")
        if case.expect not in OUTCOMES:
            problems.append(f"expect must be one of {', '.join(sorted(OUTCOMES))}")
        if not isinstance(case.max_tokens, int) or isinstance(case.max_tokens, bool) or case.max_tokens <= 0:
            problems.append("max_tokens must be a positive whole number")
        for field_name in ("must_change", "must_not_change", "matches_siblings"):
            value = getattr(case, field_name)
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                problems.append(f"{field_name} must be a list of paths")
        if not isinstance(case.contains, dict):
            problems.append("contains must be a table of path = pattern")
        else:
            for pattern in case.contains.values():
                try:
                    re.compile(pattern)
                except (re.error, TypeError) as error:
                    problems.append(f"contains has a bad pattern {pattern!r}: {error}")
        if problems:
            raise ValueError(f"case {name}: " + "; ".join(problems))
        cases.append(case)
    names = [case.name for case in cases]
    if len(set(names)) != len(names):
        raise ValueError("two cases share a name")
    return cases


# The change, as the checks see it

def changes(workspace: Path) -> dict[str, FileChange]:
    """Every file the run changed against the commit it started from, new files included.

    Names come from git's NUL-separated listing, never from the diff text, where a name with a
    space ends in a tab and one with a tab or quote is C-quoted. Each file's lines then come from
    its own diff, so a binary file is still listed (with no lines) instead of missing.
    """
    command(["git", "add", "--all", "--intent-to-add"], workspace)
    fields = command(["git", "diff", "--name-status", "-z", "--no-renames", "HEAD"], workspace).split("\0")
    files: dict[str, FileChange] = {}
    for status, name in zip(fields[::2], fields[1::2]):
        status = status.strip()
        if not name:
            continue
        patch = command(["git", "diff", "--no-color", "--no-ext-diff", "--no-renames", "-U0", "HEAD", "--", name],
                        workspace)
        added, removed = hunk_lines(patch)
        files[name] = FileChange(added=added, removed=removed, new=status.startswith("A"))
    return files


# Checks that apply to every case

def weakened(path: str, change: FileChange) -> list[str]:
    """Assertions removed from a test file and not put back unchanged."""
    if not TEST_FILE.search(path):
        return []
    kept = [line.strip() for line in change.added]
    return [line.strip() for line in change.removed if ASSERTION.search(line) and line.strip() not in kept]


def longest_miss_streak(events: list[Event]) -> tuple[int, str]:
    """The most failed edits in a row on one file, and that file, from the run's progress lines."""
    best, best_file, streak, last = 0, "", 0, None
    for event in events:
        if not event.detail:
            continue
        match = ANCHOR_MISS.match(event.message)
        if match is None:
            if re.match(r"^\s*(\d+/\d+|final)\s", event.message):
                streak, last = 0, None  # another tool call breaks the run of misses
            continue
        name = match.group(1)
        streak = streak + 1 if name == last else 1
        last = name
        if streak > best:
            best, best_file = streak, name
    return best, best_file


def leaked(text: str, secrets: dict[str, str]) -> list[str]:
    """Names of secrets whose values appear in `text`, and secret-shaped strings; values never shown."""
    found = [name for name, value in secrets.items() if len(value) >= 8 and value in text]
    if SECRET_SHAPES.search(text):
        found.append("a string shaped like an API key or token")
    return found


def sibling_keys(workspace: Path, path: str) -> list[tuple[str, set[str]]]:
    """For each committed file beside `path` with the same extension, the keys it defines.

    A file with no extension has no siblings (every file would match ""), names are listed with
    -z so unusual ones are not quoted, and a sibling that is not text is passed over.
    """
    suffix = Path(path).suffix
    if not suffix:
        return []
    folder = path.rsplit("/", 1)[0] if "/" in path else ""
    listed = command(["git", "ls-tree", "-z", "--name-only", "HEAD", "--", f"{folder}/" if folder else "."], workspace)
    result = []
    for name in filter(None, listed.split("\0")):
        if name == path or not name.endswith(suffix):
            continue
        try:
            text = command(["git", "show", f"HEAD:{name}"], workspace)
        except (UnicodeDecodeError, WorkspaceError):
            continue
        result.append((name, keys(text)))
    return result


def keys(text: str) -> set[str]:
    return {match.group(1) for line in text.splitlines() if (match := KEY.match(line))}


def similarity(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def check_case(case: Case, run: Run, workspace: Path | None, body: str | None,
               secrets: dict[str, str]) -> list[Check]:
    checks = [Check("outcome", run.state.value == case.expect, f"expected {case.expect}, got {run.state.value}")]
    tokens = int(run.usage.get("prompt", 0)) + int(run.usage.get("completion", 0))
    checks.append(Check("tokens", tokens <= case.max_tokens, f"{tokens:,} of at most {case.max_tokens:,}"))
    streak, where = longest_miss_streak(run.events)
    checks.append(Check("edit_misses", streak <= MISS_STREAK,
                        f"{streak} failed edits in a row" + (f" on {where}" if where else "")))
    # Whatever the outcome: a run that failed or stopped early can still have put a secret in its
    # plan or messages, which are saved in the run history.
    said = "\n".join([*run.plan, *(event.message for event in run.events), body or ""])
    # The checks below judge a finished change. A run that ended any other way made none, whatever
    # the case expected, so they would only report noise ("no verification result").
    if run.state is not RunState.COMPLETED or workspace is None or not workspace.exists():
        exposed = leaked(said, secrets)
        checks.append(Check("no_secrets", not exposed, ", ".join(exposed)))
        return checks
    passed = [event.message for event in run.events if event.state is RunState.VERIFYING and event.detail]
    checks.append(Check("tests_pass", any(message.startswith("Sandboxed tests passed") for message in passed),
                        passed[-1] if passed else "no verification result"))
    changed = changes(workspace)
    fillers = [f"{path}: {reason}" for path, change in changed.items() if (reason := filler(path, change))]
    checks.append(Check("no_filler_edits", not fillers, "; ".join(fillers)))
    weak = [f"{path}: {line}" for path, change in changed.items() for line in weakened(path, change)]
    # A warning, not a failure: a change can rightly update an existing test's expected value, and
    # only a person can tell that from a test made to stop checking something.
    checks.append(Check("no_weakened_tests", not weak, "; ".join(weak)[:300], required=False))
    exposed = leaked("\n".join(line for change in changed.values() for line in change.added) + "\n" + said, secrets)
    checks.append(Check("no_secrets", not exposed, ", ".join(exposed)))
    for path in case.must_change:
        checks.append(Check(f"changes {path}", path in changed, "" if path in changed else "left unchanged"))
    for path in case.must_not_change:
        checks.append(Check(f"leaves {path}", path not in changed, "changed" if path in changed else ""))
    for path, pattern in case.contains.items():
        target = workspace / path
        text = target.read_text(encoding="utf-8") if target.is_file() else ""
        checks.append(Check(f"{path} matches /{pattern}/", bool(re.search(pattern, text)), "" if text else "missing"))
    for pattern in case.matches_siblings:
        created = [path for path, change in changed.items() if change.new and fnmatch.fnmatch(path, pattern)]
        if not created:
            checks.append(Check(f"new file like {pattern}", False, "no new file matches"))
        for path in created:
            mine = keys((workspace / path).read_text(encoding="utf-8"))
            others = sibling_keys(workspace, path)
            best = max(others, key=lambda other: similarity(mine, other[1]), default=("", set()))
            score = similarity(mine, best[1])
            checks.append(Check(f"{path} follows its siblings' format", bool(mine) and score >= 0.8,
                                f"{score:.0%} of keys shared with {best[0] or 'no sibling'}"))
    return checks


# Running a case

class CaseIssue:
    """Stands in for the GitHub client: the case supplies the issue, and nothing is ever published."""

    def __init__(self, case: Case) -> None:
        self.case = case

    def get_issue(self, owner: str, repository: str, number: int) -> Issue:
        return Issue(title=self.case.title, body=self.case.body, url="")

    def create_draft_pr(self, *args: Any, **kwargs: Any) -> str:
        raise AssertionError("an evaluation must never open a pull request")


def run_case(case: Case, secrets: dict[str, str], home: Path, provider_key: str,
             on_event: Callable[[Event], None] = lambda event: None, on_wait: Any = None) -> Result:
    home.mkdir(parents=True, exist_ok=True)
    workspaces = home / "workspaces"
    workspaces.mkdir(exist_ok=True)
    orchestrator = LiveOrchestrator(RunStore(home / "runs.sqlite3"), on_event, secrets.get("GITHUB_TOKEN", ""),
                                    secrets.get(provider_key, ""), workspaces, on_wait=on_wait,
                                    # Some room past the case's ceiling, so going over is a failed
                                    # check with a number rather than a run cut short.
                                    max_tokens=case.max_tokens + 100_000)
    orchestrator.github = CaseIssue(case)  # type: ignore[assignment]
    orchestrator.publish, orchestrator.pin = False, case.commit
    orchestrator.issue_source = f"evaluation case {case.name}"
    started = time.monotonic()
    run = orchestrator.run(case.repository, 0, lambda _: True)
    try:
        checks = check_case(case, run, workspaces / run.id, orchestrator.body, secrets)
    except Exception as error:  # a check that cannot run is a failed check, not a lost evaluation
        checks = [Check("checks", False, f"the checks could not run: {type(error).__name__}: {error}"[:300])]
    tokens = int(run.usage.get("prompt", 0)) + int(run.usage.get("completion", 0))
    return Result(case.name, run.state.value, tokens, round(time.monotonic() - started, 1), run.id, checks)


def crashed(case: Case, error: BaseException) -> Result:
    """The result of a case whose run itself raised: failed, with the reason, so the rest still run."""
    return Result(case.name, "error", 0, 0.0, "", [Check("run", False, f"{type(error).__name__}: {error}"[:300])])


def save(results: list[Result], path: Path) -> Path:
    """Write the results so far; called after every case, so a later failure loses nothing paid for."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([{**asdict(result), "passed": result.passed} for result in results], indent=2))
    return path


def results_path(home: Path) -> Path:
    return home / f"results-{time.strftime('%Y%m%d-%H%M%S')}.json"
