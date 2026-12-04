from __future__ import annotations

import os
import re
from collections.abc import Callable, Collection
from pathlib import Path

from .agent import finish_tool, run_agent
from .diffs import file_change, filler
from .github import GitHubClient, Issue
from .llm import MAX_TOKENS, BudgetExceeded, LLMError, Tick, Usage, json_call, provider
from .models import Event, Run, RunState
from .store import RunStore
from .tools import EDIT_TOOLS, TOOLS, anchor_missed, read_span, relative, siblings
from .workspace import (
    WorkspaceError, changed_files, check_out, clone, command, commit_and_push, create_branch, default_branch, diff,
    relevant_paths, repository_snapshot, safe_target, verify,
)

EventHandler = Callable[[Event], None]
# True approves; a string rejects with a reason and asks for another plan; False ends the run.
ApprovalHandler = Callable[[Run], "bool | str"]
MAX_REPLANS = 3

SYSTEM = """You are DevPilot, a careful software engineer. Return only valid JSON matching the requested shape.
Do not use Markdown. Make focused, minimal changes. Never include secrets. """


def valid_plan(response: dict) -> bool:
    plan = response.get("plan")
    return isinstance(plan, list) and 1 <= len(plan) <= 5 and all(isinstance(step, str) for step in plan)


PLANNER = """You are DevPilot, a careful software engineer planning a fix for a GitHub issue.
Investigate the repository with the tools before planning: search for the code the issue is about,
and read the files you intend to change. Where many files follow one pattern, read one as an example
rather than every one. Work efficiently: when you already know you need several files or searches,
request them together in one turn, and plan as soon as you know which files change, well within
your tool-call budget. Never include secrets. When you are sure, call submit_plan."""

SUBMIT_PLAN = finish_tool("submit_plan", "Submit the implementation plan once you have investigated.", {
    "type": "object", "additionalProperties": False, "required": ["plan"],
    "properties": {
        "plan": {
            "type": "array", "maxItems": 5, "items": {"type": "string"},
            "description": 'One step per file, each "<exact path>: <what to change in it>".',
        },
        "already_resolved": {
            "type": "string",
            "description": "Only if the repository already does everything the issue asks, including every "
                           "specific it names (where something appears, what it sits next to, which names "
                           "or values it uses). Say, part by part, where each is already met. If something "
                           "close exists but any detail differs, the work is needed: submit plan steps "
                           "instead. Submit an empty plan with it.",
        },
    },
})


class RevisionFailed(Exception):
    """A review-driven revision broke the tests and its debugging pass could not fix them."""


class AlreadyResolved(Exception):
    """The planner found that the repository already does what the issue asks."""


# "<path>: <change>". The path may contain spaces; it ends at the first colon.
STEP = re.compile(r"^\s*`?([^:`]+?)`?\s*:\s*(\S.*)$", re.DOTALL)
# Only at the start of the change: "add a new theme to THEMES" edits an existing file, and a word
# like "new" anywhere in it must not excuse a guessed path.
CREATES = re.compile(r"(create[sd]?|creating|new)\b", re.IGNORECASE)
# A step written verb-first ("create a/b.py: …") would otherwise read as a path with a space in it.
LEADING_VERBS = frozenset("create add update edit modify change register delete remove rename write".split())


def step_path(step: str) -> str | None:
    """Return the path a plan step starts with, or None if it does not start with one."""
    match = STEP.match(step)
    return match.group(1).strip().removeprefix("./") if match else None


def plan_problems(workspace: Path, answer: dict, allow_resolved: bool = True) -> None:
    """Reject a plan the model could not have checked against the repository.

    Raises ValueError with a reason the model is shown. The point is the path: a step naming a
    file that does not exist is almost always a guess, so it is only accepted when the step says
    it creates that file. `allow_resolved` is False once the user has rejected a plan, since they
    have just said the work is needed.
    """
    resolved = answer.get("already_resolved")
    if resolved is not None and not isinstance(resolved, str):
        raise ValueError("already_resolved must be text explaining where the repository already does this")
    if resolved and resolved.strip():
        if not allow_resolved:
            raise ValueError("the user rejected a plan and asked for a different one, so the work is needed; "
                             "submit plan steps")
        if answer.get("plan"):
            raise ValueError("submit either plan steps or already_resolved, not both")
        return
    if not valid_plan(answer):
        raise ValueError("the plan must be a list of 1–5 steps, each a string")
    for number, step in enumerate(answer["plan"], 1):
        match = STEP.match(step)
        if not match:
            raise ValueError(f'step {number} must start with a file path and a colon: "<exact path>: <change>"')
        path, change = step_path(step) or "", match.group(2)
        verb, _, rest = path.partition(" ")
        if rest and verb.lower() in LEADING_VERBS:
            raise ValueError(f'step {number} must start with the path, then a colon: "{rest}: {verb} …"')
        if "\\" in path:
            raise ValueError(f"step {number} names {path}; write paths with forward slashes")
        try:
            target = safe_target(workspace, path)
        except WorkspaceError:
            raise ValueError(f"step {number} names {path}, which is outside the repository") from None
        if target.is_dir():
            raise ValueError(f"step {number} names {path}, which is a directory; name the file to change")
        if not target.is_file() and not CREATES.match(change):
            raise ValueError(f"step {number} names {path}, which does not exist; use the path of an existing "
                             'file, or start the change with "create" if the step makes a new file')


# Steps that begin with one of these describe looking at something rather than changing it.
NON_CHANGING = frozenset(
    "examine inspect read review locate find understand check verify confirm run test start open commit push ensure".split()
)
PATH_TOKEN = re.compile(r"[\w.-]+(?:/[\w.-]+)+\.\w+")


def step_files(step: str) -> set[str]:
    """The files a plan step changes; empty for a step that only looks at something."""
    words = re.sub(r"^\s*step\s*\d+\s*[:.)-]\s*", "", step, flags=re.IGNORECASE).split()
    if words and words[0].lower().strip("*`'\"") in NON_CHANGING:
        return set()
    named = {token.removeprefix("./") for token in PATH_TOKEN.findall(step)}
    # The step's own path, which PATH_TOKEN misses for root files such as README.md.
    if (own := step_path(step)) is not None:
        named.add(own)
    return named


def uncovered(plan: list[str], paths: set[str], skipped: Collection[int] = ()) -> str | None:
    """Return why a change leaves part of the approved plan undone, or None if it covers it.

    A step that names files is satisfied when at least one of them is changed, so "create
    themes/solarized.tcss like themes/nord.tcss" is met by the new file alone, while "register
    it in widgets/screens.py" can only be met by editing screens.py. Without this check the
    retry loop quietly favours the reply that skips the hard file: an edit whose anchor fails
    is rejected, and a reply that never attempted the edit passes.

    A step in `skipped` (by number) was declared unnecessary with a reason, which the reviewer
    and the pull request both see. Without that way out, a plan step that turned out to need
    nothing was met with a filler edit: a comment added to satisfy this check.
    """
    for number, step in enumerate(plan, 1):
        named = step_files(step)
        if number not in skipped and named and not named & paths:
            return (f"step {number} of the approved plan changes {', '.join(sorted(named))}, "
                    "but the reply leaves it untouched; implement every step, or list it in skipped "
                    "with the reason if it turned out to need no change")
    return None


SKIP_READ_LINES = 40  # lines of a file, or all of a shorter one, read before it may be skipped
MIN_REASON = 20  # characters: "not needed" alone explains nothing to the reviewer
MAX_REASON = 300  # characters kept: a reason is one sentence, and it reaches the pull request


def skip_problems(workspace: Path, plan: list[str], skipped: object, paths: set[str],
                  read: set[str] = frozenset(), failed: set[str] = frozenset()) -> dict[int, str]:
    """Validate finish's `skipped` and return it as {step number: reason}; ValueError explains a problem.

    A skip is the model's claim that a file needs no change, so it is only accepted where the
    claim could be true and was checked: the file exists, the model read it in this pass, and no
    edit to it failed. Without those, a skip would reopen the gap `uncovered` closes — finishing
    without the hard file — with a plausible sentence in place of the edit.
    """
    if skipped in (None, []):
        return {}
    if not isinstance(skipped, list):
        raise ValueError('skipped must be a list of {"step": <number>, "reason": "<why no change is needed>"}')
    seen_read, seen_failed = covered(workspace, plan, set(read)), covered(workspace, plan, set(failed))
    result: dict[int, str] = {}
    dropped: set[int] = set()  # steps listed as skipped that were changed after all
    for item in skipped:
        step = item.get("step") if isinstance(item, dict) else None
        reason = item.get("reason") if isinstance(item, dict) else None
        if isinstance(step, bool) or not isinstance(step, int) or not 1 <= step <= len(plan):
            raise ValueError(f"each skipped entry needs a step number from 1 to {len(plan)}")
        if step in result or step in dropped:
            raise ValueError(f"step {step} is listed in skipped twice")
        files, own = step_files(plan[step - 1]), step_path(plan[step - 1])
        if files & paths:
            # Done, so not skipped: ignored rather than refused. Live runs listed changed steps
            # here five times in three runs, and each refusal cost a turn that resent everything.
            dropped.add(step)
            continue
        # One line, capped: the reason reaches the progress display, the review and the PR body.
        reason = " ".join(reason.split())[:MAX_REASON] if isinstance(reason, str) else ""
        if len(reason) < MIN_REASON:
            raise ValueError(f"skipped step {step} needs a reason saying why the file needs no change")
        if own is None or not (workspace / own).is_file():
            raise ValueError(f"step {step} makes a file that does not exist yet, so it cannot be skipped")
        # The step's own file, the one it changes, not any file it mentions: in "screens.py: add it
        # like themes/nord.tcss", reading nord.tcss says nothing about whether screens.py needs work.
        if own in seen_failed:
            raise ValueError(f"an edit to {own} could not find its old_code; read the file and correct the edit "
                             f"instead of skipping step {step}")
        if own not in seen_read:
            raise ValueError(f"read {own} (at least {SKIP_READ_LINES} lines, or all of it if shorter) before saying "
                             f"it needs no change; step {step} cannot be skipped unread")
        result[step] = reason
    if len(result) == len(plan):
        raise ValueError("every step is skipped; implement the change the issue asks for")
    return result


# An issue or plan step that asks for comments or documentation, where a comment-only edit is the work.
ASKS_FOR_COMMENTS = re.compile(r"comment|docstring|document|\bdocs?\b|annotat|licen[cs]e|copyright|\btodo\b",
                               re.IGNORECASE)


def comment_only_edits(workspace: Path, issue: Issue, plan: list[str], written: Collection[str],
                       earlier: Collection[str] = ()) -> dict[str, list[int]]:
    """Files written in this pass whose whole change is comments, each with the plan steps naming it.

    The pattern is a planned file touched only to satisfy the plan while the real change is in
    another file: live runs added a comment to config.py (PR #12) and to app.py (the fourth
    evaluation), and the reviewer approved both. So a file counts only when some other file
    carries a real change, and never when the issue or the file's step asks for comments or
    documentation, where a comment is the work. Comments only: reordered lines can be what an
    issue asks for ("sort the list"). A heuristic, so any git failure means no finding.
    """
    if ASKS_FOR_COMMENTS.search(f"{issue.title}\n{issue.body}"):
        return {}
    found: dict[str, list[int]] = {}
    real = False
    try:
        for path in dict.fromkeys([*earlier, *written]):
            if not (workspace / path).is_file():
                continue
            if not command(["git", "ls-files", "--", path], workspace):
                real = True  # a new file
                continue
            change = file_change(workspace, path)
            if not change.added and not change.removed:
                continue
            reason = filler(path, change)
            if reason == "only comments changed" and path in written:
                steps = [number for number, step in enumerate(plan, 1) if path in step_files(step)]
                if not any(ASKS_FOR_COMMENTS.search(plan[number - 1]) for number in steps):
                    found[path] = steps
                    continue
            real = real or reason is None
    except WorkspaceError:
        return {}
    return found if real else {}


# "FAILED tests/test_x.py::test_y - …" and "ERROR tests/test_x.py" in pytest's short summary.
FAILING_TEST = re.compile(r"^(?:FAILED|ERROR)\s+([^\s:]+\.py)\b", re.MULTILINE)


def own_tests_hint(verification: str, authored: Collection[str]) -> str:
    """A pointer to failing tests the change itself wrote, or "" if none of them did.

    In a live run the new tests read an attribute the UI library does not have; the debugging
    pass changed the code under test, never opened the tests it had written, and failed again.
    """
    mine = sorted(set(FAILING_TEST.findall(verification)) & set(authored))
    if not mine:
        return ""
    return (f"\n\nThe failing tests are in {', '.join(mine)}, which this change wrote. Read them first: the "
            "mistake may be in the test (an attribute, helper or fixture that does not exist, say), not in "
            "the code it tests. Check how the existing tests check the same kind of thing, and do the same.")


def inert(text: str) -> str:
    """Model text made safe to paste into a pull request body as plain prose.

    One line, with nothing GitHub acts on:
    - "Fixes #12", "GH-12" or an issue URL in a merged PR can close that issue; "@name" notifies
      a person. A zero-width space after #, @, "GH-" and "github.com/" breaks each reference
      without changing what a reader sees (only what a copy-paste picks up).
    - A stray ``` turns the rest of the body into a code block: backticks become quotes.
    - HTML: "<!--" with no end hides the rest of the body, "<details>" folds it away. Every "<"
      becomes "&lt;", which GitHub shows as "<".
    - Markdown links and images: "[text](url)" hides where a link goes. Brackets are escaped,
      so the text shows as written and a URL in it stays visible.
    """
    text = " ".join(str(text).split()).replace("`", "'").replace("<", "&lt;")
    text = text.replace("[", "\\[").replace("]", "\\]")
    text = re.sub(r"([#@])(?=\w)", "\\1\u200b", text)
    text = re.sub(r"\b(GH-)(?=\d)", "\\1\u200b", text, flags=re.IGNORECASE)
    return re.sub(r"(github\.com)/", "\\1/\u200b", text, flags=re.IGNORECASE)


def fenced(text: str) -> str:
    """Text shown verbatim in a code block it cannot close early, whatever backticks it holds.

    Test output is printed by code the model wrote, so it can carry anything; inside a code
    block GitHub renders no HTML, Markdown, mentions or issue references.
    """
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text}\n{fence}"


IMPLEMENTER = """You are DevPilot, a careful software engineer implementing an approved plan.
Read each file before changing it, change existing files with edit_file, and make new files with
create_file. Before creating a file, read an existing file of the same kind and follow its format,
variable names and conventions exactly. Where many files follow one pattern, read one as an example
rather than every one. When you already know you need several files, request them together in one turn.
Make focused, minimal changes: change only what the plan needs and never reformat lines it does not
touch. Add no section, heading or list the plan does not ask for: if text you expected to update is
not in the file, read the file again; the change belongs in what is there, not in something new.
If reading a planned file shows it already handles the change (it already passes the value along,
already lists the option), make no edit to it and list its step in finish's skipped with the reason.
Never make an edit that changes no behaviour just to have touched a file: not a comment, not
reordering lines whose order does not matter, not renaming for its own sake. When the plan
asks for a test, add a new test beside the existing ones; never change an existing test so that it
stops checking what it checked before. Never include secrets. When every step is done, call finish."""

FINISH = finish_tool("finish", "Call when every step of the plan is implemented.", {
    "type": "object", "additionalProperties": False, "required": ["summary"],
    "properties": {
        "summary": {"type": "string", "description": "One sentence on what changed."},
        "skipped": {
            "type": "array",
            "description": "Only steps whose file turned out to need no change at all, after reading it. "
                           "The reviewer and the pull request see each reason.",
            "items": {"type": "object", "additionalProperties": False, "required": ["step", "reason"],
                      "properties": {"step": {"type": "integer", "description": "The step's number."},
                                     "reason": {"type": "string", "description": "Why its file needs no change."}}},
        },
    },
})
SKIPPED_REVIEW = {
    "verdict": "skipped", "findings": [],
    "summary": "Automated review skipped: the run reached its token limit (DEVPILOT_MAX_TOKENS).",
}
# Tool calls per pass. Every turn resends the whole conversation, so cost grows much faster than the
# number of calls, and prompting the model to be brief did not change how many it made. The limit,
# stated to it up front, does. A plan was settled by about the 11th call in measured runs.
PLAN_CALLS = 15
# Repeat reads that end planning: the next turn asks for the plan. Only planning: a finish forced
# part way through implementing would cut a half-made change short.
PLAN_REPEATS = 3
IMPLEMENT_CALLS = 40  # reading and editing together need more room than planning
WRITES = frozenset({"edit_file", "create_file"})


def covered(workspace: Path, plan: list[str], paths: set[str]) -> set[str]:
    """Add to `paths` every path the plan names that is the same file as one already in it.

    Changed paths are recorded resolved, so a plan naming lib/x.py where lib links to src, or
    SRC/x.py on a case-insensitive disk, would otherwise never count as done.
    """
    named = {token.removeprefix("./") for step in plan for token in PATH_TOKEN.findall(step)}
    named |= {path for step in plan if (path := step_path(step)) is not None}
    same = set()
    for name in named - paths:
        for path in paths:
            try:
                if os.path.samefile(workspace / name, workspace / path):
                    same.add(name)
                    break
            except OSError:
                continue
    return paths | same


def outcome(verification: str) -> str:
    """Summarise a verification result in one line: its headline plus any test tally."""
    lines = [line.strip() for line in verification.splitlines() if line.strip()]
    if not lines:
        return "Verification complete."
    headline = lines[0].rstrip(":")
    tally = next((line for line in reversed(lines) if re.search(r"\b\d+ (passed|failed)\b", line)), "")
    tally = tally.strip("= ")  # pytest pads its summary line with "=" to the terminal width
    return f"{headline} — {tally}" if tally and tally != lines[0] else headline


def still_skipped(workspace: Path, plan: list[str], skips: dict[int, str], changed: set[str]) -> list[int]:
    """The skipped step numbers whose files the change leaves untouched, matched as files, not spellings."""
    done = covered(workspace, plan, set(changed))
    return [number for number in sorted(skips) if number <= len(plan) and not step_files(plan[number - 1]) & done]


def skipped_steps(workspace: Path, plan: list[str], skips: dict[int, str], changed: set[str]) -> str:
    """Those steps, one per line with the reason, safe to paste into a pull request."""
    return "\n".join(f"- Step {number}: {inert(plan[number - 1])} — {inert(skips[number])}"
                     for number in still_skipped(workspace, plan, skips, changed))


def skipped_files(workspace: Path, plan: list[str], numbers: list[int]) -> str:
    """The start of each skipped step's file, so the reviewer can check the claim, not just read it."""
    shown = []
    for number in numbers[:MAX_EXAMPLES]:
        path = step_path(plan[number - 1]) or ""
        try:
            with safe_target(workspace, path).open(encoding="utf-8") as handle:
                text = handle.read(EXAMPLE_CHARS)
        except (WorkspaceError, OSError, UnicodeDecodeError):
            continue
        shown.append(f"--- {path} (step {number}, left unchanged) ---\n{text}")
    return "\n".join(shown)


EXAMPLE_CHARS = 3_000  # of each existing file shown to the reviewer beside a new one
MAX_EXAMPLES = 3  # new files given an example; the rest are judged on the diff alone


def examples(workspace: Path, paths: list[str]) -> str:
    """For each new file, the start of one committed file of the same kind beside it.

    Only extra context for the reviewer: whatever goes wrong here leaves it out, never the review.
    """
    shown: list[str] = []
    for path in paths:
        if len(shown) == MAX_EXAMPLES:
            break
        folder = Path(path).parent.as_posix()
        try:
            # One listing of the folder as committed; the trailing slash lists what is inside it,
            # and -z keeps unusual names unquoted so they still match.
            tracked = set(command(["git", "ls-tree", "-z", "--name-only", "HEAD"] +
                                  ([] if folder == "." else ["--", f"{folder}/"]), workspace).split("\0"))
        except (WorkspaceError, UnicodeDecodeError):
            continue
        if path in tracked:
            continue  # an existing file: its diff already shows its format
        for sibling in (sibling for sibling in siblings(workspace, path) if sibling in tracked):
            try:
                # As committed, so a sibling this run edited is still shown as it was.
                text = command(["git", "show", f"HEAD:{sibling}"], workspace)
            except (WorkspaceError, UnicodeDecodeError):  # git's output is decoded strictly
                continue
            if "\0" in text or "�" in text:
                continue  # binary, or not UTF-8: no use as an example
            shown.append(f"--- {sibling} (beside the new {path}) ---\n{text[:EXAMPLE_CHARS]}")
            break
    return "\n".join(shown)


class LiveOrchestrator:
    # Class-level defaults so an instance assembled without __init__ (as the tests do) still has them.
    on_wait: Tick | None = None
    _active: Run | None = None
    max_tokens: int = MAX_TOKENS
    usage: Usage | None = None
    _skips: dict[int, str] | None = None  # plan steps declared unnecessary in this run, by number
    # For evaluation: with publish off, a finished run keeps its change in the clone and pushes
    # nothing; `body` holds the pull request text it would have sent. `pin` checks out one commit
    # after cloning, so every evaluation of a case starts from the same code.
    publish: bool = True
    pin: str | None = None
    body: str | None = None
    issue_source: str | None = None  # where the issue comes from when it is not GitHub, for the progress line

    def __init__(
        self, store: RunStore, on_event: EventHandler, github_token: str, api_key: str, workspaces: Path,
        on_wait: Tick | None = None, max_tokens: int = MAX_TOKENS,
    ) -> None:
        self.store, self.on_event, self.on_wait, self.max_tokens = store, on_event, on_wait, max_tokens
        self.github = GitHubClient(github_token)
        self.github_token, self.api_key, self.workspaces = github_token, api_key, workspaces

    def _transition(self, run: Run, state: RunState, message: str, detail: bool = False) -> None:
        event = run.transition(state, message, detail)
        if self.usage is not None:
            run.usage = self.usage.summary()
        self.store.save(run)
        self.on_event(event)

    def _spent(self) -> str:
        """The run's token use so far, for the end of a phase's message; empty if not counted."""
        return f" {self.usage.total:,} tokens so far." if self.usage is not None else ""

    def _progress(self, message: str) -> None:
        """Record a model-call progress line under whichever state the run is currently in."""
        if self._active is not None:
            self._transition(self._active, self._active.state, message, detail=True)

    def _ask(self, prompt: str, shape: Callable[[dict], bool] | None = None) -> dict:
        return json_call(self.api_key, SYSTEM, prompt, shape=shape, progress=self._progress, tick=self.on_wait,
                         usage=self.usage)

    @staticmethod
    def _coordinates(url: str) -> tuple[str, str]:
        match = re.fullmatch(r"https://github\.com/([\w.-]+)/([\w.-]+)", url)
        if not match:
            raise ValueError("Expected https://github.com/owner/repository")
        return match.group(1), match.group(2)

    def _plan(self, workspace: Path, issue: Issue, snapshot: str,
              rejected: list[tuple[list[str], str]] | None = None) -> list[str]:
        """Let the model explore the clone with the read-only tools, then submit a plan.

        The file list is given up front so the first searches are aimed rather than blind; what
        the files contain the model reads for itself, so a large file the change depends on can
        no longer be crowded out of a fixed context budget.
        """
        history = "".join(
            f"\nYou previously proposed: {plan}\nThe user rejected it because: {reason or 'no reason given'}"
            for plan, reason in (rejected or [])
        )
        answer = run_agent(self.api_key, workspace, PLANNER, f"""Plan the change for this GitHub issue.
Issue title: {issue.title}
Issue body: {issue.body}

Repository overview:
{snapshot[:4000]}

Files that look related to the issue, by keyword (a starting point; check them, do not trust it):
{chr(10).join(relevant_paths(workspace, issue.title + chr(10) + issue.body)) or "(none stood out)"}
{history}
{'Propose a genuinely different approach that addresses the rejection.' if history else ''}
Write each step as "<exact path>: <what to change in it>", one file per step. Decide which file; do not
hedge between candidates. Include every file the change needs — for a new option or variant that means
the file which lists or registers it, not only the new file — and no file that needs no change: if
existing code already handles the new case (it loads files by name, or already passes the value
along, say), leave that file out. Do not include steps that change no file,
such as running, testing, verifying or committing. For a new file, start the change with "create".
Submit 1–5 steps with submit_plan. You have {PLAN_CALLS} tool calls; submit as soon as you know which files change.
{'' if history else '''If the repository already does everything the issue asks, do not invent steps: submit an empty plan
and, in already_resolved, say for each part of the issue where it is already met. Check every specific the
issue names: where something appears, what it sits next to, which names or values it uses. If the feature
exists but any such detail differs (it is shown, but not where the issue says, say), the issue is not
resolved: plan the change for that detail.'''}""",
            SUBMIT_PLAN, check=lambda answer: plan_problems(workspace, answer, allow_resolved=not rejected),
            max_calls=PLAN_CALLS, stop_after_repeats=PLAN_REPEATS,
            progress=self._progress, tick=self.on_wait, usage=self.usage)
        resolved = answer.get("already_resolved")
        if isinstance(resolved, str) and resolved.strip():
            raise AlreadyResolved(resolved.strip())
        return answer["plan"]

    def _implement(self, workspace: Path, issue: Issue, plan: list[str], feedback: str = "",
                   already: frozenset[str] = frozenset(), changed: dict[str, None] | None = None) -> list[str]:
        """Let the model read and edit the clone until the plan is done, and return what it changed.

        `changed` collects each path as it is written, so a caller can undo a pass that fails part
        way. `already` holds paths changed by an earlier pass, which count towards covering the
        plan when a debug or revision pass touches only one file. Finishing is refused until
        something has changed and every planned file has been touched: without that, the loop
        would quietly accept the answer that skipped the hard file.
        """
        changed = {} if changed is None else changed
        root = workspace.resolve()

        read: set[str] = set()  # files this pass read enough of, which a skip must have checked
        shown: dict[str, set[int]] = {}  # line numbers of each file the reads have shown so far
        # Files an edit in this pass could not anchor in, which it must not skip: the model was
        # trying to change them. A refusal saying nothing would change is the opposite signal, and
        # a wrongly-shaped call says nothing about the file, so neither counts.
        failed: set[str] = set()

        def observe(tool: str, arguments: dict, result: str) -> None:
            if tool in WRITES and result.startswith(("Edited ", "Created ")):
                changed[str(safe_target(workspace, arguments["path"]).relative_to(root))] = None
                failed.discard(relative(workspace, arguments.get("path")) or "")
            elif (name := relative(workspace, arguments.get("path"))) is None:
                return
            elif tool == "read_file" and not result.startswith("Error:"):
                # Enough of it to judge, across however many reads: one line of a 500-line file
                # does not back the claim that the file needs no change.
                span = read_span(result)
                if span is None:  # an empty file, read whole
                    read.add(name)
                else:
                    lines, total = span
                    shown.setdefault(name, set()).update(lines)
                    if len(shown[name]) >= min(total, SKIP_READ_LINES):
                        read.add(name)
            elif tool == "edit_file" and anchor_missed(result):
                failed.add(name)

        if self._skips is None:
            self._skips = {}
        skips, before, accepted = self._skips, dict(self._skips), []

        def check(answer: dict) -> None:
            if accepted:
                return  # a second finish in the same turn: the first answer stands, unchanged
            if not changed:
                raise ValueError("no file has been changed yet; make the changes before calling finish")
            comments = comment_only_edits(workspace, issue, plan, list(changed), already)
            if comments:
                # Undone here, not by the model: an edit putting the text back would still count
                # as having changed the file, and the step would look done.
                for path in comments:
                    command(["git", "checkout", "--", path], workspace)
                    changed.pop(path, None)
                raise ValueError("; ".join(
                    f"the only change to {path} was a comment, which changes no behaviour, so DevPilot undid it. "
                    + (f"Make the change step {', '.join(map(str, steps))} asks for, or, if {path} needs no change, "
                       f"list that step in skipped with the reason" if steps else "Leave that file alone")
                    for path, steps in comments.items()))
            paths = covered(workspace, plan, set(already) | set(changed))
            # Steps an earlier pass skipped stay skipped: a debug pass fixes one file, not the plan.
            # (The revision starts with none, so a skip its reviewer questioned is justified again.)
            declared = {**skips, **skip_problems(workspace, plan, answer.get("skipped"), paths, read, failed)}
            reason = uncovered(plan, paths, declared)
            if reason:
                raise ValueError(reason)
            skips.update(declared)
            accepted.append(True)

        steps = "\n".join(f"{number}. {step}" for number, step in enumerate(plan, 1))
        extra = f"\n{feedback[-5000:]}\n" if feedback else ""
        run_agent(self.api_key, workspace, IMPLEMENTER, f"""Implement this GitHub issue in the repository.
Issue: {issue.title}
{issue.body}

Approved plan. Implement every step; a step left undone is a missing part of the change:
{steps}
{extra}
Use edit_file for every existing file and create_file only for new ones. Do not run or write tests
unless the plan says so. If a step's file turns out to need no change, list it in skipped with the
reason instead of editing it. Call finish when every step is done.""",
            FINISH, check=check, tools=[*TOOLS, *EDIT_TOOLS], max_calls=IMPLEMENT_CALLS,
            progress=self._progress, tick=self.on_wait, observe=observe, usage=self.usage,
            creatable={name for step in plan if (name := relative(workspace, step_path(step))) is not None})
        for number in sorted(skips.keys() - before.keys()):  # after "finish ✓", which they explain
            self._progress(f"skipped step {number}: {skips[number]}")
        return list(changed)

    @staticmethod
    def _undo(workspace: Path, saved: dict[str, bytes], touched: list[str]) -> None:
        """Put back every file a failed pass touched: earlier content if saved, else git's or none."""
        def same(path: str) -> str | None:
            """The saved key for `path`, matching by file rather than spelling (symlinks, case)."""
            if path in saved:
                return path
            for key in saved:
                try:
                    if os.path.samefile(workspace / key, workspace / path):
                        return key
                except OSError:
                    continue
            return None

        for path in touched:
            target = workspace / path
            if (key := same(path)) is not None:
                (workspace / key).write_bytes(saved[key])
            elif command(["git", "ls-files", "--", path], workspace):
                command(["git", "checkout", "--", path], workspace)
            else:
                target.unlink(missing_ok=True)

    def _review(self, issue: Issue, patch: str, verification: str, examples: str = "", skipped: str = "") -> dict:
        """Ask the model to review its own diff before the pull request is opened.

        A self-review catches the failure the test suite cannot: a change that passes because
        it does something other than what the issue asked for. The verdict never blocks the
        pull request — it is written into the body so the human reviewer sees it first.
        `examples` holds existing files of the same kind as each new file, because a diff alone
        cannot show that a new file is in the wrong format.
        """
        compare = (f"""Existing files of the same kind as the new files, unchanged, for comparison:
{examples}
A new file whose syntax, structure or naming differs from the existing files of its kind will
not work: that is a reason for "concerns".
""" if examples else "")
        compare += (f"""Planned steps the implementer left out, saying their files need no change:
{skipped}
If a step was needed for the issue after all, that is a reason for "concerns".
""" if skipped else "")
        response = self._ask(f"""Review this diff as a critical reviewer.
Issue: {issue.title}\n{issue.body}
Verification result: {verification[-2000:]}
Diff:
{patch}
{compare}Judge the diff{" and the skipped steps" if skipped else ""}, nothing else. Does it address the issue, and does it break or delete anything?
Return exactly {{"verdict":"approve"|"concerns","summary":"one sentence","findings":["finding"]}}.
Use "concerns" only for a problem that should stop this merging: the issue not fully addressed,
something broken or deleted, or changes unrelated to the issue. Re-indenting or reformatting
existing lines the issue did not require is an unrelated change, and so is an edit that changes no
behaviour (one that only adds a comment the issue did not ask for, or reorders lines whose order does
not matter, such as independent assignments), or a new section, heading or list that repeats what the
file already says or that the issue did not ask for. An existing test changed so that it no longer checks what it
checked before (rather than a new test added beside it) weakens the tests: that is "something
broken". Do not raise concerns about missing tests, documentation, or style. Return at most 5 findings.""")
        verdict = response.get("verdict")
        findings = response.get("findings")
        return {
            "verdict": verdict if verdict in {"approve", "concerns"} else "unclear",
            "summary": str(response.get("summary", "")).strip(),
            "findings": [str(item) for item in findings][:5] if isinstance(findings, list) else [],
        }

    @staticmethod
    def _review_body(review: dict) -> str:
        heading = {"approve": "No concerns raised", "concerns": "Concerns raised", "skipped": "Skipped"}.get(
            review["verdict"], "Inconclusive")
        # The summary and findings are model text, made inert like any other in the PR body.
        lines = [f"**Automated review — {heading}.** {inert(review['summary'])}".rstrip()]
        lines += [f"- {inert(finding)}" for finding in review["findings"]]
        lines.append("\nThis review was written by the same model that wrote the change; treat it as a prompt to look, not as assurance.")
        return "\n".join(lines)

    def _verify(self, run: Run, workspace: Path, issue: Issue, authored: dict,
                changed: dict[str, None] | None = None, fail_run: bool = True) -> str | None:
        """Verify the change, allowing one debugging pass. Returns None if it still fails.

        `changed` collects what the debugging pass writes, so a caller can undo it. With
        `fail_run` the run is marked failed; without it the caller decides, as the revision does
        when it can fall back to a change that already passed.
        """
        for attempt in range(2):
            self._transition(run, RunState.VERIFYING, "Running the repository's tests in a sandbox.")
            try:
                verification = verify(workspace, run.repository_url)
            except Exception as error:
                verification = str(error)
                if attempt:
                    if fail_run:
                        self._transition(run, RunState.FAILED,
                                         f"Verification failed after one debug attempt: {verification[-500:]}")
                    else:
                        # The caller falls back, so this is the only record of why the attempt failed.
                        self._transition(run, run.state, f"Still failing after the debug attempt: {verification[-500:]}",
                                         detail=True)
                    return None
                # Kept, so a run that still fails can be diagnosed from both attempts, not the last.
                self._transition(run, RunState.VERIFYING, f"Tests failed: {verification[-500:]}", detail=True)
                self._transition(run, RunState.IMPLEMENTING, "Verification failed; requesting one constrained debugging pass.")
                # The hint goes last: the feedback is cut from the front to fit.
                feedback = ("The previous attempt failed verification. Fix only the cause:\n"
                            + verification[-4000:] + own_tests_hint(verification, authored))
                retried = self._implement(workspace, issue, run.plan, feedback=feedback, already=frozenset(authored),
                                          changed=changed)
                authored.update(dict.fromkeys(retried))
                self._transition(run, RunState.IMPLEMENTING, f"Debug pass changed: {', '.join(retried)}")
                continue
            self._transition(run, RunState.VERIFYING, outcome(verification), detail=True)
            return verification
        return None

    def _reviewed(self, run: Run, issue: Issue, workspace: Path, authored: dict, verification: str) -> dict:
        paths = list(authored)
        try:
            self._transition(run, RunState.REVIEWING, f"Reviewing the diff: {changed_files(workspace, paths)}.")
            compare = examples(workspace, paths)  # before diff(), which stages new files
            skips = self._skips or {}
            skipped = skipped_steps(workspace, run.plan, skips, set(paths))
            if skipped:
                unchanged = skipped_files(workspace, run.plan, still_skipped(workspace, run.plan, skips, set(paths)))
                skipped += f"\nTheir files as they stand:\n{unchanged}" if unchanged else ""
            review = self._review(issue, diff(workspace, paths), verification, examples=compare, skipped=skipped)
        except BudgetExceeded:
            # The change already passed its tests, so it still goes out: discarding it would waste
            # everything the limit was protecting. Nothing further asks the model.
            review = dict(SKIPPED_REVIEW)
        except Exception as error:
            # A review that cannot be produced must not discard a change that already passed
            # its tests; the pull request opens with the failure recorded in its place.
            review = {"verdict": "unclear", "summary": f"The review could not be produced: {error}", "findings": []}
        self._transition(run, RunState.REVIEWING, f"Review verdict: {review['verdict']}. {review['summary']}")
        for finding in review["findings"]:
            self._transition(run, RunState.REVIEWING, f"· {finding}", detail=True)
        return review

    def run(self, repository_url: str, issue_number: int, approve: ApprovalHandler) -> Run:
        """Execute one run, recording any failure as a persisted state rather than a traceback."""
        run = Run(repository_url=repository_url, issue_number=issue_number)
        self.store.save(run)
        self._active = run
        self.usage = Usage(limit=self.max_tokens)
        self._skips = {}
        try:
            return self._execute(run, repository_url, issue_number, approve)
        except Exception as error:
            self._transition(run, RunState.FAILED, f"{type(error).__name__}: {error}")
            return run

    def _execute(self, run: Run, repository_url: str, issue_number: int, approve: ApprovalHandler) -> Run:
        owner, repository = self._coordinates(repository_url)
        self._transition(run, RunState.UNDERSTANDING, f"Using the issue from {self.issue_source}." if self.issue_source
                         else f"Fetching GitHub issue #{issue_number}.")
        issue = self.github.get_issue(owner, repository, issue_number)
        workspace = self.workspaces / run.id
        self._transition(run, RunState.EXPLORING, "Cloning repository into an isolated DevPilot workspace.")
        clone(repository_url, workspace, self.github_token)
        if self.pin:
            check_out(workspace, self.pin, self.github_token)
        snapshot = repository_snapshot(workspace)
        rejected: list[tuple[list[str], str]] = []
        while True:
            self._transition(run, RunState.PLANNING, f"Exploring the repository and planning with {provider().label}.")
            try:
                run.plan = self._plan(workspace, issue, snapshot, rejected)
            except AlreadyResolved as resolved:
                # Nothing to approve and nothing to write: the run ends here, without a PR.
                self._transition(run, RunState.ALREADY_RESOLVED, f"The repository already resolves this issue: {resolved}")
                return run
            self.store.save(run)
            self._transition(run, RunState.AWAITING_APPROVAL, f"Plan ready. No files have been changed.{self._spent()}")
            decision = approve(run)
            if decision is True:
                break
            # A handler may return a rejection reason instead of False, asking for another plan.
            # Nothing has been written yet, so re-planning costs one model call and no cleanup.
            if not isinstance(decision, str) or len(rejected) >= MAX_REPLANS:
                self._transition(run, RunState.REJECTED, "Plan rejected by user. The isolated clone was left untouched.")
                return run
            rejected.append((run.plan, decision))
            self._transition(run, RunState.PLANNING, f"Re-planning ({len(rejected)}/{MAX_REPLANS}): {decision}")
        branch = f"devpilot/issue-{issue_number}-{run.id}"
        create_branch(workspace, branch)
        self._transition(run, RunState.IMPLEMENTING, f"Implementing the plan with {provider().label}.")
        # Accumulated across the debug pass: verification installs dependencies into the clone,
        # so only paths DevPilot authored may be staged, and a debug pass must not drop the first.
        authored = dict.fromkeys(self._implement(workspace, issue, run.plan))
        self._transition(run, RunState.IMPLEMENTING, f"Changed: {', '.join(authored)}.{self._spent()}")
        verification = self._verify(run, workspace, issue, authored)
        if verification is None:
            return run
        review = self._reviewed(run, issue, workspace, authored, verification)
        if review["verdict"] == "concerns":
            # The review is acted on once rather than merely attached: an incomplete change
            # that reaches a pull request with its own reviewer's objection stapled to it helps
            # nobody. Once, because a reviewer that is never satisfied must not loop forever.
            self._transition(run, RunState.IMPLEMENTING, "The review raised concerns; revising the change once.")
            feedback = ("A review of this change raised the concerns below. Address them and change nothing else:\n"
                        + "\n".join(f"- {item}" for item in review["findings"] or [review["summary"]]))
            if earlier := still_skipped(workspace, run.plan, self._skips or {}, set(authored)):
                # Without this the revision rediscovers each skip by being refused at finish, and
                # "implement every step" against "change nothing else" invites a filler edit.
                feedback += ("\nThe first pass left these steps out as needing no change:\n"
                             + "\n".join(f"- Step {number}: {self._skips[number]}" for number in earlier)
                             + "\nIf the review says one is needed, implement it. Otherwise read its file again "
                               "and list it in skipped again; do not edit it to satisfy the plan.")
            # Edits land as the model makes them, so a revision that fails part way must be undone:
            # the pull request has to carry the change that was verified and reviewed, not half of one.
            # Only DevPilot's own files need saving: tests run on a copy, so every other untracked
            # file in the clone was written by this run, and the tools refuse ignored paths.
            saved = {path: (workspace / path).read_bytes() for path in authored if (workspace / path).is_file()}
            touched: dict[str, None] = {}
            reviewed, skips_before = dict(authored), dict(self._skips or {})
            # The reviewer may have questioned a skip, so the revision must skip it again (having
            # read the file) or implement it; it does not inherit the first pass's word for it.
            self._skips = {}
            try:
                retried = self._implement(workspace, issue, run.plan, feedback=feedback,
                                          already=frozenset(authored), changed=touched)
                authored.update(dict.fromkeys(retried))
                self._transition(run, RunState.IMPLEMENTING, f"Revision changed: {', '.join(retried)}")
                revised = self._verify(run, workspace, issue, authored, changed=touched, fail_run=False)
                if revised is None:
                    raise RevisionFailed("the revision did not pass verification")
                verification, review = revised, self._reviewed(run, issue, workspace, authored, revised)
            except (LLMError, BudgetExceeded, RevisionFailed) as error:
                # In every case the reviewed change is still sound: put it back exactly and ship it.
                try:
                    self._undo(workspace, saved, list(touched))
                except (WorkspaceError, OSError) as undo_error:
                    # The tree is now neither the reviewed change nor the revision: shipping it
                    # would be worse than failing, and the original reason must not be lost.
                    raise WorkspaceError(f"could not undo the revision ({undo_error}) after: {error}") from error
                authored.clear()
                authored.update(reviewed)
                self._skips = skips_before  # the undone revision's skips go with it
                if isinstance(error, BudgetExceeded):
                    addition = ("A revision was cut short by the token limit (DEVPILOT_MAX_TOKENS), "
                                "so this is the change that was reviewed.")
                    note = "The token limit was reached during the revision; keeping the reviewed change."
                elif isinstance(error, RevisionFailed):
                    addition = "A revision did not pass the tests, so this is the change that was reviewed and verified."
                    note = "The revision did not pass verification; keeping the reviewed change."
                else:
                    addition = ""
                    note = f"No revision could be produced; keeping the reviewed change. ({error})"
                if addition:
                    review = {**review, "summary": f"{review['summary']} {addition}".strip()}
                self._transition(run, RunState.IMPLEMENTING, note, detail=True)
        run.review = review
        self.store.save(run)
        paths = list(authored)
        skipped = skipped_steps(workspace, run.plan, self._skips or {}, set(paths))
        noted = f"\n\n**Planned steps left out as not needed:**\n{skipped}" if skipped else ""
        body = self.body = (f"Closes #{issue_number}\n\n{self._review_body(review)}{noted}\n\n"
                            f"DevPilot verification:\n{fenced(verification[-2000:])}")
        if not self.publish:
            self._transition(run, RunState.COMPLETED, "Evaluation run: the change is kept in the clone; nothing was pushed.")
            return run
        base = default_branch(workspace)
        self._transition(run, RunState.CREATING_DRAFT_PR, "Committing, pushing, and creating a GitHub draft PR.")
        commit_and_push(workspace, branch, f"feat: address issue #{issue_number}", self.github_token, paths)
        pr_url = self.github.create_draft_pr(owner, repository, f"Draft: {issue.title}", body, branch, base)
        self._transition(run, RunState.COMPLETED, f"Draft PR created: {pr_url}")
        return run
