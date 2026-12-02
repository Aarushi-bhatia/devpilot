from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path

from .agent import finish_tool, run_agent
from .github import GitHubClient, Issue
from .llm import MAX_TOKENS, BudgetExceeded, LLMError, Tick, Usage, json_call, provider
from .models import Event, Run, RunState
from .store import RunStore
from .tools import EDIT_TOOLS, TOOLS
from .workspace import (
    WorkspaceError, changed_files, clone, command, commit_and_push, create_branch, default_branch, diff,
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
            "description": "Only if the repository already does what the issue asks: say where. "
                           "Submit an empty plan with it.",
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


def uncovered(plan: list[str], paths: set[str]) -> str | None:
    """Return why a change leaves part of the approved plan undone, or None if it covers it.

    A step that names files is satisfied when at least one of them is changed, so "create
    themes/solarized.tcss like themes/nord.tcss" is met by the new file alone, while "register
    it in widgets/screens.py" can only be met by editing screens.py. Without this check the
    retry loop quietly favours the reply that skips the hard file: an edit whose anchor fails
    is rejected, and a reply that never attempted the edit passes.
    """
    for number, step in enumerate(plan, 1):
        words = re.sub(r"^\s*step\s*\d+\s*[:.)-]\s*", "", step, flags=re.IGNORECASE).split()
        if words and words[0].lower().strip("*`'\"") in NON_CHANGING:
            continue
        named = {token.removeprefix("./") for token in PATH_TOKEN.findall(step)}
        # The step's own path, which PATH_TOKEN misses for root files such as README.md.
        if (own := step_path(step)) is not None:
            named.add(own)
        if named and not named & paths:
            return (f"step {number} of the approved plan changes {', '.join(sorted(named))}, "
                    "but the reply leaves it untouched; implement every step")
    return None


IMPLEMENTER = """You are DevPilot, a careful software engineer implementing an approved plan.
Read each file before changing it, change existing files with edit_file, and make new files with
create_file. Before creating a file, read an existing file of the same kind and follow its format,
variable names and conventions exactly. Where many files follow one pattern, read one as an example
rather than every one. When you already know you need several files, request them together in one turn.
Make focused, minimal changes: change only what the plan needs and never reformat lines it does not
touch. Never include secrets. When every step is done, call finish."""

FINISH = finish_tool("finish", "Call when every step of the plan is implemented.", {
    "type": "object", "additionalProperties": False, "required": ["summary"],
    "properties": {"summary": {"type": "string", "description": "One sentence on what changed."}},
})
SKIPPED_REVIEW = {
    "verdict": "skipped", "findings": [],
    "summary": "Automated review skipped: the run reached its token limit (DEVPILOT_MAX_TOKENS).",
}
# Tool calls per pass. Every turn resends the whole conversation, so cost grows much faster than the
# number of calls, and prompting the model to be brief did not change how many it made. The limit,
# stated to it up front, does. A plan was settled by about the 11th call in measured runs.
PLAN_CALLS = 15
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


class LiveOrchestrator:
    # Class-level defaults so an instance assembled without __init__ (as the tests do) still has them.
    on_wait: Tick | None = None
    _active: Run | None = None
    max_tokens: int = MAX_TOKENS
    usage: Usage | None = None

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
the file which lists or registers it, not only the new file. Do not include steps that change no file,
such as running, testing, verifying or committing. For a new file, start the change with "create".
Submit 1–5 steps with submit_plan. You have {PLAN_CALLS} tool calls; submit as soon as you know which files change.
{'' if history else '''If the repository already does what the issue asks, do not invent steps: submit an empty plan and
explain where in already_resolved.'''}""",
            SUBMIT_PLAN, check=lambda answer: plan_problems(workspace, answer, allow_resolved=not rejected),
            max_calls=PLAN_CALLS,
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

        def observe(tool: str, arguments: dict, result: str) -> None:
            if tool in WRITES and result.startswith(("Edited ", "Created ")):
                changed[str(safe_target(workspace, arguments["path"]).relative_to(root))] = None

        def check(answer: dict) -> None:
            if not changed:
                raise ValueError("no file has been changed yet; make the changes before calling finish")
            reason = uncovered(plan, covered(workspace, plan, set(already) | set(changed)))
            if reason:
                raise ValueError(reason)

        steps = "\n".join(f"{number}. {step}" for number, step in enumerate(plan, 1))
        extra = f"\n{feedback[-5000:]}\n" if feedback else ""
        run_agent(self.api_key, workspace, IMPLEMENTER, f"""Implement this GitHub issue in the repository.
Issue: {issue.title}
{issue.body}

Approved plan. Implement every step; a skipped step is a missing part of the change:
{steps}
{extra}
Use edit_file for every existing file and create_file only for new ones. Do not run or write tests
unless the plan says so. Call finish when every step is done.""",
            FINISH, check=check, tools=[*TOOLS, *EDIT_TOOLS], max_calls=IMPLEMENT_CALLS,
            progress=self._progress, tick=self.on_wait, observe=observe, usage=self.usage)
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

    def _review(self, issue: Issue, patch: str, verification: str) -> dict:
        """Ask the model to review its own diff before the pull request is opened.

        A self-review catches the failure the test suite cannot: a change that passes because
        it does something other than what the issue asked for. The verdict never blocks the
        pull request — it is written into the body so the human reviewer sees it first.
        """
        response = self._ask(f"""Review this diff as a critical reviewer.
Issue: {issue.title}\n{issue.body}
Verification result: {verification[-2000:]}
Diff:
{patch}
Judge only what the diff shows. Does it address the issue, and does it break or delete anything?
Return exactly {{"verdict":"approve"|"concerns","summary":"one sentence","findings":["finding"]}}.
Use "concerns" only for a problem that should stop this merging: the issue not fully addressed,
something broken or deleted, or changes unrelated to the issue. Re-indenting or reformatting
existing lines the issue did not require is an unrelated change. Do not raise concerns about
missing tests, documentation, or style. Return at most 5 findings.""")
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
        lines = [f"**Automated review — {heading}.** {review['summary']}".rstrip()]
        lines += [f"- {finding}" for finding in review["findings"]]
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
                self._transition(run, RunState.IMPLEMENTING, "Verification failed; requesting one constrained debugging pass.")
                feedback = "The previous attempt failed verification. Fix only the cause:\n" + verification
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
            self._transition(run, RunState.REVIEWING, f"Reviewing the diff. {changed_files(workspace, paths)}")
            review = self._review(issue, diff(workspace, paths), verification)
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
        try:
            return self._execute(run, repository_url, issue_number, approve)
        except Exception as error:
            self._transition(run, RunState.FAILED, f"{type(error).__name__}: {error}")
            return run

    def _execute(self, run: Run, repository_url: str, issue_number: int, approve: ApprovalHandler) -> Run:
        owner, repository = self._coordinates(repository_url)
        self._transition(run, RunState.UNDERSTANDING, f"Fetching GitHub issue #{issue_number}.")
        issue = self.github.get_issue(owner, repository, issue_number)
        workspace = self.workspaces / run.id
        self._transition(run, RunState.EXPLORING, "Cloning repository into an isolated DevPilot workspace.")
        clone(repository_url, workspace, self.github_token)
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
            # Edits land as the model makes them, so a revision that fails part way must be undone:
            # the pull request has to carry the change that was verified and reviewed, not half of one.
            # Only DevPilot's own files need saving: tests run on a copy, so every other untracked
            # file in the clone was written by this run, and the tools refuse ignored paths.
            saved = {path: (workspace / path).read_bytes() for path in authored if (workspace / path).is_file()}
            touched: dict[str, None] = {}
            reviewed = dict(authored)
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
        base = default_branch(workspace)
        self._transition(run, RunState.CREATING_DRAFT_PR, "Committing, pushing, and creating a GitHub draft PR.")
        commit_and_push(workspace, branch, f"feat: address issue #{issue_number}", self.github_token, paths)
        body = f"Closes #{issue_number}\n\n{self._review_body(review)}\n\nDevPilot verification:\n{verification[-2000:]}"
        pr_url = self.github.create_draft_pr(owner, repository, f"Draft: {issue.title}", body, branch, base)
        self._transition(run, RunState.COMPLETED, f"Draft PR created: {pr_url}")
        return run
