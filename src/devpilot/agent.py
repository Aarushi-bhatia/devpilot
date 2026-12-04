"""The agent loop: the model calls tools until it calls the finish tool with its answer.

Instead of DevPilot choosing which files the model sees, the model looks for itself — it
searches, reads what it found, and searches again — and ends by calling a finish tool whose
arguments are the answer. That answer is checked by the caller; a rejection goes back to the
model as the finish call's result, so it corrects the answer inside the same conversation
rather than the whole exchange being thrown away.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import llm
from .tools import (CREATE_FIRST, MISS_LIMIT, NOT_PLANNED, REREAD, REREAD_AGAIN, REREAD_FIRST, TOOLS, anchor_missed,
                    describe, plural, relative, run_tool, unread_example)

MAX_CALLS = 25  # tool calls per run of the loop, finish included
BUDGET = 600  # wall-clock seconds per run of the loop
RETRIES = 2  # extra attempts for a request that times out, fails, or comes back empty
NUDGE = "Use a tool to keep investigating, or call {finish} with your answer."
LAST_TURN = "You have reached the tool-call limit. Call {finish} now with your best answer."
# Finish-only turns after the limit. More than one, because the answer given on the first is
# the one most likely to be rejected, and a fixable answer must not end the run.
FINAL_TURNS = 2
# With stop_after_repeats: once that many reads have returned text the model already had, the next
# turn offers only the finish tool. Live planning runs went on re-reading the same two files after
# a plain "do not read it again" until all fifteen calls were used, then planned well on the
# finish-only turn: the extra turns cost about 50,000 tokens and changed nothing.
STALLED_TURN = ("You have asked {count} times for file text you already have, so the investigation is over. "
                "Call {finish} now with your answer, using what you have read.")


class AgentError(llm.LLMError):
    pass


def finish_tool(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """Define the tool the model calls to end the loop; its arguments are the result."""
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


def ask(api_key: str, messages: list[dict], tools: list[dict], ends: float, budget: int, tick: llm.Tick | None,
        say: Callable[[str], None], usage: llm.Usage | None = None) -> dict[str, Any]:
    """One model turn, retried on transient failure. A rate limit is not retried.

    Each attempt gets only the time left before `ends`, so retries cannot stretch a turn past
    the loop's budget.
    """
    for attempt in range(RETRIES + 1):
        remaining = ends - time.monotonic()
        if remaining < 1:
            raise AgentError(f"No answer within {budget}s.")
        try:
            return llm.chat(api_key, messages, tools, deadline=int(min(llm.DEADLINE, remaining)), tick=tick,
                            usage=usage)
        except llm.RateLimited:
            raise
        except llm.LLMError as error:
            if attempt == RETRIES:
                raise AgentError(f"The model failed {RETRIES + 1} times in a row. Last failure: {error}") from error
            say(f"↳ {llm.brief(error)}; retrying")
        finally:
            if tick is not None:
                tick(None)
    raise AssertionError("unreachable")


def run_agent(
    api_key: str,
    workspace: Path,
    system: str,
    task: str,
    finish: dict[str, Any],
    check: Callable[[dict[str, Any]], None] | None = None,
    tools: list[dict[str, Any]] = TOOLS,
    max_calls: int = MAX_CALLS,
    budget: int = BUDGET,
    progress: Callable[[str], None] | None = None,
    tick: llm.Tick | None = None,
    observe: Callable[[str, dict[str, Any], str], None] | None = None,
    usage: llm.Usage | None = None,
    creatable: Collection[str] | None = None,
    stop_after_repeats: int | None = None,
) -> dict[str, Any]:
    """Run the loop and return the arguments of an accepted finish call.

    `check` rejects a finish call by raising ValueError with a reason, which is what the model
    is told; a KeyError or TypeError from reading a malformed answer is told to it the same way.
    Raises AgentError when the call limit or the time budget runs out first. `observe` is told
    each tool call that ran — its name, arguments and result — so a caller can record what the
    model changed. With `creatable`, create_file only makes those paths. With `stop_after_repeats`,
    that many repeat reads end the investigation: one turn offers only the finish tool, and if
    its answer is rejected (or it gives none) the model may use the tools again to correct it.
    """
    say = progress or (lambda message: None)
    name = finish["function"]["name"]
    offered = {tool["function"]["name"] for tool in tools}
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    ends, calls, final = time.monotonic() + budget, 0, 0
    seen = Seen(creatable=None if creatable is None else frozenset(creatable), finish=name)
    released = False  # the stall turn has been used, so repeats no longer end the investigation
    while True:
        limited = calls >= max_calls
        stalled = (not limited and not released and stop_after_repeats is not None
                   and seen.repeats >= stop_after_repeats)
        last = limited or stalled
        if limited:
            final += 1
            # One final turn offering only the finish tool, so a model that investigated
            # thoroughly still gets to answer instead of the run failing at the limit.
            messages.append({"role": "user", "content": LAST_TURN.format(finish=name)})
        elif stalled:
            say(f"{plural(seen.repeats, 'repeat read')} of files already read: asking for the answer now")
            messages.append({"role": "user", "content": STALLED_TURN.format(count=seen.repeats, finish=name)})
        message = ask(api_key, messages, [finish] if last else [*tools, finish], ends, budget, tick, say, usage)
        requested = message.get("tool_calls") or []
        # An empty tool_calls list is left out: the API rejects one on the next request.
        messages.append({"role": "assistant", "content": message.get("content"),
                         **({"tool_calls": requested} if requested else {})})
        if not requested:
            if limited and final >= FINAL_TURNS:
                raise AgentError(f"The model did not call {name} after {calls} tool calls.")
            released = released or stalled
            messages.append({"role": "user", "content": NUDGE.format(finish=name)})
            continue
        answer, rejection, skipped = None, "", 0
        for call in requested:
            function = call.get("function") or {}
            tool = str(function.get("name") or "")
            if tool != name and (calls >= max_calls or stalled):
                # The limit holds within a turn too, and on the finish-only turn; only the
                # answer itself is still accepted.
                result = (f"Not run: the investigation is over. Call {name} with your answer." if stalled and
                          calls < max_calls else f"Not run: the tool-call limit is reached. Call {name} with your answer.")
                skipped += 1
            else:
                calls += 1
                # Numbered against the limit, so a run that is exploring too much shows it.
                step = (f"{calls}/{max_calls}" if calls <= max_calls else "final").rjust(
                    max(len(f"{max_calls}/{max_calls}"), len("final")))
                arguments, result = parse(function.get("arguments"))
                if result:
                    say(f"{step}  {tool} ✗ unreadable arguments")
                elif tool == name:
                    result, accepted = accept(arguments, check)
                    answer, rejection = answer or accepted, "" if accepted else result
                    outcome = "✓" if accepted else "✗ " + result.removeprefix("Rejected: ").split(". Correct this")[0][:90]
                    say(f"{step}  {name} {outcome}")
                else:
                    result = call_tool(workspace, tool, arguments, offered, calls, seen)
                    try:
                        line = describe(tool, arguments, result)
                    except Exception:  # a progress line must never be what stops a run
                        line = tool
                    say(f"{step}  {line}")
                    if observe is not None and isinstance(arguments, dict):
                        observe(tool, arguments, result)
            # Every call gets a reply, even ones after an accepted finish: the API rejects a
            # conversation with an unanswered tool call.
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})
        if skipped:
            say(f"skipped {plural(skipped, 'call')}: " + ("the investigation is over" if stalled and not limited
                                                         else "the tool-call limit is reached"))
        if answer is not None:
            return answer
        # A rejected answer on the stall turn may need the tools to correct (a wrong path, say):
        # the calls left are still the model's.
        released = released or stalled
        if limited and final >= FINAL_TURNS:
            if rejection:
                raise AgentError(f"The model's final {name} call was rejected: {rejection}")
            raise AgentError(f"The model did not call {name} after {calls} tool calls.")


@dataclass
class Seen:
    """What this conversation has already shown the model.

    `files` are the files whose text it has seen, by reading or by writing them whole; `reads`
    maps each read result to the step that first returned it.
    """
    files: set[str] = field(default_factory=set)
    reads: dict[str, int] = field(default_factory=dict)
    misses: dict[str, int] = field(default_factory=dict)  # edits in a row whose old_code was not found, by file
    # The new files the approved plan names; None where any may be made. The user approved a list
    # of files, and a file outside it is a change they never saw.
    creatable: frozenset[str] | None = None
    # Reads that returned text the model already had, in this conversation. Counted across files:
    # a live run alternated between two, which a per-file count let go on twice as long.
    repeats: int = 0
    finish: str = "finish"  # the tool that ends this conversation, for the repeat-read note


def call_tool(workspace: Path, tool: str, arguments: object, offered: set[str], step: int, seen: Seen) -> str:
    """Run one tool call, with the rules that need to know what the conversation already holds.

    A new file is refused unless the approved plan names it, and until the model has read an
    existing file of the same kind, whose format it must copy. And a read that returns exactly what an earlier one did gets a short
    note instead of the same text again, which costs tokens and tells the model nothing new.
    """
    path = arguments.get("path") if isinstance(arguments, dict) else None
    name = relative(workspace, path)
    # An existing path is left to create_file, whose "use edit_file instead" is the useful answer.
    if tool == "create_file" and tool in offered and name is not None and not (workspace / name).exists():
        if seen.creatable is not None and name not in seen.creatable:
            return NOT_PLANNED.format(path=path, allowed=", ".join(sorted(seen.creatable)) or "none")
        example = unread_example(workspace, name, seen.files)
        if example is not None:
            return CREATE_FIRST.format(path=path, example=example, suffix=Path(example).suffix)
    if tool == "edit_file" and name is not None and seen.misses.get(name, 0) >= MISS_LIMIT:
        # Guessing again costs a call and resends the whole conversation; in a live run fifteen
        # guesses in a row ended in a new section added elsewhere. Reading the file breaks the loop.
        return REREAD_FIRST.format(count=seen.misses[name], path=path)
    result = run_tool(workspace, tool, arguments, allowed=offered)
    if name is not None and tool == "edit_file":
        seen.misses[name] = seen.misses.get(name, 0) + 1 if anchor_missed(result) else 0
    if result.startswith(("Error:", "Not run:")) or name is None:
        return result
    if tool in {"create_file", "edit_file"}:
        # A write makes earlier reads of the file history: a later read that matches one of
        # them (an edit undone, say) is not "unchanged" next to the newer text in between.
        seen.reads = {key: step for key, step in seen.reads.items() if not key.startswith(f"{name}\0")}
        seen.repeats = 0  # a write is progress, and changes what a read returns
    if tool == "create_file":
        seen.files.add(name)
    elif tool == "read_file":
        seen.files.add(name)
        seen.misses.pop(name, None)
        # Keyed on the file and the numbered lines, not the header: "./a.py" and "a.py" are the
        # same read. Identical numbered lines mean nothing in them has changed since.
        key = f"{name}\0{result.split(chr(10), 1)[-1]}"
        if (first := seen.reads.get(key)) is not None:
            seen.repeats += 1
            header = result.split("\n", 1)[0]
            if seen.repeats == 1:
                return REREAD.format(step=first, header=header)
            # The gentle note did not stop it: the second repeat says plainly what to do instead.
            return REREAD_AGAIN.format(step=first, header=header, path=name, count=seen.repeats,
                                       finish=seen.finish)
        seen.reads[key] = step
    return result


def parse(raw: object) -> tuple[object, str]:
    """Return a tool call's arguments, or an error for the model if they cannot be read.

    Most providers send a JSON string; some OpenRouter backends send the object itself.
    """
    if isinstance(raw, dict):
        return raw, ""
    if raw is None or raw == "":
        return {}, ""
    if not isinstance(raw, str):
        return None, "Error: the arguments must be a JSON object."
    try:
        return json.loads(raw), ""
    except json.JSONDecodeError:
        return None, "Error: the arguments were not valid JSON."


def accept(arguments: object, check: Callable[[dict[str, Any]], None] | None) -> tuple[str, dict | None]:
    """Return the reply to a finish call and, if it was accepted, the answer."""
    if not isinstance(arguments, dict):
        return "Error: the arguments must be a JSON object.", None
    try:
        if check is not None:
            check(arguments)
    except KeyError as error:  # a check reading a field the model left out
        return f"Rejected: the answer is missing the {error} field. Correct this and call it again.", None
    except (ValueError, TypeError) as error:
        return f"Rejected: {error}. Correct this and call it again.", None
    return "Accepted.", arguments
