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
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import llm
from .tools import TOOLS, describe, plural, run_tool

MAX_CALLS = 25  # tool calls per run of the loop, finish included
BUDGET = 600  # wall-clock seconds per run of the loop
RETRIES = 2  # extra attempts for a request that times out, fails, or comes back empty
NUDGE = "Use a tool to keep investigating, or call {finish} with your answer."
LAST_TURN = "You have reached the tool-call limit. Call {finish} now with your best answer."
# Finish-only turns after the limit. More than one, because the answer given on the first is
# the one most likely to be rejected, and a fixable answer must not end the run.
FINAL_TURNS = 2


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
) -> dict[str, Any]:
    """Run the loop and return the arguments of an accepted finish call.

    `check` rejects a finish call by raising ValueError with a reason, which is what the model
    is told; a KeyError or TypeError from reading a malformed answer is told to it the same way.
    Raises AgentError when the call limit or the time budget runs out first. `observe` is told
    each tool call that ran — its name, arguments and result — so a caller can record what the
    model changed.
    """
    say = progress or (lambda message: None)
    name = finish["function"]["name"]
    offered = {tool["function"]["name"] for tool in tools}
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    ends, calls, final = time.monotonic() + budget, 0, 0
    while True:
        last = calls >= max_calls
        if last:
            final += 1
            # One final turn offering only the finish tool, so a model that investigated
            # thoroughly still gets to answer instead of the run failing at the limit.
            messages.append({"role": "user", "content": LAST_TURN.format(finish=name)})
        message = ask(api_key, messages, [finish] if last else [*tools, finish], ends, budget, tick, say, usage)
        requested = message.get("tool_calls") or []
        # An empty tool_calls list is left out: the API rejects one on the next request.
        messages.append({"role": "assistant", "content": message.get("content"),
                         **({"tool_calls": requested} if requested else {})})
        if not requested:
            if last and final >= FINAL_TURNS:
                raise AgentError(f"The model did not call {name} after {calls} tool calls.")
            messages.append({"role": "user", "content": NUDGE.format(finish=name)})
            continue
        answer, rejection, skipped = None, "", 0
        for call in requested:
            function = call.get("function") or {}
            tool = str(function.get("name") or "")
            if tool != name and calls >= max_calls:
                # The limit holds within a turn too, and on the finish-only turn; only the
                # answer itself is still accepted.
                result = f"Not run: the tool-call limit is reached. Call {name} with your answer."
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
                    result = run_tool(workspace, tool, arguments, allowed=offered)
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
            say(f"skipped {plural(skipped, 'call')}: the tool-call limit is reached")
        if answer is not None:
            return answer
        if last and final >= FINAL_TURNS:
            if rejection:
                raise AgentError(f"The model's final {name} call was rejected: {rejection}")
            raise AgentError(f"The model did not call {name} after {calls} tool calls.")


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
