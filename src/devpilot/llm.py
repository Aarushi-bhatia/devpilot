"""Which AI service DevPilot talks to, and how it asks.

OpenAI and OpenRouter accept the same chat-completions request, so switching between them is
only a different address, key and model; nothing else in DevPilot knows which is in use.
Change PROVIDER below to switch in code, or set DEVPILOT_PROVIDER in ~/.dev-pilot/.env or the
environment to switch without editing anything.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .config import load_secrets

PROVIDER = "openai"  # or "openrouter"


@dataclass(frozen=True)
class Provider:
    name: str
    label: str
    url: str
    key: str  # the .env entry holding this provider's API key
    model: str
    quota: str  # what a 429 means here, since retrying it only spends more of the same quota
    # Whether the endpoint can be told to reply with a JSON object. OpenRouter's free router
    # forwards to whichever model it picks, and not all of them accept the option.
    json_mode: bool = False
    headers: dict[str, str] = field(default_factory=dict)


PROVIDERS = {
    "openai": Provider(
        name="openai",
        label="OpenAI",
        url="https://api.openai.com/v1/chat/completions",
        key="OPENAI_API_KEY",
        model="gpt-4.1",
        quota="OpenAI rejected the request: the rate limit or the account's quota is exhausted. "
              "Wait a minute, or check billing at platform.openai.com.",
        json_mode=True,
    ),
    "openrouter": Provider(
        name="openrouter",
        label="OpenRouter",
        url="https://openrouter.ai/api/v1/chat/completions",
        key="OPENROUTER_API_KEY",
        # Zero-cost, so the default cannot reach a paid model by accident. The router picks a
        # different free model per call, which outlives any single free model being withdrawn.
        model="openrouter/free",
        quota="OpenRouter rejected the request: the free-model daily quota is exhausted. "
              "It resets at 00:00 UTC, or adding credits raises the free-model limit.",
        headers={"X-Title": "DevPilot"},
    ),
}


def provider() -> Provider:
    """Return the selected provider: DEVPILOT_PROVIDER if set, otherwise PROVIDER."""
    name = (load_secrets().get("DEVPILOT_PROVIDER") or PROVIDER).strip().lower()
    if name not in PROVIDERS:
        raise ValueError(f"Unknown provider {name!r}. Choose one of: {', '.join(PROVIDERS)}.")
    return PROVIDERS[name]


def selected_model() -> str:
    """Return DEVPILOT_MODEL if set, otherwise the selected provider's model."""
    return (load_secrets().get("DEVPILOT_MODEL") or provider().model).strip()


SOCKET_TIMEOUT = 120
# A healthy endpoint answers an anchored edit in well under a minute; one still silent after
# two is wedged, not thinking. Waiting longer buys nothing, so the deadline is short and the
# attempts are many: six quick attempts beat three slow ones when the failure being retried is
# an endpoint that never answers.
DEADLINE = 120
ATTEMPTS = 6
BUDGET = 780


# Called about once a second with the seconds elapsed while a request is in flight, then with
# None when it settles, so an interface can show a live wait instead of a frozen screen.
Tick = Callable[[float | None], None]


class LLMError(RuntimeError):
    pass


# Tokens one run may use before it is stopped, unless DEVPILOT_MAX_TOKENS says otherwise.
MAX_TOKENS = 2_000_000


class BudgetExceeded(Exception):
    """The run used up its token budget.

    Deliberately not an LLMError: every retry loop retries those, and retrying here would only
    spend more of what the limit exists to protect.
    """


@dataclass
class Usage:
    """Tokens one run has used, counted from each response and checked against `limit`."""

    limit: int = 0  # 0 means no limit
    prompt: int = 0
    completion: int = 0

    @property
    def total(self) -> int:
        return self.prompt + self.completion

    def add(self, response: object) -> None:
        """Count a response's tokens, then stop the run if the limit is now passed.

        Counted after the reply, since only the reply says what it cost, so a run can finish one
        call past its limit, never more.
        """
        counts = response.get("usage") if isinstance(response, dict) else None
        if isinstance(counts, dict):
            self.prompt += _count(counts.get("prompt_tokens"))
            self.completion += _count(counts.get("completion_tokens"))
        if self.limit and self.total > self.limit:
            raise BudgetExceeded(f"The run used {self.total:,} tokens, over its limit of {self.limit:,}. "
                                 "Raise DEVPILOT_MAX_TOKENS in ~/.dev-pilot/.env to allow more.")

    def summary(self) -> dict[str, int]:
        return {"prompt": self.prompt, "completion": self.completion}


def _count(value: object) -> int:
    return value if isinstance(value, int) and value > 0 else 0


class RateLimited(LLMError):
    """The account is out of quota. Retrying only consumes more of it."""


def post(request: urllib.request.Request, deadline: int, tick: Tick | None = None) -> dict:
    """Perform the request under a wall-clock deadline.

    A socket timeout only fires when a read stalls completely. The free router can instead
    trickle bytes indefinitely, which keeps the socket alive and hangs the run with no upper
    bound — observed in practice. The request therefore runs on a daemon thread that is
    abandoned once the deadline passes, so a wedged connection cannot outlive the call or
    block interpreter exit.
    """
    outcome: dict[str, Any] = {}

    def attempt() -> None:
        try:
            with urllib.request.urlopen(request, timeout=SOCKET_TIMEOUT) as response:
                outcome["data"] = json.loads(response.read())
        except Exception as error:  # re-raised on the calling thread below
            outcome["error"] = error

    worker = threading.Thread(target=attempt, daemon=True)
    worker.start()
    began = time.monotonic()
    while worker.is_alive():
        elapsed = time.monotonic() - began
        if elapsed >= deadline:
            raise LLMError(f"{provider().label} did not respond within {deadline}s; abandoning the request.")
        worker.join(min(1.0, deadline - elapsed))
        if tick is not None and worker.is_alive():
            tick(time.monotonic() - began)
    if "error" in outcome:
        failure = outcome["error"]
        if getattr(failure, "code", None) == 429:
            raise RateLimited(provider().quota)
        raise LLMError(f"{provider().label} request failed: {failure}")
    return outcome["data"]


def complete(
    api_key: str, system: str, prompt: str, deadline: int = DEADLINE, model: str = "", tick: Tick | None = None,
    usage: Usage | None = None,
) -> str:
    """Call the selected provider's chat-completions endpoint and return the reply text."""
    service = provider()
    if not api_key:
        raise LLMError(f"{service.key} is missing. Add it to ~/.dev-pilot/.env.")
    body: dict[str, Any] = {
        "model": model or selected_model(), "temperature": 0.1,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
    }
    if service.json_mode:
        body["response_format"] = {"type": "json_object"}
    request = urllib.request.Request(
        service.url, data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", **service.headers},
    )
    data = post(request, deadline, tick=tick)
    if usage is not None:
        usage.add(data)
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as error:
        raise LLMError(f"{service.label} returned an unexpected response shape: {error}") from error
    # Reasoning models leave "content" null and put their output under "reasoning"; an
    # overloaded one returns both empty. Raising here keeps every such reply inside the retry
    # loop rather than letting a null propagate into the caller as an AttributeError.
    content = message.get("content") or message.get("reasoning") or ""
    if not isinstance(content, str) or not content.strip():
        raise LLMError(f"{service.label} returned an empty message.")
    return content


def chat(
    api_key: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], deadline: int = DEADLINE,
    tick: Tick | None = None, usage: Usage | None = None,
) -> dict[str, Any]:
    """Send a conversation with tool definitions and return the model's message.

    The message carries either `tool_calls` for the caller to run, or text in `content`. An
    empty one is raised as an error, like complete(), so the caller retries it.
    """
    service = provider()
    if not api_key:
        raise LLMError(f"{service.key} is missing. Add it to ~/.dev-pilot/.env.")
    body = {"model": selected_model(), "temperature": 0.1, "messages": messages, "tools": tools}
    request = urllib.request.Request(
        service.url, data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", **service.headers},
    )
    data = post(request, deadline, tick=tick)
    if usage is not None:
        usage.add(data)
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as error:
        raise LLMError(f"{service.label} returned an unexpected response shape: {error}") from error
    if not isinstance(message, dict) or not (message.get("tool_calls") or (message.get("content") or "").strip()):
        raise LLMError(f"{service.label} returned an empty message.")
    return message


def json_response(content: str) -> dict[str, Any]:
    """Parse a model JSON response, accepting a Markdown fence or surrounding prose.

    JSON mode makes this a plain parse on OpenAI; free models routinely wrap their JSON.
    """
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.MULTILINE).strip()
    for candidate in (cleaned, cleaned[cleaned.find("{"):cleaned.rfind("}") + 1]):
        try:
            result = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(result, dict):
            return result
    raise LLMError(f"The model returned no usable JSON object (got {content[:80]!r}).")


def brief(error: Exception) -> str:
    """Reduce a failure to the few words worth showing beside a progress line."""
    text = str(error)
    if "did not respond" in text:
        return "no response"
    if "empty message" in text:
        return "empty reply"
    if "no usable JSON" in text:
        return "reply was not JSON"
    return text.split(" request failed: ", 1)[-1][:70]


def json_call(
    api_key: str,
    system: str,
    prompt: str,
    attempts: int = ATTEMPTS,
    budget: int = BUDGET,
    shape: Callable[[dict[str, Any]], bool] | None = None,
    progress: Callable[[str], None] | None = None,
    tick: Tick | None = None,
    usage: Usage | None = None,
) -> dict[str, Any]:
    """Ask the selected provider for JSON, retrying because a model intermittently ignores the
    JSON contract entirely (the free router may pick a safety classifier, for instance).

    `shape` is checked inside the retry loop. A reply that parses but carries the wrong keys is
    just as useless as one that does not parse, and is as likely to succeed on a second
    attempt, so validating it outside the loop would throw away a whole run over one bad draw.

    Retries share one wall-clock budget so a run cannot spend attempts x deadline stalled.

    `progress` receives one line per attempt and one per outcome, naming the model, so a slow
    run reads as work in progress rather than a hang. `tick` drives a transient live wait.
    """
    say = progress or (lambda message: None)
    chosen = selected_model()
    started, failure, reason = time.monotonic(), "", ""
    for attempt in range(attempts):
        remaining = budget - (time.monotonic() - started)
        if remaining <= 0:
            break
        then = "; retrying" if attempt + 1 < attempts else ""
        # A rejected reply is retried with the reason attached. Re-sending the identical prompt
        # invites the identical mistake — the same mis-copied anchor, the same skipped file —
        # whereas naming it is usually enough to get it corrected.
        asked = f"{prompt}\n\nA previous reply to this request was rejected because {reason}. Correct that." if reason else prompt
        say(f"Asking {chosen} (attempt {attempt + 1}/{attempts})")
        began = time.monotonic()
        try:
            result = json_response(
                complete(api_key, system, asked, deadline=int(min(DEADLINE, remaining)), model=chosen, tick=tick,
                         usage=usage)
            )
        except RateLimited:
            raise  # the next attempt draws on the same account quota, so it cannot succeed either
        except LLMError as error:
            failure = f"{chosen}: {error}"
            if brief(error) == "reply was not JSON":
                reason = "it was not a single valid JSON object"
            say(f"↳ {brief(error)} after {time.monotonic() - began:.0f}s{then}")
            continue
        finally:
            if tick is not None:
                tick(None)
        # A validator rejects generically by returning False, or specifically by raising
        # ValueError with a reason, which is both shown and fed into the next attempt.
        try:
            accepted = shape is None or shape(result)
            rejection = "" if accepted else "the reply parsed but did not match the requested shape"
        except ValueError as error:
            accepted, rejection = False, str(error)
        if accepted:
            say(f"↳ answered in {time.monotonic() - began:.0f}s")
            return result
        reason, failure = rejection, f"{chosen}: {rejection}"
        say(f"↳ rejected after {time.monotonic() - began:.0f}s: {rejection}{then}")
    raise LLMError(f"The model returned no usable JSON within {budget}s. Last failure: {failure}")
