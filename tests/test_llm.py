"""The provider switch: one setting decides the address, key, models and messages."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path

import pytest
from typer.testing import CliRunner

from devpilot import cli, llm


def sent(monkeypatch: pytest.MonkeyPatch) -> list:
    requests: list = []

    def capture(request, deadline, **_):
        requests.append(request)
        return {"choices": [{"message": {"content": '{"plan":["a"]}'}}]}

    monkeypatch.setattr(llm, "post", capture)
    return requests


def test_the_code_constant_decides_when_nothing_overrides_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEVPILOT_PROVIDER")
    assert llm.provider().name == llm.PROVIDER
    monkeypatch.setattr(llm, "PROVIDER", "openrouter")
    assert llm.provider().name == "openrouter"


def test_the_env_file_overrides_the_code_constant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEVPILOT_PROVIDER")
    monkeypatch.setattr(llm, "PROVIDER", "openai")
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("DEVPILOT_PROVIDER=openrouter\n", encoding="utf-8")
    assert llm.provider().name == "openrouter"


def test_an_unknown_provider_names_the_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEVPILOT_PROVIDER", "gemini")
    with pytest.raises(ValueError, match="openai, openrouter"):
        llm.provider()


@pytest.mark.parametrize("name, url, title, json_mode", [
    ("openai", "https://api.openai.com/v1/chat/completions", None, True),
    ("openrouter", "https://openrouter.ai/api/v1/chat/completions", "DevPilot", False),
])
def test_requests_go_to_the_selected_provider(
    monkeypatch: pytest.MonkeyPatch, name: str, url: str, title, json_mode: bool,
) -> None:
    monkeypatch.setenv("DEVPILOT_PROVIDER", name)
    requests = sent(monkeypatch)
    llm.json_call("secret", "s", "p")
    request = requests[0]
    body = json.loads(request.data)
    assert request.full_url == url
    assert request.get_header("Authorization") == "Bearer secret"
    assert request.get_header("X-title") == title
    assert body["model"] == llm.PROVIDERS[name].model
    assert ("response_format" in body) is json_mode


def test_devpilot_model_overrides_the_providers_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEVPILOT_PROVIDER", "openai")
    monkeypatch.setenv("DEVPILOT_MODEL", "some-other-model")
    requests = sent(monkeypatch)
    llm.json_call("k", "s", "p")
    assert json.loads(requests[0].data)["model"] == "some-other-model"


def test_a_missing_key_names_the_selected_providers_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEVPILOT_PROVIDER", "openai")
    with pytest.raises(llm.LLMError, match="OPENAI_API_KEY is missing"):
        llm.complete("", "s", "p")


def test_a_rate_limit_explains_the_selected_providers_quota(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEVPILOT_PROVIDER", "openai")

    def refuse(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 429, "Too Many Requests", {}, None)

    monkeypatch.setattr(llm.urllib.request, "urlopen", refuse)
    with pytest.raises(llm.RateLimited, match="platform.openai.com"):
        llm.json_call("k", "s", "p")


def test_a_failed_attempt_retries_the_same_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEVPILOT_PROVIDER", "openai")
    replies = iter(["not json", '{"plan":["a"]}'])
    monkeypatch.setattr(llm, "complete", lambda *a, **k: next(replies))
    lines: list[str] = []
    llm.json_call("k", "s", "p", progress=lines.append)
    assert lines[0].startswith("Asking gpt-4.1")
    assert "; retrying" in lines[1] and "next model" not in lines[1]


def test_the_cli_requires_only_the_selected_providers_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEVPILOT_PROVIDER", "openai")
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("OPENROUTER_API_KEY", "present but not the selected provider")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = CliRunner().invoke(cli.app, ["run", "https://github.com/o/r", "--issue", "1"])
    assert result.exit_code == 1
    assert "OPENAI_API_KEY" in result.output


def test_the_cli_rejects_an_unknown_provider_without_a_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEVPILOT_PROVIDER", "gemini")
    result = CliRunner().invoke(cli.app, ["run", "https://github.com/o/r", "--issue", "1"])
    assert result.exit_code == 1
    assert "Unknown provider" in result.output
    assert "Traceback" not in result.output
