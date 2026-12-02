from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's own ~/.dev-pilot/.env and environment out of every test.

    The provider is pinned because the suite predates the provider switch and asserts
    OpenRouter's model and messages; the switch itself is covered in test_llm.py, which
    overrides this per test.
    """
    monkeypatch.setenv("DEV_PILOT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DEVPILOT_PROVIDER", "openrouter")
    monkeypatch.delenv("DEVPILOT_MODEL", raising=False)
