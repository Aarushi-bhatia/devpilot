from __future__ import annotations

import os
import time
from pathlib import Path


ENV_TEMPLATE = """# Required for live DevPilot runs. Keep this file private.
GITHUB_TOKEN=
# Only the selected provider's key is needed: PROVIDER in src/devpilot/llm.py picks it.
OPENAI_API_KEY=
OPENROUTER_API_KEY=
# Optional: openai or openrouter, overriding PROVIDER without editing code.
# DEVPILOT_PROVIDER=
# Optional: stop a run once it has used this many tokens (0 for no limit). Default 2000000.
# DEVPILOT_MAX_TOKENS=
"""


def home_dir() -> Path:
    """Return DevPilot's user-owned application directory."""
    return Path(os.environ.get("DEV_PILOT_HOME", Path.home() / ".dev-pilot")).expanduser()


def database_path() -> Path:
    return home_dir() / "runs.sqlite3"


def env_path() -> Path:
    return home_dir() / ".env"


def initialize() -> tuple[Path, bool]:
    """Create the DevPilot home and a private secrets template, without overwriting user data.

    There is deliberately no settings file: the provider is chosen in code (or by one .env
    entry) and the debug budget is fixed, so exposing more as configuration would only invite
    breaking those guarantees. Secrets are the one thing a user must supply, and they live in
    .env alone.
    """
    directory = home_dir()
    created = not directory.exists()
    directory.mkdir(parents=True, exist_ok=True)
    secrets = env_path()
    if not secrets.exists():
        secrets.write_text(ENV_TEMPLATE, encoding="utf-8")
        secrets.chmod(0o600)
    return directory, created


def load_secrets() -> dict[str, str]:
    """Load a minimal dotenv file without adding a runtime dependency."""
    values: dict[str, str] = {}
    if env_path().exists():
        for line in env_path().read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("\"'")
    return {**values, **{key: value for key, value in os.environ.items() if value}}


def reclaimable(keep: set[str]) -> list[tuple[Path, int]]:
    """Return cloned workspaces eligible for deletion, with their size in bytes.

    Verification installs the target repository's dependencies into the clone, so these grow
    far faster than the shallow clone alone suggests.
    """
    found = []
    for path in sorted(workspaces_dir().iterdir()):
        if path.is_dir() and path.name not in keep:
            found.append((path, size_of(path)))
    # Sandbox copies are deleted after every run; any left are from a run that was killed. One
    # changed in the last hour may belong to a run still going, so it is left alone.
    sandbox = home_dir() / "sandbox"
    if sandbox.is_dir():
        cutoff = time.time() - 3600
        for path in sorted(sandbox.iterdir()):
            if path.is_dir() and path.stat().st_mtime < cutoff:
                found.append((path, size_of(path)))
    return found


def size_of(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file() and not item.is_symlink())


def workspaces_dir() -> Path:
    path = home_dir() / "workspaces"
    path.mkdir(parents=True, exist_ok=True)
    return path
