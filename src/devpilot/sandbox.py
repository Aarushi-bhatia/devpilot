"""Run a cloned repository's own test suite inside a disposable container.

Verifying generated code means executing the target repository's code: its test script, its
conftest, and — if dependencies are installed — the postinstall hooks of every package it
depends on. On the host that code runs as the user, with the user's environment, next to the
user's credentials. In a container it gets a throwaway filesystem, no host environment, and
no way back out, which is what makes installing dependencies safe enough to be worth doing.

The container never sees the clone itself, only a copy of its files without any git metadata.
Git on the host later reads the clone, and anything a suite could plant there — a hook, a
config key, a nested repository with its own filters — would run on the host. Blocking those
one at a time kept missing some; a copy the host never reads closes all of them.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from .config import home_dir

# Each ecosystem installs and tests in one shell invocation. Install failures are not fatal:
# a suite that runs without its optional dependencies still tells us more than no suite.
# Exit code reserved by the scripts below to mean "the test runner never installed", which is
# an environment gap rather than a failing suite and must not provoke a debugging pass.
NO_RUNNER = 123
# Printed by every recipe once installing is done and the tests themselves begin. DevPilot
# watches the output for it: the install and the tests each get their own clock, so a long first
# install (an empty cache) cannot leave a healthy suite too little time, and a suite that runs
# out of its own time is told apart from an install that never finished.
TESTS_STARTED = "__DEVPILOT_TESTS_STARTED__"
INSTALL_TIMEOUT = 600
TEST_TIMEOUT = 600

# Test dependencies are declared in at least four incompatible ways, so each is tried in turn.
# PEP 735 dependency-groups come first because pip only learned them in 25.1 and a project
# using them looks, to an older pip, exactly like a project with no test dependencies at all.
# Always `python -m pip`: the container runs as the invoking user, so the pip upgrade lands in the
# user site, and a bare `pip` would still be the image's old one — which has no --group.
PYTHON_INSTALL = (
    "python -m pip install -qU pip 2>/dev/null || true; "
    "python -m pip install -q -e . 2>/dev/null || true; "
    "python -m pip install -q --group dev 2>/dev/null "
    "|| python -m pip install -q -e '.[dev]' 2>/dev/null "
    "|| python -m pip install -q -e '.[test]' 2>/dev/null "
    "|| python -m pip install -q -r requirements-dev.txt 2>/dev/null "
    "|| python -m pip install -q -r requirements.txt 2>/dev/null || true; "
    f"python -m pytest --version >/dev/null 2>&1 || exit {NO_RUNNER}"
)

# (file that identifies the ecosystem, image, install step, test command). No -q for pytest:
# projects commonly set it in addopts already, and a second one suppresses the "N passed"
# summary that the run log and the pull request report.
RECIPES: list[tuple[str, str, str, str]] = [
    ("pyproject.toml", "python:3.12-slim", PYTHON_INSTALL, "python -m pytest"),
    ("pytest.ini", "python:3.12-slim", PYTHON_INSTALL, "python -m pytest"),
    ("package.json", "node:22-slim", "npm ci --silent || npm install --silent", "npm test"),
    ("go.mod", "golang:1.23-alpine", "go mod download", "go test ./..."),
    ("Cargo.toml", "rust:1-slim", "cargo fetch", "cargo test"),
]


def script(install: str, test: str) -> str:
    """Join a recipe into one shell invocation: install, announce the tests, run them.

    No `timeout` inside: its behaviour differs between images (GNU never escalates to a kill;
    BusyBox exits 143), so the limits are enforced from outside by run_container.
    """
    return f"{install}; echo {TESTS_STARTED}; {test}"


class SandboxError(RuntimeError):
    """The suite ran inside the container and reported failure — a defect in the change."""


class SandboxUnavailable(RuntimeError):
    """The container itself could not run. Nothing was learned about the generated change,
    so this must never be fed back to the model as though its code were at fault."""


# Docker Desktop for macOS installs its CLI here and does not always add it to PATH, which
# would otherwise make DevPilot silently fall back to unsandboxed verification.
FALLBACK_BINARIES = (
    Path.home() / ".docker/bin/docker",
    Path("/usr/local/bin/docker"),
    Path("/opt/homebrew/bin/docker"),
)


def executable() -> str | None:
    """Locate the container runtime, looking beyond PATH before giving up."""
    found = shutil.which("docker")
    if found:
        return found
    return next((str(path) for path in FALLBACK_BINARIES if path.exists()), None)


def installed() -> bool:
    """Return whether a container runtime exists at all, regardless of daemon state."""
    return executable() is not None


def available() -> bool:
    """Return whether a usable container runtime is present and its daemon is responding."""
    binary = executable()
    if binary is None:
        return False
    try:
        return subprocess.run([binary, "info"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def recipe(workspace: Path) -> tuple[str, str] | None:
    """Return the (image, script) pair for the first ecosystem this repository matches."""
    for marker, image, install, test in RECIPES:
        if (workspace / marker).exists():
            return image, script(install, test)
    return None


def cache_dir(repository: str) -> Path:
    """Return the download cache for one repository, kept between runs.

    One per repository, never shared: whatever runs in the container can write to its cache,
    so a hostile repository could plant packages there. Kept separate, it can only affect its
    own later runs, which execute that repository's code anyway. The key is the URL DevPilot was
    asked to run on — never anything read from the clone, which the container can rewrite.
    """
    normalised = repository.strip().rstrip("/").removesuffix(".git").lower()
    return home_dir() / "cache" / hashlib.sha256(normalised.encode()).hexdigest()[:16]


# Package-manager settings passed explicitly. They hold no secrets, and they make installs survive
# a flaky network: a stalled connection is abandoned after 15s and retried, rather than holding
# the whole install until the 600s verification timeout.
PACKAGE_ENV = (
    "PIP_TIMEOUT=15",
    "PIP_RETRIES=10",
    "PIP_DISABLE_PIP_VERSION_CHECK=1",
    "PIP_CACHE_DIR=/cache/pip",
    "npm_config_cache=/cache/npm",
)


def copy_tree(source: Path, destination: Path) -> Path:
    """Copy a work tree for the container, leaving out every .git folder or file at any depth.

    Compared without case, since on macOS .GIT is the same folder. Symlinks are copied as links:
    one pointing outside the clone names a host path that does not exist inside the container.
    """
    shutil.copytree(source, destination, symlinks=True,
                    ignore=lambda directory, names: [name for name in names if name.lower() == ".git"])
    return destination


def remove(path: Path) -> None:
    """Delete a copy completely, even parts the suite made unreadable or undeletable.

    The container runs as the user, so anything it wrote the user may change back: permissions
    are restored top-down before removing, so no copy is left behind in ~/.dev-pilot/sandbox.
    """
    if not path.exists():
        return
    try:
        os.chmod(path, stat.S_IRWXU)
        for root, directories, _ in os.walk(path):
            for directory in directories:
                full = os.path.join(root, directory)
                if not os.path.islink(full):
                    os.chmod(full, stat.S_IRWXU)
    except OSError:
        pass
    shutil.rmtree(path, ignore_errors=True)


def kill(name: str) -> None:
    """Stop a container by name. Killing `docker run` on a timeout leaves the container running."""
    try:
        subprocess.run([executable() or "docker", "kill", name], capture_output=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        pass


def arguments(workspace: Path, image: str, script: str, uid: int, gid: int, binary: str = "docker",
              cache: Path | None = None, name: str | None = None) -> list[str]:
    """Build the container invocation. Every flag here is load-bearing, so they are listed
    with their reason rather than folded into one line."""
    return [
        binary, "run", "--rm",
        # Named so that it can be stopped: on a timeout only the docker client is killed.
        *(["--name", name] if name else []),
        # A minimal init as PID 1, so the suite is not PID 1 and signals reach it normally.
        "--init",
        # Only the copy of the clone is visible. The host filesystem, ~/.dev-pilot/.env and the
        # clone that host git reads are not mounted, so nothing inside can read or change them.
        "--volume", f"{workspace}:/work",
        "--workdir", "/work",
        # This repository's own download cache, so a second run does not fetch everything again.
        *(["--volume", f"{cache}:/cache"] if cache is not None else []),
        # Only these values are passed: the host environment is not inherited, so no token
        # reaches the container.
        "--env", "HOME=/tmp",
        "--env", "CI=true",
        *[item for pair in (("--env", value) for value in PACKAGE_ENV) for item in pair],
        # Write as the invoking user so the copy can be removed afterwards without root.
        "--user", f"{uid}:{gid}",
        # A test suite needs no privileges of any kind.
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        # Bound the blast radius of a runaway or hostile suite.
        "--memory", "2g",
        "--pids-limit", "512",
        "--cpus", "2",
        # A plain shell, not a login one: a login shell resets PATH and loses go and cargo.
        image, "sh", "-c", script,
    ]


def run_container(argv: list[str], install_timeout: int, test_timeout: int,
                  stop: Callable[[], None]) -> tuple[int, str]:
    """Run the container and return its exit code and output, enforcing each phase's limit.

    The install has `install_timeout` until TESTS_STARTED appears; from then on the tests have
    `test_timeout`. Running out of either calls `stop` (which kills the container) and raises:
    an unfinished install is a skip, since nothing was learned about the change; tests that
    never finish most likely hang, which is the model's to fix.
    """
    process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    lines: list[str] = []
    started: list[float] = []

    def read() -> None:
        for line in process.stdout:
            lines.append(line)
            if not started and TESTS_STARTED in line:
                started.append(time.monotonic())

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    began = time.monotonic()
    try:
        while process.poll() is None:
            now = time.monotonic()
            if not started and now - began > install_timeout:
                raise SandboxUnavailable(f"installing the test dependencies took longer than {install_timeout}s")
            if started and now - started[0] > test_timeout:
                tail = "".join(lines).split(TESTS_STARTED, 1)[-1][-6000:]
                raise SandboxError(f"Sandboxed tests did not finish within {test_timeout}s; the change may hang:\n{tail}")
            time.sleep(0.2)
    except (SandboxUnavailable, SandboxError):
        stop()
        process.kill()  # the docker client; the container itself was stopped above
        process.wait(timeout=30)
        raise
    reader.join(timeout=10)
    return process.returncode, "".join(lines)


def verify(workspace: Path, uid: int, gid: int, cache_key: str | None = None, timeout: int = TEST_TIMEOUT,
           install_timeout: int = INSTALL_TIMEOUT) -> str:
    """Install dependencies and run the repository's suite inside a container.

    Returns the captured output on success. Raises SandboxError when the suite fails, which
    the caller treats as a genuine defect in the generated change — unlike a missing
    toolchain on the host, which is not the model's fault and is reported as a skip.
    """
    selected = recipe(workspace)
    if selected is None:
        return "No supported test configuration found."
    image, command = selected
    # Without a repository to key it on, the clone itself is the key: a cache used by one run.
    cache = cache_dir(cache_key or str(workspace.resolve()))
    cache.mkdir(parents=True, exist_ok=True)
    # Under DevPilot's home, which Docker Desktop shares with its VM by default.
    scratch = home_dir() / "sandbox"
    scratch.mkdir(parents=True, exist_ok=True)
    holder = Path(tempfile.mkdtemp(prefix="run-", dir=scratch))
    name = f"devpilot-{uuid.uuid4().hex[:12]}"
    try:
        copy = copy_tree(workspace, holder / "work")
        returncode, output = run_container(
            arguments(copy, image, command, uid, gid, executable() or "docker", cache, name),
            install_timeout, timeout, lambda: kill(name),
        )
    except (OSError, shutil.Error) as error:
        raise SandboxUnavailable(f"the container could not run ({error})") from error
    finally:
        remove(holder)
    output = output.strip()
    installed, marker, tested = output.partition(TESTS_STARTED)
    if marker and returncode not in (125, NO_RUNNER):
        # The tests ran: from the marker on is their output. On a pass the install log is noise;
        # on a failure its end stays, since an install that failed quietly (npm ERR!, a go mod
        # download that could not reach its proxy) is often the cause of the failing tests.
        installed, tested = installed.strip(), tested.strip()
        output = (f"Install log (end):\n{installed[-INSTALL_TAIL:]}\n\nTest output:\n{tested}"
                  if returncode and installed else tested)
    if returncode == 125:
        # Docker's own exit code for "the container never started": bad image, pull failure,
        # daemon gone. The generated change was never executed.
        raise SandboxUnavailable(f"the container never started:\n{output[-2000:]}")
    if returncode == NO_RUNNER:
        raise SandboxUnavailable("the repository's test dependencies could not be installed")
    if returncode:
        raise SandboxError(f"Sandboxed tests failed ({returncode}):\n{output[-6000:]}")
    return f"Sandboxed tests passed in {image}:\n{without_progress(output)[-4000:]}"


# pytest's progress rows: "......F.s [ 37%]". On a pass they say nothing the tally does not.
# Without -q each row starts with its test file: "tests/test_app.py ....   [ 50%]".
PROGRESS_ROW = re.compile(r"(?:\S+\s+)?[.sxXEF]+\s*\[\s*\d+%\]")
INSTALL_TAIL = 1_500  # characters of the install log kept beside failing tests


def without_progress(output: str) -> str:
    return "\n".join(line for line in output.splitlines() if not PROGRESS_ROW.fullmatch(line.strip())).strip()
