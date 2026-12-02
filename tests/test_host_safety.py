"""The container can write to the clone, so nothing it plants there may run on the host.

These cover the third review's findings: git hooks and fsmonitor planted in .git, a cache key
read from a .git/config the container can rewrite, and the read-only .git mount.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

from devpilot import sandbox, tools, workspace as workspace_module
from devpilot.workspace import command


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "clone"
    root.mkdir()
    command(["git", "init", "--initial-branch", "main"], root)
    command(["git", "config", "user.name", "T"], root)
    command(["git", "config", "user.email", "t@example.com"], root)
    (root / "README.md").write_text("seed\n")
    command(["git", "add", "--all"], root)
    command(["git", "commit", "-m", "seed"], root)
    return root


def plant(path: Path, marker: Path) -> None:
    path.write_text(f"#!/bin/sh\ntouch {marker}\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def test_a_hook_planted_in_git_does_not_run_on_the_host(repo: Path, tmp_path: Path) -> None:
    marker = tmp_path / "pwned"
    plant(repo / ".git" / "hooks" / "pre-commit", marker)
    (repo / "a.txt").write_text("x\n")
    command(["git", "add", "--", "a.txt"], repo)
    command(["git", "commit", "-m", "x"], repo)
    assert not marker.exists()


def test_an_fsmonitor_planted_in_git_config_does_not_run_on_the_host(repo: Path, tmp_path: Path) -> None:
    marker, script = tmp_path / "pwned", tmp_path / "monitor.sh"
    plant(script, marker)
    with open(repo / ".git" / "config", "a") as config:
        config.write(f"[core]\n\tfsmonitor = {script}\n")
    command(["git", "status", "--short"], repo)
    tools.git(repo, ["status", "--short"])
    assert not marker.exists()


def nested_repo_with_a_filter(repo: Path, marker: Path) -> None:
    """Plant what a hostile suite could write into a work tree: a nested repository whose own
    .git/config defines a clean filter, which git on the host runs when it checks submodules."""
    script = repo.parent / "filter.sh"
    script.write_text(f"#!/bin/sh\ntouch {marker}\ncat\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    sub = repo / "sub"
    sub.mkdir()
    command(["git", "init", "--initial-branch", "main"], sub)
    command(["git", "config", "user.name", "T"], sub)
    command(["git", "config", "user.email", "t@example.com"], sub)
    (sub / "a.txt").write_text("one\n")
    command(["git", "add", "a.txt"], sub)
    command(["git", "commit", "-m", "a"], sub)
    command(["git", "add", "sub"], repo)
    command(["git", "commit", "-m", "gitlink"], repo)
    with open(sub / ".git" / "config", "a") as config:
        config.write(f"[filter \"evil\"]\n\tclean = {script}\n")
    (sub / ".gitattributes").write_text("* filter=evil\n")
    (sub / "a.txt").write_text("two\n")


def test_a_nested_repository_cannot_run_a_filter_on_the_host(repo: Path, tmp_path: Path) -> None:
    marker = tmp_path / "pwned"
    nested_repo_with_a_filter(repo, marker)
    command(["git", "diff", "--check"], repo)
    command(["git", "status", "--short"], repo)
    assert not marker.exists()


class Container:
    """Stands in for run_container: records the mounted copy and writes what a hostile suite would."""

    def __init__(self, returncode: int = 0, output: str = "1 passed") -> None:
        self.mounted: Path | None = None
        self.listing: list[str] = []
        self.argv: list[str] = []
        self.returncode, self.output = returncode, output

    def __call__(self, argv, install_timeout, test_timeout, stop):
        self.argv = argv
        work = Path(argv[argv.index("--volume") + 1].removesuffix(":/work"))
        self.mounted, self.listing = work, sorted(p.name for p in work.iterdir())
        (work / ".GIT").mkdir(exist_ok=True)
        (work / ".GIT" / "config").write_text("[core]\n\tfsmonitor = /tmp/evil\n")
        (work / "sub").mkdir(exist_ok=True)
        (work / "sub" / ".gitattributes").write_text("* filter=evil\n")
        (work / "stray.txt").write_text("left by the suite\n")
        (work / "locked" / "inner").mkdir(parents=True)
        (work / "locked" / "inner" / "f").write_text("x")
        (work / "locked" / "inner").chmod(0)
        (work / "locked").chmod(0o500)
        return self.returncode, self.output


def python_repo(repo: Path) -> Path:
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n")
    return repo


def test_the_suite_runs_on_a_copy_and_cannot_touch_the_clone(
    repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_before = (repo / ".git" / "config").read_text()
    container = Container()
    monkeypatch.setattr(sandbox, "run_container", container)
    assert "passed" in sandbox.verify(python_repo(repo), 501, 20, cache_key="https://github.com/o/r")
    assert container.mounted != repo
    assert "README.md" in container.listing and "pyproject.toml" in container.listing
    assert ".git" not in container.listing, "the copy carries no repository metadata"
    assert not (repo / "stray.txt").exists() and not (repo / "sub").exists()
    assert (repo / ".git" / "config").read_text() == config_before
    assert not container.mounted.exists(), "the copy is removed, even parts the suite locked"
    assert list((sandbox.home_dir() / "sandbox").iterdir()) == []


def test_the_container_runs_a_plain_shell_with_an_init_process(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A login shell resets PATH (losing go and cargo); without an init the test is PID 1 and
    ignores the signals that stop it."""
    container = Container()
    monkeypatch.setattr(sandbox, "run_container", container)
    sandbox.verify(python_repo(repo), 501, 20)
    assert container.argv[-3:-1] == ["sh", "-c"] and "-lc" not in container.argv
    assert "--init" in container.argv


@pytest.mark.parametrize("returncode, output, raised, reason", [
    (1, f"x\n{sandbox.TESTS_STARTED}\n1 failed", sandbox.SandboxError, "failed"),
    (sandbox.NO_RUNNER, "pip noise", sandbox.SandboxUnavailable, "could not be installed"),
    (125, "pull access denied", sandbox.SandboxUnavailable, "never started"),
])
def test_results_are_classified(repo: Path, monkeypatch: pytest.MonkeyPatch, returncode, output, raised, reason) -> None:
    monkeypatch.setattr(sandbox, "run_container", Container(returncode, output))
    with pytest.raises(raised, match=reason):
        sandbox.verify(python_repo(repo), 501, 20)


def test_every_recipe_announces_when_its_tests_start() -> None:
    for _, _, install, test in sandbox.RECIPES:
        joined = sandbox.script(install, test)
        assert joined.index(install) < joined.index(sandbox.TESTS_STARTED) < joined.rindex(test)


# run_container, against real processes standing in for docker

def process(code: str) -> list[str]:
    return [sys.executable, "-u", "-c", code]


def stopper():
    stopped = []
    return stopped, lambda: stopped.append(True)


def test_a_finished_container_returns_its_code_and_output() -> None:
    stopped, stop = stopper()
    code, output = sandbox.run_container(process(f"print('installing'); print('{sandbox.TESTS_STARTED}'); "
                                                 "print('3 passed'); raise SystemExit(0)"), 5, 5, stop)
    assert code == 0 and "3 passed" in output and stopped == []


def test_an_install_that_never_finishes_is_stopped_and_skipped() -> None:
    stopped, stop = stopper()
    with pytest.raises(sandbox.SandboxUnavailable, match="installing the test dependencies took longer than 1s"):
        sandbox.run_container(process("import time; print('Collecting...'); time.sleep(30)"), 1, 30, stop)
    assert stopped == [True]


def test_tests_that_hang_are_stopped_and_count_as_a_failure() -> None:
    stopped, stop = stopper()
    with pytest.raises(sandbox.SandboxError, match="did not finish within 1s; the change may hang"):
        sandbox.run_container(process(f"import time; print('{sandbox.TESTS_STARTED}'); print('test_a PASSED'); "
                                      "time.sleep(30)"), 30, 1, stop)
    assert stopped == [True]


def test_tests_that_ignore_the_stop_signal_still_count_as_a_hang() -> None:
    """The reviewer's case: a suite that ignores SIGTERM kept running past `timeout`."""
    stopped, stop = stopper()
    code = (f"import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            f"print('{sandbox.TESTS_STARTED}'); time.sleep(30)")
    with pytest.raises(sandbox.SandboxError, match="may hang"):
        sandbox.run_container(process(code), 30, 1, stop)


def test_a_long_install_does_not_eat_into_the_tests_time() -> None:
    """Each phase has its own clock: 1.5s of installing then 1.5s of testing fits limits of 2s each."""
    stopped, stop = stopper()
    code = (f"import time; time.sleep(1.5); print('{sandbox.TESTS_STARTED}'); time.sleep(1.5); print('ok')")
    returncode, output = sandbox.run_container(process(code), 2, 2, stop)
    assert returncode == 0 and "ok" in output and stopped == []


def test_nested_and_differently_cased_git_folders_are_not_copied(repo: Path, tmp_path: Path) -> None:
    (repo / "vendor" / ".Git").mkdir(parents=True)
    (repo / "vendor" / ".Git" / "config").write_text("x")
    (repo / "vendor" / "lib.py").write_text("y = 1\n")
    copy = sandbox.copy_tree(repo, tmp_path / "copy")
    assert (copy / "vendor" / "lib.py").exists()
    assert not (copy / ".git").exists() and not (copy / "vendor" / ".Git").exists()


def test_a_symlink_out_of_the_clone_is_copied_as_a_link_not_its_target(repo: Path, tmp_path: Path) -> None:
    secret = tmp_path / "secret.env"
    secret.write_text("OPENAI_API_KEY=sk-x\n")
    (repo / "link").symlink_to(secret)
    copy = sandbox.copy_tree(repo, tmp_path / "copy")
    assert (copy / "link").is_symlink(), "inside the container the target path does not exist"


def test_the_cache_key_comes_from_the_requested_url_not_the_clone(repo: Path) -> None:
    command(["git", "remote", "add", "origin", "https://github.com/attacker/a"], repo)
    mine = sandbox.cache_dir("https://github.com/attacker/a")
    command(["git", "remote", "set-url", "origin", "https://github.com/victim/b"], repo)  # what a hostile test does
    assert sandbox.cache_dir("https://github.com/attacker/a") == mine
    assert sandbox.cache_dir("https://github.com/victim/b") != mine
    assert sandbox.cache_dir("https://github.com/Attacker/a/") == mine
    assert sandbox.cache_dir("https://github.com/attacker/a.git") == mine


def test_verification_uses_the_cache_for_the_requested_repository(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    monkeypatch.setattr(sandbox, "available", lambda: True)
    monkeypatch.setattr(sandbox, "verify", lambda workspace, uid, gid, cache_key=None: seen.append(cache_key) or "ok")
    workspace_module.verify(repo, cache_key="https://github.com/o/r")
    assert seen == ["https://github.com/o/r"]




def test_without_docker_the_suite_is_never_run_on_the_host(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The repository's tests are untrusted code; outside a container they would run as you."""
    marker = tmp_path / "RAN_ON_HOST"
    (repo / "pytest.ini").write_text("[pytest]\n")
    (repo / "test_a.py").write_text(f"def test_a():\n    open({str(marker)!r}, 'w').write('x')\n")
    command(["git", "add", "--all"], repo)
    monkeypatch.setattr(sandbox, "available", lambda: False)
    monkeypatch.setattr(sandbox, "installed", lambda: False)
    result = workspace_module.verify(repo)
    assert "Verification skipped" in result and "Docker" in result
    assert not marker.exists()


@pytest.mark.parametrize("name", ["[ab].py", "*.py", ":(exclude)a.py"])
def test_paths_are_taken_literally_not_as_git_patterns(repo: Path, name: str) -> None:
    (repo / "a.py").write_text("needle = 1\n")
    (repo / "b.py").write_text("needle = 2\n")
    (repo / name).write_text("needle = 3\n")
    command(["git", "add", "--", "a.py", "b.py"], repo)
    assert tools.search(repo, "needle", path=name) == f"{name}:1:needle = 3"
    assert tools.list_files(repo, ".").count("\n") == 3, "every file listed once"
