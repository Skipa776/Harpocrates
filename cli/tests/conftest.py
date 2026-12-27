"""Fixtures shared by every test.

SEC-08: paths.home() reads the password database, never $HOME, so a test that moves HOME to a temp folder would
reach the real home folder. The autouse fixture below makes paths.home() follow $HOME again, which keeps every
existing test inside the fixture home it sets. The SEC-08 tests opt out (pytest.mark.passwd_home) and fake the
password database instead. A child process cannot be patched from here: child_python() builds a command that
makes the same patch before it runs a module.

Two more nets keep the suite off the real home folder: every test starts with a made-up $HOME, and a session fixture
fails the run if the real ~/.harpo, ~/.harpocrates, ~/.claude/settings.json or ~/.codex/config.toml changed
(_real_home.py; test_sec_08_real_home_guard.py).
"""
from __future__ import annotations

import pwd
import sys
from pathlib import Path
from types import SimpleNamespace

import _real_home
import pytest

from Harpocrates import paths

# The product has no switch: the text model is the only verifier (text_plan.enabled() is always True). The older
# verifier is still reachable from tests, so every test that is not marked `text_only` gets the old switch
# (HARPO_TEXT_MODEL=1 turns the text model on, anything else keeps the older verifier). The replacement is session-wide
# and set before any module- or class-scoped fixture runs, and the child processes of child_python() get the same one.
_RUN_MODULE = (
    "import pathlib, os, runpy, sys\n"
    "import Harpocrates.paths\n"
    "Harpocrates.paths.home = lambda: pathlib.Path(os.environ['HOME'])\n"
    "from Harpocrates import envvars\n"
    "from Harpocrates.ml import text_plan\n"
    "text_plan.enabled = lambda: envvars.getenv('TEXT_MODEL') == '1'\n"
    "runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)\n"
)
_REAL_ENABLED = None  # text_plan.enabled as the product defines it, kept for the tests marked text_only


def _legacy_switch() -> bool:
    """The switch as it was before the text model became the only verifier."""
    from Harpocrates import envvars

    return envvars.getenv("TEXT_MODEL") == "1"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "text_only: tests the product's text-model behaviour; keeps text_plan.enabled real")


@pytest.fixture(scope="session", autouse=True)
def _text_model_switch():
    """Replace text_plan.enabled for the whole run (see the comment above _RUN_MODULE). Session scope matters: a
    module-scoped fixture (test_hooks_grants.py `kinds`) runs before any function-scoped fixture and would see the product's
    switch otherwise."""
    global _REAL_ENABLED
    from Harpocrates.ml import text_plan

    _REAL_ENABLED = text_plan.enabled
    patch = pytest.MonkeyPatch()
    patch.setattr(text_plan, "enabled", _legacy_switch)
    yield
    patch.undo()


@pytest.fixture(autouse=True)
def _no_model_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """`harpo install` would fetch the 130 MB text model: every test skips that step (an install-time variable; it
    cannot weaken the guard). The tests of the step itself delete the variable."""
    monkeypatch.setenv("HARPO_INSTALL_MODEL", "0")


@pytest.fixture(autouse=True)
def _text_model_product_state(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Per test: the product's switch for `text_only` tests, and a clean planner state (the hook sets `deadline` and
    the REVIEW reasons are kept per process; neither may leak into the next test)."""
    from Harpocrates.ml import text_plan

    if request.node.get_closest_marker("text_only") is not None:
        monkeypatch.setattr(text_plan, "enabled", _REAL_ENABLED)
    monkeypatch.setattr(text_plan, "deadline", None)
    monkeypatch.setattr(text_plan, "_reasons", set())


@pytest.fixture(scope="session", autouse=True)
def _real_home_untouched():
    """Fail the run if any test changed the real home's ~/.harpo, ~/.harpocrates, ~/.claude/settings.json or
    ~/.codex/config.toml (a read-only snapshot, mtime, mode, size and SHA-256, before the first test and after the last)."""
    before = _real_home.snapshot()
    yield
    moved = _real_home.changed(before, _real_home.snapshot())
    assert not moved, f"a test touched the real home folder: {moved}"


@pytest.fixture(autouse=True)
def _isolated_home(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch,
                   tmp_path_factory: pytest.TempPathFactory) -> None:
    """Start every test with a made-up $HOME, so code that follows it (the agent config files that `harpo install`
    edits, a bare Path.home()) cannot reach the real one. A test that needs another sets it itself. The integration
    tests (they build and install a wheel) keep the real $HOME for pip and its caches."""
    if request.node.get_closest_marker("integration") is None:
        monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))


@pytest.fixture(autouse=True)
def _home_follows_env(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch,
                      tmp_path_factory: pytest.TempPathFactory) -> None:
    """Make paths.home() return $HOME for this test.

    A test marked passwd_home keeps the real paths.home() (the password database) and fakes that database instead,
    to a made-up folder; it can fake its own folder on top, but it can never reach the real home."""
    if request.node.get_closest_marker("passwd_home") is None:
        monkeypatch.setattr(paths, "home", lambda: Path.home())
    else:
        made_up = str(tmp_path_factory.mktemp("made-up-passwd-home"))
        monkeypatch.setattr(pwd, "getpwuid", lambda uid: SimpleNamespace(pw_dir=made_up))


@pytest.fixture
def child_python():
    """A function (module, *args) -> argv that runs `python -m module args` with paths.home() following $HOME."""
    def build(module: str, *args: str) -> list[str]:
        return [sys.executable, "-c", _RUN_MODULE, module, *args]

    return build
