"""The text model step of `harpo install` and the `harpo model` commands, and the doctor's "text model" check.

Every test runs with a made-up HOME and PATH limited to a temp bin dir. `text_store.install` is replaced with a recorder
unless a test needs the real store. Nothing is downloaded and no real agent is started.
"""
from __future__ import annotations

from pathlib import Path

import os
import pytest
from typer.testing import CliRunner

from Harpocrates import guard
from Harpocrates.cli import app
from Harpocrates.ml import text_store

# the real model folder for the tests that need it: set HARPO_TEST_MODEL_DIR; they are skipped without it
BUNDLE = Path(os.environ.get("HARPO_TEST_MODEL_DIR") or "/nonexistent/harpo-test-model")


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    h = tmp_path / "home"
    (h / ".claude").mkdir(parents=True)
    (h / ".codex").mkdir()
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))  # no real claude or codex can be found
    monkeypatch.delenv("HARPO_INSTALL_MODEL", raising=False)
    monkeypatch.delenv("HARPOCRATES_INSTALL_MODEL", raising=False)
    for name in ("HARPO_TEXT_MODEL_DIR", "HARPOCRATES_TEXT_MODEL_DIR"):  # the doctor checks the made-up home's folder
        monkeypatch.delenv(name, raising=False)
    yield h
    guard.stop_gate(guard.Files(h / ".harpo"))


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> list:
    """Replaces text_store.install with a recorder; returns the list of sources it was called with."""
    calls: list = []

    def fake_install(source=None, self_test=True):
        calls.append(source)
        return "installed"

    monkeypatch.setattr(text_store, "install", fake_install)
    return calls


def _by_name(checks):
    return {c.name: c for c in checks}


def test_model_install_from_passes_the_source_and_prints_the_outcome(home: Path, recorder: list) -> None:
    result = CliRunner().invoke(app, ["model", "install", "--from", "/some/source"])
    assert result.exit_code == 0, result.output
    assert recorder == ["/some/source"]
    assert "Text model installed" in result.output


def test_model_install_failure_exits_1_with_the_reason(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(source=None, self_test=True):
        raise text_store.StoreError("tokenizer.json is missing from the archive")

    monkeypatch.setattr(text_store, "install", refuse)
    result = CliRunner().invoke(app, ["model", "install", "--from", "/x.zip"])
    assert result.exit_code == 1
    assert "Text model not installed" in result.output
    assert "tokenizer.json is missing from the archive" in result.output


def test_install_claude_code_no_model_skips_the_model_step(home: Path, recorder: list) -> None:
    result = CliRunner().invoke(app, ["install", "--claude-code", "--no-model"])
    assert result.exit_code == 0, result.output
    assert recorder == []
    assert "run `harpo model install`" in result.output


def test_install_env_switch_off_skips_the_model_step(home: Path, recorder: list, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HARPO_INSTALL_MODEL", "0")
    result = CliRunner().invoke(app, ["install", "--claude-code"])
    assert result.exit_code == 0, result.output
    assert recorder == []


def test_install_claude_code_model_from_passes_the_source(home: Path, recorder: list) -> None:
    result = CliRunner().invoke(app, ["install", "--claude-code", "--model-from", "/some/source"])
    assert result.exit_code == 0, result.output
    assert recorder == ["/some/source"]


def test_install_dry_run_does_not_install_the_model(home: Path, recorder: list) -> None:
    result = CliRunner().invoke(app, ["install", "--claude-code", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert recorder == []
    assert "would be installed" in result.output


def test_failed_model_step_exits_1_after_the_harness_report(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(source=None, self_test=True):
        raise text_store.StoreError("the download failed")

    monkeypatch.setattr(text_store, "install", refuse)
    result = CliRunner().invoke(app, ["install", "--claude-code"])
    assert result.exit_code == 1
    assert (home / ".claude" / "settings.json").exists()  # the harness step ran first
    assert "Text model not installed" in result.output


def test_model_remove_reports_then_nothing(home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    synthetic = {name: f"synthetic {name}".encode() for name in text_store.NAMES}
    monkeypatch.setattr(text_store, "expected",
                        lambda: {name: hashlib.sha256(data).hexdigest() for name, data in synthetic.items()})
    source = tmp_path / "source"
    source.mkdir()
    for name, data in synthetic.items():
        (source / name).write_bytes(data)
    text_store.install(str(source), self_test=False)
    result = CliRunner().invoke(app, ["model", "remove"])
    assert result.exit_code == 0, result.output
    assert "Removed the text model" in result.output
    result = CliRunner().invoke(app, ["model", "remove"])
    assert result.exit_code == 0 and "nothing to remove" in result.output


def test_doctor_without_a_model_fails_and_names_the_fix(home: Path, tmp_path: Path) -> None:
    text = _by_name(guard.doctor(tmp_path, environ={}))["text model"]
    assert text.status == "fail"
    assert text.detail.startswith("not installed")
    assert "harpo model install" in text.detail


@pytest.mark.parametrize("outcome, restart", [("installed", True), ("already installed", False)])
def test_model_install_prints_the_restart_note_only_after_a_new_install(home: Path, monkeypatch: pytest.MonkeyPatch,
                                                                       outcome: str, restart: bool) -> None:
    monkeypatch.setattr(text_store, "install", lambda source=None, self_test=True: outcome)
    result = CliRunner().invoke(app, ["model", "install", "--from", "/x"])
    assert result.exit_code == 0, result.output
    assert ("Restart running agent sessions" in result.output) is restart


def test_install_remove_only_checks_the_folder_exists(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_hashing(folder=None):
        raise AssertionError("the remove branch hashed the model")

    monkeypatch.setattr(text_store, "verify", no_hashing)
    monkeypatch.setattr(text_store.paths, "state_dir", no_hashing)  # the dry-run style lookup must not create it
    result = CliRunner().invoke(app, ["install", "--claude-code", "--remove"])
    assert result.exception is None or isinstance(result.exception, SystemExit), repr(result.exception)
    assert "Traceback" not in result.output


def test_install_with_an_unusable_model_folder_exits_without_a_traceback(home: Path) -> None:
    models = text_store.paths.peek_state_dir() / "models"
    models.parent.mkdir(parents=True, exist_ok=True)
    models.write_bytes(b"not a folder")
    result = CliRunner().invoke(app, ["install", "--claude-code", "--no-model"])
    assert result.exception is None or isinstance(result.exception, SystemExit), repr(result.exception)
    assert "Traceback" not in result.output


@pytest.fixture
def synthetic_model(home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import hashlib

    synthetic = {name: f"synthetic {name}".encode() for name in text_store.NAMES}
    monkeypatch.setattr(text_store, "expected",
                        lambda: {name: hashlib.sha256(data).hexdigest() for name, data in synthetic.items()})
    source = tmp_path / "source"
    source.mkdir()
    for name, data in synthetic.items():
        (source / name).write_bytes(data)
    text_store.install(str(source), self_test=False)
    return source


def test_doctor_text_model_names_the_folder_with_a_tilde(home: Path, tmp_path: Path, synthetic_model: Path) -> None:
    text = _by_name(guard.doctor(tmp_path, environ={}))["text model"]
    assert "(folder ~" in text.detail and str(home) not in text.detail, text.detail


def test_doctor_reports_missing_packages_before_the_self_test(home: Path, tmp_path: Path, synthetic_model: Path,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def without_onnxruntime(name, *args, **kwargs):
        if name == "onnxruntime":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    def no_self_test(*args, **kwargs):
        raise AssertionError("the self-test ran without its packages")

    monkeypatch.setattr(builtins, "__import__", without_onnxruntime)
    monkeypatch.setattr(text_store, "run_self_test", no_self_test)
    text = _by_name(guard.doctor(tmp_path, environ={}))["text model"]
    assert text.status == "fail"
    assert text.detail.startswith("the packages onnxruntime and tokenizers are needed (folder ~"), text.detail


@pytest.mark.skipif(not all((BUNDLE / name).exists() for name in text_store.NAMES),
                    reason="the release bundle is not present")
def test_doctor_with_the_bundle_installed_reports_ok(home: Path, tmp_path: Path) -> None:
    text_store.install(str(BUNDLE), self_test=False)
    text = _by_name(guard.doctor(tmp_path, environ={}))["text model"]
    assert text.status == "ok", text.detail
    assert "self-test" in text.detail
