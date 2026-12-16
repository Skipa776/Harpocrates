"""REL-8: the Claude Code PreToolUse hook entry carries onFailure "block" and a timeout only when Claude Code is 2.1.295+.

Every test runs with HOME in a temp dir and PATH limited to a temp bin dir holding a fake `claude`, so nothing touches
the real ~/.claude, ~/.harpo or the real `claude` binary. The fake's `--version` output is set per test.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from Harpocrates import harness, install
from Harpocrates.cli import app

WARN = ("warn: Claude Code {version}: the hook entry is written without onFailure (needs 2.1.295 or later); "
        "a hook that times out would not block")

FAKE = """#!/bin/sh
echo "$*" >> "@LOG@"
if [ "$1" = "--version" ]; then
  @VERSION@
fi
case "$1 $2" in
  "mcp get") f="@STATE@.$3"; [ -f "$f" ] && { /bin/cat "$f"; exit 0; }; exit 1;;
  "mcp add") echo "$*" > "@STATE@.$5"; exit 0;;
  "mcp remove") /bin/rm -f "@STATE@.$5"; exit 0;;
esac
exit 0
"""


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    h = tmp_path / "home"
    h.mkdir()
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))  # no real claude can be found except the fake
    return h


def fake_claude(home: Path, version_body: str) -> Path:
    """Write the fake `claude` whose `--version` runs version_body (a shell snippet); returns its call log."""
    root = home.parent
    log = root / "claude.log"
    exe = root / "bin" / "claude"
    text = (FAKE.replace("@VERSION@", version_body).replace("@LOG@", str(log))
            .replace("@STATE@", str(root / "claude.state")))
    exe.write_text(text)
    exe.chmod(0o755)
    return log


def calls(log: Path) -> list[str]:
    return log.read_text().splitlines() if log.exists() else []


def snap(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def settings_of(home: Path) -> dict:
    return json.loads((home / ".claude" / "settings.json").read_text())


def harpo_pre_hooks(settings: dict) -> list[dict]:
    """Every PreToolUse hook object whose command is a Harpo hook."""
    return [h for e in settings["hooks"]["PreToolUse"] for h in e["hooks"] if install.HOOK_MARK in h["command"]]


V336 = 'echo "2.1.336 (Claude Code)"'
V294 = 'echo "2.1.294 (Claude Code)"'


# --- harness.claude_code_settings ---------------------------------------------------------------------------------

def test_fr_rel8_default_settings_have_no_onfailure_key() -> None:
    cfg = json.loads(json.dumps(harness.claude_code_settings()))
    assert set(cfg["hooks"]["PreToolUse"][0]["hooks"][0]) == {"type", "command"}
    assert harness.claude_code_settings() == harness.claude_code_settings(fail_block=False)


def test_fr_rel8_fail_block_adds_keys_to_the_pretooluse_hook_only() -> None:
    cfg = harness.claude_code_settings(fail_block=True)
    pre = cfg["hooks"]["PreToolUse"][0]["hooks"][0]
    assert pre["onFailure"] == "block" and pre["timeout"] == 60
    for event in ("PostToolUse", "PostToolUseFailure", "SessionEnd"):
        for entry in cfg["hooks"][event]:
            assert set(entry["hooks"][0]) == {"type", "command"}, event


# --- install with the version gate ----------------------------------------------------------------------------------

def test_fr_rel8_claude_2_1_336_writes_both_keys_on_pretooluse_only(home: Path) -> None:
    log = fake_claude(home, V336)
    result = CliRunner().invoke(app, ["install", "--claude-code"])
    assert result.exit_code == 0, result.output
    assert "warn:" not in result.output
    pre = harpo_pre_hooks(settings_of(home))
    assert len(pre) == 1 and pre[0]["onFailure"] == "block" and pre[0]["timeout"] == 60
    post = [h for ev in ("PostToolUse", "PostToolUseFailure", "SessionEnd")
            for e in settings_of(home)["hooks"][ev] for h in e["hooks"]]
    assert post and all(set(h) == {"type", "command"} for h in post)
    assert calls(log)[0] == "--version"


def test_fr_rel8_second_install_changes_nothing(home: Path) -> None:
    fake_claude(home, V336)
    assert CliRunner().invoke(app, ["install", "--claude-code"]).exit_code == 0
    before = snap(home)
    result = CliRunner().invoke(app, ["install", "--claude-code"])
    assert result.exit_code == 0, result.output
    assert snap(home) == before


def test_fr_rel8_uninstall_removes_the_entry_and_keeps_a_users_hook(home: Path) -> None:
    fake_claude(home, V336)
    users = {"matcher": "Bash", "hooks": [{"type": "command", "command": "echo mine"}]}
    (home / ".claude").mkdir()
    (home / ".claude" / "settings.json").write_text(json.dumps({"hooks": {"PreToolUse": [users]}}, indent=2) + "\n")
    assert CliRunner().invoke(app, ["install", "--claude-code"]).exit_code == 0
    assert len(harpo_pre_hooks(settings_of(home))) == 1
    result = CliRunner().invoke(app, ["uninstall", "--claude-code"])
    assert result.exit_code == 0, result.output
    assert settings_of(home)["hooks"]["PreToolUse"] == [users]


def test_fr_rel8_claude_2_1_294_writes_no_keys_and_warns(home: Path) -> None:
    fake_claude(home, V294)
    result = CliRunner().invoke(app, ["install", "--claude-code"])
    assert result.exit_code == 0, result.output
    assert WARN.format(version="2.1.294") in result.output
    pre = harpo_pre_hooks(settings_of(home))
    assert len(pre) == 1 and set(pre[0]) == {"type", "command"}


@pytest.mark.parametrize("version_body", ["true", "exit 1"], ids=["prints-nothing", "fails"])
def test_fr_rel8_unreadable_version_writes_no_keys_and_says_unknown(home: Path, version_body: str) -> None:
    fake_claude(home, version_body)
    result = CliRunner().invoke(app, ["install", "--claude-code"])
    assert result.exit_code == 0, result.output
    assert WARN.format(version="version unknown") in result.output
    assert set(harpo_pre_hooks(settings_of(home))[0]) == {"type", "command"}


@pytest.mark.parametrize(("first", "second", "keys"), [(V294, V336, True), (V336, V294, False)],
                         ids=["upgrade", "downgrade"])
def test_fr_rel8_reinstall_switches_the_keys_with_the_version(home: Path, first: str, second: str, keys: bool) -> None:
    fake_claude(home, first)
    assert CliRunner().invoke(app, ["install", "--claude-code"]).exit_code == 0
    fake_claude(home, second)
    result = CliRunner().invoke(app, ["install", "--claude-code"])
    assert result.exit_code == 0, result.output
    pre = harpo_pre_hooks(settings_of(home))
    assert len(pre) == 1
    assert set(pre[0]) == ({"type", "command", "onFailure", "timeout"} if keys else {"type", "command"})


def test_fr_rel8_dry_run_writes_nothing_and_does_not_run_claude_version(home: Path) -> None:
    log = fake_claude(home, V336)
    (home / ".claude").mkdir()
    before = snap(home)
    result = CliRunner().invoke(app, ["install", "--dry-run", "--claude-code"])
    assert result.exit_code == 0, result.output
    assert snap(home) == before
    assert calls(log) == []
    assert "warn:" not in result.output


KEEP_NOTE = ("note: Claude Code version unknown: the hook entry keeps onFailure from the earlier install")
V200 = 'echo "2.1.200 (Claude Code)"'


def test_fr_rel9_unreadable_version_keeps_onfailure_from_the_earlier_install(home: Path) -> None:
    fake_claude(home, V336)
    assert CliRunner().invoke(app, ["install", "--claude-code"]).exit_code == 0
    fake_claude(home, "exit 1")
    result = CliRunner().invoke(app, ["install", "--claude-code"])
    assert result.exit_code == 0, result.output
    assert KEEP_NOTE in result.output
    assert "written without onFailure" not in result.output
    pre = harpo_pre_hooks(settings_of(home))
    assert len(pre) == 1 and pre[0]["onFailure"] == "block" and pre[0]["timeout"] == 60


def test_fr_rel9_first_install_with_unreadable_version_has_no_keys_and_warns(home: Path) -> None:
    fake_claude(home, "exit 1")
    result = CliRunner().invoke(app, ["install", "--claude-code"])
    assert result.exit_code == 0, result.output
    assert WARN.format(version="version unknown") in result.output
    assert KEEP_NOTE not in result.output
    assert set(harpo_pre_hooks(settings_of(home))[0]) == {"type", "command"}


def test_fr_rel9_older_version_after_2_1_336_removes_the_keys(home: Path) -> None:
    fake_claude(home, V336)
    assert CliRunner().invoke(app, ["install", "--claude-code"]).exit_code == 0
    fake_claude(home, V200)
    result = CliRunner().invoke(app, ["install", "--claude-code"])
    assert result.exit_code == 0, result.output
    assert WARN.format(version="2.1.200") in result.output
    assert set(harpo_pre_hooks(settings_of(home))[0]) == {"type", "command"}
