"""FR-READ-03 end to end: the generated Claude Code and Codex PreToolUse hook commands, run as the harness runs them
(a shell, the event on stdin, the decision on stdout), refuse a synthetic secret and pass a clean file.

The interpreter in each command is a test shim that runs the real Harpocrates.hooks main with the home folder in a
temp directory, since no environment variable may move the state directory (SEC-08) and a test must not write to
the real one. Canary values come from bench/canary_repo.py; none is a real credential.
"""
from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from toml_compat import tomllib

from bench.canary_repo import build
from Harpocrates import harness as harness_mod

CLI = Path(harness_mod.__file__).resolve().parents[1]
RUN_HOOK = ("import pathlib, sys; sys.path.insert(0, sys.argv.pop(1)); import Harpocrates.paths as p; "
            "home = pathlib.Path(sys.argv.pop(1)); p.home = lambda: home; from Harpocrates import hooks; hooks.main()")


@pytest.fixture()
def commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    home = tmp_path / "home"
    home.mkdir()
    shim = tmp_path / "python"
    # Drops the generated interpreter flags and `-m Harpocrates.hooks`, keeps the hook's own flags (--ask).
    shim.write_text("#!/bin/sh\nwhile [ \"$1\" != Harpocrates.hooks ]; do shift; done\nshift\n"
                    f"exec {shlex.join([sys.executable, '-c', RUN_HOOK, str(CLI), str(home)])} \"$@\"\n")
    shim.chmod(0o700)
    monkeypatch.setattr(harness_mod, "mcp_server", lambda: (str(shim), ["-m", "x"]))
    claude = harness_mod.claude_code_settings()["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
    codex = tomllib.loads(harness_mod.codex_config())["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
    return {"claude": claude, "codex": codex}


def _hook(command: str, event: dict) -> tuple[int, str, str]:
    done = subprocess.run(command, shell=True, input=json.dumps(event).encode(), capture_output=True, timeout=60)
    return done.returncode, done.stdout.decode(), done.stderr.decode()


def test_fr_read_03_generated_hook_commands_refuse_a_secret_end_to_end(commands, tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    canaries = build(root, seed=7)
    secret_file = sorted({c["file"] for c in canaries})[0]
    events = {
        "claude": {"hook_event_name": "PreToolUse", "session_id": "s", "cwd": str(root), "tool_name": "Read",
                   "tool_input": {"file_path": secret_file}},
        "codex": {"hook_event_name": "PreToolUse", "session_id": "s", "turn_id": "t", "model": "m", "cwd": str(root),
                  "tool_name": "Bash", "tool_input": {"command": f"/bin/zsh -lc 'nl -ba {secret_file}'"}},
    }
    for agent, command in commands.items():
        code, out, err = _hook(command, events[agent])
        assert code == 0, (agent, err[-300:])
        decision = json.loads(out)["hookSpecificOutput"]
        assert decision["permissionDecision"] == "deny" and secret_file in decision["permissionDecisionReason"], agent
        assert not any(c["value"][:12] in out + err for c in canaries), "the hook must never echo a secret"
        clean = dict(events[agent], tool_input={"file_path": "README.md"} if agent == "claude"
                     else {"command": "/bin/zsh -lc 'nl -ba README.md'"})
        assert _hook(command, clean)[:2] == (0, ""), agent
