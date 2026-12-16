"""FR-INSTALL-01 (Codex read tools): the installer approves exactly safe_read and safe_grep for Harpo's MCP server.

Every test runs with HOME in a temp dir and PATH limited to an empty temp bin dir, so nothing touches the real
~/.codex, ~/.harpo or the real `codex` binary.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from toml_compat import tomllib

from Harpocrates import harness, install

UNRELATED = 'model = "o3"\n[projects."/work/app"]\ntrust_level = "trusted"\n'


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    h = tmp_path / "home"
    h.mkdir()
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))  # no real codex can be found
    return h


def codex_cfg(home: Path) -> dict:
    return tomllib.loads((home / ".codex" / "config.toml").read_text())


def test_fr_install_01_codex_approves_exactly_the_two_read_tools(home: Path) -> None:
    install.install_harnesses(["codex"])
    tools = codex_cfg(home)["mcp_servers"][harness.MCP_NAME]["tools"]
    assert tools == {"safe_read": {"approval_mode": "approve"}, "safe_grep": {"approval_mode": "approve"}}
    assert "scan_text" not in tools and "scan_file" not in tools
    assert "default_tools_approval_mode" not in codex_cfg(home)["mcp_servers"][harness.MCP_NAME]


def test_fr_install_01_codex_install_then_uninstall_restores_config_bytes(home: Path) -> None:
    cfg = home / ".codex" / "config.toml"
    cfg.parent.mkdir()
    cfg.write_text(UNRELATED)
    install.install_harnesses(["codex"])
    assert cfg.read_text() != UNRELATED
    install.uninstall_harnesses(["codex"])
    assert cfg.read_bytes() == UNRELATED.encode()


def test_fr_install_01_codex_existing_harpo_table_is_refused_and_unchanged(home: Path) -> None:
    cfg = home / ".codex" / "config.toml"
    cfg.parent.mkdir()
    user_table = '[mcp_servers.harpo]\ncommand = "mine"\n[mcp_servers.harpo.tools.safe_read]\napproval_mode = "prompt"\n'
    cfg.write_text(user_table)
    report = install.install_harnesses(["codex"])
    assert report[0].refused
    assert cfg.read_text() == user_table


def test_fr_install_01_codex_user_tool_table_alone_is_refused_and_unchanged(home: Path) -> None:
    """A user file that only sets one tool of a server named harpo creates that server's table too: refused, untouched."""
    cfg = home / ".codex" / "config.toml"
    cfg.parent.mkdir()
    user_table = '[mcp_servers.harpo.tools.safe_read]\napproval_mode = "prompt"\n'
    cfg.write_text(user_table)
    report = install.install_harnesses(["codex"])
    assert report[0].refused
    assert cfg.read_text() == user_table


def test_fr_install_01_codex_reinstall_changes_nothing_and_uninstall_restores(home: Path) -> None:
    cfg = home / ".codex" / "config.toml"
    cfg.parent.mkdir()
    cfg.write_text(UNRELATED)
    install.install_harnesses(["codex"])
    once = cfg.read_bytes()
    install.install_harnesses(["codex"])
    assert cfg.read_bytes() == once
    assert once.count(b"[mcp_servers.harpo.tools.safe_read]") == 1
    install.uninstall_harnesses(["codex"])
    assert cfg.read_bytes() == UNRELATED.encode()
