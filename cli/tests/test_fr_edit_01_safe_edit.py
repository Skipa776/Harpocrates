"""FR-EDIT-01: safe_edit changes visible text in a file that holds detected secrets, never showing the secrets.

Fake secrets are built at run time; nothing here is a real credential. Every test works in a temporary folder, and
conftest keeps HOME pointed at a temporary folder as well.
"""
from __future__ import annotations

import asyncio
import os
import secrets
import stat
import string
import types
from pathlib import Path

import pytest

from Harpocrates import edit, harness, read

_ALNUM = string.ascii_letters + string.digits
_PLACEHOLDER_MSG = "Use only the text beside the placeholder: a placeholder is not the real value."
_NO_SECRET_MSG = (
    "No detected secret in this file: safe_edit changes only files that hold one. Use the built-in edit tool, or ask "
    "the user if it is refused."
)
_ONCE_MSG = "old_string must match exactly once in the visible text of the file."
_CHANGED_DETECTION_MSG = "This edit would change which values are detected as secrets."
_CHANGED_FILE_MSG = "The file changed while it was being edited: read it again."
_REFUSED_PATH = "safe_edit refuses this path."
_REFUSED_TEXT = "safe_edit changes only UTF-8 text without NUL characters, within the read limit."
_NO_MODEL_MSG = "The text model is not loaded, so safe_edit cannot check the edit: run `harpo doctor`, then restart the session."
_EDITED_MSG = (
    "Edited {path}: 1 replacement at line {line}. Check it with safe_read: a shell command that prints the file or its "
    "diff shows the secrets."
)


def _token() -> str:
    return "ghp_" + "".join(secrets.choice(_ALNUM) for _ in range(36))


@pytest.fixture
def work(tmp_path, monkeypatch) -> Path:
    folder = tmp_path / "work"
    folder.mkdir()
    monkeypatch.chdir(folder)
    return folder


def _leftovers(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.name.startswith(".harpo-edit-"))


def test_fr_edit_01_visible_line_changes_and_secret_and_mode_stay(work):
    token = _token()
    target = work / "config.txt"
    target.write_text(f"DEBUG=false\nTOKEN={token}\n", encoding="utf-8")
    os.chmod(target, 0o640)

    result = edit.safe_edit("config.txt", "DEBUG=false", "DEBUG=true")

    assert result == _EDITED_MSG.format(path="config.txt", line=1)
    assert token not in result
    assert target.read_text(encoding="utf-8") == f"DEBUG=true\nTOKEN={token}\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert _leftovers(work) == []


def test_fr_edit_02_placeholder_in_either_argument_is_refused(work):
    token = _token()
    target = work / "config.txt"
    original = f"DEBUG=false\nTOKEN={token}\n"
    target.write_text(original, encoding="utf-8")
    placeholder = "<<HARPO:github_token:abcd>>"

    with pytest.raises(ValueError) as in_old:
        edit.safe_edit("config.txt", placeholder, "x")
    with pytest.raises(ValueError) as in_new:
        edit.safe_edit("config.txt", "DEBUG=false", f"DEBUG={placeholder}")

    assert str(in_old.value) == _PLACEHOLDER_MSG
    assert str(in_new.value) == _PLACEHOLDER_MSG
    assert target.read_text(encoding="utf-8") == original


def test_fr_edit_03_secret_or_overlap_gets_the_absent_message(work):
    token = _token()
    target = work / "config.txt"
    original = f"DEBUG=false\nTOKEN={token}\n"
    target.write_text(original, encoding="utf-8")

    cases = [
        token,                      # equal to the hidden value
        "=" + token[:4],            # overlaps the hidden value
        "not-in-this-file-at-all",  # absent
    ]
    for old in cases:
        with pytest.raises(ValueError) as refused:
            edit.safe_edit("config.txt", old, "x")
        assert str(refused.value) == _ONCE_MSG
    assert target.read_text(encoding="utf-8") == original

    repeated = work / "repeated.txt"
    repeated_original = f"DEBUG=false\nDEBUG=false\nTOKEN={token}\n"
    repeated.write_text(repeated_original, encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        edit.safe_edit("repeated.txt", "DEBUG=false", "x")
    assert str(refused.value) == _ONCE_MSG
    assert repeated.read_text(encoding="utf-8") == repeated_original
    assert _leftovers(work) == []


def test_fr_edit_04_file_without_a_detected_secret_points_to_built_in_edit(work):
    target = work / "notes.txt"
    target.write_text("hello world\n", encoding="utf-8")

    with pytest.raises(ValueError) as refused:
        edit.safe_edit("notes.txt", "hello", "goodbye")

    assert str(refused.value) == _NO_SECRET_MSG
    assert target.read_text(encoding="utf-8") == "hello world\n"


def test_fr_edit_05_edit_that_changes_detection_is_refused_and_writes_nothing(work, monkeypatch):
    token = _token()
    target = work / "config.txt"
    original = f"DEBUG=false\nTOKEN={token}\n"
    target.write_text(original, encoding="utf-8")
    real = edit._hidden_values
    calls = []

    def listing(text, path, file):
        calls.append(text)
        if len(calls) == 1:
            return real(text, path, file)
        return {}  # detection on the new text no longer finds the secret

    monkeypatch.setattr(edit, "_hidden_values", listing)

    with pytest.raises(ValueError) as refused:
        edit.safe_edit("config.txt", "DEBUG=false", "DEBUG=true")

    assert str(refused.value) == _CHANGED_DETECTION_MSG
    assert len(calls) == 2
    assert target.read_text(encoding="utf-8") == original
    assert _leftovers(work) == []


def test_fr_edit_06_path_rules_refuse_and_write_nothing(tmp_path, monkeypatch):
    token = _token()
    body = f"DEBUG=false\nTOKEN={token}\n"
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    real = work / "real.txt"
    real.write_text(body, encoding="utf-8")
    (work / "link.txt").symlink_to(real)
    hard = work / "hard.txt"
    hard.write_text(body, encoding="utf-8")
    os.link(hard, work / "hard-second.txt")

    outside = tmp_path / "outside.txt"
    outside.write_text(body, encoding="utf-8")

    for part in (".git", ".claude", ".codex"):
        folder = work / part
        folder.mkdir()
        (folder / "config.txt").write_text(body, encoding="utf-8")
    (work / ".mcp.json").write_text(body, encoding="utf-8")

    binary = work / "latin1.txt"
    binary.write_bytes(b"DEBUG=false\n\xff\xfe TOKEN=" + token.encode() + b"\n")

    home_state = Path(os.environ["HOME"]) / ".harpo"
    home_state.mkdir(parents=True, exist_ok=True)
    (home_state / "allow.txt").write_text(body, encoding="utf-8")

    cases = [
        "link.txt",
        "hard.txt",
        str(outside),
        ".git/config.txt",
        ".claude/config.txt",
        ".codex/config.txt",
        ".mcp.json",
    ]
    for path in cases:
        with pytest.raises(ValueError) as refused:
            edit.safe_edit(path, "DEBUG=false", "DEBUG=true")
        assert str(refused.value) == _REFUSED_PATH, path

    monkeypatch.chdir(Path(os.environ["HOME"]))  # the state folder is inside the working folder here
    with pytest.raises(ValueError) as refused:
        edit.safe_edit(".harpo/allow.txt", "DEBUG=false", "DEBUG=true")
    assert str(refused.value) == _REFUSED_PATH

    monkeypatch.chdir(work)
    with pytest.raises(ValueError) as refused:
        edit.safe_edit("latin1.txt", "DEBUG", "DEBUGX")
    assert str(refused.value) == _REFUSED_TEXT

    assert real.read_text(encoding="utf-8") == body
    assert outside.read_text(encoding="utf-8") == body
    assert binary.read_bytes() == b"DEBUG=false\n\xff\xfe TOKEN=" + token.encode() + b"\n"
    assert _leftovers(work) == []


def test_fr_edit_07_file_changed_between_read_and_write_is_refused(work, monkeypatch):
    token = _token()
    target = work / "config.txt"
    target.write_text(f"DEBUG=false\nTOKEN={token}\n", encoding="utf-8")
    real = edit._hidden_values

    def listing(text, path, file):
        found = real(text, path, file)
        target.write_text(f"DEBUG=false\nTOKEN={token}\nOTHER=1\n", encoding="utf-8")  # another writer
        return found

    monkeypatch.setattr(edit, "_hidden_values", listing)

    with pytest.raises(ValueError) as refused:
        edit.safe_edit("config.txt", "DEBUG=false", "DEBUG=true")

    assert str(refused.value) == _CHANGED_FILE_MSG
    assert target.read_text(encoding="utf-8") == f"DEBUG=false\nTOKEN={token}\nOTHER=1\n"
    assert _leftovers(work) == []


def test_fr_edit_08_env_file_changes_the_plain_line_and_keeps_the_secret_line(work):
    token = _token()
    target = work / ".env"
    target.write_text(f"APP_NAME=demo\nGITHUB_TOKEN={token}\n", encoding="utf-8")

    result = edit.safe_edit(".env", "APP_NAME=demo", "APP_NAME=shop")

    assert result == _EDITED_MSG.format(path=".env", line=1)
    assert target.read_text(encoding="utf-8") == f"APP_NAME=shop\nGITHUB_TOKEN={token}\n"


def test_fr_edit_09_mcp_server_has_safe_edit_and_harness_keeps_two_read_tools():
    pytest.importorskip("mcp", reason="mcp package not installed; install harpo-scan[mcp]")
    from Harpocrates.mcp import server

    names = {tool.name for tool in asyncio.run(server.mcp.list_tools())}

    assert "safe_edit" in names
    assert len(harness.MCP_TOOLS) == 2
    assert set(harness.MCP_TOOLS) == {f"mcp__{harness.MCP_NAME}__safe_read", f"mcp__{harness.MCP_NAME}__safe_grep"}


def test_fr_edit_10_written_file_hides_the_same_values(work):
    from Harpocrates.read import Redactor

    token = _token()
    target = work / "config.txt"
    target.write_text(f"DEBUG=false\nTOKEN={token}\n", encoding="utf-8")
    full = str(target.resolve())
    before = set(Redactor().secret_values(target.read_text(encoding="utf-8"), path="", file=full))

    edit.safe_edit("config.txt", "DEBUG=false", "DEBUG=true")

    written = target.read_text(encoding="utf-8")
    redacted = Redactor().redact(written, path="", file=full)
    assert token not in redacted
    assert set(Redactor().secret_values(written, path="", file=full)) == before


def test_fr_edit_11_folder_names_compare_case_folded(work):
    token = _token()
    body = f"DEBUG=false\nTOKEN={token}\n"
    for part in (".GIT", ".Claude"):
        folder = work / part
        folder.mkdir()
        (folder / "config.txt").write_text(body, encoding="utf-8")
        with pytest.raises(ValueError) as refused:
            edit.safe_edit(f"{part}/config.txt", "DEBUG=false", "DEBUG=true")
        assert str(refused.value) == _REFUSED_PATH, part
        assert (folder / "config.txt").read_text(encoding="utf-8") == body


def test_fr_edit_12_installer_does_not_allow_the_tool():
    assert not any("safe_edit" in tool for tool in harness.MCP_TOOLS)
    allowed = harness.claude_code_settings()["permissions"]["allow"]
    assert not any("safe_edit" in tool for tool in allowed)


def test_fr_edit_13_nul_in_new_text_is_refused(work):
    token = _token()
    target = work / "config.txt"
    original = f"DEBUG=false\nTOKEN={token}\n"
    target.write_text(original, encoding="utf-8")

    for new in ("DEBUG=\x00true", "".join(c + "\x00" for c in "DEBUG=true")):
        with pytest.raises(ValueError) as refused:
            edit.safe_edit("config.txt", "DEBUG=false", new)
        assert str(refused.value) == _REFUSED_TEXT
    assert target.read_bytes() == original.encode("utf-8")
    assert _leftovers(work) == []


def test_fr_edit_14_nul_in_the_file_is_refused(work):
    token = _token()
    target = work / "config.txt"
    original = b"DEBUG=false\nTOKEN=" + token.encode() + b"\n\x00"
    target.write_bytes(original)

    with pytest.raises(ValueError) as refused:
        edit.safe_edit("config.txt", "DEBUG=false", "DEBUG=true")

    assert str(refused.value) == _REFUSED_TEXT
    assert target.read_bytes() == original
    assert _leftovers(work) == []


def test_fr_edit_15_result_over_the_read_limit_is_refused(work, monkeypatch):
    token = _token()
    target = work / "config.txt"
    original = f"DEBUG=false\nTOKEN={token}\n".encode("utf-8")
    target.write_bytes(original)
    monkeypatch.setattr(read, "MAX_BYTES", len(original) + 5)

    with pytest.raises(ValueError) as refused:
        edit.safe_edit("config.txt", "DEBUG=false", "DEBUG=" + "t" * 12)

    assert str(refused.value) == _REFUSED_TEXT
    assert target.read_bytes() == original
    assert _leftovers(work) == []


def test_fr_edit_16_lone_surrogate_is_refused(work):
    token = _token()
    target = work / "config.txt"
    original = f"DEBUG=false\nTOKEN={token}\n"
    target.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError) as refused:
        edit.safe_edit("config.txt", "DEBUG=false", "DEBUG=\ud800")

    assert str(refused.value) == _REFUSED_TEXT
    assert not isinstance(refused.value, UnicodeError)
    assert target.read_bytes() == original.encode("utf-8")
    assert _leftovers(work) == []


def test_fr_edit_17_adding_a_second_secret_is_refused(work):
    token = _token()
    second = _token()
    target = work / "config.txt"
    original = f"DEBUG=false\nTOKEN={token}\n"
    target.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError) as refused:
        edit.safe_edit("config.txt", "DEBUG=false", f"DEBUG=false\nOTHER={second}")

    assert str(refused.value) == _CHANGED_DETECTION_MSG
    assert second not in str(refused.value)
    assert target.read_text(encoding="utf-8") == original
    assert _leftovers(work) == []


def test_fr_edit_18_bom_crlf_and_missing_final_newline_are_kept(work):
    token = _token()
    target = work / "config.txt"
    original = b"\xef\xbb\xbfDEBUG=false\r\nTOKEN=" + token.encode()
    target.write_bytes(original)

    result = edit.safe_edit("config.txt", "DEBUG=false", "DEBUG=true")

    assert result == _EDITED_MSG.format(path="config.txt", line=1)
    assert target.read_bytes() == b"\xef\xbb\xbfDEBUG=true\r\nTOKEN=" + token.encode()
    assert _leftovers(work) == []


def test_fr_edit_19_parent_symlink_out_of_the_folder_is_refused(tmp_path, work):
    token = _token()
    body = f"DEBUG=false\nTOKEN={token}\n"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside = outside_dir / "config.txt"
    outside.write_text(body, encoding="utf-8")
    (work / "linked").symlink_to(outside_dir, target_is_directory=True)

    with pytest.raises(ValueError) as refused:
        edit.safe_edit("linked/config.txt", "DEBUG=false", "DEBUG=true")

    assert str(refused.value) == _REFUSED_PATH
    assert outside.read_text(encoding="utf-8") == body
    assert _leftovers(outside_dir) == []


def test_fr_edit_20_refusal_through_the_mcp_server_has_no_value(work):
    pytest.importorskip("mcp", reason="mcp package not installed; install harpo-scan[mcp]")
    from Harpocrates.mcp import server

    token = _token()
    target = work / "config.txt"
    original = f"DEBUG=false\nTOKEN={token}\n"
    target.write_text(original, encoding="utf-8")

    with pytest.raises(Exception) as refused:
        asyncio.run(server.mcp.call_tool("safe_edit", {"path": "config.txt", "old_string": token, "new_string": "x"}))

    assert _ONCE_MSG in str(refused.value)
    assert token not in str(refused.value)
    assert target.read_text(encoding="utf-8") == original
    assert _leftovers(work) == []


def test_fr_edit_21_model_on_but_not_loaded_is_refused(work, monkeypatch):
    token = _token()
    target = work / "config.txt"
    original = f"DEBUG=false\nTOKEN={token}\n"
    target.write_text(original, encoding="utf-8")
    monkeypatch.setattr(edit.text_plan, "enabled", lambda: True)
    monkeypatch.setattr(edit.text_plan, "verifier", lambda: types.SimpleNamespace(threshold=None))

    with pytest.raises(ValueError) as refused:
        edit.safe_edit("config.txt", "DEBUG=false", "DEBUG=true")

    assert str(refused.value) == _NO_MODEL_MSG
    assert target.read_text(encoding="utf-8") == original
    assert _leftovers(work) == []
