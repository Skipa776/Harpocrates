"""The detector identity (Harpocrates.identity) and the doctor's "detector" check.

Changes are made to a temp copy of the listed files, so the installed package is never modified. Nothing loads a model.
"""
from __future__ import annotations

import importlib.metadata
import re
import shutil
from pathlib import Path

import pytest

from Harpocrates import guard, identity, paths

HEX = re.compile(r"^[0-9a-f]{64}$")


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setattr(paths, "home", lambda: h)
    return h


@pytest.fixture
def package_copy(tmp_path: Path) -> Path:
    root = tmp_path / "pkg"
    for rel in (*identity.IDENTITY_FILES, "ml/models/text_model_hashes.json"):
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(identity.PACKAGE / rel, dest)
    return root


def test_keys_and_hex_values() -> None:
    ident = identity.detector_identity()
    assert set(ident) == {"identity", "manifest", "rules", "code", "engine", "versions"}
    for key in ("identity", "manifest", "rules", "code"):
        assert HEX.match(ident[key]), key
    assert ident["engine"] in ("rust", "python")
    assert set(ident["versions"]) == {"harpo", "onnxruntime", "tokenizers", "python"}


def test_second_call_gives_the_same_result() -> None:
    assert identity.detector_identity() == identity.detector_identity()


def test_one_byte_in_a_listed_file_changes_code_and_identity(package_copy: Path) -> None:
    before = identity.detector_identity(package_copy)
    target = package_copy / "read.py"
    data = bytearray(target.read_bytes())
    data[0] ^= 1
    target.write_bytes(bytes(data))
    after = identity.detector_identity(package_copy)
    assert after["code"] != before["code"]
    assert after["identity"] != before["identity"]
    assert after["manifest"] == before["manifest"]
    assert after["rules"] == before["rules"]


def test_missing_listed_file_raises(package_copy: Path) -> None:
    (package_copy / "gate" / "finder.py").unlink()
    with pytest.raises(FileNotFoundError):
        identity.detector_identity(package_copy)


def test_versions_do_not_change_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    before = identity.detector_identity()
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "9.9.9")
    after = identity.detector_identity()
    assert after["identity"] == before["identity"]
    assert after["versions"]["onnxruntime"] == "9.9.9"
    assert after["versions"]["tokenizers"] == "9.9.9"


def test_doctor_detector_check_is_ok_and_names_the_identity(home: Path, tmp_path: Path) -> None:
    prefix = identity.detector_identity()["identity"][:16]
    rows = [check for check in guard.doctor(tmp_path, environ={}) if check.name == "detector"]
    assert len(rows) == 1
    assert rows[0].status == "ok"
    assert rows[0].detail.startswith(f"identity {prefix} (rules: ")
