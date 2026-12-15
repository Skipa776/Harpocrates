"""scripts/build_release.py: reproducible release files from made-up model bytes, plus the real-model release.

The made-up tests load the script in-process and patch the manifest, so they use synthetic digests only. Every install
runs in a made-up home. The real-model test runs only when the bundle holds the three files and HARPO_RELEASE_OUT is set.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import zipfile
from pathlib import Path

import pytest

from Harpocrates import __version__
from Harpocrates import identity, paths
from Harpocrates.ml import text_store

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_release.py"
# the real model folder for the tests that need it: set HARPO_TEST_MODEL_DIR; they are skipped without it
BUNDLE = Path(os.environ.get("HARPO_TEST_MODEL_DIR") or "/nonexistent/harpo-test-model")
MEMBERS = [text_store.MODEL, text_store.CONFIG, text_store.TOKENIZER, "LICENSE-APACHE-2.0.txt", "NOTICE.txt"]
PACKAGE = Path(__file__).resolve().parents[1] / "Harpocrates"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_wheel(folder: Path, name: str = f"harpo_scan-{__version__}-py3-none-any.whl", append_to: str = "") -> Path:
    """A made-up wheel: the checkout's Harpocrates package at top level, without __pycache__ and training.

    append_to names a member (for example "Harpocrates/read.py") that gets one extra byte.
    """
    folder.mkdir(parents=True, exist_ok=True)
    wheel = folder / name
    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(PACKAGE.rglob("*")):
            rel = path.relative_to(PACKAGE.parent)
            if path.is_dir() or "__pycache__" in rel.parts or "training" in rel.parts:
                continue
            data = path.read_bytes() + (b"\n" if rel.as_posix() == append_to else b"")
            archive.writestr(rel.as_posix(), data)
    return wheel


def load_script():
    spec = importlib.util.spec_from_file_location("build_release", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(module, model: Path, wheel: Path, out: Path) -> int:
    return module.main(["--model-dir", str(model), "--wheel", str(wheel), "--out", str(out)])


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setattr(paths, "home", lambda: h)
    return h


@pytest.fixture
def made_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    files = {text_store.MODEL: b"synthetic model bytes", text_store.TOKENIZER: b'{"synthetic": "tokenizer"}\n'}
    config = {"synthetic": True, "model_sha256": digest(files[text_store.MODEL]),
              "thresholds": {"gate": 0.5, "commit": 0.5}}
    files[text_store.CONFIG] = (json.dumps(config, sort_keys=True) + "\n").encode("utf-8")
    model = tmp_path / "model"
    model.mkdir()
    for name, data in files.items():
        (model / name).write_bytes(data)
    expected = {name: digest(data) for name, data in files.items()}
    monkeypatch.setattr(text_store, "expected", lambda: expected)
    monkeypatch.setattr(text_store, "ASSET", "harpo-model-synthetic.zip")
    licence = tmp_path / "Apache-2.0"
    licence.write_bytes(b"synthetic licence text\n")
    module = load_script()
    monkeypatch.setattr(module, "LICENSE_SRC", licence)
    wheel = make_wheel(tmp_path / "wheels")
    return model, wheel, module


def test_writes_the_release_files(made_up, tmp_path: Path) -> None:
    model, wheel, module = made_up
    out = tmp_path / "out"
    assert run(module, model, wheel, out) == 0
    assert sorted(p.name for p in out.iterdir()) == sorted(
        ["harpo-model-synthetic.zip", "release-manifest.json", "SHA256SUMS", "INSTALL.txt", "RELEASE-HASHES.md",
         wheel.name])
    assert zipfile.ZipFile(out / "harpo-model-synthetic.zip").namelist() == MEMBERS


def test_second_run_is_byte_identical(made_up, tmp_path: Path) -> None:
    model, wheel, module = made_up
    first, second = tmp_path / "first", tmp_path / "second"
    assert run(module, model, wheel, first) == 0
    assert run(module, model, wheel, second) == 0
    for name in ("harpo-model-synthetic.zip", "release-manifest.json", "SHA256SUMS"):
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


def test_asset_installs_into_a_made_up_home(made_up, tmp_path: Path, home: Path) -> None:
    model, wheel, module = made_up
    out = tmp_path / "out"
    assert run(module, model, wheel, out) == 0
    assert text_store.install(str(out / "harpo-model-synthetic.zip"), self_test=False) == "installed"


def test_config_with_another_model_sha256_exits_1(made_up, tmp_path: Path, capsys) -> None:
    model, wheel, module = made_up
    config = json.loads((model / text_store.CONFIG).read_text(encoding="utf-8"))
    config["model_sha256"] = "0" * 64
    data = (json.dumps(config, sort_keys=True) + "\n").encode("utf-8")
    (model / text_store.CONFIG).write_bytes(data)
    text_store.expected()[text_store.CONFIG] = digest(data)
    assert run(module, model, wheel, tmp_path / "out") == 1
    assert "model_sha256" in capsys.readouterr().err


def test_changed_model_byte_exits_1(made_up, tmp_path: Path, capsys) -> None:
    model, wheel, module = made_up
    data = bytearray((model / text_store.MODEL).read_bytes())
    data[0] ^= 1
    (model / text_store.MODEL).write_bytes(bytes(data))
    assert run(module, model, wheel, tmp_path / "out") == 1
    assert text_store.MODEL in capsys.readouterr().err


def _real_inputs_present() -> bool:
    names = (text_store.MODEL, text_store.CONFIG, text_store.TOKENIZER)
    return all((BUNDLE / name).exists() for name in names) and bool(os.environ.get("HARPO_RELEASE_OUT"))


@pytest.mark.skipif(not _real_inputs_present(),
                    reason="needs the three files in the bundle and HARPO_RELEASE_OUT")
def test_real_model_release_installs_with_the_self_test(home: Path, tmp_path: Path) -> None:
    out = Path(os.environ["HARPO_RELEASE_OUT"])
    wheels = sorted(Path(os.environ.get("HARPO_RELEASE_WHEELS", "")).glob("*.whl"))
    assert wheels, "HARPO_RELEASE_WHEELS names no *.whl files"
    args = ["--model-dir", str(BUNDLE), "--out", str(out)]
    for wheel in wheels:
        args += ["--wheel", str(wheel)]
    assert load_script().main(args) == 0
    assert text_store.install(str(out / text_store.ASSET)) == "installed"


def test_manifest_identity_is_the_wheels_and_equals_the_checkout(made_up, tmp_path: Path) -> None:
    model, wheel, module = made_up
    out = tmp_path / "out"
    assert run(module, model, wheel, out) == 0
    manifest = json.loads((out / "release-manifest.json").read_text(encoding="utf-8"))
    expected = {k: v for k, v in identity.detector_identity().items() if k not in ("versions", "engine")}
    assert manifest["identity"] == expected
    assert manifest["identity_source"] == wheel.name


def test_wheel_with_one_extra_byte_in_read_py_exits_1(made_up, tmp_path: Path, capsys) -> None:
    model, _, module = made_up
    changed = make_wheel(tmp_path / "changed", append_to="Harpocrates/read.py")
    assert run(module, model, changed, tmp_path / "out") == 1
    assert "differs" in capsys.readouterr().err


def test_no_harpo_scan_wheel_exits_1(made_up, tmp_path: Path, capsys) -> None:
    model, _, module = made_up
    other = make_wheel(tmp_path / "other", name="harpo_native-0.0.0-cp312-cp312-linux_x86_64.whl")
    assert run(module, model, other, tmp_path / "out") == 1
    assert "harpo_scan-" in capsys.readouterr().err


def test_wheel_of_another_version_exits_1(made_up, tmp_path: Path, capsys) -> None:
    """The manifest's version is the checkout's: a wheel file of another version must not ship under it."""
    model, _wheel, module = made_up
    other = make_wheel(tmp_path / "old", name="harpo_scan-0.0.0-py3-none-any.whl")
    assert run(module, model, other, tmp_path / "o") == 1
    assert "not version" in capsys.readouterr().err
