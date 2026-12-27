"""Release 1.5.1 pins: every package carries one version, and tokenizers stays below 1.0.

tokenizers 1.0 removed Tokenizer.token_to_id, which ml/text_rows.py calls, so the
text model cannot load with it. Reads the repository files only; no install, no network.
"""
from __future__ import annotations

import re
from pathlib import Path

from toml_compat import tomllib

PROJECT_ROOT = Path(__file__).parent.parent.parent


def _load(path: str) -> dict:
    with open(PROJECT_ROOT / path, "rb") as f:
        return tomllib.load(f)


def _init_version() -> str:
    text = (PROJECT_ROOT / "cli" / "Harpocrates" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.M)
    assert match, "cli/Harpocrates/__init__.py has no __version__"
    return match.group(1)


def test_all_distributions_share_the_release_version() -> None:
    version = _load("pyproject.toml")["project"]["version"]
    assert version == "1.5.1"
    assert _load("shim/pyproject.toml")["project"]["version"] == version
    assert _load("core/pyproject.toml")["project"]["version"] == version
    assert _init_version() == version


def test_shim_pins_harpo_scan_to_the_release_version() -> None:
    shim = _load("shim/pyproject.toml")
    pins = list(shim["project"]["dependencies"])
    for extras in shim["project"]["optional-dependencies"].values():
        pins.extend(extras)
    assert pins, "shim declares no harpo-scan pins"
    for spec in pins:
        assert spec.endswith("==1.5.1"), spec


def test_native_extra_pins_harpo_native_to_the_release_version() -> None:
    native = _load("pyproject.toml")["project"]["optional-dependencies"]["native"]
    assert native == ["harpo-native==1.5.1"]


def test_tokenizers_is_bounded_below_1_0() -> None:
    deps = _load("pyproject.toml")["project"]["dependencies"]
    tokenizers = [d for d in deps if re.match(r"tokenizers\b", d)]
    assert tokenizers, "tokenizers is not a core dependency"
    assert tokenizers == ["tokenizers>=0.20,<1"], tokenizers
