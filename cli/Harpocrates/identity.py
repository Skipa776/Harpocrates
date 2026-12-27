"""The detector identity: one hash that names the rules, the model manifest and the code that decides the lines to hide.

Runtime versions are reported next to the identity but are not part of it.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from typing import Optional

from Harpocrates import __version__
from Harpocrates.core import detector

IDENTITY_FILES = (
    "ml/model_rows.py",
    "ml/text_rows.py",
    "ml/text_plan.py",
    "ml/text_verifier.py",
    "detectors/ported_rules.py",
    "detectors/regex_patterns.py",
    "detectors/entropy_detector.py",
    "detectors/data/morphemes.txt",
    "core/detector.py",
    "core/passwords.py",
    "read.py",
    "gate/finder.py",
    # also on the path from a text to the lines that are hidden (found when the list was checked against the code)
    "detectors/path_tokens.py",
    "ml/context.py",
    "core/classification.py",
    "ml/onnx_verifier.py",
    "utils/file_utils.py",
    "hooks.py",
    "core/result.py",
    "ml/tokens.py",
    "allowlist.py",
)
PACKAGE = Path(__file__).resolve().parent


def _sha256(data: bytes) -> str:
    """
    Description: The SHA-256 hex digest of some bytes.
    Parameters:
        data: the bytes to hash.
    Output: A 64-character lowercase hex string.
    """
    return hashlib.sha256(data).hexdigest()


def _version(name: str) -> Optional[str]:
    """
    Description: The installed version of a distribution, read from its metadata; nothing is imported.
    Parameters:
        name: the distribution name.
    Output: The version string, or None when the distribution is not installed.
    """
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def detector_identity(root: Optional[Path] = None) -> dict:
    """
    Description: Compute the detector identity from files and the loaded rules. The model is never loaded and no
        network is used. The root selects the files for "manifest" and "code" only; "rules" always comes from the
        loaded package, so another package's identity is computed by importing that package in its own process, as
        the release script does.
    Parameters:
        root: the package folder to read the manifest and IDENTITY_FILES from; None for the installed package.
            A missing listed file raises, so the identity is never computed from a partial list.
    Output: A dict with "identity" (hex; the hash of the manifest, rules and code digests), "manifest" (hex; the bytes
        of the model manifest), "rules" (hex; the Python rule text the Rust module must equal), "code" (hex; the
        IDENTITY_FILES, each path, a zero byte, its bytes and a zero byte), "engine" ("rust" or "python"; the rules in
        use now) and "versions" (harpo, onnxruntime, tokenizers, python; None where not installed).
    """
    base = PACKAGE if root is None else Path(root)
    manifest = _sha256((base / "ml" / "models" / "text_model_hashes.json").read_bytes())
    rules = _sha256(json.dumps(detector.rule_patterns(), separators=(",", ":"), ensure_ascii=True).encode("utf-8"))
    code = hashlib.sha256()
    for name in IDENTITY_FILES:
        code.update(name.encode("utf-8") + b"\0" + (base / name).read_bytes() + b"\0")
    code_hex = code.hexdigest()
    identity = _sha256(json.dumps({"manifest": manifest, "rules": rules, "code": code_hex}, sort_keys=True,
                                  separators=(",", ":")).encode("utf-8"))
    engine = "rust" if detector._native_module() is not None else "python"
    harpo = _version("harpo-scan") or __version__
    return {
        "identity": identity,
        "manifest": manifest,
        "rules": rules,
        "code": code_hex,
        "engine": engine,
        "versions": {"harpo": harpo, "onnxruntime": _version("onnxruntime"), "tokenizers": _version("tokenizers"),
                     "python": platform.python_version()},
    }
