"""The model card states the hashes of the model files: they must be the ones the package checks at install."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CARD = ROOT / "docs" / "model-card.md"
MANIFEST = ROOT / "cli" / "Harpocrates" / "ml" / "models" / "text_model_hashes.json"


def test_every_hash_in_the_model_card_is_in_the_manifest_and_none_is_missing() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    card = CARD.read_text(encoding="utf-8")
    stated = set(re.findall(r"\b[0-9a-f]{64}\b", card))
    assert stated == set(manifest.values())
    for name, digest in manifest.items():
        assert f"| `{name}` | `{digest}` |" in card, f"{name} is not listed with its hash"


def test_the_card_names_the_archive_the_package_downloads() -> None:
    from Harpocrates.ml import text_store

    assert text_store.ASSET in CARD.read_text(encoding="utf-8")
