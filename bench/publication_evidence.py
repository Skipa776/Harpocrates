#!/usr/bin/env python3
"""Exercise production safe_read and request scanning with generated fixtures.

No sockets, CLI session, provider, user history or model inference. This proves
scan-step output only; it is deliberately NOT described as receiver evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cli"))
from Harpocrates.gate.request_scan import RequestScanner
from Harpocrates.gate.blocks import HEADER_SECRET, PARSE
from Harpocrates.gate.finder import strict_findings
from Harpocrates.gate.routes import classify
from Harpocrates.gate.scan import Block, Forward, RequestHead, run_scan
from Harpocrates.gate.headers import upstream_request_headers
from Harpocrates.read import Redactor


def collect(output: Path) -> dict:
    output = output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("output must be project-owned")
    output.mkdir(parents=True, exist_ok=False)
    work = ROOT / "bench/.creddata-work"
    work.mkdir(parents=True, exist_ok=True)
    # Matches public token syntax, generated here with no associated account.
    canary = "ghp_" + "B" * 36
    text = 'token = "' + canary + '"\n'
    with tempfile.TemporaryDirectory(dir=work) as temp:
        fixture = Path(temp) / "settings.py"
        fixture.write_text(text)
        fixture_hash_before = hashlib.sha256(fixture.read_bytes()).hexdigest()
        safe = Redactor().safe_read(str(fixture))
        fixture_hash_after = hashlib.sha256(fixture.read_bytes()).hexdigest()
    raw = json.dumps({"model": "local-fixture", "max_tokens": 32,
                      "messages": [{"role": "user", "content": text}]}).encode()
    auth = "Bearer DEMO_AUTH_NOT_LIVE"
    head = RequestHead((("Authorization", auth),), "/v1/messages", "")
    route = classify("POST", "/v1/messages", {"anthropic-version": "2023-06-01"})
    scanner = RequestScanner()
    decision = run_scan(scanner, raw, route, head, 5)
    if not isinstance(decision, Forward):
        raise AssertionError("regex fixture unexpectedly blocked")
    duplicate = run_scan(scanner, b'{"messages":[],"messages":[]}', route, head, 5)
    header = run_scan(scanner, b'{"messages":[]}', route,
                      RequestHead((("X-Debug-Value", canary),), "/v1/messages", ""), 5)
    # Strict scanning must block when a non-regex candidate needs unavailable ML.
    ambiguous = json.dumps({"messages": [{"role": "user", "content": 'password = "orchard-moon-river"'}]}).encode()
    missing_ml = any(importlib.util.find_spec(name) is None for name in ("numpy", "onnxruntime"))
    ml_failure = run_scan(scanner, ambiguous, route, head, 5) if missing_ml else None
    ml_diagnostic = None
    if missing_ml:
        try:
            strict_findings('password = "orchard-moon-river"')
        except Exception as error:
            ml_diagnostic = {"exception_type": type(error).__name__,
                             "missing_module": getattr(error, "name", None)}
    forwarded_headers = upstream_request_headers(head.headers, "identity", len(decision.body))
    checks = {"input_contains_canary": canary.encode() in raw,
              "safe_read_removed_canary": canary not in safe and "<<HARPO:" in safe,
              "scan_step_removed_canary": canary.encode() not in decision.body and b"<<HARPO:" in decision.body,
              "auth_header_builder_preserves_auth": ("Authorization", auth) in forwarded_headers,
              "fixture_file_unchanged": fixture_hash_before == fixture_hash_after,
              "duplicate_json_key_blocked": isinstance(duplicate, Block) and duplicate.reason == PARSE,
              "noncredential_header_secret_blocked": isinstance(header, Block) and header.reason == HEADER_SECRET}
    if not all(checks.values()):
        raise AssertionError(f"publication evidence failed: {checks}")
    (output / "input.txt").write_text("SYNTHETIC FIXTURE; no associated account\n" + text)
    (output / "safe-read.txt").write_text(safe)
    (output / "request-before.json").write_bytes(raw)
    (output / "request-after-scan.json").write_bytes(decision.body)
    result = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "production scan-step and read-tool functions; synthetic regex fixture",
              "checks": checks, "forward_body_sha256": hashlib.sha256(decision.body).hexdigest(),
              "input_body_sha256": hashlib.sha256(raw).hexdigest(),
              "fixture_sha256_before": fixture_hash_before, "fixture_sha256_after": fixture_hash_after,
              "duplicate_key_reason": duplicate.reason, "header_secret_reason": header.reason,
              "ambiguous_candidate_result": (ml_failure.reason if isinstance(ml_failure, Block)
                                             else "not attempted: ML dependencies installed" if not missing_ml else "forwarded"),
              "model_inference": "not exercised; ambiguous probe runs only when ML runtime is unavailable",
              "ml_probe_diagnostic": ml_diagnostic,
              "http_receiver": "not tested: socket creation denied with PermissionError EPERM",
              "claude_transcript_and_permission_preview": "not tested: Claude worker Bash sandbox cannot start",
              "lm_studio": "pending user-run experiment outside VM"}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    print(json.dumps(collect(args.out), indent=2))
