"""`harpo scan` in text mode: rules plus the text model, when the model folder is installed (REL-4).

Every value here is synthetic, except the real-model test, which reads its lines from the fixtures file in the repository
and never prints them. The fake verifier answers rows from a table, so no model is needed except in that one test.
"""
from __future__ import annotations

import os
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from Harpocrates.cli import app
from Harpocrates.core.result import ScanResult
from Harpocrates.ml import text_plan, text_verifier
from Harpocrates.ml.text_plan import ScanOutcome
from Harpocrates.ml.text_verifier import REVIEW, SAFE, SECRET, RowResult

pytestmark = pytest.mark.text_only

AWS_LINE = 'aws = "AKIAIOSFODNN7EXAMPLE"\n'  # the AWS documentation example key: a rule finding (critical)
CANDIDATE = "Zq8Vt2Lm9Rk4Wp7Xc3Nb"  # a high-entropy value: an ENTROPY_CANDIDATE on its line
CANDIDATE_LINE = f'secret_thing = "{CANDIDATE}"\n'
# the real model folder for the tests that need it: set HARPO_TEST_MODEL_DIR; they are skipped without it
BUNDLE = Path(os.environ.get("HARPO_TEST_MODEL_DIR") or "/nonexistent/harpo-test-model")
FIXTURES = Path(__file__).parent / "fixtures" / "text_model" / "fixtures.json"
BUNDLE_PRESENT = all((BUNDLE / name).is_file() for name in (text_verifier.MODEL, text_verifier.CONFIG,
                                                            text_verifier.TOKENIZER))


class _FakeVerifier:
    """Answers each row with the first table entry whose key is in the row's line; SAFE otherwise."""

    def __init__(self, table):
        self.table = table

    def score(self, lines, rows, path, deadline=None):
        return [next((result for key, result in self.table.items() if key in lines[row]), RowResult(SAFE, 0.0))
                for row in rows]


@pytest.fixture
def model_folder(tmp_path, monkeypatch):
    folder = tmp_path / "model"
    folder.mkdir()
    monkeypatch.setenv("HARPO_TEXT_MODEL_DIR", str(folder))
    return folder


def _fake(monkeypatch, table=None):
    fake = _FakeVerifier(table or {})
    monkeypatch.setattr(text_plan, "verifier", lambda: fake)
    return fake


def _write(folder: Path, name: str, *lines: str) -> Path:
    path = folder / name
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _types(stdout: str):
    return [finding["type"] for finding in json.loads(stdout)["findings"]]


def test_rule_and_model_findings_are_reported(tmp_path, model_folder, monkeypatch):
    _fake(monkeypatch, {CANDIDATE: RowResult(SECRET, 0.99)})
    target = tmp_path / "project"
    target.mkdir()
    _write(target, "a.env", AWS_LINE, CANDIDATE_LINE)

    result = CliRunner().invoke(app, ["scan", str(target), "--json"])

    assert result.exit_code == 1
    types = _types(result.stdout)
    assert "AWS_ACCESS_KEY_ID" in types
    assert "TEXT_MODEL" in types
    leaked = CANDIDATE in result.stdout
    assert not leaked
    assert "verifier: text model " in result.stderr
    assert ", 2 rows scored" in result.stderr  # the rule line and the candidate line


def test_model_finding_is_masked_in_table_and_default_fail_on_is_medium(tmp_path, model_folder, monkeypatch):
    _fake(monkeypatch, {CANDIDATE: RowResult(SECRET, 0.99)})
    target = tmp_path / "project"
    target.mkdir()
    _write(target, "a.env", CANDIDATE_LINE)

    result = CliRunner().invoke(app, ["scan", str(target)])

    assert result.exit_code == 1
    assert "TEXT_MODEL" in result.stdout
    leaked = CANDIDATE in result.stdout
    assert not leaked


def test_fail_on_high_passes_with_only_a_model_finding(tmp_path, model_folder, monkeypatch):
    _fake(monkeypatch, {CANDIDATE: RowResult(SECRET, 0.99)})
    target = tmp_path / "project"
    target.mkdir()
    _write(target, "a.env", CANDIDATE_LINE)

    result = CliRunner().invoke(app, ["scan", str(target), "--json", "--fail-on", "high"])

    assert result.exit_code == 0
    assert _types(result.stdout) == ["ENTROPY_CANDIDATE", "TEXT_MODEL"]  # the candidate stands (info) and its line is flagged (medium)


def test_fail_on_high_fails_with_a_high_rule_finding(tmp_path, model_folder, monkeypatch):
    _fake(monkeypatch, {CANDIDATE: RowResult(SECRET, 0.99)})
    target = tmp_path / "project"
    target.mkdir()
    _write(target, "a.env", AWS_LINE, CANDIDATE_LINE)

    result = CliRunner().invoke(app, ["scan", str(target), "--json", "--fail-on", "high"])

    assert result.exit_code == 1
    assert "AWS_ACCESS_KEY_ID" in _types(result.stdout)


def test_candidate_scored_safe_leaves_only_the_rule_finding(tmp_path, model_folder, monkeypatch):
    _fake(monkeypatch, {CANDIDATE: RowResult(SAFE, 0.01)})
    target = tmp_path / "project"
    target.mkdir()
    _write(target, "a.env", AWS_LINE, CANDIDATE_LINE)

    result = CliRunner().invoke(app, ["scan", str(target), "--json"])

    assert result.exit_code == 1
    assert _types(result.stdout) == ["AWS_ACCESS_KEY_ID"]


def test_two_files_keep_their_own_findings(tmp_path, model_folder, monkeypatch):
    _fake(monkeypatch, {CANDIDATE: RowResult(SECRET, 0.99)})
    target = tmp_path / "project"
    target.mkdir()
    _write(target, "a.env", AWS_LINE)
    _write(target, "b.env", CANDIDATE_LINE)

    result = CliRunner().invoke(app, ["scan", str(target), "--json"])

    files = {finding["type"]: Path(finding["file"]).name for finding in json.loads(result.stdout)["findings"]}
    assert files == {"AWS_ACCESS_KEY_ID": "a.env", "ENTROPY_CANDIDATE": "b.env", "TEXT_MODEL": "b.env"}


def test_review_for_a_load_failure_exits_2(tmp_path, model_folder, monkeypatch):
    _fake(monkeypatch, {CANDIDATE: RowResult(REVIEW, None, "files")})
    target = tmp_path / "project"
    target.mkdir()
    _write(target, "a.env", CANDIDATE_LINE)

    result = CliRunner().invoke(app, ["scan", str(target), "--json"])

    assert result.exit_code == 2
    assert "text model could not be loaded: run `harpo model install`" in result.stderr


def test_review_for_another_reason_keeps_the_review_finding(tmp_path, model_folder, monkeypatch):
    _fake(monkeypatch, {CANDIDATE: RowResult(REVIEW, None, "timeout")})
    target = tmp_path / "project"
    target.mkdir()
    _write(target, "a.env", CANDIDATE_LINE)

    result = CliRunner().invoke(app, ["scan", str(target), "--json"])

    assert result.exit_code == 1
    assert _types(result.stdout) == ["ENTROPY_CANDIDATE", "TEXT_MODEL_REVIEW"]
    assert "could not be loaded" not in result.stderr


def test_no_model_folder_runs_the_older_verifier(tmp_path, monkeypatch):
    monkeypatch.setenv("HARPO_TEXT_MODEL_DIR", str(tmp_path / "missing"))
    built = []

    class _RecordingOnnxVerifier:
        def __init__(self, **kwargs):
            built.append(kwargs)
            raise RuntimeError("recorded, not loaded")

    import Harpocrates.ml.onnx_verifier as onnx_verifier

    monkeypatch.setattr(onnx_verifier, "OnnxVerifier", _RecordingOnnxVerifier)
    target = tmp_path / "project"
    target.mkdir()
    _write(target, "a.env", AWS_LINE)

    result = CliRunner().invoke(app, ["scan", str(target)])

    assert built == [{"layer": "commit", "lazy_load": False}]
    assert "legacy verifier: text model not installed (run `harpo model install`)" in result.stderr
    assert result.exit_code == 2


def test_explain_is_refused_in_text_mode(tmp_path, model_folder, monkeypatch):
    _fake(monkeypatch)
    target = _write(tmp_path, "a.env", AWS_LINE)

    result = CliRunner().invoke(app, ["scan", str(target), "--explain"])

    assert result.exit_code == 2
    assert "--explain needs the older verifier; it is not available with the text model" in result.stderr


def test_engine_rust_is_refused_in_text_mode(tmp_path, model_folder, monkeypatch):
    _fake(monkeypatch)
    target = _write(tmp_path, "a.env", AWS_LINE)

    result = CliRunner().invoke(app, ["scan", str(target), "--engine", "rust"])

    assert result.exit_code == 2
    assert ("--engine rust is not available with the text model; the Rust rules run in process when "
            "harpo-native is installed") in result.stderr


def test_history_does_not_call_scan_findings(tmp_path, model_folder, monkeypatch):
    import Harpocrates.cli as cli

    _fake(monkeypatch)
    called = []

    def _no_findings_history(path):
        return ScanResult(findings=[], scanned_files=0, total_lines=0, duration_ms=0.0, errors=[])

    def _recording_scan_findings(findings):
        called.append(True)
        return ScanOutcome(findings=[], rows=0, load_failed=False, blocked_files=[])

    monkeypatch.setattr(cli, "scan_git_history", _no_findings_history)
    monkeypatch.setattr(text_plan, "scan_findings", _recording_scan_findings)

    result = CliRunner().invoke(app, ["scan", str(tmp_path), "--history"])

    assert result.exit_code == 0
    assert called == []


@pytest.mark.skipif(not BUNDLE_PRESENT, reason="the text model bundle is not installed here")
def test_real_model_on_synthetic_folder(tmp_path, monkeypatch):
    """Two made-up passwords (random letters and digits, generated here) under a cued and a neutral name: the scanner
    proposes both lines and the real model flags them; neither value is printed."""
    import random
    import string

    monkeypatch.setenv("HARPO_TEXT_MODEL_DIR", str(BUNDLE))
    rng = random.Random(5)
    cued, neutral = ("".join(rng.choice(string.ascii_letters + string.digits) for _ in range(28)) for _ in range(2))
    folder = tmp_path / "synthetic"
    folder.mkdir()
    _write(folder, "store.py", "import os\n\n", f'db_password = "{cued}"\n', f'retry_window = "{neutral}"\n', "timeout = 30\n")
    _write(folder, "plain.py", "import os\n\n\ndef load(path):\n    return open(path).read()\n")

    result = CliRunner().invoke(app, ["scan", str(folder), "--json"])

    assert result.exit_code == 1
    assert "verifier: text model " in result.stderr and ", 2 rows scored" in result.stderr
    found = [(Path(f["file"]).name, f["line"]) for f in json.loads(result.stdout)["findings"] if f["type"] == "TEXT_MODEL"]
    assert found == [("store.py", 3), ("store.py", 4)]
    assert cued not in result.stdout and neutral not in result.stdout


def test_unreadable_file_with_rule_findings_is_blocked_and_keeps_them(tmp_path, model_folder, monkeypatch):
    """REL-9: a file the text reader refuses keeps its rule findings and is listed as blocked, not passed silently."""
    import Harpocrates.read as read
    from Harpocrates.core.result import EvidenceType, Finding

    target = _write(tmp_path, "a.env", AWS_LINE)
    real_read_text = read._read_text

    def _refuse_a_env(path):
        if Path(path).name == "a.env":
            raise ValueError(f"binary file, not read: {path}")
        return real_read_text(path)

    monkeypatch.setattr(read, "_read_text", _refuse_a_env)
    _fake(monkeypatch)
    finding = Finding(type="AWS_ACCESS_KEY_ID", snippet="AKIA", evidence=EvidenceType.REGEX, file=str(target), line=1)

    outcome = text_plan.scan_findings([finding])

    assert outcome.blocked_files == [str(target)]
    assert [f.evidence for f in outcome.findings] == [EvidenceType.REGEX]


def test_unreadable_file_makes_the_command_exit_2_and_name_the_file(tmp_path, model_folder, monkeypatch):
    import Harpocrates.read as read

    target = tmp_path / "project"
    target.mkdir()
    _write(target, "a.env", AWS_LINE)
    real_read_text = read._read_text

    def _refuse_a_env(path):
        if Path(path).name == "a.env":
            raise ValueError(f"file over 10 bytes, not read: {path}")
        return real_read_text(path)

    monkeypatch.setattr(read, "_read_text", _refuse_a_env)
    _fake(monkeypatch)

    result = CliRunner().invoke(app, ["scan", str(target), "--json"])

    assert result.exit_code == 2
    assert "could not place a finding in " in result.stderr and "a.env" in result.stderr
