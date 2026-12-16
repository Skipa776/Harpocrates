"""The text model is the only verifier: the product has no switch, a missing model is REVIEW, and scoring stops at the
hook's deadline. These tests keep text_plan.enabled() real (the `text_only` marker, see conftest.py). Synthetic text only."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from Harpocrates import hooks
from Harpocrates.core.result import EvidenceType, Finding
from Harpocrates.ml import text_plan
from Harpocrates.ml.text_verifier import REVIEW, SAFE, RowResult, TextVerifier
from Harpocrates.read import Redactor

pytestmark = pytest.mark.text_only

CANDIDATE_LINE = "keyring_label: synthetic-label-0007"  # no rule matches it: only the model can flag it
# The product's switch, with paths.home() following $HOME. Unlike child_python(), it does not force the legacy switch.
_PRODUCT_BOOT = (
    "import pathlib, os, runpy, sys\n"
    "import Harpocrates.paths\n"
    "Harpocrates.paths.home = lambda: pathlib.Path(os.environ['HOME'])\n"
    "runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)\n"
)


@pytest.fixture
def fresh_verifier():
    """The process's cached verifier is cleared before and after, so a test's model folder is the one it loaded."""
    text_plan.verifier.cache_clear()
    yield
    text_plan.verifier.cache_clear()


@pytest.fixture
def empty_model_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    folder = tmp_path / "no-model-here"
    folder.mkdir()
    monkeypatch.delenv("HARPOCRATES_TEXT_MODEL_DIR", raising=False)
    monkeypatch.setenv("HARPO_TEXT_MODEL_DIR", str(folder))
    return folder


def _repo(tmp_path: Path, text: str) -> Path:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / ".git").mkdir()
    (repo / "src" / "app.py").write_text(text, encoding="utf-8")
    return repo


def _read_event(repo: Path) -> dict:
    return {"hook_event_name": "PreToolUse", "session_id": "s", "cwd": str(repo), "tool_name": "Read",
            "tool_input": {"file_path": "src/app.py"}}


def _candidate(token: str, line: int) -> Finding:
    return Finding(type="GENERIC_SECRET", snippet="", evidence=EvidenceType.ENTROPY, line=line, token=token)


def test_enabled_is_always_on_whatever_the_old_switch_says(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HARPO_TEXT_MODEL", raising=False)
    monkeypatch.delenv("HARPOCRATES_TEXT_MODEL", raising=False)
    assert text_plan.enabled() is True
    for value in ("0", "1", ""):
        monkeypatch.setenv("HARPO_TEXT_MODEL", value)
        assert text_plan.enabled() is True


def test_missing_model_hides_the_candidate_line_and_keeps_the_others(empty_model_dir: Path, fresh_verifier) -> None:
    redacted = Redactor().redact(f"a = 1\n{CANDIDATE_LINE}\nb = 2")
    assert "synthetic-label-0007" not in redacted
    assert redacted.split("\n")[0] == "a = 1" and redacted.split("\n")[-1] == "b = 2"


def test_missing_model_denies_a_read_and_names_the_install_command(empty_model_dir: Path, fresh_verifier, tmp_path: Path,
                                                                   capsys: pytest.CaptureFixture) -> None:
    repo = _repo(tmp_path, f"a = 1\n{CANDIDATE_LINE}\n")
    code = hooks.decide(json.dumps(_read_event(repo)))
    out = capsys.readouterr().out
    payload = json.loads(out)["hookSpecificOutput"]
    assert code == 0 and payload["permissionDecision"] == "deny"
    assert "harpo model install" in payload["permissionDecisionReason"]
    assert "synthetic-label-0007" not in out


def test_scoring_stops_at_the_deadline_and_the_rest_is_review_timeout(tmp_path: Path) -> None:
    verifier = TextVerifier(folder=tmp_path, batch=8)
    verifier._session, verifier._tokenizer, verifier._threshold = object(), None, 0.5  # loaded: no files needed

    def slow_batch(lines, part, path):  # 0.05 s per batch of 8 rows, in place of the ONNX session
        time.sleep(0.05)
        return [RowResult(SAFE, 0.0) for _ in part]

    verifier._run = slow_batch
    lines = [f"value {i}" for i in range(40)]
    started = time.monotonic()
    results = verifier.score(lines, list(range(40)), "", deadline=started + 0.12)
    elapsed = time.monotonic() - started
    scored = [r for r in results if r.verdict == SAFE]
    assert len(results) == 40 and elapsed < 0.5
    assert 0 < len(scored) < 40 and len(scored) % 8 == 0
    assert results[:len(scored)] == scored
    assert all(r.verdict == REVIEW and r.reason == "timeout" for r in results[len(scored):])


def test_a_passed_deadline_scores_nothing_and_does_not_load_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    verifier = TextVerifier(folder=tmp_path)

    def never_load():
        raise AssertionError("the model was loaded after the deadline")

    monkeypatch.setattr(verifier, "_load", never_load)
    results = verifier.score(["a", "b"], [0, 1], "", deadline=time.monotonic() - 1.0)
    assert results == [RowResult(REVIEW, None, "timeout")] * 2


def _recording_loader(verifier: TextVerifier, calls: list) -> None:
    def load():
        calls.append("load")
        verifier._session, verifier._tokenizer, verifier._threshold = object(), None, 0.5

    verifier._load = load


def test_less_than_the_load_reserve_left_means_no_load_and_all_timeout(tmp_path: Path) -> None:
    verifier = TextVerifier(folder=tmp_path)
    calls: list = []
    _recording_loader(verifier, calls)
    results = verifier.score(["a", "b"], [0, 1], "", deadline=time.monotonic() + 2.0)
    assert calls == []
    assert results == [RowResult(REVIEW, None, "timeout")] * 2


def test_enough_time_left_starts_the_load(tmp_path: Path) -> None:
    verifier = TextVerifier(folder=tmp_path)
    calls: list = []
    _recording_loader(verifier, calls)
    verifier._run = lambda lines, part, path: [RowResult(SAFE, 0.0) for _ in part]
    results = verifier.score(["a", "b"], [0, 1], "", deadline=time.monotonic() + 30.0)
    assert calls == ["load"]
    assert results == [RowResult(SAFE, 0.0)] * 2


def test_a_batch_that_would_cross_the_deadline_is_not_started(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A made-up clock that only the batches move: a real sleep made this depend on the machine (a slow runner took
    # over 0.3 s for a 0.2 s batch, so the second batch was rightly not started and the count differed).
    from Harpocrates.ml import text_verifier

    clock = {"now": 100.0}
    monkeypatch.setattr(text_verifier, "time", type("Clock", (), {"monotonic": staticmethod(lambda: clock["now"])}))
    verifier = TextVerifier(folder=tmp_path, batch=8)
    verifier._session, verifier._tokenizer, verifier._threshold = object(), None, 0.5  # loaded already

    def batch_of_0_2_seconds(lines, part, path):
        clock["now"] += 0.2
        return [RowResult(SAFE, 0.0) for _ in part]

    verifier._run = batch_of_0_2_seconds
    lines = [f"value {i}" for i in range(40)]
    deadline = clock["now"] + 0.5
    results = verifier.score(lines, list(range(40)), "", deadline=deadline)
    scored = [r for r in results if r.verdict == SAFE]
    assert len(scored) == 16 and len(results) == 40  # two batches fit: 0.2 s + 0.2 s, the third would end after 0.5 s
    assert all(r.reason == "timeout" for r in results[16:])
    assert clock["now"] <= deadline  # it returned before the deadline


def test_plan_past_the_deadline_is_review_with_the_timeout_note(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(text_plan, "deadline", time.monotonic() - 1.0)
    decided = text_plan.plan(f"a = 1\n{CANDIDATE_LINE}\n", "src/app.py", [_candidate("synthetic-label-0007", 2)],
                             TextVerifier(folder=tmp_path))
    assert decided.verdict == REVIEW and decided.review >= 1
    assert "timed out" in text_plan.review_note()


def test_the_review_note_never_contains_scanned_text(tmp_path: Path, empty_model_dir: Path) -> None:
    marker = "synthetic-marker-0099"
    text_plan.plan(f"a = 1\nkeyring_label: {marker}\n", "src/app.py", [_candidate(marker, 2)],
                   TextVerifier(folder=empty_model_dir))
    note = text_plan.review_note()
    assert note != "" and marker not in note


def test_child_process_hook_matches_the_in_process_decision(tmp_path: Path, empty_model_dir: Path, fresh_verifier,
                                                            capsys: pytest.CaptureFixture) -> None:
    repo = _repo(tmp_path, f"a = 1\n{CANDIDATE_LINE}\n")
    event = _read_event(repo)
    done = subprocess.run([sys.executable, "-c", _PRODUCT_BOOT, "Harpocrates.hooks"], input=json.dumps(event).encode(),
                          capture_output=True, timeout=60)
    assert done.returncode == 0, done.stderr.decode()[-300:]
    hooks.decide(json.dumps(event))
    in_process = json.loads(capsys.readouterr().out)["hookSpecificOutput"]
    child = json.loads(done.stdout.decode())["hookSpecificOutput"]
    assert child == in_process and child["permissionDecision"] == "deny"
    assert "synthetic-label-0007" not in done.stdout.decode()
