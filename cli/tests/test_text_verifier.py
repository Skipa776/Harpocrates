"""The text model's verifier (I3): probabilities equal the training export on the 128 synthetic fixtures, and every
row that cannot be scored gets REVIEW, never SAFE and never an exception."""

import json
import logging
import os
import shutil
import sys
from pathlib import Path

import pytest

from Harpocrates import envvars
from Harpocrates.ml import text_verifier as tv
from Harpocrates.ml.text_verifier import REVIEW, SAFE, SECRET, TextVerifier

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "text_model" / "fixtures.json").read_text(encoding="utf-8"))["fixtures"]
THRESHOLD = 0.018510818481445312
CANARY = "canary-value-4f9a2c7e1b"  # synthetic; must never reach a log line
LINES = ["import os", f'password = "{CANARY}"', "print(1)", "x = 2", "y = 3"]


@pytest.fixture(scope="module")
def bundle():
    pytest.importorskip("tokenizers")
    pytest.importorskip("onnxruntime")
    folder = envvars.getenv("TEXT_MODEL_DIR")
    if not folder or not all((Path(folder) / n).is_file() for n in (tv.MODEL, tv.CONFIG, tv.TOKENIZER)):
        pytest.skip("HARPO_TEXT_MODEL_DIR does not hold the model files: the text model is NOT tested")
    return Path(folder)


def _path(rel: str) -> str:
    return rel.split("/", 1)[-1]


def test_probabilities_and_verdicts_equal_the_export_on_every_fixture(bundle):
    v = TextVerifier(bundle)
    assert v.threshold == THRESHOLD
    worst = 0.0
    for f in FIXTURES:
        (r,) = v.score(f["source_lines"], [f["line"]], _path(f["rel"]))
        assert r.reason == "scored" and r.verdict == (SECRET if f["p_fp32"] >= THRESHOLD else SAFE), f["kind"]
        worst = max(worst, abs(r.probability - f["p_fp32"]))
    assert worst <= 1e-3
    assert {SECRET, SAFE} == {(SECRET if f["p_fp32"] >= THRESHOLD else SAFE) for f in FIXTURES}  # both verdicts occur


def test_batch_size_does_not_change_a_row(bundle):
    f = FIXTURES[0]
    lines, path, rows = f["source_lines"], _path(f["rel"]), [0, 1, 2, 1, 0, 2, 2, 1, 0, 1]
    got = {b: TextVerifier(bundle, batch=b).score(lines, rows, path) for b in (1, 8, 32)}
    assert [r.verdict for r in got[1]] == [r.verdict for r in got[8]] == [r.verdict for r in got[32]]
    assert max(abs(a.probability - b.probability) for b8 in (got[8], got[32]) for a, b in zip(got[1], b8)) <= 1e-4
    assert abs(got[8][1].probability - f["p_fp32"]) <= 1e-3 and got[8][1] == got[8][3]  # a repeated row, the same result


def test_no_rows_loads_nothing(tmp_path):
    v = TextVerifier(tmp_path / "absent")
    assert v.score(LINES, [], "a.py") == [] and v._session is None and v._broken is None


def _all_review(results, n, reason):
    return len(results) == n and all(r.verdict == REVIEW and r.probability is None and r.reason == reason for r in results)


def test_missing_folder_gives_review_and_is_not_tried_again(tmp_path, monkeypatch, caplog):
    v, calls = TextVerifier(tmp_path / "absent"), []
    real = v._load
    monkeypatch.setattr(v, "_load", lambda: (calls.append(1), real()))
    with caplog.at_level(logging.WARNING):
        assert _all_review(v.score(LINES, [1, 2], "a.py"), 2, "files")
        assert _all_review(v.score(LINES, [1], "a.py"), 1, "files")
    assert len(calls) == 1 and v.threshold is None
    assert CANARY not in caplog.text and "absent" not in caplog.text


def test_a_changed_model_file_gives_review(bundle, tmp_path):
    for n in (tv.CONFIG, tv.TOKENIZER):
        shutil.copy(bundle / n, tmp_path / n)
    (tmp_path / tv.MODEL).write_bytes((bundle / tv.MODEL).read_bytes()[:-1] + b"\x00")  # the same size, one byte changed
    assert _all_review(TextVerifier(tmp_path).score(LINES, [1], "a.py"), 1, "files")


def test_a_changed_file_gives_review(bundle, tmp_path):
    for name in (tv.CONFIG, tv.TOKENIZER):
        folder = tmp_path / name
        folder.mkdir()
        for n in (tv.CONFIG, tv.TOKENIZER):
            shutil.copy(bundle / n, folder / n)
        os.symlink((bundle / tv.MODEL).resolve(), folder / tv.MODEL)
        with open(folder / name, "ab") as fh:
            fh.write(b" ")
        assert _all_review(TextVerifier(folder).score(LINES, [1], "a.py"), 1, "files"), name


def test_a_missing_package_gives_review(bundle, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # makes `import onnxruntime` raise ImportError
    assert _all_review(TextVerifier(bundle).score(LINES, [1, 3], "a.py"), 2, "dependency")


class _Tok:
    """A stand-in tokenizer, so the failure paths run without the model files."""

    def encode(self, text):
        return type("E", (), {"offsets": [(i, i + 1) for i in range(len(text))]})()

    def encode_batch(self, texts):
        return [type("E", (), {"ids": [1] * 128, "attention_mask": [1] * 128})() for _ in texts]


class _Session:
    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), 0

    def run(self, _names, feed):
        self.calls += 1
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return [out(len(feed["input_ids"])) if callable(out) else out]


def _loaded(outputs, batch=8):
    v = TextVerifier(Path("unused"), batch=batch)
    v._session, v._tokenizer, v._threshold = _Session(outputs), _Tok(), THRESHOLD
    return v


def test_scores_map_to_verdicts_at_the_threshold():
    import numpy as np

    v = _loaded([np.array([[0.0], [THRESHOLD - 1e-9], [THRESHOLD], [1.0]], np.float32).astype(np.float64)])
    assert [r.verdict for r in v.score(LINES, [0, 1, 2, 3], "a.py")] == [SAFE, SAFE, SECRET, SECRET]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.01, 1.01])
def test_an_impossible_probability_gives_review_for_that_row_only(bad):
    import numpy as np

    got = _loaded([np.array([0.5, bad, 0.0])]).score(LINES, [0, 1, 2], "a.py")
    assert [(r.verdict, r.reason) for r in got] == [(SECRET, "scored"), (REVIEW, "output"), (SAFE, "scored")]
    assert got[1].probability is None


def _bad_outputs():
    import numpy as np

    return [np.array([0.5, 0.5]), np.zeros((3, 2)), np.zeros((1, 3)), np.float64(0.0), np.array(["0.0", "0.0", "0.0"]),
            np.array([False, False, False]), np.array([0, 0, 0]), np.zeros(3, np.complex128), np.zeros((3, 1, 1)), None, [0.0, 0.0, 0.0][:2]]


@pytest.mark.parametrize("case", range(11))
def test_an_output_that_is_not_one_real_number_per_row_gives_review_for_the_batch(case):
    assert _all_review(_loaded([_bad_outputs()[case]]).score(LINES, [0, 1, 2], "a.py"), 3, "output")


def test_both_output_shapes_of_the_model_are_read():
    import numpy as np

    for out in (np.array([0.9, 0.0], np.float32), np.array([[0.9], [0.0]], np.float32)):
        assert [r.verdict for r in _loaded([out]).score(LINES, [0, 1], "a.py")] == [SECRET, SAFE]


@pytest.mark.parametrize("threads, batch", [(4, 0), (0, 8), (4, -1), (4, 2.5), ("4", 8)])
def test_impossible_settings_are_refused_when_the_verifier_is_made(threads, batch):
    with pytest.raises(ValueError):
        TextVerifier(Path("unused"), threads=threads, batch=batch)


@pytest.mark.parametrize("limit", ["many", float("nan"), object()])
def test_a_budget_that_is_not_a_number_gives_review_not_an_exception(limit):
    import numpy as np

    assert _all_review(_loaded([lambda n: np.zeros(n)]).score(LINES, [0, 1], "a.py", max_rows=limit), 2, "error")


def test_a_broken_log_handler_does_not_turn_review_into_an_exception(tmp_path):
    import numpy as np

    class Broken(logging.Handler):
        def emit(self, record):
            raise RuntimeError("handler")

    handler = Broken()
    tv.logger.addHandler(handler)
    try:
        assert _all_review(TextVerifier(tmp_path / "absent").score(LINES, [1], "a.py"), 1, "files")
        assert _all_review(_loaded([RuntimeError("x")]).score(LINES, [1], "a.py"), 1, "error")
    finally:
        tv.logger.removeHandler(handler)


def _fake_bundle(tmp_path, monkeypatch, config, model=b"not an onnx file", tokenizer=b"{}"):
    """A model folder of small made-up files with a manifest that matches them: every check after the hashes runs."""
    import hashlib

    files = {tv.CONFIG: json.dumps(config).encode(), tv.TOKENIZER: tokenizer, tv.MODEL: model}
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    manifest = tmp_path / "hashes.json"
    manifest.write_text(json.dumps({n: hashlib.sha256(d).hexdigest() for n, d in files.items()}))
    monkeypatch.setattr(tv, "MANIFEST", manifest)
    return tmp_path


GOOD = {"mode": "text_onnx", "max_length": 128, "thresholds": {"gate": THRESHOLD, "commit": THRESHOLD}}


@pytest.mark.parametrize("change", [
    {"mode": "features"}, {"max_length": 256}, {"thresholds": {"commit": THRESHOLD}}, {"thresholds": {"gate": "0.0185"}},
    {"thresholds": {"gate": 0.0}}, {"thresholds": {"gate": 1.5}}, {"thresholds": {"gate": float("nan")}},
    {"thresholds": {"gate": True}}, {"thresholds": {"gate": 1}}, {"thresholds": None},
])
def test_a_config_this_code_was_not_written_for_gives_review(tmp_path, monkeypatch, change):
    v = TextVerifier(_fake_bundle(tmp_path, monkeypatch, {**GOOD, **change}))
    assert _all_review(v.score(LINES, [1], "a.py"), 1, "files") and v.threshold is None


def test_a_model_file_that_does_not_load_gives_review(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    v = TextVerifier(_fake_bundle(tmp_path, monkeypatch, GOOD))
    assert _all_review(v.score(LINES, [1, 2], "a.py"), 2, "load") and v._session is None and v._tokenizer is None


def test_first_calls_from_several_threads_load_once(tmp_path, monkeypatch):
    import threading
    import time

    v, calls = TextVerifier(tmp_path / "absent"), []

    def slow_load():
        calls.append(1)
        time.sleep(0.05)
        raise OSError("absent")

    monkeypatch.setattr(v, "_load", slow_load)
    got = []
    threads = [threading.Thread(target=lambda: got.append(v.score(LINES, [1], "a.py"))) for _ in range(6)]
    for t_ in threads:
        t_.start()
    for t_ in threads:
        t_.join()
    assert len(calls) == 1 and len(got) == 6 and all(_all_review(g, 1, "files") for g in got)


def test_a_failing_batch_does_not_take_the_others_with_it(caplog):
    import numpy as np

    v = _loaded([lambda n: np.full(n, 0.9), RuntimeError(CANARY), lambda n: np.zeros(n)], batch=2)
    with caplog.at_level(logging.WARNING):
        got = v.score(LINES, [0, 1, 2, 3, 4], "a.py")
    assert [(r.verdict, r.reason) for r in got] == [(SECRET, "scored")] * 2 + [(REVIEW, "error")] * 2 + [(SAFE, "scored")]
    assert "RuntimeError" in caplog.text and CANARY not in caplog.text


def test_a_row_outside_the_file_gives_review_not_an_exception():
    import numpy as np

    got = _loaded([lambda n: np.zeros(n)], batch=1).score(LINES, [99, 1], "a.py")
    assert [(r.verdict, r.reason) for r in got] == [(REVIEW, "error"), (SAFE, "scored")]


@pytest.mark.parametrize("limit, scored", [(3, 3), (0, 0), (9, 5), (-1, 0)])
def test_rows_over_the_limit_get_review(limit, scored):
    import numpy as np

    got = _loaded([lambda n: np.zeros(n)] * 5, batch=2).score(LINES, [0, 1, 2, 3, 4], "a.py", max_rows=limit)
    assert [r.reason for r in got] == ["scored"] * scored + ["overflow"] * (5 - scored)
    assert all(r.verdict == REVIEW for r in got[scored:])


def test_telemetry_is_off_and_the_folder_comes_from_the_environment(monkeypatch, tmp_path):
    assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"
    monkeypatch.setenv("HARPO_TEXT_MODEL_DIR", str(tmp_path / "m"))
    assert tv.model_dir() == tmp_path / "m"
    monkeypatch.delenv("HARPO_TEXT_MODEL_DIR")
    monkeypatch.delenv("HARPOCRATES_TEXT_MODEL_DIR", raising=False)
    monkeypatch.setattr(tv.paths, "peek_state_dir", lambda: tmp_path / "state")
    assert tv.model_dir() == tmp_path / "state" / "models" / "jev-vp"


def test_the_manifest_names_the_three_files_with_full_hashes():
    manifest = json.loads(tv.MANIFEST.read_text(encoding="utf-8"))
    assert set(manifest) == {tv.MODEL, tv.CONFIG, tv.TOKENIZER}
    assert all(len(h) == 64 and set(h) <= set("0123456789abcdef") for h in manifest.values())
