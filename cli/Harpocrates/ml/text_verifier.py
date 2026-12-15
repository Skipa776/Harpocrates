"""The Jev text model: hash-checked loading and scoring of rows.

A row is one line of a file (ml/model_rows.py says which lines are rows; ml/text_rows.py renders them). Each row gets
SECRET (probability at or above the threshold), SAFE (below it) or REVIEW (it could not be scored). REVIEW is never
permission: a missing file, a wrong hash, a missing package, a failed run or an impossible output all give REVIEW.

The model, its tokenizer and its config are not in the repository (the model is 130 MB). They are read from the folder
HARPO_TEXT_MODEL_DIR (default: models/jev-vp in the state folder), and each file must have the SHA-256 recorded in
models/text_model_hashes.json. Nothing is downloaded. Nothing here logs or returns source text.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from Harpocrates import envvars, paths
from Harpocrates.ml import text_rows
from Harpocrates.ml.onnx_verifier import _verify_file_hash

logger = logging.getLogger(__name__)

SAFE, SECRET, REVIEW = "SAFE", "SECRET", "REVIEW"
MANIFEST = Path(__file__).parent / "models" / "text_model_hashes.json"
MODEL, CONFIG, TOKENIZER = "jev_vp_final_s42.fp32.onnx", "model_config.json", "tokenizer.json"
BATCH, THREADS = 8, 4
LOAD_RESERVE = 8.0  # seconds: the model is loaded only when at least this much time is left before a deadline


@dataclass(frozen=True)
class RowResult:
    """
    Description: One row's verdict. The probability is None unless the row was scored; the reason is a fixed code, never
        text.
    Parameters:
        verdict: SAFE, SECRET or REVIEW.
        probability: the model's probability for the row, or None.
        reason: "scored" for a scored row, otherwise a fixed code such as "output", "timeout", "overflow" or "error".
    Output: A frozen RowResult instance.
    """

    verdict: str
    probability: Optional[float] = None
    reason: str = "scored"


def _warn(message: str, exc: BaseException) -> None:
    """
    Description: Log a failure by its exception type only; a broken log handler must not turn REVIEW into an exception.
    Parameters:
        message: what failed, for the log line.
        exc: the exception; only its type name is logged.
    Output: None. An error raised by the logger is swallowed.
    """
    try:
        logger.warning("%s (%s): its rows need review", message, type(exc).__name__)
    except Exception:
        pass


def model_dir() -> Path:
    """
    Description: The folder the model files are read from: HARPO_TEXT_MODEL_DIR when it is set, else models/jev-vp in the
        state folder.
    Parameters: None
    Output: A Path.
    """
    folder = envvars.getenv("TEXT_MODEL_DIR")
    return Path(folder) if folder else paths.peek_state_dir() / "models" / "jev-vp"


class TextVerifier:
    """
    Description: Scores rows with the text model. One instance holds one session; create it once per process.
    Parameters:
        folder: the folder that holds the model files, or None for model_dir().
        layer: the key of the threshold to use in the model config ("gate" by default).
        threads: the number of intra-op threads for the session.
        batch: the number of rows per model run.
    Output: A TextVerifier. Nothing is read until the first score.
    """

    def __init__(self, folder: Optional[Path] = None, layer: str = "gate", threads: int = THREADS, batch: int = BATCH) -> None:
        """
        Description: Store the settings and prepare an unloaded model. Raises ValueError when threads or batch is not a
            whole number from 1.
        Parameters:
            folder: the folder that holds the model files, or None for model_dir().
            layer: the key of the threshold to use in the model config.
            threads: the number of intra-op threads for the session.
            batch: the number of rows per model run.
        Output: None.
        """
        if not (isinstance(threads, int) and isinstance(batch, int) and threads >= 1 and batch >= 1):
            raise ValueError("threads and batch must be whole numbers from 1")
        self._folder, self._layer, self._threads, self._batch = folder, layer, threads, batch
        self._session = self._tokenizer = self._threshold = None
        self._broken: Optional[str] = None  # the reason code of a failed load: later calls do not try again
        self._lock = threading.Lock()  # one load, even when several threads ask for the first row at once

    def _load(self) -> None:
        """
        Description: Read the manifest and the config, tokenizer and model files, check each file's SHA-256 against the
            manifest, check the config (mode, max_length and a threshold from 0 to 1, NaN refused), then build the ONNX
            session and the tokenizer from the verified bytes. The session is set last and marks the model as loaded.
        Parameters: None
        Output: None. Raises ValueError when the config is not the one this code was written for; other errors (OSError,
            KeyError, TypeError, ImportError, or the runtimes' own types) propagate to _ready().
        """
        folder = Path(self._folder) if self._folder else model_dir()
        expected = json.loads(MANIFEST.read_text(encoding="utf-8"))
        files = {name: _verify_file_hash(folder / name, expected) for name in (CONFIG, TOKENIZER, MODEL)}
        config = json.loads(files[CONFIG])
        threshold = config["thresholds"][self._layer]
        if (config.get("mode") != "text_onnx" or config.get("max_length") != text_rows.MAX_TOKENS
                or type(threshold) is not float or not 0.0 < threshold <= 1.0):  # NaN fails the comparison too
            raise ValueError("the text model's config is not the one this code was written for")
        import onnxruntime as ort  # lazy; the package __init__ has already turned its telemetry off
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = self._threads, 1
        # both are built from the bytes that were hashed, so a file swapped after the check is never read
        session = ort.InferenceSession(files[MODEL], options, providers=["CPUExecutionProvider"])
        tokenizer = text_rows.configure(Tokenizer.from_str(files[TOKENIZER].decode("utf-8")))
        self._tokenizer, self._threshold, self._session = tokenizer, threshold, session  # the session last: it marks "loaded"

    def _ready(self) -> Optional[str]:
        """
        Description: Load the model on first use. After a failed load no retry is made. The reason codes are "dependency"
            (ImportError), "files" (OSError, ValueError, KeyError or TypeError) and "load" (any other error). Only one thread
            loads at a time.
        Parameters: None
        Output: None when the model is loaded, else the reason code for REVIEW.
        """
        with self._lock:
            if self._session is None and self._broken is None:
                try:
                    self._load()
                except ImportError as exc:
                    self._broken = "dependency"
                    _warn("text model unavailable", exc)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    self._broken = "files"
                    _warn("text model files missing or not as recorded", exc)
                except Exception as exc:  # onnxruntime and tokenizers raise their own types
                    self._broken = "load"
                    _warn("text model did not load", exc)
            return self._broken

    @property
    def threshold(self) -> Optional[float]:
        """
        Description: The probability from which a row is SECRET. Reading it loads the model if that has not been tried yet.
        Parameters: None
        Output: The threshold as a float, or None when the model could not be loaded.
        """
        return None if self._ready() else self._threshold

    def _run(self, lines: Sequence[str], rows: Sequence[int], path: str) -> List[RowResult]:
        """
        Description: Encode the rows, run the session once and turn the output into results. Output that is not one float
            per row (shape (n,) or (n, 1)) gives REVIEW "output" for every row; a value that is not finite or is outside
            0 to 1 gives REVIEW "output" for that row. Errors from encoding or the session propagate to score(), which
            limits them to the batch.
        Parameters:
            lines: the file's lines without line ends.
            rows: 0-based indexes into `lines` for this batch.
            path: the file's path inside its repository, or "" when the text has no file.
        Output: One RowResult per row, in the order of `rows`.
        """
        import numpy as np

        ids, mask = text_rows.encode_rows(lines, rows, path, self._tokenizer)
        feed = {"input_ids": np.asarray(ids, np.int64), "attention_mask": np.asarray(mask, np.int64)}
        out = np.asarray(self._session.run(None, feed)[0])
        if out.dtype.kind != "f" or out.shape not in ((len(rows),), (len(rows), 1)):  # one real number per row, or nothing
            return [RowResult(REVIEW, None, "output")] * len(rows)
        out = out.reshape(-1).astype(np.float64)
        return [RowResult(SECRET if p >= self._threshold else SAFE, float(p)) if math.isfinite(p) and 0.0 <= p <= 1.0
                else RowResult(REVIEW, None, "output") for p in out.tolist()]

    def score(self, lines: Sequence[str], rows: Sequence[int], path: str, max_rows: Optional[int] = None,
              deadline: Optional[float] = None) -> List[RowResult]:
        """
        Description: One result per requested row, in the order asked for. Never returns SAFE for a row that was not
            scored, and never raises once `rows` is a list (only listing `rows` itself can raise: a caller error).
        Parameters:
            lines: the file's lines without line ends.
            rows: 0-based indexes into `lines`.
            path: the file's path inside its repository, or "" when the text has no file.
            max_rows: score at most this many rows (the first ones asked for); the rest get REVIEW "overflow". None: no limit.
            deadline: a time.monotonic() value, or None. An unloaded model is loaded only when at least LOAD_RESERVE seconds
                remain; a batch starts only when the time left is more than the previous batch took (0 for the first). Otherwise
                the rows not yet scored get REVIEW "timeout" and scoring ends. Rows already scored keep their results.
        Output: RowResult per row; the model is loaded on the first call that has a row, unless the deadline has passed.
        """
        rows = list(rows)
        if not rows:
            return []
        results: List[RowResult] = []
        try:
            if deadline is not None and self._session is None and self._broken is None \
                    and deadline - time.monotonic() < LOAD_RESERVE:
                return [RowResult(REVIEW, None, "timeout")] * len(rows)
            broken = self._ready()
            if broken:
                return [RowResult(REVIEW, None, broken)] * len(rows)
            keep = len(rows) if max_rows is None else min(len(rows), max(0, int(max_rows)))
            last = 0.0  # seconds the previous batch took
            for start in range(0, keep, self._batch):
                if deadline is not None and deadline - time.monotonic() <= last:
                    results += [RowResult(REVIEW, None, "timeout")] * (keep - len(results))
                    break
                began = time.monotonic()
                part = rows[start:min(start + self._batch, keep)]
                try:
                    part_results = self._run(lines, part, path)
                except Exception as exc:  # this batch only: the others keep their scores
                    _warn("text model failed on a batch", exc)
                    part_results = [RowResult(REVIEW, None, "error")] * len(part)
                last = time.monotonic() - began
                results += part_results
            return results + [RowResult(REVIEW, None, "overflow")] * (len(rows) - len(results))
        except Exception as exc:  # anything else (a budget that is not a number, ...): what was scored stays, the rest is REVIEW
            _warn("text model could not score", exc)
            return results[:len(rows)] + [RowResult(REVIEW, None, "error")] * (len(rows) - len(results))
