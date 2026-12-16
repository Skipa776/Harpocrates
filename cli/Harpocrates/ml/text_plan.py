"""Planner for the text model: decides which findings stand and which whole lines are redacted.

Lines are 1-based in Finding.line and 0-based in rows. A REGEX finding is a rule finding; any other is a candidate.
1-5: split the text into lines; place each finding on a 0-based line (_index); score the model rows of those lines.
     A verifier result count that does not match the rows makes every row REVIEW.
6: a candidate on a SAFE row is dropped.
7: every SECRET or REVIEW row with a non-empty line gets one TEXT_MODEL (or TEXT_MODEL_REVIEW) line finding.
8: a rule finding on a SAFE row with an unusable token gets one TEXT_MODEL_RULE_LINE finding for its line.
9-12: blocked when a finding has no line; findings in order; review and rows counts; verdict SECRET > REVIEW > SAFE.
The text model is the only verifier: there is no switch in the product. `deadline` (set by the hook) bounds scoring;
`review_note()` gives the fixed sentence the hook adds to a refusal when some rows could not be scored.
Nothing here logs or prints text.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence, Union

from Harpocrates.core.result import EvidenceType, Finding
from Harpocrates.detectors import ported_rules
from Harpocrates.ml import model_rows, text_verifier
from Harpocrates.ml.text_verifier import REVIEW, SAFE, SECRET, RowResult, TextVerifier


class TextModelBlocked(Exception):  # a refusal, named for what it is  # noqa: N818
    """
    Description: A finding could not be placed in the text, so nothing can be redacted for it: the caller must refuse.
    Parameters: None
    Output: The exception, raised by findings_for() when the plan is blocked.
    """


deadline: Optional[float] = None  # a time.monotonic() value set by the hook; None: no limit (read tool, gate)
_reasons: set = set()  # the REVIEW reason codes seen in this process (fixed codes only, never text)


def split_lines(text: str) -> List[str]:
    """
    Description: Split a text into lines exactly as the model's training read them: CRLF and CR become LF, then the text is
        split on LF.
    Parameters:
        text: the text to split.
    Output: A list of str, one per line.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


@dataclass(frozen=True)
class Plan:
    """
    Description: The findings that stand, the verdict, the rows given to the model, the REVIEW rows, and whether it is
        blocked.
    Parameters:
        findings: the findings that stand, in the order plan() builds them.
        verdict: SECRET, REVIEW or SAFE.
        rows: the number of model rows.
        review: the number of rows with a REVIEW verdict.
        blocked: True when a finding could not be placed in the text.
    Output: A frozen Plan instance.
    """

    findings: List[Finding]
    verdict: str
    rows: int
    review: int
    blocked: bool


def _first(finding: Finding) -> str:
    """
    Description: The first line of a finding's token, with line ends read as split_lines reads them.
    Parameters:
        finding: the finding; a token of None counts as empty.
    Output: The first line as a str, possibly empty.
    """
    return (finding.token or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")[0]


def _index(finding: Finding, lines: Sequence[str]) -> Optional[int]:
    """
    Description: The 0-based line a finding sits on (rule 3 of the module header). The stated line is used when it is in
        range and contains the first line of the token. Otherwise the line nearest to the stated one that contains it is
        used, then the stated line when it is in range.
    Parameters:
        finding: the finding to place.
        lines: the lines of the text.
    Output: The 0-based line index, or None when the finding has no usable line.
    """
    first = _first(finding)
    line = finding.line if isinstance(finding.line, int) else None
    in_range = line is not None and 1 <= line <= len(lines)
    if in_range and first in lines[line - 1]:
        return line - 1
    holders = [i for i, text in enumerate(lines) if first and first in text]
    if holders:
        target = line - 1 if line is not None else 0
        return min(holders, key=lambda i: abs(i - target))
    return line - 1 if in_range else None


def plan(text: str, path: str, findings: Sequence[Finding], verifier) -> Plan:
    """
    Description: The planner's decision for one text: rules 1 to 12 of the module header, in order. Rule findings (REGEX)
        always stand. Candidates stand unless their row is SAFE; a candidate with no placed row is dropped too. Each SECRET or REVIEW row with text gets one TEXT_MODEL
        or TEXT_MODEL_REVIEW finding. A rule finding on a SAFE row whose token cannot be found in that row gets one
        TEXT_MODEL_RULE_LINE finding. A finding with no line blocks the plan. A count of results that does not match the
        rows makes every row REVIEW with reason "count". The module-level deadline, when set, is passed to score().
    Parameters:
        text: the whole text.
        path: the file's path inside its repository, or "".
        findings: the findings for this text.
        verifier: an object with score(lines, rows, path, **options), such as TextVerifier.
    Output: A Plan.
    """
    lines = split_lines(text)
    placed = [(finding, _index(finding, lines)) for finding in findings]
    numbers = [index + 1 for finding, index in placed
               if index is not None and finding.type not in ported_rules.NAMES]
    rows = [number - 1 for number in model_rows.model_rows(lines, numbers)]
    extra = {} if deadline is None else {"deadline": deadline}
    results = verifier.score(lines, rows, path, **extra)
    if len(results) != len(rows):
        results = [RowResult(REVIEW, None, "count")] * len(rows)
    _reasons.update(result.reason for result in results if result.verdict == REVIEW)
    by_row = dict(zip(rows, results))
    rule = [(finding, index) for finding, index in placed if finding.evidence == EvidenceType.REGEX]
    standing = [finding for finding, index in placed
                if finding.evidence != EvidenceType.REGEX and index is not None and by_row[index].verdict != SAFE]
    flagged = [row for row in rows if by_row[row].verdict in (SECRET, REVIEW) and lines[row].strip()]
    line_findings = [Finding(type="TEXT_MODEL" if by_row[row].verdict == SECRET else "TEXT_MODEL_REVIEW", snippet="",
                             evidence=EvidenceType.ML, line=row + 1, token=lines[row].strip(),
                             confidence=by_row[row].probability) for row in flagged]
    rule_line = [Finding(type="TEXT_MODEL_RULE_LINE", snippet="", evidence=EvidenceType.ML, line=row + 1,
                         token=lines[row].strip())
                 for row in rows
                 if by_row[row].verdict == SAFE and lines[row].strip()
                 and any(index == row and not (_first(finding) and _first(finding) in lines[row])
                         for finding, index in rule)]
    blocked = any(index is None for _, index in placed)
    review = sum(by_row[row].verdict == REVIEW for row in rows)
    if rule or any(result.verdict == SECRET for result in by_row.values()):
        verdict = SECRET
    elif review or blocked:
        verdict = REVIEW
    else:
        verdict = SAFE
    found = [finding for finding, _ in rule] + standing + line_findings + rule_line
    return Plan(findings=found, verdict=verdict, rows=len(rows), review=review, blocked=blocked)


def enabled() -> bool:
    """
    Description: Always True. The text model is the only verifier of the read tool, the hooks and the gate; nothing in the
        product turns it off. A missing or changed model file means "cannot score" (REVIEW), never the older verifier. The
        test fixtures replace this function (cli/tests/conftest.py, fixture `_text_model_switch`), so the older verifier is
        reachable only from tests.
    Parameters: None
    Output: True.
    """
    return True


def review_note() -> str:
    """
    Description: One fixed sentence for the REVIEW reasons seen in this process, or "" when there were none. The first
        matching reason wins, in the order files, dependency, timeout, then a general sentence. Never contains text.
    Parameters: None
    Output: The sentence as a str, or "".
    """
    if not _reasons:
        return ""
    if "files" in _reasons:
        return "Harpo's text model is not installed or its files changed: run `harpo model install`."
    if "dependency" in _reasons:
        return "Harpo's text model needs the packages onnxruntime and tokenizers."
    if "timeout" in _reasons:
        return "Harpo ran out of time scoring this file (timed out)."
    return "Harpo's text model could not score some lines."


@lru_cache(maxsize=1)
def verifier() -> TextVerifier:
    """
    Description: The process's one text verifier (one session), created on the first call.
    Parameters: None
    Output: A TextVerifier.
    """
    return TextVerifier()


def findings_for(text: str, path: str, findings: Sequence[Finding]) -> List[Finding]:
    """
    Description: The findings that stand for a text when the text model is on: plan() run with the process's verifier.
    Parameters:
        text: the whole text.
        path: the file's path inside its repository, or "".
        findings: the findings for this text.
    Output: The list of standing findings. Raises TextModelBlocked when a finding could not be placed in the text.
    """
    decided = plan(text, path, findings, verifier())
    if decided.blocked:
        raise TextModelBlocked("a finding could not be placed in the text, so the text cannot be redacted")
    return decided.findings


@dataclass(frozen=True)
class ScanOutcome:
    """
    Description: The result of a scan: the findings that stand, the rows scored (SECRET or SAFE, not REVIEW), whether a
        model load failed, and the files whose findings could not be placed or that could not be read as text. Those
        files keep only their rule findings.
    Parameters:
        findings: the findings that stand, across all files.
        rows: the number of rows with a SECRET or SAFE verdict.
        load_failed: True when a REVIEW reason is files, dependency or load.
        blocked_files: the paths of the files listed above.
    Output: A frozen ScanOutcome instance.
    """

    findings: List[Finding]
    rows: int
    load_failed: bool
    blocked_files: List[str]


_LOAD_REASONS = ("files", "dependency", "load")


def scan_findings(findings: Sequence[Finding]) -> ScanOutcome:
    """
    Description: Apply plan() to every file of the findings. Files keep their first-seen order; findings without a file pass
        unchanged. The REVIEW reasons seen so far are cleared first. A file that cannot be read as text (OSError or
        ValueError) keeps only its rule findings and is listed in blocked_files, and so does a file whose plan is blocked.
    Parameters:
        findings: the findings of one or more files.
    Output: A ScanOutcome.
    """
    from Harpocrates.read import _read_text  # lazy: read.py imports this module

    _reasons.clear()
    groups: dict = {}
    for finding in findings:
        groups.setdefault(finding.file, []).append(finding)
    out: List[Finding] = []
    rows = 0
    blocked_files: List[str] = []
    for file, file_findings in groups.items():
        if file is None:
            out.extend(file_findings)
            continue
        rule = [finding for finding in file_findings if finding.evidence == EvidenceType.REGEX]
        try:
            text = _read_text(Path(file))
        except (OSError, ValueError):
            blocked_files.append(file)
            out.extend(rule)
            continue
        decided = plan(text, model_path(file), file_findings, verifier())
        if decided.blocked:
            blocked_files.append(file)
            out.extend(rule)
            continue
        rows += decided.rows - decided.review
        out.extend(replace(finding, file=file) for finding in decided.findings)
    load_failed = any(reason in _reasons for reason in _LOAD_REASONS)
    return ScanOutcome(findings=out, rows=rows, load_failed=load_failed, blocked_files=blocked_files)


def _repo_root(full: str) -> Optional[str]:
    """
    Description: The nearest folder, from the file's own folder up, with an entry named .git (file or folder).
    Parameters:
        full: the absolute path of the file.
    Output: The folder's path, or None when no folder up to the filesystem root has such an entry.
    """
    folder = os.path.dirname(full)
    while not os.path.lexists(os.path.join(folder, ".git")):
        if os.path.dirname(folder) == folder:
            return None
        folder = os.path.dirname(folder)
    return folder


def model_path(path: Union[str, Path], cwd: Union[str, Path, None] = None) -> str:
    """
    Description: The path the model is given for a file, never absolute. Relative to its repository root when it has one;
        otherwise relative to the base folder when the file is inside it; otherwise the base name. Written with "/" and cut
        to 120 characters. An empty path gives "".
    Parameters:
        path: the file's path, relative to cwd or absolute.
        cwd: the base folder, or None for the process's working folder.
    Output: The path as a str.
    """
    if not os.fspath(path):
        return ""
    base = os.path.abspath(Path.cwd() if cwd is None else cwd)
    full = os.path.abspath(os.path.join(base, os.fspath(path)))
    root = _repo_root(full)
    if root is not None:
        rel = os.path.relpath(full, root)
    elif os.path.commonpath([full, base]) == base:
        rel = os.path.relpath(full, base)
    else:
        rel = os.path.basename(full)
    return Path(rel).as_posix()[:120]


def status() -> dict:
    """
    Description: Whether the three model files exist in text_verifier.model_dir(). Loads nothing.
    Parameters: None
    Output: {"mode": "text", "files_present": True or False}.
    """
    folder = text_verifier.model_dir()
    names = (text_verifier.MODEL, text_verifier.CONFIG, text_verifier.TOKENIZER)
    return {"mode": "text", "files_present": all((folder / name).is_file() for name in names)}
