"""
Core detection engine for Harpo.

Three-phase pipeline per line:
  1. CRITICAL regex  → Finding(CRITICAL, confidence=0.99) — skips ML
  2. HIGH regex      → Finding(HIGH,     confidence=0.95) — skips ML
  3. Entropy         → Finding(ENTROPY_CANDIDATE)         → ML verification

Regex hits bypass XGBoost entirely; only entropy candidates are forwarded
to the ML verifier. This keeps the fast path deterministic and CPU-free.

The rules run in Rust when the optional `harpo_native` extension is installed and has the same rules
(`rule_patterns()`); otherwise in Python, in `_python_scan_line`. HARPO_NATIVE=0 forces Python.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import re
from collections.abc import Sequence as SequenceABC
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

from Harpocrates import envvars
from Harpocrates.core import classification
from Harpocrates.core.classification import extract_var_name, infer_category
from Harpocrates.core.passwords import OPEN_VALUE_REASON, UnterminatedPassword, password_findings
from Harpocrates.core.result import EvidenceType, Finding, Severity
from Harpocrates.detectors import ported_rules
from Harpocrates.detectors.entropy_detector import looks_like_secret, shannon_entropy
from Harpocrates.detectors.path_tokens import benign_path_token
from Harpocrates.detectors.regex_patterns import CRITICAL_SIGNATURES, HIGH_SIGNATURES
from Harpocrates.ml.context import HIGH_RISK_EXTENSIONS, LOW_NOISE_EXTENSIONS
from Harpocrates.utils.file_utils import MEMORY_CAP, PIECE_OVERLAP, iter_line_pieces

if TYPE_CHECKING:
    from Harpocrates.core.classification import CategoryInference
    from Harpocrates.ml.context import CodeContext
    from Harpocrates.ml.verifier import Verifier


class MLVerificationError(RuntimeError):
    """
    Description: Represent failure to complete explicitly requested ML verification.
    Parameters: None
    Output: A RuntimeError subtype raised for verifier failures or result-count mismatches.
    """


_ML_VERIFICATION_BATCH_SIZE = 1024


# Tier 2: tightened token alphabet — drops '.' so dotted identifiers and URLs
# no longer form single long tokens. Retains '-' for UUID-style and hyphenated
# API keys (Azure SAS, some OAuth tokens). Minimum length matches the
# looks_like_secret() floor, eliminating a redundant per-token short check.
_TOKEN_RE = re.compile(r"[A-Za-z0-9+/=_\-]{20,}")

# Tier 2: strip URL and data: URI runs before tokenizing so CDN/IDP/doc URLs
# and inline sourcemap data URIs don't generate entropy candidates.
_URL_RE = re.compile(r"(?:https?://|data:)\S+")

# Tier 1: pure base64 lines of PEM / X.509 certificate bodies.
# RFC 7468 specifies exactly 64 chars per non-terminal body line. Using {64}
# (not a range) avoids false-matching 60–63 or 65–76 char real-credential
# lines in non-PEM contexts (raw AES-256 keys, JWT segments, etc.).
_PEM_BODY_RE = re.compile(r"^[A-Za-z0-9+/]{64}$")

# Comment detection — all common styles: Python/shell/Ruby/YAML (#),
# JS/TS/Go/Java/C/Rust (// and /* */), HTML/XML (<!-- -->), SQL/Lua (--).
# Single `*` catches continuation lines inside /* */ blocks.
_COMMENT_PREFIXES = ("#", "//", "/*", "*", "<!--", "--")
_COMMENT_STRIP_RE = re.compile(r"^(?:#+|//+|/\*+|\*+|<!--|--)\s*")
# The prose-comment fast path: one compiled regex, about 10x faster than any() over the characters on heavily
# commented files.
_PROSE_FILTER_RE = re.compile(r"[=:'\"]")

# Phase 2b: sensitive-variable assignment bypass — forwards low-entropy literals
# assigned to clearly credential-named variables directly to ML, skipping the
# entropy gate. Only fires when regex phases found nothing on the line.
_SENSITIVE_ASSIGNMENT_RE = re.compile(
    r"(?i)(?<![a-zA-Z])(?:pass(?:word|wd|w)?|pwd|usr(?:name)?|user|host|conn(?:ection|str)?|secret|token|key|auth|cred)[a-z0-9_]{0,40}\s*[:=]\s*['\"]([^'\"]{3,100})['\"]"
)

# Phase 2c: unquoted KEY=VALUE for .env-style files. Restricted to
# HIGH_RISK_EXTENSIONS (detector.py gates by file extension). Covers cases
# _SENSITIVE_ASSIGNMENT_RE misses because .env files write values without quotes.
# Value stops at whitespace or quote to avoid double-matching quoted .env values.
# Intentionally excludes `host` and `user` — unquoted HOST=localhost and
# USER=postgres are standard config, not credentials; quoted variants are still
# caught by _SENSITIVE_ASSIGNMENT_RE.
_ENV_ASSIGNMENT_RE = re.compile(
    r"(?i)(?<![a-zA-Z])(?:pass(?:word|wd|w)?|pwd|conn(?:ection|str)?|secret|token|key|auth|cred|url|endpoint|callback)[a-z0-9_]{0,40}\s*=\s*([^\s'\"]{3,200})"
)

# Phase 2d: credential shapes the tokenizer cannot see, forwarded to ML as
# candidates (the verifier decides). Tokens are >=20 chars of [A-Za-z0-9+/=_-]
# and URLs are stripped, so these never became entropy candidates:
# - URI with userinfo password (postgres://user:pw@host, redis://:pw@host)
# Scheme is bounded and must not continue a longer [a-z0-9+.-] run: otherwise a long dotted/hyphenated
# run with no "://" is rescanned from every boundary (quadratic on minified lines).
_CONN_URI_RE = re.compile(r"(?<![a-z0-9+.\-])[a-z][a-z0-9+.\-]{0,19}://[^\s:/@'\"]*:[^\s@'\"/]{3,}@[^\s'\"]+")
# - key=value password fields in ADO/ODBC/JDBC strings (value not quote-delimited)
_KV_PASSWORD_RE = re.compile(r"(?i)(?:^|[;&?\s'\"])(?:password|pwd|passwd)\s*=\s*([^;&'\"\s]{3,})")
# - unquoted `name: value` credentials (YAML, compose, properties); value must be password-shaped
_COLON_CREDENTIAL_RE = re.compile(
    r"(?i)(?<![a-z])(?:pass(?:word|wd)?|pwd|secret|token|api_?key|auth)[a-z0-9_]{0,40}['\"]?\s*:\s+([^\s'\"#]{6,200})\s*$"
)
# - credential query parameters in URLs (run before URL stripping)
_URL_TOKEN_RE = re.compile(
    r"(?i)[?&](?:token|access_token|api_key|apikey|key|sig|signature|auth|secret|client_secret)=([^&\s'\"#]{8,})"
)
# - long lowercase hex (auth tokens, HMAC keys) that sits below the entropy gate
_HEX_SECRET_RE = re.compile(r"(?<![0-9a-f])[0-9a-f]{32,64}(?![0-9a-f])")
# - password-shaped quoted literals regardless of variable name: letters + digits
#   + (uppercase or a password symbol), no spaces/paths
_QUOTED_LITERAL_RE = re.compile(r"['\"]([^'\"\s/]{8,64})['\"]")
_PASSWORD_SYMBOLS = set("!@#$%^&*+=")
# Round 2 (bench/model_improvement.ipynb section 14), from uncovered secrets in LLM-written code:
# - header values: `Bearer <token>` (any length >= 6) and `X-Deploy-Key: <token>`
_BEARER_RE = re.compile(r"(?i)\bbearer\s+([^\s'\"\\<>`]{6,200})")
_HEADER_SECRET_RE = re.compile(r"(?i)\b[\w-]{0,40}(?:key|token|sig|signature|secret)[\w-]{0,20}:\s*([^\s'\"\\`]{12,200})")
# - secrets inside URLs: key-only userinfo (Sentry DSN), random path segments, any query value
_URL_IN_LINE_RE = re.compile(r"(?i)(?<![a-z0-9+.\-])[a-z][a-z0-9+.\-]{0,19}://[^\s'\"<>`]{1,2000}")
_URL_TRAILING = ").,;:!?]}"
_URL_PIECE_RE = re.compile(r"[^/?&#]+")
_USERINFO_KEY_RE = re.compile(r"[A-Za-z0-9_+\-]{16,200}(?=@)")
_WORDS_JOINED_RE = re.compile(r"[A-Za-z]+(?:[-_.~][A-Za-z0-9]+)*")
_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}")
# - symbol-heavy random values after = or : (generic random secrets the tokenizer splits apart)
_ASSIGNED_VALUE_RE = re.compile(r"[=:]\s*[\"']?([^\s'\"`]{12,120})")
_SOUP_SYMBOLS = set("!@#$%^&*()[]{}<>;,?|~")
_LETTER_RUN_RE = re.compile(r"[A-Za-z]{5,}")


def _random_url_piece(value: str) -> bool:
    """
    Description: Identify random-looking URL pieces for ML candidate extraction.
    Parameters:
        value: Candidate value to inspect.
    Output: True for password-shaped pieces at least 16 characters long that are neither joined
        words nor UUIDs.
    """
    return (len(value) >= 16 and _password_shaped(value) and not _WORDS_JOINED_RE.fullmatch(value)
            and not _UUID_RE.fullmatch(value))


def _symbol_soup(value: str) -> bool:
    """
    Description: Identify punctuation-heavy random values while rejecting word-like text and URLs. Code and prose have
        long letter runs that random strings lack.
    Parameters:
        value: Candidate value to inspect.
    Output: True for at least three distinct unusual symbols, three letters, a digit, no five-letter
        run, and no URL scheme; otherwise False.
    """
    return (len(_SOUP_SYMBOLS & set(value)) >= 3 and sum(c.isalpha() for c in value) >= 3
            and any(c.isdigit() for c in value) and not _LETTER_RUN_RE.search(value)
            and "://" not in value)


def _url_candidates(scan_target: str) -> List[Tuple[str, int, int]]:
    """
    Description: Extract userinfo keys and random-looking URL path/query pieces with source offsets.
    Parameters:
        scan_target: Source text whose character coordinates identify candidates.
    Output: List of candidate text and inclusive-start/exclusive-end offsets in scan_target.
    """
    out = []
    for url in _URL_IN_LINE_RE.finditer(scan_target):
        rest = url.start() + url.group().index("://") + 3
        end = url.start() + len(url.group().rstrip(_URL_TRAILING))  # "(see https://x/y)." ends before ")."
        m = _USERINFO_KEY_RE.match(scan_target, rest, end)
        if m and m.end() < end:
            out.append((m.group(), m.start(), m.end()))
        query = scan_target.find("?", rest, end)
        query = end if query < 0 else query
        for piece in _URL_PIECE_RE.finditer(scan_target, rest, end):
            if piece.start() == rest:  # the host
                continue
            value, start = piece.group(), piece.start()
            if start > query and "=" in value:  # name=value only in the query; a path keeps its base64 padding
                cut = value.index("=") + 1
                value, start = value[cut:], start + cut
            if _random_url_piece(value):
                out.append((value, start, start + len(value)))
    return out


def _password_shaped(value: str) -> bool:
    """
    Description: Check letter/digit combinations for password-like structure to admit low-entropy
        candidates.
    Parameters:
        value: Candidate value to inspect.
    Output: True when letters and digits accompany uppercase, a password symbol, or at least three
        letters and two digits; otherwise False.
    """
    letters = sum(c.isalpha() for c in value)
    digits = sum(c.isdigit() for c in value)
    if not letters or not digits:
        return False
    # Mixed case or a password symbol, or a weak lowercase+digits password like "hunter4242".
    return (any(c.isupper() for c in value) or bool(_PASSWORD_SYMBOLS & set(value))
            or (letters >= 3 and digits >= 2))


def _structured_candidates(scan_target: str) -> List[Tuple[str, int, int]]:
    """
    Description: Collect Phase 2d credential shapes that ordinary entropy tokenization can miss.
    Parameters:
        scan_target: Source text whose character coordinates identify candidates.
    Output: List of value/start/end tuples in scan_target coordinates; may include overlapping or
        repeated candidates.
    """
    out = [(m.group(), m.start(), m.end()) for m in _CONN_URI_RE.finditer(scan_target)] if "://" in scan_target else []
    for pattern in (_KV_PASSWORD_RE, _URL_TOKEN_RE, _HEX_SECRET_RE):
        for m in pattern.finditer(scan_target):
            group = 1 if pattern.groups else 0
            out.append((m.group(group), m.start(group), m.end(group)))
    for m in (*_QUOTED_LITERAL_RE.finditer(scan_target), *_COLON_CREDENTIAL_RE.finditer(scan_target),
              *_BEARER_RE.finditer(scan_target), *_HEADER_SECRET_RE.finditer(scan_target)):
        if _password_shaped(m.group(1)):
            out.append((m.group(1), m.start(1), m.end(1)))
    for m in _ASSIGNED_VALUE_RE.finditer(scan_target):
        if _symbol_soup(m.group(1)):
            out.append((m.group(1), m.start(1), m.end(1)))
    if "://" in scan_target:
        out += _url_candidates(scan_target)
    return out


# Characters kept on each side of a token when building ML context (NFR-01 latency bound).
_CONTEXT_WINDOW = 256


@functools.lru_cache(maxsize=512)
def _file_ext(file: str) -> str:
    """
    Description: Derive and cache a lowercase file extension for risk routing, recognizing dotted
        .env variants. It is computed once per file instead of once per line.
    Parameters:
        file: Optional source file path.
    Output: Extension string, including .env for supported dotenv names; updates the bounded LRU
        cache.
    """
    ext = Path(file).suffix.lower()
    if not ext or ext not in HIGH_RISK_EXTENSIONS:
        basename = Path(file).name.lower()
        if basename == ".env" or basename.startswith(".env."):
            return ".env"
    return ext


def _calculate_entropy_confidence(entropy_val: Optional[float]) -> float:
    """
    Description: Map entropy 4.0–5.5 linearly to confidence 0.6–0.8.
    Parameters:
        entropy_val: Optional Shannon entropy value.
    Output: Confidence from 0.6 to 0.8; missing or sub-4.0 entropy gives 0.6, and entropy at least
        5.5 gives 0.8.
    """
    if entropy_val is None:
        return 0.6
    if entropy_val >= 5.5:
        return 0.8
    if entropy_val >= 4.0:
        return 0.6 + (entropy_val - 4.0) * (0.2 / 1.5)
    return 0.6


def _severity_from_entropy(inference: "CategoryInference") -> Severity:
    """
    Description: Assign pre-ML severity for entropy-stage findings, so strong heuristics such as
        PASSWORD 0.90 or JWT 0.85 can reach HIGH without ML confirmation.
    Parameters:
        inference: Category inference and classification confidence.
    Output: Severity.INFO, MEDIUM, or HIGH; delegates to _severity_from_classification without an ML
        confidence. ML verification can still upgrade MEDIUM to HIGH when it runs.
    """
    return _severity_from_classification(inference)


def _severity_from_classification(
    inference: "CategoryInference",
    ml_confidence: Optional[float] = None,
) -> Severity:
    """
    Description: Map category and optional ML confidence into severity bands with HIGH as the heuristic
        ceiling. The regex tier owns CRITICAL (deterministic format, 0.99 confidence), so heuristic and
        ML paths cannot claim it.
    Parameters:
        inference: Category inference and classification confidence.
        ml_confidence: Optional model confidence for severity promotion.
    Output: Severity.INFO, MEDIUM, or HIGH, never CRITICAL; weak category confidence below 0.5 is
        INFO before any ML promotion.
    """
    from Harpocrates.core.classification import ViolationCategory

    cat = inference.category
    cat_conf = inference.confidence

    if cat_conf < 0.5:
        return Severity.INFO

    if cat != ViolationCategory.GENERIC_SECRET and cat_conf >= 0.85:
        return Severity.HIGH

    if (
        ml_confidence is not None
        and ml_confidence >= 0.85
        and cat != ViolationCategory.GENERIC_SECRET
    ):
        return Severity.HIGH

    if cat != ViolationCategory.GENERIC_SECRET and cat_conf >= 0.70:
        return Severity.MEDIUM

    if cat == ViolationCategory.GENERIC_SECRET and cat_conf >= 0.70:
        return Severity.MEDIUM

    return Severity.INFO


def _scan_target(line: str) -> Tuple[str, str, bool]:
    """
    Description: What the line scan matches against: the stripped line, without a comment prefix.
    Parameters:
        line: the source line.
    Output: (stripped line, scan target, whether the line is a comment). The target is a suffix of the stripped line,
        so token offsets count from where it starts. A PEM header's five hyphens are not an SQL comment.
    """
    stripped = line.strip()
    is_comment = not stripped.startswith("-----BEGIN ") and stripped.startswith(_COMMENT_PREFIXES)
    return stripped, _COMMENT_STRIP_RE.sub("", stripped) if is_comment else stripped, is_comment


def _line_base(line: str) -> Tuple[int, bool]:
    """
    Description: Where token offsets of a line count from, for the later pieces of a long line (FR-CORE-05).
    Parameters:
        line: the line, or its first piece.
    Output: (characters dropped before the scan target, whether the line is a comment).
    """
    stripped, target, is_comment = _scan_target(line)
    return len(line) - len(line.lstrip()) + len(stripped) - len(target), is_comment


def _assigned_name(text: str, value_start: int) -> Optional[str]:
    """
    Description: Name the variable an assignment match assigns to.
    Parameters:
        text: the scanned text.
        value_start: where the assigned value starts in text.
    Output: Everything left of the value, cut at the first = or :, stripped; None when that is empty.
    """
    return text[:value_start].split("=")[0].split(":")[0].strip() or None


# The names, in order, of the patterns and constants the line scan uses besides the signatures (rule_patterns).
_RULE_NAMES = (
    "_TOKEN_RE", "_URL_RE", "_PEM_BODY_RE", "_COMMENT_STRIP_RE", "_PROSE_FILTER_RE", "_SENSITIVE_ASSIGNMENT_RE",
    "_ENV_ASSIGNMENT_RE", "_CONN_URI_RE", "_KV_PASSWORD_RE", "_COLON_CREDENTIAL_RE", "_URL_TOKEN_RE", "_HEX_SECRET_RE",
    "_QUOTED_LITERAL_RE", "_BEARER_RE", "_HEADER_SECRET_RE", "_URL_IN_LINE_RE", "_URL_PIECE_RE", "_USERINFO_KEY_RE",
    "_WORDS_JOINED_RE", "_UUID_RE", "_ASSIGNED_VALUE_RE", "_LETTER_RUN_RE",
)
_SYMBOL_SETS = ("_PASSWORD_SYMBOLS", "_SOUP_SYMBOLS")


def rule_patterns() -> List[Tuple[str, str]]:
    """
    Description: List every pattern and constant the line scan uses, the way the Rust core lists its own
        (`harpocrates-rust-scanner patterns`, `harpo_native.patterns()`), so the two can be compared.
    Parameters: None
    Output: (name, text) pairs: the signatures in tier order, then the other patterns, then the symbol sets (their
        characters sorted), the URL trailing characters, and the two classifier windows.
    """
    out = [(name, pattern.pattern) for name, pattern in {**CRITICAL_SIGNATURES, **HIGH_SIGNATURES}.items()]
    out += [(name, globals()[name].pattern) for name in _RULE_NAMES]
    out += [(name, "".join(sorted(globals()[name]))) for name in _SYMBOL_SETS]
    out += [("_URL_TRAILING", _URL_TRAILING), ("_VAR_NAME_WINDOW", str(classification._VAR_NAME_WINDOW)),
            ("_SEGMENT_CAP", str(classification._SEGMENT_CAP))]
    return out + ported_rules.records()


_UNSET = object()
_native: object = _UNSET  # the harpo_native module, None for the Python rules, or _UNSET before the first line


def _native_module():
    """
    Description: Find the Rust rules for this process, once.
    Parameters: None
    Output: The harpo_native module when it is installed, HARPO_NATIVE is not "0", it speaks the scanner protocol
        and its rules are these (rule_patterns); otherwise None, and the Python rules run. Those are the same rules,
        so a stale or missing build changes speed, not findings. The answer is kept in _native.
    """
    global _native
    if _native is _UNSET:
        _native = None
        if envvars.getenv("NATIVE") != "0":
            try:
                import harpo_native
            except ImportError:
                harpo_native = None
            from Harpocrates.core.rust_backend import PROTOCOL_VERSION
            if harpo_native is not None and harpo_native.PROTOCOL_VERSION == PROTOCOL_VERSION:
                native = [(name, "".join(sorted(text)) if name in _SYMBOL_SETS else text)
                          for name, text in harpo_native.patterns()]
                if native == rule_patterns():
                    _native = harpo_native
    return _native


def _scan_line(line: str, lineno: int, file: Optional[str], continued: Optional[bool] = None) -> List[Finding]:
    """
    Description: Scan one line through all three detection phases, in Rust when harpo_native is in use, else in
        Python. Both give the same findings.
    Parameters:
        line: Source line to scan.
        lineno: One-based source line number.
        file: Optional source file path.
        continued: For a later piece of a long line (FR-CORE-05), whether the line is a comment.
    Output: The line's findings, as _python_scan_line describes them.
    """
    native = _native_module()
    if native is None:
        existing = _python_scan_line(line, lineno, file, continued)
        ported = findings_from_raw(ported_rules.raw_hits(line, lineno, continued), file=file)
        return existing + ported_rules.unshadowed(existing, ported)
    raw = native.scan_line(line, lineno, _file_ext(file) if file is not None else "", continued)
    return findings_from_raw(json.loads(raw), file=file) if raw else []


def findings_from_raw(payload: List[dict], *, file: Optional[str]) -> List[Finding]:
    """
    Description: Turn the Rust core's raw findings into Findings, with the category and severity the Python line
        scan gives: a signature alone, or the variable name and the context window around the token.
    Parameters:
        payload: Raw findings in the scanner protocol's finding format.
        file: The file label for every finding.
    Output: Findings in payload order. Raises ValueError naming the index of a malformed item.
    """
    findings = []
    for index, raw in enumerate(payload):
        try:
            evidence = EvidenceType(str(raw["evidence"]))
            kind = str(raw["type"])
            token = str(raw["token"])
            var_name = raw.get("var_name")
            context = raw.get("context")
            signature = kind if evidence == EvidenceType.REGEX and kind != "ENV_ASSIGNMENT" else None
            inference = infer_category(
                signature_name=signature,
                var_name=str(var_name) if var_name else None,
                token=token,
                line=str(context) if signature is None and context else None,
            )
            if signature is not None:
                severity, confidence = Severity(str(raw["severity"])), float(raw["confidence"])
            elif kind == "ENV_ASSIGNMENT":
                severity, confidence = _severity_from_classification(inference), inference.confidence
            else:
                severity, confidence = _severity_from_entropy(inference), float(raw["confidence"])
            findings.append(Finding(
                type=kind, file=file, line=int(raw["line"]), snippet=str(raw["snippet"]),
                entropy=float(raw["entropy"]), evidence=evidence, severity=severity, confidence=confidence,
                token=token, token_start=_optional_offset(raw.get("token_start")),
                token_end=_optional_offset(raw.get("token_end")), in_comment=raw.get("in_comment"),
                category=inference.category.value, category_reason=inference.reason,
            ))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid Rust finding payload at index {index}") from exc
    return findings


def _optional_offset(value: object) -> Optional[int]:
    """
    Description: Read an optional character offset, refusing booleans.
    Parameters:
        value: An integer, an integer string, or None.
    Output: The integer, or None. Raises TypeError for a boolean or another type, ValueError for a bad string.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise TypeError("expected an integer, string, or null")
    return int(value)


def _python_scan_line(line: str, lineno: int, file: Optional[str], continued: Optional[bool] = None) -> List[Finding]:
    """
    Description: Scan one line through all three detection phases.
    Parameters:
        line: Source line to scan.
        lineno: One-based source line number.
        file: Optional source file path.
        continued: For a later piece of a long line (FR-CORE-05), whether the line is a comment; the
            piece is then scanned as it is, without stripping or comment detection, and offsets count
            from the piece's start.
    Output: Ordered regex findings or fallback entropy/structured candidates; empty list for blank or
        excluded lines. Order is CRITICAL regex, then HIGH regex, then entropy; the entropy phase is
        skipped when the line (or split piece) has any regex hit. Findings keep raw tokens and snippets
        and may populate the file-extension cache.
    """
    findings: List[Finding] = []
    if continued is None:
        stripped, scan_target, is_comment = _scan_target(line)
    else:
        stripped = scan_target = line
        is_comment = continued

    # Determine whether this file belongs to a credential-bearing extension set
    # (.env, .pem, .key, etc.) where URL bodies are credentials, not noise.
    # Also handles dotted-variant names like .env.local and .env.production.
    file_ext = _file_ext(file) if file is not None else ""

    if not stripped.strip():
        return findings

    in_comment = True if is_comment else None

    def found(kind: str, token: str, evidence: EvidenceType, severity: Severity, confidence: float, inf,
              start: Optional[int] = None, end: Optional[int] = None, entropy: Optional[float] = None) -> None:
        """
        Description: Add one finding on this line.
        Parameters:
            kind: the finding type, such as a signature name or ENTROPY_CANDIDATE.
            token: the candidate value.
            evidence: which phase found it.
            severity: its severity.
            confidence: its confidence before ML verification.
            inf: the category inference for the token.
            start, end: the token's offsets in the scanned text, when known.
            entropy: the token's Shannon entropy, computed here when not given.
        Output: None; appends to findings.
        """
        findings.append(Finding(
            type=kind, file=file, line=lineno, snippet=stripped[:200],
            entropy=shannon_entropy(token) if entropy is None else entropy,
            evidence=evidence, severity=severity, confidence=confidence, token=token,
            token_start=start, token_end=end, in_comment=in_comment,
            category=inf.category.value, category_reason=inf.reason,
        ))

    # ------------------------------------------------------------------
    # Phase 1: CRITICAL, then HIGH regex: deterministic, no ML needed.
    # ------------------------------------------------------------------
    for signatures, severity, confidence in ((CRITICAL_SIGNATURES, Severity.CRITICAL, 0.99),
                                             (HIGH_SIGNATURES, Severity.HIGH, 0.95)):
        for sig_name, pattern in signatures.items():
            for match in pattern.finditer(scan_target):
                token = match.group()
                _inf = infer_category(signature_name=sig_name, var_name=None, token=token)
                found(sig_name, token, EvidenceType.REGEX, severity, confidence, _inf,
                      start=match.start(), end=match.end(),
                      entropy=shannon_entropy(token) if token else 0.0)

    # ------------------------------------------------------------------
    # Phase 2: Entropy fallback — only when regex found nothing.
    # ------------------------------------------------------------------
    if not findings:
        # Prose-comment guard: comments with no `=`, `:`, or quote characters
        # cannot contain assignment-style secrets — skip entropy/ML to preserve
        # the 2ms budget on heavily-commented files (legal headers, JSDoc, etc.).
        if is_comment and not _PROSE_FILTER_RE.search(scan_target):
            return findings

        # Tier 1: skip PEM/X.509 certificate body lines (pure base64, 60-76
        # chars). The BEGIN header was already caught by the regex tier above.
        if _PEM_BODY_RE.match(scan_target):
            return findings

        # Tier 1b: skip entropy for markup/style/vector files — webpack hashes,
        # CSS class fingerprints, and SVG path data saturate the entropy threshold
        # but are never credentials. Regex tier already ran above and catches any
        # real structured API key in an HTML <script> block.
        if file_ext in LOW_NOISE_EXTENSIONS:
            return findings

        # Tier 2: strip URL substrings before tokenizing so CDN/IDP/doc URLs
        # don't generate entropy candidates from their path components.
        # Exception: skip stripping for credential-bearing file types (.env,
        # .pem, .key, etc.) where URLs ARE the credential (e.g. DATABASE_URL).
        if file_ext in HIGH_RISK_EXTENSIONS:
            scan_text = scan_target
        else:
            scan_text = _URL_RE.sub(" ", scan_target)

        # Entropy candidates carry no offsets: URL stripping changes lengths, so offsets would count from
        # scan_text. The context step finds the token in the line instead.
        for token in _TOKEN_RE.findall(scan_text):
            if looks_like_secret(token):
                ent = shannon_entropy(token)
                _vn = extract_var_name(scan_target, token)
                _inf = infer_category(signature_name=None, var_name=_vn, token=token, line=scan_target)
                found("ENTROPY_CANDIDATE", token, EvidenceType.ENTROPY, _severity_from_entropy(_inf),
                      _calculate_entropy_confidence(ent), _inf, entropy=ent)

        found_tokens = {f.token for f in findings}
        # These offsets count from scan_text (after URL stripping and, on a comment line, after the prefix), not
        # from the line. The context step checks them against the line and falls back to finding the token.
        for match in _SENSITIVE_ASSIGNMENT_RE.finditer(scan_text):
            value = match.group(1)
            if value not in found_tokens:
                ent = shannon_entropy(value)
                _vn = _assigned_name(scan_text, match.start(1))
                _inf = infer_category(signature_name=None, var_name=_vn, token=value, line=scan_target)
                found("ML_CANDIDATE", value, EvidenceType.ML, _severity_from_entropy(_inf), 0.5, _inf,
                      start=match.start(1), end=match.end(1), entropy=ent)
                found_tokens.add(value)

        # Phase 2d: structured credential shapes (see _structured_candidates).
        for value, start, end in _structured_candidates(scan_target):
            if value in found_tokens:  # exact only: a password inside a whole-string candidate still gets its own
                continue
            _vn = extract_var_name(scan_target, value)
            _inf = infer_category(signature_name=None, var_name=_vn, token=value, line=scan_target)
            found("ML_CANDIDATE", value, EvidenceType.ML, _severity_from_entropy(_inf), 0.5, _inf,
                  start=start, end=end)
            found_tokens.add(value)

        # Phase 2c: unquoted KEY=VALUE for .env-style files. Runs on scan_text
        # which equals scan_target for HIGH_RISK files (URL-strip is skipped
        # above), so offsets are consistent with found_tokens populated by the
        # entropy and SA passes. Deduplicates against found_tokens to avoid
        # double-emitting a value already caught above.
        if file_ext in HIGH_RISK_EXTENSIONS:
            for match in _ENV_ASSIGNMENT_RE.finditer(scan_text):
                value = match.group(1)
                if value in found_tokens:
                    continue
                _vn = _assigned_name(scan_text, match.start(1))
                _inf = infer_category(signature_name=None, var_name=_vn, token=value, line=scan_target)
                found("ENV_ASSIGNMENT", value, EvidenceType.REGEX, _severity_from_classification(_inf),
                      _inf.confidence, _inf, start=match.start(1), end=match.end(1))
                found_tokens.add(value)

    return findings


def _apply_block_comment_flag(line_findings: List[Finding], in_block: bool) -> List[Finding]:
    """
    Description: Carry collector block-comment state into findings whose line lacks a comment prefix.
        _scan_line sets in_comment only when the line starts with a prefix, so interior lines of /* */
        blocks need this.
    Parameters:
        line_findings: Findings collected from the current line.
        in_block: Whether the line is inside an already open block comment.
    Output: Original list when no update is needed; otherwise a list replacing only findings with
        in_comment=None, with in_comment set to True. Original finding objects are not mutated.
    """
    if not in_block or not line_findings:
        return line_findings
    import dataclasses

    return [
        dataclasses.replace(f, in_comment=True) if f.in_comment is None else f
        for f in line_findings
    ]


_LINE_BREAKS = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"  # the characters at which str.splitlines() ends a line


def _open_value_finding(text: str, lineno: int, line_start: int, line: str, start: int) -> Finding:
    """
    Description: The PASSWORD_ASSIGNMENT finding for a quoted password value still open at the end of its line. Its
        token runs from the FIRST COLUMN of that line to the end of the text, without the final line terminators, so
        every other finding of the line lies inside it and none can be replaced first and leave a tail. The snippet
        holds only the line text before the value.
    Parameters:
        text: the whole text being scanned.
        lineno: the 1-based line number where the value starts.
        line_start: the offset in text where that line starts.
        line: the line text (without its terminator).
        start: the column in line where the value starts.
    Output: A Finding with the fields of password_findings and category_reason OPEN_VALUE_REASON; its token is an exact
        substring of text.
    """
    return Finding(
        type='PASSWORD_ASSIGNMENT', snippet=line[:start][:200], evidence=EvidenceType.REGEX,
        file=None, line=lineno, token=text[line_start:].rstrip(_LINE_BREAKS), token_start=0, token_end=len(line),
        severity=Severity.HIGH, confidence=None, category='password', category_reason=OPEN_VALUE_REASON,
    )


def _collect_text_findings(text: str, *, password_policy: bool = False, file: Optional[str] = None,
                           open_value_to_end: bool = False) -> List[Finding]:
    """
    Description: Scan text line by line while tracking block comments to retain all raw candidates.
    Parameters:
        text: Source text to scan.
        password_policy: Apply conservative explicit-password handling for protected reads and
            egress. Off for ordinary filesystem/commit detection; not a classifier probability.
        file: The file the text came from. Its extension is given to the line scanner only when it is a
            high-risk one (.env, .pem, .key, ...: more rules fire there), and the findings of the plain scan
            are kept beside those; for every other file the lines are scanned as before, without an extension,
            so the low-noise shortcut for markup files never removes a candidate here. Giving the path can
            only add findings. They carry file=None either way.
        open_value_to_end: The caller holds the whole text. An unterminated quoted password value is then
            one finding running from the first column of its line to the end of the text, and the policy
            stops for later lines. When False the UnterminatedPassword error propagates.
    Output: List of findings including evidence=ML; may update the file-extension cache through
        scanning. Raises UnterminatedPassword (a ValueError) and the policy's over-limit ValueError.
    """
    findings: List[Finding] = []
    in_block_comment = False
    policy_open = False
    line_start = 0
    scan_file = file if file is not None and _file_ext(file) in HIGH_RISK_EXTENSIONS else None
    for lineno, raw in enumerate(text.splitlines(keepends=True), start=1):
        line = raw.splitlines()[0]
        stripped = line.strip()
        # Track /* */ block state: a line can open and close on the same line
        # (/* ... */), in which case we must NOT set in_block for the next line.
        opens = stripped.count("/*")
        closes = stripped.count("*/")
        was_in_block = in_block_comment and not stripped.startswith("/*")
        line_findings = _scan_line(line, lineno, file=scan_file)
        if scan_file is not None:
            line_findings = [dataclasses.replace(f, file=None) for f in line_findings]
            # The extension adds rules but also changes how URLs are read: keep what the plain scan proposes as well,
            # so that giving the path never removes a candidate.
            seen = {f.token for f in line_findings}
            line_findings += [f for f in _scan_line(line, lineno, file=None) if f.token not in seen]
        if password_policy and not policy_open:
            known = {f.token for f in line_findings if f.evidence == EvidenceType.REGEX}
            try:
                policy = password_findings(line, lineno, None)
                opened = None
            except UnterminatedPassword as exc:
                if not open_value_to_end:
                    raise
                policy = password_findings(line[:exc.start], lineno, None)  # earlier values on this line
                opened = _open_value_finding(text, lineno, line_start, line, exc.start)
                policy_open = True
            line_findings.extend(f for f in policy if f.token not in known)
            if opened is not None:
                line_findings.append(opened)
        findings.extend(_apply_block_comment_flag(line_findings, was_in_block))
        in_block_comment = (in_block_comment and closes == 0) or (opens > closes)
        line_start += len(raw)
    findings = ported_rules.resolve_pairs(findings)
    return findings


def _collect_file_findings(path_obj: Path, memory_cap: Optional[int] = None) -> List[Finding]:
    """
    Description: Scan a whole file line by line, in bounded pieces, keeping every raw candidate (FR-CORE-05).
    Parameters:
        path_obj: Source file path.
        memory_cap: The most bytes the scan may hold (default MEMORY_CAP). It bounds the piece size,
            never how much of the file is scanned.
    Output: Findings including evidence=ML, with line numbers and token offsets of the file. A finding
        in the overlap of two pieces of a long line is kept once. Skips binary content, ignores decoding
        errors, propagates OSError.
    """
    file_name = str(path_obj)
    findings: List[Finding] = []
    in_block_comment = was_in_block = is_comment = False
    base = 0
    earlier: set = set()  # findings of the current line's earlier pieces
    for lineno, offset, piece in iter_line_pieces(path_obj, memory_cap or MEMORY_CAP):
        stripped = piece.strip()
        if offset == 0:
            earlier = set()
            was_in_block = in_block_comment and not stripped.startswith("/*")
            base, is_comment = _line_base(piece)
        fresh = piece[PIECE_OVERLAP:] if offset else stripped  # comment marks are counted once per character
        found: set = set()
        line_findings = _scan_line(piece, lineno, file=file_name, continued=is_comment if offset else None)
        for finding in _apply_block_comment_flag(line_findings, was_in_block):
            if offset and finding.token_start is not None:  # offsets count from the line's scan target
                shift = offset - base
                finding = dataclasses.replace(finding, token_start=finding.token_start + shift,
                                              token_end=(finding.token_end or finding.token_start) + shift)
            # A regex finding has file offsets; a candidate's count from URL-stripped text, so it is keyed by token
            # alone, as a whole-line scan keeps one candidate per token and line.
            key = (finding.type, finding.token, finding.token_start if finding.evidence == EvidenceType.REGEX else None)
            found.add(key)
            if key not in earlier:
                findings.append(finding)
        earlier |= found
        opens, closes = fresh.count("/*"), fresh.count("*/")
        in_block_comment = (in_block_comment and closes == 0) or (opens > closes)
    findings = ported_rules.resolve_pairs(findings)
    return findings


def detect_text(
    text: str,
    threshold: float = 4.0,
) -> List[Finding]:
    """
    Description: Detect secrets in a text blob (regex + entropy, no ML).
    Parameters:
        text: Text content to scan.
        threshold: Entropy threshold (reserved for future use).
    Output: List of regex and entropy findings, excluding unverified evidence=ML candidates; threshold
        is currently unused.
    """
    _ = threshold
    return [f for f in _collect_text_findings(text) if f.evidence != EvidenceType.ML]


def detect_file(
    path: str | Path,
    threshold: float = 4.0,
    memory_cap: Optional[int] = None,
) -> List[Finding]:
    """
    Description: Detect secrets in a whole file on disk (regex + entropy, no ML), in bounded pieces (FR-CORE-05).
    Parameters:
        path: Path to the file to scan.
        threshold: Entropy threshold (reserved).
        memory_cap: The most bytes the scan may hold (default MEMORY_CAP).
    Output: List excluding unverified evidence=ML candidates, or empty for missing or binary files;
        decoding errors are ignored and other OSError failures propagate. The reserved threshold is
        unused.
    """
    _ = threshold
    path_obj = Path(path)
    if not path_obj.exists():
        return []
    return [f for f in _collect_file_findings(path_obj, memory_cap) if f.evidence != EvidenceType.ML]


# ---------------------------------------------------------------------------
# ML verification — applied only to entropy candidates, never regex hits.
# ---------------------------------------------------------------------------


_REASON_CONF_RE = re.compile(r"confidence=(\d+\.\d+)")


def _inference_from_finding(finding: Finding) -> "CategoryInference":
    """
    Description: Rebuild category inference from a finding so _apply_ml_verification can recompute
        severity with ml_confidence. The original cat_conf is recovered from the reason string, so
        strong signals such as PASSWORD 0.90 or JWT 0.85 reach HIGH without requiring ml_confidence >= 0.85.
    Parameters:
        finding: Finding whose metadata and token are used.
    Output: CategoryInference using parsed reason confidence or category-dependent defaults; invalid
        categories fall back to generic.
    """
    from Harpocrates.core.classification import CategoryInference, ViolationCategory

    if finding.category:
        try:
            cat = ViolationCategory(finding.category)
        except ValueError:
            cat = ViolationCategory.GENERIC_SECRET
        # Try to recover the original cat_conf from the reason string.
        # Format written by _reason(): "... confidence=0.90"
        cat_conf = 0.30 if cat == ViolationCategory.GENERIC_SECRET else 0.75
        if finding.category_reason:
            m = _REASON_CONF_RE.search(finding.category_reason)
            if m:
                cat_conf = float(m.group(1))
    else:
        cat = ViolationCategory.GENERIC_SECRET
        cat_conf = 0.30

    reason = finding.category_reason or "layer=fallback matched=reconstructed confidence=0.00"
    return CategoryInference(category=cat, reason=reason, confidence=cat_conf)


def _apply_ml_verification(
    findings: List[Finding],
    full_content: str,
    verifier: "Verifier",
    ml_threshold: float = 0.5,
) -> List[Finding]:
    """
    Description: Build bounded candidate contexts and verify batches to filter ML-stage findings.
    Parameters:
        findings: Candidates to verify.
        full_content: Full source content for contextual verification.
        verifier: Verifier used to classify candidate batches.
        ml_threshold: Minimum combined confidence for retaining a secret finding.
    Output: Verified findings; calls the supplied verifier and propagates MLVerificationError for
        verifier failures or misaligned results.
    """
    lines = full_content.splitlines()
    verified: List[Finding] = []
    for start in range(0, len(findings), _ML_VERIFICATION_BATCH_SIZE):
        candidates = findings[start : start + _ML_VERIFICATION_BATCH_SIZE]
        findings_with_context = [
            (finding, _prepare_ml_context_from_lines(finding, lines))
            for finding in candidates
        ]
        verified.extend(
            _apply_ml_verification_with_contexts(
                findings_with_context,
                verifier=verifier,
                ml_threshold=ml_threshold,
            )
        )
    return verified


def _prepare_ml_context_from_lines(finding: Finding, lines: Sequence[str]) -> "CodeContext":
    """
    Description: Build bounded ML context from shared lines, split once per candidate batch, to limit
        feature extraction cost under NFR-01.
    Parameters:
        finding: Finding whose metadata and token are used.
        lines: Previously split source lines.
    Output: CodeContext with cropped lines and available token-span metadata; lazily imports context
        and token helpers.
    """
    from Harpocrates.ml.context import extract_context_from_lines
    from Harpocrates.ml.tokens import TokenMatch

    context = extract_context_from_lines(
        lines=lines,
        line_number=finding.line or 1,
        file_path=finding.file,
    )
    start, end = finding.token_start, finding.token_end
    # NFR-01: features scan the whole line and its neighbours; on minified files that is
    # ~100k chars per candidate. Keep a window around the token instead (training and
    # scanning both come through here, so features stay consistent).
    line = context.line_content
    if len(line) > 2 * _CONTEXT_WINDOW:
        at = line.find(finding.token) if finding.token else -1
        if start is None or line[start:end] != finding.token:
            start = at if at >= 0 else None
            end = start + len(finding.token) if start is not None else None
        center = start if start is not None else 0
        lo = max(0, center - _CONTEXT_WINDOW)
        hi = min(len(line), (end or center) + _CONTEXT_WINDOW)
        line = line[lo:hi]
        start, end = (start - lo, end - lo) if start is not None else (None, None)
    context = dataclasses.replace(
        context,
        line_content=line,
        lines_before=[ln[: 2 * _CONTEXT_WINDOW] for ln in context.lines_before],
        lines_after=[ln[: 2 * _CONTEXT_WINDOW] for ln in context.lines_after],
    )
    if finding.token is not None and start is not None and end is not None:
        context = dataclasses.replace(context, token_match=TokenMatch(
            token=finding.token,
            start=start,
            end=end,
            kind=("regex" if finding.evidence == EvidenceType.REGEX else "sensitive_assignment"),
        ))
    return context


_CONTEXT_LINES = 3  # neighbours on each side that extract_context_from_lines reads


class _KeptLines(SequenceABC):
    """
    Description: The few lines of a file the verifier reads around one candidate, standing in for the whole list of
        lines (FR-CORE-05); every other line reads as "".
    Parameters:
        total: the file's line count.
        kept: {line number from 1: text}.
    Output: A read-only sequence of `total` strings.
    """

    def __init__(self, total: int, kept: Dict[int, str]) -> None:
        """
        Description: Keep the line count and the kept lines.
        Parameters:
            total: the line count.
            kept: the kept lines.
        Output: None.
        """
        self.total, self.kept = total, kept

    def __len__(self) -> int:
        """
        Description: The file's line count.
        Parameters: None
        Output: total.
        """
        return self.total

    def __getitem__(self, index):  # type: ignore[override]
        """
        Description: One line by 0-based index, or a list for a slice.
        Parameters:
            index: an int or a slice.
        Output: The kept text, or "" for a line not kept. Raises IndexError past the end.
        """
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.total))]
        if index < 0:
            index += self.total
        if not 0 <= index < self.total:
            raise IndexError(index)
        return self.kept.get(index + 1, "")


def _streamed_contexts(path_obj: Path, candidates: Sequence[Finding],
                       memory_cap: Optional[int]) -> List[Tuple[Finding, "CodeContext"]]:
    """
    Description: Build each candidate's verifier context from one more streaming pass over the file, keeping only what
        the context reads (FR-CORE-05): the start of each line around the candidate, and on a long line the window
        around its token (FR-CORE-07).
    Parameters:
        path_obj: the file.
        candidates: findings with line numbers; at most _ML_VERIFICATION_BATCH_SIZE, so the pass stays bounded.
        memory_cap: the scan's memory cap, or None for MEMORY_CAP.
    Output: (finding, context) pairs in order, with the contexts _prepare_ml_context_from_lines builds from the
        whole list of lines. Raises OSError.
    """
    from Harpocrates.ml.context import is_comment_line

    width = 2 * _CONTEXT_WINDOW
    wanted = {n for f in candidates for n in range((f.line or 1) - _CONTEXT_LINES, (f.line or 1) + _CONTEXT_LINES + 1)}
    starts: Dict[int, str] = {}
    long_lines: set = set()
    windows: Dict[int, list] = {}  # candidate index -> [start of token, start of window, end of window, text]
    total = 0
    for lineno, offset, piece in iter_line_pieces(path_obj, memory_cap or MEMORY_CAP):
        total = lineno
        if lineno not in wanted:
            continue
        if offset == 0:
            starts[lineno] = piece[:width]
        if offset or len(piece) > width:
            long_lines.add(lineno)
        for i, finding in enumerate(candidates):
            if (finding.line or 1) != lineno or not finding.token:
                continue
            if i not in windows:
                at = finding.token_start
                if at is None:
                    found = piece.find(finding.token)
                    if found < 0:
                        continue
                    at = offset + found
                lo = max(at - _CONTEXT_WINDOW, offset)
                windows[i] = [at, lo, at + len(finding.token) + _CONTEXT_WINDOW, ""]
            at, lo, hi, text = windows[i]
            filled = lo + len(text)
            if filled < hi:
                windows[i][3] = text + piece[max(filled, offset) - offset:min(hi, offset + len(piece)) - offset]
    pairs: List[Tuple[Finding, "CodeContext"]] = []
    for i, finding in enumerate(candidates):
        line = finding.line or 1
        kept = {n: starts[n] for n in range(line - _CONTEXT_LINES, line + _CONTEXT_LINES + 1) if n in starts}
        local = finding
        if line in long_lines:
            if i in windows:
                at, lo, _hi, text = windows[i]
                kept[line] = text
                local = dataclasses.replace(finding, token_start=at - lo, token_end=at - lo + len(finding.token or ""))
            else:
                kept[line] = starts.get(line, "")[:_CONTEXT_WINDOW]
        context = _prepare_ml_context_from_lines(local, _KeptLines(total, kept))
        if line in long_lines:
            context = dataclasses.replace(context, in_comment=is_comment_line(starts.get(line, "")))
        pairs.append((finding, context))
    return pairs


def verify_file_candidates(path_obj: Path, candidates: List[Finding], verifier: "Verifier",
                           ml_threshold: float = 0.5, memory_cap: Optional[int] = None) -> List[Finding]:
    """
    Description: Verify a file's non-regex candidates with the model, reading the file again in bounded pieces for
        their contexts (FR-CORE-05); both engines use it.
    Parameters:
        path_obj: the file.
        candidates: the candidates.
        verifier: the model.
        ml_threshold: the least confidence kept.
        memory_cap: the scan's memory cap, or None for MEMORY_CAP.
    Output: The candidates the model keeps. Raises OSError when the file cannot be read again, MLVerificationError
        when the verifier fails.
    """
    verified: List[Finding] = []
    for start in range(0, len(candidates), _ML_VERIFICATION_BATCH_SIZE):
        batch = candidates[start : start + _ML_VERIFICATION_BATCH_SIZE]
        verified.extend(_apply_ml_verification_with_contexts(_streamed_contexts(path_obj, batch, memory_cap),
                                                             verifier=verifier, ml_threshold=ml_threshold))
    return verified


def _apply_ml_verification_with_contexts(
    findings_with_context: List[Tuple[Finding, "CodeContext"]],
    verifier: "Verifier",
    ml_threshold: float = 0.5,
) -> List[Finding]:
    """
    Description: Filter benign path candidates and verify pre-built contexts in bounded batches,
        preserving alignment, before retained findings are constructed.
    Parameters:
        findings_with_context: Aligned finding/context pairs to verify.
        verifier: Verifier used to classify candidate batches.
        ml_threshold: Minimum combined confidence for retaining a secret finding.
    Output: New HYBRID findings meeting the secret and combined-confidence criteria, with calibrated
        confidence when available (FR-CORE-03). Calls the verifier; raises MLVerificationError for
        verification failures or result-count mismatches.
    """
    # Filesystem paths are dropped before the model (detectors/path_tokens.py has the rule and
    # its recall trade-off). Applied here, after candidate generation, so the Python and Rust
    # engines keep identical raw candidates (FR-CORE-01) and both get the same filtering.
    findings_with_context = [
        (finding, context) for finding, context in findings_with_context
        if not (finding.type == "ENTROPY_CANDIDATE" and finding.token
                and benign_path_token(finding.token, context.line_content))
    ]
    if not findings_with_context:
        return []

    verified: List[Finding] = []
    for start in range(0, len(findings_with_context), _ML_VERIFICATION_BATCH_SIZE):
        batch = findings_with_context[start : start + _ML_VERIFICATION_BATCH_SIZE]
        try:
            results = verifier.verify_batch(batch)
        except Exception as exc:
            raise MLVerificationError(f"ML verification failed: {exc}") from exc

        if len(results) != len(batch):
            raise MLVerificationError(
                "ML verification failed: verifier returned "
                f"{len(results)} results for {len(batch)} candidates"
            )

        for (finding, _context), result in zip(batch, results):
            if result.is_secret and result.combined_confidence >= ml_threshold:
                inference = _inference_from_finding(finding)
                new_severity = _severity_from_classification(
                    inference, ml_confidence=result.combined_confidence
                )
                verified.append(
                    Finding(
                        type=finding.type,
                        file=finding.file,
                        line=finding.line,
                        snippet=finding.snippet,
                        entropy=finding.entropy,
                        evidence=EvidenceType.HYBRID,
                        severity=new_severity,
                        # FR-CORE-03: report calibrated P(secret) when the model ships a map.
                        confidence=(
                            calibrated
                            if (calibrated := getattr(result, "calibrated", None)) is not None
                            else result.combined_confidence
                        ),
                        token=finding.token,
                        token_start=finding.token_start,
                        token_end=finding.token_end,
                        in_comment=finding.in_comment,
                        category=finding.category,
                        category_reason=finding.category_reason,
                    )
                )
    return verified


def detect_text_with_ml(
    text: str,
    verifier: "Verifier",
    threshold: float = 4.0,
    ml_threshold: float = 0.5,
) -> List[Finding]:
    """
    Description: Detect secrets in text with ML verification for entropy candidates.
    Parameters:
        text: Text content to scan.
        verifier: ML verifier instance.
        threshold: Entropy threshold (reserved).
        ml_threshold: Minimum ML confidence to keep an entropy finding.
    Output: Regex findings (CRITICAL and HIGH) returned immediately with no ML call, followed by
        verified non-regex findings. The verifier is called only for non-regex (entropy) candidates, to
        filter false positives. MLVerificationError propagates. Any Verifier implementation is accepted.
    """
    _ = threshold
    findings = _collect_text_findings(text)
    if not findings:
        return findings

    regex_findings = [f for f in findings if f.evidence == EvidenceType.REGEX]
    entropy_findings = [f for f in findings if f.evidence != EvidenceType.REGEX]

    if not entropy_findings:
        return regex_findings

    verified_entropy = _apply_ml_verification(
        findings=entropy_findings,
        full_content=text,
        verifier=verifier,
        ml_threshold=ml_threshold,
    )

    return regex_findings + verified_entropy


def detect_file_with_ml(
    path: str | Path,
    verifier: "Verifier",
    threshold: float = 4.0,
    memory_cap: Optional[int] = None,
    ml_threshold: float = 0.5,
) -> List[Finding]:
    """
    Description: Detect secrets in a whole file with ML verification for entropy candidates, in bounded
        pieces (FR-CORE-05).
    Parameters:
        path: Path to the file.
        verifier: ML verifier instance.
        threshold: Entropy threshold (reserved).
        memory_cap: The most bytes the scan may hold (default MEMORY_CAP).
        ml_threshold: Minimum ML confidence to keep an entropy finding.
    Output: Regex findings (CRITICAL and HIGH) returned immediately with no ML call, followed by
        verified non-regex findings. The verifier is called only for non-regex (entropy) candidates.
        Missing or binary files return no findings, and initial read errors propagate. If rereading the
        file for context raises OSError, the non-ML raw findings are returned. Verification failures
        raise MLVerificationError. Any Verifier implementation is accepted.
    """
    _ = threshold
    path_obj = Path(path)
    if not path_obj.exists():
        return []

    findings = _collect_file_findings(path_obj, memory_cap)
    regex_findings = [f for f in findings if f.evidence == EvidenceType.REGEX]
    entropy_findings = [f for f in findings if f.evidence != EvidenceType.REGEX]
    if not entropy_findings:
        return regex_findings
    try:
        return regex_findings + verify_file_candidates(path_obj, entropy_findings, verifier, ml_threshold, memory_cap)
    except OSError:
        return [f for f in findings if f.evidence != EvidenceType.ML]


__all__ = [
    "detect_text",
    "detect_file",
    "detect_text_with_ml",
    "detect_file_with_ml",
    "MLVerificationError",
    "Finding",
]
