"""Ported rules: detectors taken from CredSweeper, in the same form as the Rust core (core/src/ported_rules.rs).

RULES lists the ported rules. A rule is a record: name (the finding type), upstream (the CredSweeper rule name), pattern
(Python syntax with a named group "value", at most a trailing look-ahead), min_line_len (on the stripped line, in
characters), required (substrings, one of which the lower-cased stripped line must contain; empty means no condition)
and filters ((name, integer) pairs, all of which must accept the value). A filter named in FILTERS is ported:
ValuePatternCheck takes the dynamic parameter -1, ValueMorphemesCheck the dynamic parameter -1 or a non-negative
threshold, ValueGrafanaServiceCheck the parameter 0; a rule naming any other filter or a parameter its filter does not take is an error. near, when set, names a
marker rule and a window in lines: resolve_pairs keeps a finding of the rule only with a marker finding within the window.
Ported findings are appended after a line's own findings, so they never change phases 1 and 2.
"""
from __future__ import annotations

import binascii
import functools
import json
import re
import struct
from pathlib import Path
from typing import Dict, FrozenSet, List, NamedTuple, Optional, Tuple

from Harpocrates.detectors.entropy_detector import shannon_entropy

# Raised whenever a filter's code changes, so the two engines disagree and the Python side falls back.
FILTERS_REVISION = "8"

# The filter names a rule may use. A rule naming any other filter is an error when the rules are checked.
FILTERS: frozenset = frozenset({"ValueGrafanaServiceCheck", "ValueMorphemesCheck", "ValuePatternCheck"})

# The parameter that means the dynamic threshold of ValueMorphemesCheck (upstream passes none); ValuePatternCheck
# takes the same sentinel for its dynamic pattern length.
DYNAMIC = -1

# The morpheme list of ValueMorphemesCheck, shared with the Rust core (which embeds the same file).
MORPHEMES: FrozenSet[str] = frozenset(
    (Path(__file__).resolve().parent / "data" / "morphemes.txt").read_text(encoding="ascii").split()
)

# Upstream constants of ValuePatternCheck (CredSweeper 1.19.6, common/constants.py, filters/value_pattern_check.py).
MAX_PATTERN_LENGTH = 13  # int(MAX_LINE_LENGTH = 8000).bit_length()
DEFAULT_PATTERN_LEN = 4
MIN_DATA_LEN = 8


class Rule(NamedTuple):
    """
    Description: One ported rule (the fields are described in the module docstring).
    Parameters:
        name: the finding type.
        upstream: the CredSweeper rule name.
        pattern: the Python regular expression, with a named group "value".
        min_line_len: the minimum length of the stripped line, in characters.
        required: lower-case substrings; the lower-cased stripped line must contain one of them. Empty means no condition.
        filters: (filter name, parameter) pairs; every one must accept the value.
        near: (marker name, window in lines) for a paired member rule, or None.
        shadowed_by: the signature type whose overlapping finding wins, or None.
    Output: A Rule record.
    """

    name: str
    upstream: str
    pattern: str
    min_line_len: int
    required: Tuple[str, ...]
    filters: Tuple[Tuple[str, int], ...]
    near: Optional[Tuple[str, int]] = None  # (marker name, window in lines): this rule's findings pair with a marker
    shadowed_by: Optional[str] = None  # the signature type covering the same span: its overlapping finding wins (unshadowed)


# Ported from CredSweeper 1.19.6, MIT licence, credsweeper/rules/config.yaml ("PASERK Keys", "NTLM Token",
# "Twilio Credentials"). The TokenPattern group's ValueNumberCheck and ValueCamelCaseCheck are not ported: they cannot
# drop a 34-character value that starts with two capitals (credsweeper/filters/value_number_check.py, value_camel_case_check.py).
# "JWK" (credsweeper/rules/config.yaml, 1.19.6) is two records: the marker JWK_KTY (its first pattern, the kty line) is
# never reported; the member JWK (its second pattern) is reported only with a marker within 10 lines (resolve_pairs).
# Divergence from upstream: upstream pairs one member per marker and reports the marker line too; here every member
# that passes the filters near a marker is reported.
# ValueSearchCheck (upstream's containment test between two values) can never drop a pair of this rule: the marker
# value is at most 16 characters and holds a separator character outside [0-9A-Za-z_-], while the member value is at
# least 22 characters of [0-9A-Za-z_-]. The marker is never inside the member, and the member is never inside the marker.
RULES: List[Rule] = [Rule(
    name="PASERK_KEYS",
    upstream="PASERK Keys",
    pattern=r"(?P<value>k[1-4]\.(local|secret)(-pw)?\.[0-9A-Za-z_-]{15,8000})",
    min_line_len=64,
    required=("local", "secret"),
    filters=(("ValuePatternCheck", -1),),
), Rule(
    name="NTLM_TOKEN",
    upstream="NTLM Token",
    pattern=r"(?P<value>TlRMTVNTUAA[BCD]AAAA[=0-9A-Za-z_/+-]{28,8000})(?![0-9A-Za-z_/+-])",
    min_line_len=44,
    required=("tlrmtvntuaa",),
    filters=(("ValueMorphemesCheck", 2), ("ValuePatternCheck", -1)),
), Rule(
    name="TWILIO_CREDENTIALS",
    upstream="Twilio Credentials",
    pattern=r"(?:^|/|[^\\0-9A-Za-z+_-]|\\[0abfnrtv]|(?:%|\\x)[0-9A-Fa-f]{2}|\\[0-7]{3}|\\[Uu][0-9A-Fa-f]{4}|\x1B\[[0-9;]{0,80}m)(?P<value>(AC|AD|AL|CA|CF|CL|CN|CR|FW|IP|KS|MM|NO|PK|PN|QU|RE|SC|SD|SK|SM|TR|UT|XE|XR)([0-9A-F]{32}|[0-9a-f]{32}))(?![0-9A-Za-z_+-])",
    min_line_len=34,
    required=("ac", "ad", "al", "ca", "cf", "cl", "cn", "cr", "fw", "ip", "ks", "mm", "no", "pk", "pn", "qu", "re", "sc",
              "sd", "sk", "sm", "tr", "ut", "xe", "xr"),
    filters=(("ValueMorphemesCheck", 2), ("ValuePatternCheck", -1)),
), Rule(
    name="JWK_KTY",
    upstream="JWK",
    pattern=r"(?P<value>['\"]?\b(?P<variable>kty)[^0-9A-Za-z_-]{1,8}(RSA|EC|oct)\b['\"]?)",
    min_line_len=8,
    required=("kty",),
    filters=(("ValuePatternCheck", DYNAMIC), ("ValueMorphemesCheck", DYNAMIC)),
), Rule(
    name="JWK",
    upstream="JWK",
    pattern=r"(?P<variable>\b[dk])[^0-9A-Za-z_-]{1,8}(?P<value>[0-9A-Za-z_-]{22,8000})(?![=0-9A-Za-z_-])",
    min_line_len=0,
    required=(),
    filters=(("ValuePatternCheck", DYNAMIC), ("ValueMorphemesCheck", DYNAMIC)),
    near=("JWK_KTY", 10),
), Rule(
    name="SLACK_TOKEN_UPSTREAM",
    upstream="Slack Token",
    pattern=r"(?P<value>(xapp|xox[a-z])\-[0-9A-Za-z-]{10,250})(?![0-9A-Za-z_-])",
    min_line_len=15,
    required=("xox", "xapp"),
    # ValueNumberCheck and ValueCamelCaseCheck are not needed: every value starts with 'x', so neither the hexadecimal
    # nor the decimal test matches, and the value holds '-', which the letters-only camel-case patterns never match.
    filters=(("ValueMorphemesCheck", DYNAMIC), ("ValuePatternCheck", DYNAMIC)),
    shadowed_by="SLACK_TOKEN",
), Rule(
    name="GRAFANA_SERVICE_ACCOUNT_TOKEN",
    upstream="Grafana Service Account Token",
    pattern=r"(?P<value>glsa_[0-9A-Za-z_-]{32}_[0-9A-Fa-f]{8})",
    min_line_len=46,
    required=("glsa_",),
    filters=(("ValueGrafanaServiceCheck", 0),),
)]

# The type names of the rules: their findings are not model-row lines (text_plan).
NAMES: frozenset = frozenset(rule.name for rule in RULES)

# The marker names (the rules some rule pairs with) and the pairs (member, marker, window), as the records give them.
MARKERS: frozenset = frozenset(rule.near[0] for rule in RULES if rule.near)
PAIRED_MEMBERS: frozenset = frozenset(rule.name for rule in RULES if rule.near)

# The upstream dynamic threshold of ValueMorphemesCheck (threshold is None): thresholds[i] for a value of i-bit length,
# with the last entry used past the end (value_morphemes_check.py, THRESHOLDS_X3 = 13).
DYNAMIC_THRESHOLDS: Tuple[int, ...] = tuple(max(1, x - 4) for x in range(13))


def _check_rules() -> None:
    """
    Description: Refuse a bad rule, as the Rust core does when it is built: the pattern compiles, it has a value group,
        every required needle is stripped and lower-case, and every filter name is known. Checked at import and in
        records(); hits() does not repeat it.
    Parameters: None
    Output: None. Raises ValueError naming the rule only (never the pattern text).
    """
    for rule in RULES:
        try:
            compiled = re.compile(rule.pattern)
        except re.error:
            raise ValueError(f"ported rule {rule.name} does not compile") from None
        if "value" not in compiled.groupindex:
            raise ValueError(f"ported rule {rule.name} has no value group")
        # Upstream strips and lower-cases each needle when it loads a rule; a needle not in that form never matches.
        for needle in rule.required:
            if needle != needle.strip().lower():
                raise ValueError(f"ported rule {rule.name} has a required needle that is not stripped and lower-case")
        for filter_name, param in rule.filters:
            if filter_name not in FILTERS:
                raise ValueError(f"ported rule {rule.name} names an unknown filter {filter_name}")
            # ValuePatternCheck takes DYNAMIC (upstream passes none); ValueGrafanaServiceCheck takes 0 (it has no
            # parameter); ValueMorphemesCheck takes DYNAMIC or a non-negative threshold. Any other parameter is refused.
            if filter_name == "ValuePatternCheck":
                valid = param == DYNAMIC
            elif filter_name == "ValueGrafanaServiceCheck":
                valid = param == 0
            else:
                valid = param == DYNAMIC or param >= 0
            if not valid:
                raise ValueError(f"ported rule {rule.name} gives filter {filter_name} parameter {param}, which is not valid for it")
        if rule.near is not None:
            marker, window = rule.near
            if marker not in {other.name for other in RULES} or not isinstance(window, int) or window < 0:
                raise ValueError(f"ported rule {rule.name} is paired with an unknown marker or a bad window")


_check_rules()


def _digest_of(entries) -> str:
    """
    Description: The stale-build guard of the morpheme list: 64-bit FNV-1a of the UTF-8 bytes of the entries, sorted and
        joined by a single newline, as 16 lower-case hexadecimal digits. The Rust core computes the same value.
    Parameters:
        entries: the morpheme strings (a set or a list).
    Output: The digest as a str of 16 hexadecimal digits.
    """
    value = 0xCBF29CE484222325
    for byte in "\n".join(sorted(entries)).encode("utf-8"):
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def records() -> List[Tuple[str, str]]:
    """
    Description: One (name, text) pair per rule, then the filter names and the filter revision; appended to
        rule_patterns(). The rule text is a JSON array with no spaces, as the Rust core writes it.
    Parameters: None
    Output: The pairs in the same text format as the Rust core's records().
    """
    _check_rules()
    out = [(rule.name, json.dumps(
        [rule.upstream, rule.pattern, rule.min_line_len, list(rule.required), [list(f) for f in rule.filters],
         list(rule.near) if rule.near else None, rule.name in MARKERS, rule.shadowed_by],
        separators=(",", ":"), ensure_ascii=True,
    )) for rule in RULES]
    out.append(("_PORTED_FILTERS", ",".join(sorted(FILTERS))))
    out.append(("_PORTED_MORPHEMES", _digest_of(MORPHEMES)))
    out.append(("_PORTED_FILTERS_REVISION", FILTERS_REVISION))
    return out


def hits(line: str) -> List[Tuple[str, int, int, str]]:
    """
    Description: Every accepted match of every rule on the raw line, in rule order then line order. As upstream, the
        length limit counts the stripped line in characters, and required is matched in its lower-case stripped form.
    Parameters:
        line: the raw line or piece (not stripped, not comment-stripped).
    Output: (name, start, end, value) per hit, with start and end as character offsets of the value group in the line.
    """
    out: List[Tuple[str, int, int, str]] = []
    stripped = line.strip()
    lower = stripped.lower()
    for rule in RULES:
        if len(stripped) < rule.min_line_len or (rule.required and not any(needle in lower for needle in rule.required)):
            continue
        for match in re.finditer(rule.pattern, line):
            start, end = match.span("value")
            value = match.group("value")
            if all(_accepts(filter_name, param, value) for filter_name, param in rule.filters):
                out.append((rule.name, start, end, value))
    return out


def _accepts(filter_name: str, param: int, value: str) -> bool:
    """
    Description: Whether one filter keeps a value. ValueMorphemesCheck and ValueGrafanaServiceCheck go to their own
        checks; any other name is tested as ValuePatternCheck. Parameters are checked by _check_rules.
    Parameters:
        filter_name: the filter name from a rule (a name in FILTERS).
        param: the filter's parameter from the rule.
        value: the matched value.
    Output: True when the filter keeps the value, else False.
    """
    if filter_name == "ValueMorphemesCheck":
        return _value_morphemes_accepts(value, param)
    if filter_name == "ValueGrafanaServiceCheck":
        return _value_grafana_service_accepts(value)
    return filter_name == "ValuePatternCheck" and _value_pattern_accepts(value)


# Ported from CredSweeper 1.19.6, MIT licence, credsweeper/filters/value_grafana_service_check.py: keeps the value when
# the CRC-32 of the text before its last 9 characters equals the last 8 characters read as little-endian hex bytes.
def _value_grafana_service_accepts(value: str) -> bool:
    """
    Description: Whether the value's checksum is right. The last 8 characters, read as hexadecimal bytes in little-endian
        order, must equal the CRC-32 of the text before the last 9 characters. Any error counts as not kept.
    Parameters:
        value: the matched value.
    Output: True when the checksum matches, else False.
    """
    try:
        checksum = struct.unpack("<I", bytes.fromhex(value[-8:]))[0]
        return checksum == binascii.crc32(value[:-9].encode("ascii"))
    except Exception:
        return False


# Ported from CredSweeper 1.19.6, MIT licence, credsweeper/filters/value_morphemes_check.py and
# credsweeper/common/keyword_checklist.py (check_morphemes): keeps the value when at most threshold distinct
# morphemes of the list are substrings of its lower-case form.
def _value_morphemes_accepts(value: str, threshold: int) -> bool:
    """
    Description: Whether the value has at most threshold distinct morphemes. A morpheme counts when it is a substring of
        the value's lower-case form. With DYNAMIC, the threshold comes from DYNAMIC_THRESHOLDS at the bit length of the
        value's length.
    Parameters:
        value: the matched value.
        threshold: a non-negative threshold, or DYNAMIC.
    Output: True when the count is at most the threshold, else False.
    """
    if threshold == DYNAMIC:
        threshold = DYNAMIC_THRESHOLDS[min(len(value).bit_length(), len(DYNAMIC_THRESHOLDS) - 1)]
    lower = value.lower()
    return sum(1 for morpheme in MORPHEMES if morpheme in lower) <= threshold


def unshadowed(existing: list, ported: list) -> list:
    """
    Description: Drop the ported findings that a signature finding of the same line already covers: a ported finding
        whose rule has shadowed_by X is removed when an existing finding of type X overlaps its span, so one span gives one
        finding and the existing name wins. Every other ported finding is kept, in order.
    Parameters:
        existing: the line's other findings (the signature findings), with token_start and token_end.
        ported: the line's ported findings, with the same offsets.
    Output: The ported findings that are not shadowed. A missing offset falls back to token containment (_covers).
    """
    if not existing or not ported:
        return ported
    shadows = {rule.name: rule.shadowed_by for rule in RULES if rule.shadowed_by}
    return [finding for finding in ported if not (
        finding.type in shadows and any(
            other.type == shadows[finding.type] and _covers(other, finding) for other in existing))]


def _covers(existing, ported) -> bool:
    """
    Description: Whether two findings share a span. When all four offsets are present, the spans must overlap. Otherwise
        one finding's token must contain the other's.
    Parameters:
        existing: a finding with token_start, token_end and token.
        ported: a finding with token_start, token_end and token.
    Output: True when they share a span, else False.
    """
    if None not in (existing.token_start, existing.token_end, ported.token_start, ported.token_end):
        return existing.token_start < ported.token_end and ported.token_start < existing.token_end
    return ported.token in existing.token or existing.token in ported.token


def resolve_pairs(findings: list) -> list:
    """
    Description: Pair the JWK member findings with their marker. Drops every marker finding (a marker is never reported)
        and every member finding with no marker finding within its window (abs(member line - marker line) <= window).
        Other findings and their order are kept; a list with no paired type is returned unchanged.
    Parameters:
        findings: the Findings of one text or file, each with a type and a line.
    Output: The list with the marker and unpaired member findings removed.
    """
    if not any(finding.type in MARKERS or finding.type in PAIRED_MEMBERS for finding in findings):
        return findings
    marker_lines: Dict[str, List[int]] = {}
    for finding in findings:
        if finding.type in MARKERS:
            marker_lines.setdefault(finding.type, []).append(finding.line)
    windows = {rule.name: rule.near for rule in RULES if rule.near}
    out = []
    for finding in findings:
        if finding.type in MARKERS:
            continue
        if finding.type in windows:
            marker, window = windows[finding.type]
            if not any(abs(finding.line - line) <= window for line in marker_lines.get(marker, ())):
                continue
        out.append(finding)
    return out


# Ported from CredSweeper 1.19.6, MIT licence, credsweeper/filters/value_pattern_check.py (dynamic pattern length).
@functools.lru_cache(maxsize=None)
def _equal_pattern(bit: int) -> "re.Pattern[str]":
    """
    Description: Upstream get_pattern. A regular expression for a run of at least bit equal characters. From MIN_DATA_LEN
        up, the run may not be whitespace, A, / or _; below MIN_DATA_LEN, whitespace is allowed in it.
    Parameters:
        bit: the pattern length.
    Output: The compiled pattern. Cached per bit.
    """
    if MIN_DATA_LEN <= bit:
        return re.compile(fr"([^\sA/_])\1{{{bit - 1},}}")
    return re.compile(fr"(\S)\1{{{bit - 1},}}")


def _monotone_run(value: str, bit: int, descending: bool) -> bool:
    """
    Description: Upstream ascending_pattern_check or descending_pattern_check. Whether the value has a run of bit characters
        in which each character is one code point after (or, when descending, before) the one before it. The run is
        checked as the value is read; it returns True as soon as the run reaches bit characters.
    Parameters:
        value: the value to scan.
        bit: the run length.
        descending: True to test a descending run, False for an ascending one.
    Output: True when such a run exists, else False.
    """
    count = 1
    for key in range(len(value) - 1):
        step = ord(value[key]) - ord(value[key + 1]) if descending else ord(value[key + 1]) - ord(value[key])
        if step == 1:
            count += 1
            if count == bit:
                return True
        else:
            count = 1
    return False


def _check_val(value: str, bit: int) -> bool:
    """
    Description: Upstream check_val. Whether the value has an equal run, an ascending run or a descending run of bit
        characters.
    Parameters:
        value: the value to scan.
        bit: the run length.
    Output: True when any of the three runs is found, else False.
    """
    return bool(_equal_pattern(bit).search(value)) or _monotone_run(value, bit, False) or _monotone_run(value, bit, True)


def _value_pattern_accepts(value: str) -> bool:
    """
    Description: Upstream ValuePatternCheck.run with the dynamic pattern length. The length is the larger of 4 and the bit
        length of the value's length. When that length is more than 13, the value is kept. A value shorter than the length is rejected. A
        value that has a run (see _check_val) is rejected. So is a value whose even-indexed and odd-indexed characters each
        have a run, when the value is at least twice the length.
    Parameters:
        value: the matched value.
    Output: True keeps the value, False rejects it.
    """
    length = len(value)
    bit = max(DEFAULT_PATTERN_LEN, length.bit_length())
    if MAX_PATTERN_LENGTH < bit:
        return True  # huge values may contain anything
    if length < bit:
        return False  # too short
    if _check_val(value, bit):
        return False
    if 2 * bit <= length and _check_val(value[0::2], bit) and _check_val(value[1::2], bit):
        return False
    return True


def raw_hits(line: str, lineno: int, continued: "bool | None" = None) -> List[Dict[str, object]]:
    """
    Description: The hits of a line as raw findings, in the shape the Rust core serialises its findings. Offsets are
        target-relative, as the other findings of the line are: a whole line (continued None) counts from where its
        scan target starts, a hit before that point is clamped to 0; a later piece counts from its own start.
    Parameters:
        line: the source line, or a later piece of a long line.
        lineno: One-based source line number.
        continued: For a later piece of a long line, whether the line is a comment; None for a whole line.
    Output: A list of dicts for findings_from_raw; empty when there are no rules or the line is blank.
    """
    if not RULES:
        return []
    from Harpocrates.core.detector import (  # lazy: detector imports this module
        _line_base,
        _scan_target,
    )

    if continued is None:
        stripped, _, is_comment = _scan_target(line)
        base = _line_base(line)[0]
    else:
        stripped, is_comment, base = line, continued, 0
    if not stripped.strip():
        return []
    in_comment = True if is_comment else None
    return [{
        "type": name, "line": lineno, "snippet": stripped[:200], "token": value,
        "token_start": max(0, start - base), "token_end": max(0, end - base),
        "evidence": "regex", "severity": "high", "confidence": 0.95,
        "entropy": shannon_entropy(value), "in_comment": in_comment, "var_name": None, "context": None,
    } for name, start, end, value in hits(line)]
