"""The ported-rule layer in the Python reference: the shipped rules, same records as the Rust core, and hits as findings.

The made-up rules here (synthetic-value-0001 style text) are installed with monkeypatch.
"""
import json
import re
import sys
import types
from pathlib import Path

import pytest

from Harpocrates.core import detector
from Harpocrates.core.result import EvidenceType, Finding
from Harpocrates.core.rust_backend import PROTOCOL_VERSION, RustScannerBackend
from Harpocrates.detectors import ported_rules
from Harpocrates.detectors.ported_rules import Rule
from Harpocrates.detectors.regex_patterns import SIGNATURES
from Harpocrates.ml import text_plan
from Harpocrates.ml.text_verifier import SAFE, RowResult

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ported_rules"

MADE_UP = Rule(
    name="SYNTHETIC_TOKEN", upstream="Synthetic Rule", pattern=r"(?P<value>synthetic-[0-9]{4})(?![0-9])",
    min_line_len=12, required=("synthetic",), filters=(),
)

# The same literal table as SHARED_TABLE in core/src/ported_rules.rs: the Rust side cannot take a Python rule, so both
# test files state the lines and the expected (token, start, end) of the made-up rule.
SHARED_TABLE = [
    ("synthetic-0001", [("synthetic-0001", 0, 14)]),
    ("    token = synthetic-0001", [("synthetic-0001", 8, 22)]),
    ("# synthetic-0001 note", [("synthetic-0001", 0, 14)]),
    ("\t// synthetic-0001", [("synthetic-0001", 0, 14)]),
    ("é synthetic-0001", [("synthetic-0001", 2, 16)]),
    ("x synthetic-0001 and synthetic-0002", [("synthetic-0001", 2, 16), ("synthetic-0002", 21, 35)]),
    ("synthetic-00012", []),
]


@pytest.fixture
def rules(monkeypatch):
    """Install a list of made-up rules, and reset the cached native module before and after."""
    def install(*items):
        monkeypatch.setattr(ported_rules, "RULES", list(items))
        monkeypatch.setattr(detector, "_native", detector._UNSET)
        return items
    monkeypatch.setattr(detector, "_native", detector._UNSET)
    yield install
    monkeypatch.setattr(detector, "_native", detector._UNSET)


def synthetic(findings):
    """(token, token_start, token_end) of the made-up findings, in order."""
    return [(f.token, f.token_start, f.token_end) for f in findings if f.type == "SYNTHETIC_TOKEN"]


def test_records_text_joins_the_rule_fields(rules):
    rules(Rule(name="SYNTHETIC_TOKEN", upstream="Synthetic Rule", pattern="(?P<value>a+)", min_line_len=10,
               required=("x", "y"), filters=()))
    assert ported_rules.records() == [
        ("SYNTHETIC_TOKEN", '["Synthetic Rule","(?P<value>a+)",10,["x","y"],[],null,false,null]'),
        ("_PORTED_FILTERS", "ValueGrafanaServiceCheck,ValueMorphemesCheck,ValuePatternCheck"),
        ("_PORTED_MORPHEMES", "125828dcf0f8751f"),
        ("_PORTED_FILTERS_REVISION", "8"),
    ]


def test_records_text_with_filters(rules):
    rules(Rule(name="SYNTHETIC_TOKEN", upstream="Synthetic Rule", pattern="(?P<value>a+)", min_line_len=10,
               required=(), filters=(("ValuePatternCheck", -1),)))
    assert ported_rules.records() == [
        ("SYNTHETIC_TOKEN", '["Synthetic Rule","(?P<value>a+)",10,[],[["ValuePatternCheck",-1]],null,false,null]'),
        ("_PORTED_FILTERS", "ValueGrafanaServiceCheck,ValueMorphemesCheck,ValuePatternCheck"),
        ("_PORTED_MORPHEMES", "125828dcf0f8751f"),
        ("_PORTED_FILTERS_REVISION", "8"),
    ]


def test_min_line_len_counts_the_limit_itself(rules):
    # "synthetic-0001" is 14 characters: the limit passes, one more character above it does not.
    rules(MADE_UP._replace(min_line_len=14))
    assert len(ported_rules.hits("synthetic-0001")) == 1
    rules(MADE_UP._replace(min_line_len=15))
    assert ported_rules.hits("synthetic-0001") == []


def test_required_substring_must_be_present(rules):
    rules(MADE_UP._replace(pattern=r"(?P<value>[0-9]{4})", min_line_len=4, required=("code",)))
    assert len(ported_rules.hits("code 0001")) == 1
    assert ported_rules.hits("count 0001") == []


def test_an_empty_required_list_has_no_condition(rules):
    rules(MADE_UP._replace(required=()))
    assert len(ported_rules.hits("value synthetic-0001")) == 1


def test_two_matches_on_one_line_give_two_hits(rules):
    rules(MADE_UP)
    assert ported_rules.hits("synthetic-0001 and synthetic-0002") == [
        ("SYNTHETIC_TOKEN", 0, 14, "synthetic-0001"),
        ("SYNTHETIC_TOKEN", 19, 33, "synthetic-0002"),
    ]


def test_trailing_look_ahead_rejects_a_longer_match(rules):
    rules(MADE_UP)
    assert ported_rules.hits("synthetic-00012") == []
    assert len(ported_rules.hits("synthetic-0001x")) == 1


def test_a_look_ahead_backs_off_into_a_repetition_that_ends_before_equals(rules):
    # Same pattern and line as the Rust test in core/src/ported_rules.rs: 'abxyz' ends before '='.
    rules(Rule(name="SYNTHETIC_BACKOFF", upstream="Synthetic Rule", pattern=r"(?P<value>ab[=a-z]{3,6})(?![a-z])",
               min_line_len=5, required=("ab",), filters=()))
    assert ported_rules.hits("abxyz=pqrs ") == [("SYNTHETIC_BACKOFF", 0, 5, "abxyz")]


def test_offsets_are_characters_after_a_non_ascii_prefix(rules):
    rules(MADE_UP)
    # "é" is one character (two bytes), so the value starts at character 2 and ends at character 16.
    assert ported_rules.hits("é synthetic-0001") == [("SYNTHETIC_TOKEN", 2, 16, "synthetic-0001")]


def test_a_unit_separator_before_the_value_is_whitespace_in_the_length_check(rules):
    rules(MADE_UP._replace(pattern=r"(?P<value>synthetic-[0-9]{4})", min_line_len=64))
    under = "\x1f" + "synthetic-0001" + "x" * 49  # stripped length 63: under the limit
    at = "\x1f" + "synthetic-0001" + "x" * 50  # stripped length 64: at the limit
    assert len(under.strip()) == 63
    assert ported_rules.hits(under) == []
    assert len(ported_rules.hits(at)) == 1


def test_a_required_needle_that_is_not_stripped_and_lower_case_is_refused_when_checked(rules):
    for needle in ("Secret", " local", "local\t"):
        rules(MADE_UP._replace(required=(needle,)))
        with pytest.raises(ValueError, match="SYNTHETIC_TOKEN has a required needle that is not stripped and lower-case"):
            ported_rules._check_rules()


def test_an_unknown_filter_is_an_error_when_the_rules_are_checked(rules):
    rules(MADE_UP._replace(filters=(("no_such_filter", 1),)))
    with pytest.raises(ValueError, match="no_such_filter"):
        ported_rules._check_rules()
    with pytest.raises(ValueError, match="SYNTHETIC_TOKEN"):
        ported_rules.records()


def test_a_pattern_that_does_not_compile_is_refused_when_the_rules_are_checked(rules):
    rules(MADE_UP._replace(pattern="(?P<value>synthetic-[0-9]{4}"))
    with pytest.raises(ValueError, match="SYNTHETIC_TOKEN"):
        ported_rules._check_rules()


def test_a_pattern_without_a_value_group_is_refused_when_the_rules_are_checked(rules):
    rules(MADE_UP._replace(pattern=r"synthetic-[0-9]{4}"))
    with pytest.raises(ValueError, match="no value group"):
        ported_rules._check_rules()


def test_the_morpheme_filter_keeps_a_value_with_at_most_the_threshold_of_distinct_morphemes():
    # Three list entries occur in this value, and no others (checked here, so the test does not depend on the list
    # beyond these three words).
    three = "x7abilit9abort3abovez"
    two = "x7abilit9abortz"
    assert sorted(m for m in ported_rules.MORPHEMES if m in three) == ["abilit", "abort", "above"]
    assert ported_rules._value_morphemes_accepts(two, 2)
    assert not ported_rules._value_morphemes_accepts(three, 2)
    assert ported_rules._value_morphemes_accepts(three, 3)


def test_the_morpheme_digest_is_fnv1a_over_the_sorted_entries():
    # Standard FNV-1a 64-bit of "a" is af63dc4c8601ec8c; the shipped list has the digest the Rust core expects.
    assert ported_rules._digest_of(["a"]) == "af63dc4c8601ec8c"
    assert ported_rules._digest_of(ported_rules.MORPHEMES) == "125828dcf0f8751f"


def test_changing_one_letter_of_one_morpheme_changes_the_digest():
    assert ported_rules._digest_of(["abc", "def"]) != ported_rules._digest_of(["abd", "def"])
    assert ported_rules._digest_of(["def", "abc"]) == ported_rules._digest_of(["abc", "def"])


def test_a_morpheme_parameter_below_zero_is_refused_when_the_rules_are_checked(rules):
    rules(MADE_UP._replace(filters=(("ValueMorphemesCheck", -2),)))
    with pytest.raises(ValueError, match="SYNTHETIC_TOKEN gives filter ValueMorphemesCheck parameter -2"):
        ported_rules._check_rules()


def test_a_value_pattern_parameter_other_than_minus_one_is_refused_when_the_rules_are_checked(rules):
    rules(MADE_UP._replace(filters=(("ValuePatternCheck", 2),)))
    with pytest.raises(ValueError, match="SYNTHETIC_TOKEN gives filter ValuePatternCheck parameter 2"):
        ported_rules._check_rules()


def test_the_shipped_rules_end_with_the_filter_and_revision_records_and_ignore_a_benign_line():
    assert [rule.name for rule in ported_rules.RULES] == ["PASERK_KEYS", "NTLM_TOKEN", "TWILIO_CREDENTIALS", "JWK_KTY", "JWK", "SLACK_TOKEN_UPSTREAM", "GRAFANA_SERVICE_ACCOUNT_TOKEN"]
    assert ported_rules.records()[-3:] == [
        ("_PORTED_FILTERS", "ValueGrafanaServiceCheck,ValueMorphemesCheck,ValuePatternCheck"),
        ("_PORTED_MORPHEMES", "125828dcf0f8751f"),
        ("_PORTED_FILTERS_REVISION", "8"),
    ]
    assert ported_rules.hits("synthetic-0001 AKIAIOSFODNN7EXAMPLE") == []
    assert ported_rules.raw_hits("synthetic-0001 AKIAIOSFODNN7EXAMPLE", 1) == []


@pytest.mark.parametrize(
    ("name", "rule"),
    [("paserk_keys.json", "PASERK_KEYS"), ("ntlm_token.json", "NTLM_TOKEN"), ("twilio_credentials.json", "TWILIO_CREDENTIALS"),
     ("grafana_service_account_token.json", "GRAFANA_SERVICE_ACCOUNT_TOKEN")],
)
def test_the_fixtures_give_the_crednsweeper_line_set(name, rule):
    # Synthetic lines and the 1-based line numbers CredSweeper 1.19.6 reports for the rule on them. Only hits of the
    # fixture's own rule count: a hit of another ported rule on the same line does not.
    fixture = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    got = [
        number
        for number, line in enumerate(fixture["lines"], start=1)
        if any(hit[0] == rule for hit in ported_rules.hits(line))
    ]
    assert got == fixture["expected_lines"]


def test_raw_hits_become_regex_findings_with_the_right_fields(rules):
    rules(MADE_UP)
    payload = ported_rules.raw_hits("token = synthetic-0001", 7)
    findings = detector.findings_from_raw(payload, file=None)
    assert len(findings) == 1
    finding = findings[0]
    assert finding.type == "SYNTHETIC_TOKEN"
    assert finding.evidence == EvidenceType.REGEX
    assert finding.line == 7
    assert finding.token == "synthetic-0001"
    assert (finding.token_start, finding.token_end) == (8, 22)
    assert finding.snippet == "token = synthetic-0001"
    assert finding.in_comment is None


def test_raw_hits_in_a_comment_are_marked(rules):
    rules(MADE_UP)
    payload = ported_rules.raw_hits("# synthetic-0001", 2)
    assert payload[0]["in_comment"] is True
    assert ported_rules.raw_hits("synthetic-0001", 2, continued=True)[0]["in_comment"] is True


def test_ported_offsets_are_target_relative_on_indented_and_comment_lines(rules):
    rules(MADE_UP)
    for line, scan_target in [("    synthetic-0001", "synthetic-0001"), ("# synthetic-0001 note", "synthetic-0001 note")]:
        (payload,) = ported_rules.raw_hits(line, 1)
        assert (payload["token_start"], payload["token_end"]) == (0, 14)
        assert scan_target[payload["token_start"]:payload["token_end"]] == payload["token"]


def test_a_hit_before_the_scan_target_is_clamped_to_zero(rules):
    # The scan target of "#0001 synthetic" is "0001 synthetic", so the hit "#0001" starts before it.
    rules(MADE_UP._replace(pattern=r"(?P<value>#[0-9]{4})", min_line_len=4))
    (payload,) = ported_rules.raw_hits("#0001 synthetic", 1)
    assert (payload["token_start"], payload["token_end"]) == (0, 4)


def test_a_ported_finding_in_a_block_comment_has_the_same_flag_as_the_other_findings(rules):
    text = "/*\n AKIAIOSFODNN7EXAMPLE synthetic-0001\n*/"
    rules(MADE_UP)
    findings = detector.detect_text(text)
    on_line = [f for f in findings if f.line == 2]
    ported = [f for f in on_line if f.type == "SYNTHETIC_TOKEN"]
    others = [f for f in on_line if f.type != "SYNTHETIC_TOKEN"]
    assert len(ported) == 1 and others
    assert ported[0].in_comment is True
    assert all(f.in_comment == ported[0].in_comment for f in others)


def test_a_ported_hit_leaves_the_candidates_unchanged(rules):
    text = 'secret = "Zx9qW4rT7mKp2LvB8nYc"\nsynthetic-0001 note\nlast line here'
    baseline = detector.detect_text(text)
    rules(MADE_UP)
    with_rule = detector.detect_text(text)
    assert synthetic(with_rule) == [("synthetic-0001", 0, 14)]
    assert [f for f in with_rule if f.type != "SYNTHETIC_TOKEN"] == baseline


def test_a_long_line_in_pieces_reports_each_hit_once_with_whole_line_offsets(rules, tmp_path):
    # Four spaces of indentation, then hits near 1 000 (first piece), 70 000 (overlap of the first two pieces) and
    # 200 000 characters (a later piece). memory_cap=1 gives the smallest piece: 128 KiB of characters.
    line = "    "
    expected = []
    for at in [1_000, 70_000, 200_000]:
        while len(line) < at:
            line += "x "
        start = len(line) - 4
        line += "synthetic-0001"
        expected.append(("synthetic-0001", start, start + 14))
    path = tmp_path / "long.txt"
    path.write_text(line + "\n", encoding="utf-8")
    rules(MADE_UP)
    assert synthetic(detector.detect_file(path, memory_cap=1)) == expected


def test_the_shared_table_gives_the_offsets_the_rust_core_gives(rules):
    rules(MADE_UP)
    for line, expected in SHARED_TABLE:
        assert synthetic(detector.detect_text(line)) == expected, line


def test_made_up_rules_make_the_python_patterns_differ_and_drop_the_native_module(rules, monkeypatch):
    before = detector.rule_patterns()
    rules(MADE_UP)
    assert detector.rule_patterns() != before
    fake = types.SimpleNamespace(PROTOCOL_VERSION=PROTOCOL_VERSION, patterns=lambda: before,
                                 scan_line=lambda *args: "[]")
    monkeypatch.setitem(sys.modules, "harpo_native", fake)
    assert detector._native_module() is None


def test_the_shipped_rules_match_the_native_patterns():
    native = pytest.importorskip("harpo_native")
    expected = [(name, "".join(sorted(text)) if name in detector._SYMBOL_SETS else text)
                for name, text in native.patterns()]
    assert expected == detector.rule_patterns()
    assert detector.rule_patterns()[-3:] == [
        ("_PORTED_FILTERS", "ValueGrafanaServiceCheck,ValueMorphemesCheck,ValuePatternCheck"),
        ("_PORTED_MORPHEMES", "125828dcf0f8751f"),
        ("_PORTED_FILTERS_REVISION", "8"),
    ]


class _Verifier:
    def score(self, lines, rows, path):
        return [RowResult(SAFE, 0.0) for _ in rows]


def test_a_ported_finding_makes_no_model_row_but_still_stands(monkeypatch):
    text = "note\nsynthetic-value-0001\nlast"
    line_two = Finding(type="SYNTHETIC_TOKEN", snippet="synthetic-value-0001", evidence=EvidenceType.REGEX,
                       line=2, token="synthetic-value-0001", confidence=0.95)
    baseline = text_plan.plan(text, "notes.txt", [], _Verifier())
    monkeypatch.setattr(ported_rules, "NAMES", frozenset({"SYNTHETIC_TOKEN"}))
    decided = text_plan.plan(text, "notes.txt", [line_two], _Verifier())
    assert decided.rows == baseline.rows
    assert any(finding.type == "SYNTHETIC_TOKEN" for finding in decided.findings)
    assert not any(finding.type == "TEXT_MODEL_RULE_LINE" for finding in decided.findings)


# Item 3 in this suite: the stored upstream lines of the JWK fixture, against the expected lines and both engines.
JWK_FIXTURE = json.loads((FIXTURES / "jwk.json").read_text(encoding="utf-8"))


def _jwk_output_lines(findings):
    return {finding.line for finding in findings if finding.type == "JWK"}


def test_the_jwk_upstream_lines_minus_markers_are_expected_members_in_this_suite():
    upstream = set(JWK_FIXTURE["upstream_lines"])
    markers = set(JWK_FIXTURE["upstream_marker_lines"])
    assert upstream - markers <= set(JWK_FIXTURE["expected_lines"])


def test_no_upstream_marker_line_outside_the_expected_set_is_in_the_python_output_with_native_off(monkeypatch):
    leaked = set(JWK_FIXTURE["upstream_marker_lines"]) - set(JWK_FIXTURE["expected_lines"])
    monkeypatch.setattr(detector, "_native", None)
    assert not leaked & _jwk_output_lines(detector._collect_text_findings("\n".join(JWK_FIXTURE["lines"]) + "\n"))


def test_no_upstream_marker_line_outside_the_expected_set_is_in_the_python_output_with_native_on(monkeypatch):
    leaked = set(JWK_FIXTURE["upstream_marker_lines"]) - set(JWK_FIXTURE["expected_lines"])
    monkeypatch.setattr(detector, "_native", detector._UNSET)
    native = detector._native_module()
    if native is None:
        pytest.skip("harpo_native is not installed or does not match the rules; native-on loop not run")
    assert not leaked & _jwk_output_lines(detector._collect_text_findings("\n".join(JWK_FIXTURE["lines"]) + "\n"))


def test_no_upstream_marker_line_outside_the_expected_set_is_in_the_rust_output():
    leaked = set(JWK_FIXTURE["upstream_marker_lines"]) - set(JWK_FIXTURE["expected_lines"])
    backend = RustScannerBackend.discover()
    if backend is None:
        pytest.skip("Rust scanner binary not found (set HARPO_RUST_SCANNER); Rust loop not run")
    assert not leaked & _jwk_output_lines(backend.scan_text("\n".join(JWK_FIXTURE["lines"]) + "\n"))


SLACK_FIXTURE = json.loads((FIXTURES / "slack_token.json").read_text(encoding="utf-8"))
SLACK_TYPES = ("SLACK_TOKEN", "SLACK_TOKEN_UPSTREAM")
# The signature's pattern as copied into the fixture generator; the test asserts it equals the shipped pattern.
SLACK_SIGNATURE = r"\bxox[pboar]-[0-9]{10,13}-[a-zA-Z0-9\-]{24,48}\b"
SLACK_LINES = SLACK_FIXTURE["lines"]


@pytest.fixture(params=["python", "native"])
def slack_engine(request, monkeypatch):
    """Python detection with harpo_native off, or with it on (skipped when it is not installed)."""
    if request.param == "python":
        monkeypatch.setattr(detector, "_native", None)
    else:
        monkeypatch.setattr(detector, "_native", detector._UNSET)
        if detector._native_module() is None:
            pytest.skip("harpo_native is not installed or does not match the rules; native-on Slack loop not run")
    return request.param


def _slack_by_line(findings):
    """{one-based line: [(type, token, token_start, token_end), ...]} for the Slack types only."""
    out = {}
    for f in findings:
        if f.type in SLACK_TYPES:
            out.setdefault(f.line, []).append((f.type, f.token, f.token_start, f.token_end))
    return out


def _check_slack_lines(by_line, scanned_lines):
    """Checks (i) to (iv); scanned_lines is the set of line numbers that the engine reports Slack findings on."""
    upstream, signature = set(SLACK_FIXTURE["upstream_lines"]), set(SLACK_FIXTURE["signature_lines"])
    kinds = SLACK_FIXTURE["kinds"]
    # Lines with an upstream-only value next to a signature value: both types are reported there.
    two_values = set(sum((kinds[name] for name in (
        "two_values_signature_first", "two_values_plain_first",
        "comment_hashes_plain_then_signature", "tab_comment_hashes_plain_then_signature")), []))
    assert scanned_lines == set(SLACK_FIXTURE["expected_lines"])                                          # (i)
    for n in range(1, len(SLACK_LINES) + 1):
        found = by_line.get(n, [])
        types = [t for t, *_ in found]
        # (ii): a line with a value that only upstream hits keeps SLACK_TOKEN_UPSTREAM; the two-value kinds have one.
        assert ("SLACK_TOKEN_UPSTREAM" in types) == (n in upstream and (n not in signature or n in two_values)), n  # (ii)
        assert types.count("SLACK_TOKEN") == (1 if n in signature else 0), n
        spans = [(s, e) for *_, s, e in found]
        for i, (s, e) in enumerate(spans):                                                                 # (iii)
            for s2, e2 in spans[i + 1:]:
                assert not (s is not None and s2 is not None and s < e2 and s2 < e), n
        # Offsets count from the scan target, so the raw-line offset minus the line's base (indent and comment prefix).
        base = detector._line_base(SLACK_LINES[n - 1])[0]
        expected_sig = sorted((m.group(0), m.start() - base, m.end() - base)
                              for m in re.finditer(SLACK_SIGNATURE, SLACK_LINES[n - 1]))
        got_sig = sorted((tok, s, e) for t, tok, s, e in found if t == "SLACK_TOKEN")
        assert got_sig == expected_sig, n                                                                    # (iv)


def test_the_slack_signature_copy_is_the_shipped_pattern():
    assert SIGNATURES["SLACK_TOKEN"].pattern == SLACK_SIGNATURE


def test_the_slack_fixture_sets_are_consistent_with_its_lines():
    lines = SLACK_LINES
    upstream = set(SLACK_FIXTURE["upstream_lines"])
    signature = {n for n, line in enumerate(lines, 1) if re.search(SLACK_SIGNATURE, line)}
    assert set(SLACK_FIXTURE["signature_lines"]) == signature
    assert set(SLACK_FIXTURE["expected_lines"]) == upstream | signature
    assert sorted(n for names in SLACK_FIXTURE["kinds"].values() for n in names) == list(range(1, len(lines) + 1))


def test_the_slack_per_line_functions_give_checks_i_to_iv(slack_engine, monkeypatch):
    by_line, scanned = {}, set()
    for n, line in enumerate(SLACK_LINES, 1):
        hits = _slack_by_line(detector._scan_line(line, n, None))
        if n in hits:
            by_line[n] = hits[n]
            scanned.add(n)
    _check_slack_lines(by_line, scanned)


def test_the_slack_text_loop_gives_checks_i_to_iv(slack_engine):
    findings = detector._collect_text_findings("\n".join(SLACK_LINES) + "\n")
    by_line = _slack_by_line(findings)
    _check_slack_lines(by_line, set(by_line))


def test_the_slack_text_loop_in_rust_gives_checks_i_and_iii():
    backend = RustScannerBackend.discover()
    if backend is None:
        pytest.skip("Rust scanner binary not found (set HARPO_RUST_SCANNER); Rust Slack loop not run")
    findings = backend.scan_text("\n".join(SLACK_LINES) + "\n")
    by_line = _slack_by_line(findings)
    assert set(by_line) == set(SLACK_FIXTURE["expected_lines"])
    for n, found in by_line.items():
        spans = [(s, e) for *_, s, e in found]
        for i, (s, e) in enumerate(spans):
            for s2, e2 in spans[i + 1:]:
                assert not (s is not None and s2 is not None and s < e2 and s2 < e), n


def test_a_slack_signature_value_in_a_later_piece_gives_one_slack_token(tmp_path, monkeypatch):
    # The kind sig_kept_by_upstream is hit by both types on its own line; after 140 000 characters of filler the value
    # sits in a later piece (memory_cap=1 gives 128 KiB pieces), so the ported finding must be dropped there.
    monkeypatch.setattr(detector, "_native", None)
    number = SLACK_FIXTURE["kinds"]["sig_kept_by_upstream"][0]
    path = tmp_path / "long_slack.txt"
    path.write_text("x " * 70_000 + SLACK_LINES[number - 1] + "\n", encoding="utf-8")
    slack = [f for f in detector.detect_file(path, memory_cap=1) if f.type in SLACK_TYPES]
    assert [f.type for f in slack] == ["SLACK_TOKEN"]


def _unshadow_finding(type_, token, start, end):
    """A finding with the offsets the shadowing check reads; the snippet is the token itself (synthetic text here)."""
    return Finding(type=type_, snippet=token, evidence=EvidenceType.REGEX, token=token, token_start=start,
                   token_end=end)


def test_unshadowed_returns_the_ported_list_when_either_list_is_empty():
    ported = [_unshadow_finding("SLACK_TOKEN_UPSTREAM", "xoxb-a", 0, 6)]
    sig = [_unshadow_finding("SLACK_TOKEN", "xoxb-a", 0, 6)]
    assert ported_rules.unshadowed([], ported) == ported
    assert ported_rules.unshadowed(sig, []) == []


def test_spans_that_only_touch_do_not_shadow():
    ported = [_unshadow_finding("SLACK_TOKEN_UPSTREAM", "xoxb-after", 10, 20)]
    sig = [_unshadow_finding("SLACK_TOKEN", "xoxb-before", 0, 10)]
    assert ported_rules.unshadowed(sig, ported) == ported


def test_overlapping_spans_of_the_shadowing_type_shadow():
    ported = [_unshadow_finding("SLACK_TOKEN_UPSTREAM", "xoxb-long", 0, 10)]
    sig = [_unshadow_finding("SLACK_TOKEN", "xoxb-short", 5, 15)]
    assert ported_rules.unshadowed(sig, ported) == []


def test_an_overlap_with_another_type_does_not_shadow():
    ported = [_unshadow_finding("SLACK_TOKEN_UPSTREAM", "xoxb-long", 0, 10)]
    other = [_unshadow_finding("JWK", "xoxb-long", 0, 10)]
    assert ported_rules.unshadowed(other, ported) == ported


def test_without_offsets_one_token_containing_the_other_shadows_in_either_direction():
    ported_inside = [_unshadow_finding("SLACK_TOKEN_UPSTREAM", "xoxb-12-abc", None, None)]
    sig_long = [_unshadow_finding("SLACK_TOKEN", "xoxb-12-abc-def", None, None)]
    assert ported_rules.unshadowed(sig_long, ported_inside) == []
    ported_long = [_unshadow_finding("SLACK_TOKEN_UPSTREAM", "xoxb-12-abc-def", None, None)]
    sig_short = [_unshadow_finding("SLACK_TOKEN", "xoxb-12-abc", None, None)]
    assert ported_rules.unshadowed(sig_short, ported_long) == []


def test_without_offsets_unrelated_tokens_do_not_shadow():
    ported = [_unshadow_finding("SLACK_TOKEN_UPSTREAM", "xoxb-first", None, None)]
    sig = [_unshadow_finding("SLACK_TOKEN", "xoxp-second", None, None)]
    assert ported_rules.unshadowed(sig, ported) == ported


def test_the_unshadowed_findings_keep_their_order():
    ported = [
        _unshadow_finding("SLACK_TOKEN_UPSTREAM", "xoxb-one", 0, 5),
        _unshadow_finding("SLACK_TOKEN_UPSTREAM", "xoxb-two", 10, 15),
        _unshadow_finding("SLACK_TOKEN_UPSTREAM", "xoxb-three", 20, 25),
    ]
    sig = [_unshadow_finding("SLACK_TOKEN", "xoxb-two", 10, 15)]
    assert [f.token for f in ported_rules.unshadowed(sig, ported)] == ["xoxb-one", "xoxb-three"]


def test_a_rule_without_shadowed_by_is_kept_even_over_a_shadowing_type():
    ported = [_unshadow_finding("JWK", "xoxb-same", 0, 9)]
    sig = [_unshadow_finding("SLACK_TOKEN", "xoxb-same", 0, 9)]
    assert ported_rules.unshadowed(sig, ported) == ported


def test_covers_is_the_overlap_test_when_both_offsets_are_present():
    a = _unshadow_finding("SLACK_TOKEN", "xoxb-a", 0, 10)
    assert ported_rules._covers(a, _unshadow_finding("SLACK_TOKEN_UPSTREAM", "xoxb-b", 9, 12))
    assert not ported_rules._covers(a, _unshadow_finding("SLACK_TOKEN_UPSTREAM", "xoxb-b", 10, 12))


# Grafana Service Account Token (RL-8): the fixture's upstream line set with harpo_native off and on.
GRAFANA_TYPE = "GRAFANA_SERVICE_ACCOUNT_TOKEN"
GRAFANA_SIGNATURE = r"(?P<value>glsa_[0-9A-Za-z_-]{32}_[0-9A-Fa-f]{8})"
GRAFANA_FIXTURE = json.loads((FIXTURES / "grafana_service_account_token.json").read_text(encoding="utf-8"))


def test_the_grafana_signature_copy_is_the_shipped_pattern():
    shipped = next(rule for rule in ported_rules.RULES if rule.name == GRAFANA_TYPE)
    assert shipped.pattern == GRAFANA_SIGNATURE


def test_the_grafana_fixture_sets_are_consistent_with_its_lines():
    lines = GRAFANA_FIXTURE["lines"]
    signature = {n for n, line in enumerate(lines, 1) if re.search(GRAFANA_SIGNATURE, line)}
    assert set(GRAFANA_FIXTURE["signature_lines"]) == signature
    assert GRAFANA_FIXTURE["expected_lines"] == GRAFANA_FIXTURE["upstream_lines"]
    assert sorted(n for names in GRAFANA_FIXTURE["kinds"].values() for n in names) == list(range(1, len(lines) + 1))


def test_the_grafana_per_line_functions_give_the_upstream_line_set(slack_engine):
    scanned = {n for n, line in enumerate(GRAFANA_FIXTURE["lines"], 1)
               if any(f.type == GRAFANA_TYPE for f in detector._scan_line(line, n, None))}
    assert scanned == set(GRAFANA_FIXTURE["expected_lines"])


def test_the_grafana_text_loop_gives_the_upstream_line_set(slack_engine):
    findings = detector._collect_text_findings("\n".join(GRAFANA_FIXTURE["lines"]) + "\n")
    assert {f.line for f in findings if f.type == GRAFANA_TYPE} == set(GRAFANA_FIXTURE["expected_lines"])


def test_a_grafana_filter_parameter_other_than_zero_is_refused_when_the_rules_are_checked(rules):
    rules(MADE_UP._replace(filters=(("ValueGrafanaServiceCheck", 1),)))
    with pytest.raises(ValueError, match="SYNTHETIC_TOKEN gives filter ValueGrafanaServiceCheck parameter 1"):
        ported_rules._check_rules()
