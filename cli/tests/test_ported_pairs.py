"""The JWK pair rule end to end: paired records, the resolver and the engines reproduce the reference line set.

The fixture holds synthetic seeded lines only; its expected_lines is the reference set (upstream filter classes and the
+-10 window) and upstream_lines is CredSweeper 1.19.6's own JWK answer, which differs only by the documented
one-member-per-marker divergence (DECISIONS J3).
"""
import json
from pathlib import Path

import pytest

from Harpocrates.core import detector
from Harpocrates.core.rust_backend import RustScannerBackend
from Harpocrates.detectors import ported_rules

FIXTURE = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "ported_rules" / "jwk.json").read_text(encoding="utf-8")
)
LINES = FIXTURE["lines"]
EXPECTED = FIXTURE["expected_lines"]


def _jwk_lines(findings):
    return sorted({finding.line for finding in findings if finding.type == "JWK"})


def _write(tmp_path, text):
    path = tmp_path / "jwk_sample.json"
    path.write_bytes(text.encode("utf-8"))
    return path


def _native_or_skip(monkeypatch):
    # The Rust rules as the Python layer selects them; a missing or stale harpo_native skips, it does not pass.
    monkeypatch.setattr(detector, "_native", detector._UNSET)
    native = detector._native_module()
    if native is None:
        pytest.skip("harpo_native is not installed or does not match the rules; native-on loop not run")
    return native


def _rust_or_skip():
    backend = RustScannerBackend.discover()
    if backend is None:
        pytest.skip("Rust scanner binary not found (set HARPO_RUST_SCANNER); Rust loops not run")
    return backend


def test_python_text_gives_the_expected_lines_with_native_off(monkeypatch):
    monkeypatch.setattr(detector, "_native", None)
    assert _jwk_lines(detector._collect_text_findings("\n".join(LINES) + "\n")) == EXPECTED


def test_python_file_gives_the_expected_lines_with_native_off(monkeypatch, tmp_path):
    monkeypatch.setattr(detector, "_native", None)
    path = _write(tmp_path, "\n".join(LINES) + "\n")
    assert _jwk_lines(detector._collect_file_findings(path)) == EXPECTED


def test_python_text_gives_the_expected_lines_with_native_on(monkeypatch):
    _native_or_skip(monkeypatch)
    assert _jwk_lines(detector._collect_text_findings("\n".join(LINES) + "\n")) == EXPECTED


def test_python_file_gives_the_expected_lines_with_native_on(monkeypatch, tmp_path):
    _native_or_skip(monkeypatch)
    path = _write(tmp_path, "\n".join(LINES) + "\n")
    assert _jwk_lines(detector._collect_file_findings(path)) == EXPECTED


def test_rust_text_gives_the_expected_lines():
    backend = _rust_or_skip()
    assert _jwk_lines(backend.scan_text("\n".join(LINES) + "\n")) == EXPECTED


def test_rust_file_gives_the_expected_lines(tmp_path):
    backend = _rust_or_skip()
    path = _write(tmp_path, "\n".join(LINES) + "\n")
    assert _jwk_lines(backend.scan_file(path)) == EXPECTED


def test_the_file_scanned_in_small_pieces_gives_the_expected_lines(monkeypatch, tmp_path):
    # The 6022-character line is longer than the cap, so the long-line machinery splits it into pieces.
    monkeypatch.setattr(detector, "_native", None)
    path = _write(tmp_path, "\n".join(LINES) + "\n")
    assert _jwk_lines(detector._collect_file_findings(path, memory_cap=2048)) == EXPECTED
    backend = _rust_or_skip()
    assert _jwk_lines(backend.scan_file(path, memory_cap=2048)) == EXPECTED


def test_a_member_on_the_last_line_without_a_newline_is_kept(monkeypatch, tmp_path):
    monkeypatch.setattr(detector, "_native", None)
    start = FIXTURE["kinds"]["run_ascending_below"][0]
    pair = [LINES[start - 1], LINES[start]]
    assert start + 1 in EXPECTED
    text = "\n".join(pair)  # no trailing newline: the member is the last line
    assert _jwk_lines(detector._collect_text_findings(text)) == [2]
    assert _jwk_lines(detector._collect_file_findings(_write(tmp_path, text))) == [2]


def test_the_per_line_api_gives_the_marker_unresolved_and_the_member_before_the_window():
    # hits() is per line: it reports the marker as JWK_KTY, which the pair resolver drops, and the member as JWK.
    marker_line = FIXTURE["kinds"]["member_file_start"][-1]
    member_line = FIXTURE["kinds"]["member_file_start"][0]
    assert any(hit[0] == "JWK_KTY" for hit in ported_rules.hits(LINES[marker_line - 1]))
    assert any(hit[0] == "JWK" for hit in ported_rules.hits(LINES[member_line - 1]))


def test_the_engine_output_never_contains_a_marker(monkeypatch, tmp_path):
    monkeypatch.setattr(detector, "_native", None)
    text = "\n".join(LINES) + "\n"
    assert all(f.type != "JWK_KTY" for f in detector._collect_text_findings(text))
    assert all(f.type != "JWK_KTY" for f in detector._collect_file_findings(_write(tmp_path, text)))


def test_resolve_pairs_is_a_no_op_without_a_paired_type():
    class Stub:
        def __init__(self, type_, line):
            self.type = type_
            self.line = line

    findings = [Stub("AWS_ACCESS_KEY", 3), Stub("GITHUB_TOKEN", 9)]
    assert ported_rules.resolve_pairs(findings) is findings


def test_the_fixture_upstream_lines_minus_markers_are_expected_members():
    # Item 3: every upstream line that is not a marker is one of the expected member lines.
    upstream = set(FIXTURE["upstream_lines"])
    markers = set(FIXTURE["upstream_marker_lines"])
    assert upstream - markers <= set(EXPECTED)


def test_no_upstream_marker_line_outside_the_expected_set_is_reported_with_native_off(monkeypatch, tmp_path):
    leaked = set(FIXTURE["upstream_marker_lines"]) - set(EXPECTED)
    text = "\n".join(LINES) + "\n"
    monkeypatch.setattr(detector, "_native", None)
    assert not leaked & set(_jwk_lines(detector._collect_text_findings(text)))
    assert not leaked & set(_jwk_lines(detector._collect_file_findings(_write(tmp_path, text))))


def test_no_upstream_marker_line_outside_the_expected_set_is_reported_with_native_on(monkeypatch):
    leaked = set(FIXTURE["upstream_marker_lines"]) - set(EXPECTED)
    _native_or_skip(monkeypatch)
    assert not leaked & set(_jwk_lines(detector._collect_text_findings("\n".join(LINES) + "\n")))


def test_no_upstream_marker_line_outside_the_expected_set_is_reported_by_rust():
    leaked = set(FIXTURE["upstream_marker_lines"]) - set(EXPECTED)
    backend = _rust_or_skip()
    assert not leaked & set(_jwk_lines(backend.scan_text("\n".join(LINES) + "\n")))


# Item 1: the JWK rules next to six neighbours. The expected answers are Python's re on the rule's own pattern:
#   python3 -I -c "import re; from Harpocrates.detectors.ported_rules import RULES; p={r.name: r.pattern for r in RULES};
#   print(re.search(p['JWK'], '\u200dd: Q2x7Lp0ZkW9rTb3Vn6Yc8S') is not None)"
# (JWK_KTY for the marker lines). A member is kept only with a JWK_KTY marker within 10 lines, so each case
# holds the marker or the member next to the one under test. Accepted for Python: U+200D, U+0301, U+203F (non-word).
# Refused: U+00B2 (a digit, a word character for Python), U+00E9 (a letter), ASCII 'x'.
VALUE = "Q2x7Lp0ZkW9rTb3Vn6Yc8S"
NEIGHBOURS = {
    "U+200D": "\u200d",
    "U+0301": "\u0301",
    "U+203F": "\u203f",
    "U+00B2": "\u00b2",
    "U+00E9": "\u00e9",
    "ASCII x": "x",
    "U+1D7CE": "\U0001d7ce",  # a four-byte character that is a number for both engines
}
ACCEPTED = {"U+200D", "U+0301", "U+203F"}


def _boundary_text(position, name):
    # Returns the text and the JWK lines that must be reported (empty when the boundary refuses the match).
    neighbour = NEIGHBOURS[name]
    accepted = name in ACCEPTED
    if position == "before d":
        # The member sits on line 2 after a plain marker line.
        return "kty: RSA\n" + neighbour + "d: " + VALUE + "\n", [2] if accepted else []
    marker = neighbour + "kty: RSA" if position == "before kty" else "kty: RSA" + neighbour
    # The member is on line 1 and the marker on line 2; the marker decides whether the member is kept.
    return "d: " + VALUE + "\n" + marker + "\n", [1] if accepted else []


@pytest.mark.parametrize("native", ["off", "on"])
@pytest.mark.parametrize("position", ["before d", "before kty", "after RSA"])
@pytest.mark.parametrize("neighbour", list(NEIGHBOURS))
def test_python_word_boundary_next_to_a_neighbour(monkeypatch, native, position, neighbour):
    if native == "off":
        monkeypatch.setattr(detector, "_native", None)
    else:
        _native_or_skip(monkeypatch)
    text, expected = _boundary_text(position, neighbour)
    assert _jwk_lines(detector._collect_text_findings(text)) == expected


def test_known_difference_d3_text_split_on_formfeed(monkeypatch):
    # known difference D3 of the rule-port deviations record: the Rust text API splits on \n only
    # Python's splitlines also breaks at \x0c, so the member after 'f\x0c' is Python line 11, ten lines after the
    # marker on line 1. Python keeps it. The Rust text loop splits on \n only and counts that member as line 10.
    monkeypatch.setattr(detector, "_native", None)
    text = "kty: RSA\n" + "filler line\n" * 8 + "f\x0cd: " + VALUE + "\n"
    assert _jwk_lines(detector._collect_text_findings(text)) == [11]
    # One filler line more: the member is 11 lines after the marker for Python (dropped) and 10 for the Rust text API
    # (kept). This is the case where the two text paths give different findings, not only different line numbers.
    wider = "kty: RSA\n" + "filler line\n" * 9 + "f\x0cd: " + VALUE + "\n"
    assert _jwk_lines(detector._collect_text_findings(wider)) == []
    backend = RustScannerBackend.discover()
    if backend is None:
        pytest.skip("Rust scanner binary not found (set HARPO_RUST_SCANNER); the Rust text API is not run")
    assert _jwk_lines(backend.scan_text(text)) == [10]
    assert _jwk_lines(backend.scan_text(wider)) == [11]


# Port of the Rust resolver unit tests in core/src/ported_rules.rs (resolve_pairs).
class _Stub:
    def __init__(self, type_, line):
        self.type = type_
        self.line = line


def _kinds(findings):
    return [(finding.type, finding.line) for finding in findings]


def test_resolver_keeps_a_member_at_distance_ten_both_ways_and_drops_it_at_eleven():
    findings = [_Stub("JWK_KTY", 50), _Stub("JWK", 40), _Stub("JWK", 60), _Stub("JWK", 39), _Stub("JWK", 61)]
    assert _kinds(ported_rules.resolve_pairs(findings)) == [("JWK", 40), ("JWK", 60)]


def test_resolver_drops_markers_and_keeps_members_within_ten_lines_of_a_marker_in_order():
    findings = [
        _Stub("JWK_KTY", 10), _Stub("JWK", 1), _Stub("JWK", 0), _Stub("AKIA", 3), _Stub("JWK", 20),
        _Stub("JWK", 21), _Stub("JWK", 22), _Stub("JWK_KTY", 30), _Stub("JWK", 19),
    ]
    assert _kinds(ported_rules.resolve_pairs(findings)) == [
        ("JWK", 1), ("JWK", 0), ("AKIA", 3), ("JWK", 20), ("JWK", 21), ("JWK", 22), ("JWK", 19),
    ]


def test_resolver_leaves_other_types_untouched_and_drops_a_member_with_no_marker():
    findings = [_Stub("AKIA", 5), _Stub("JWK", 5), _Stub("GITHUB_TOKEN", 6)]
    assert _kinds(ported_rules.resolve_pairs(findings)) == [("AKIA", 5), ("GITHUB_TOKEN", 6)]


def test_resolver_returns_a_list_without_paired_types_as_the_same_object():
    findings = [_Stub("AKIA", 5), _Stub("AKIA", 1)]
    assert ported_rules.resolve_pairs(findings) is findings


# Check B (a): the member's offsets and comment flag do not depend on the lines around it.
def _member_facts(finding):
    return (finding.token, finding.token_start, finding.token_end, finding.in_comment)


@pytest.mark.parametrize("member_line", ["d: " + VALUE, "# d: " + VALUE])
def test_check_b_member_offsets_and_comment_flag_do_not_depend_on_surrounding_lines(monkeypatch, member_line):
    monkeypatch.setattr(detector, "_native", None)
    alone = detector._collect_text_findings("kty: RSA\n" + member_line + "\n")
    surrounded = detector._collect_text_findings("filler line\nkty: RSA\n" + member_line + "\nfiller line\n")
    (a,) = [finding for finding in alone if finding.type == "JWK"]
    (b,) = [finding for finding in surrounded if finding.type == "JWK"]
    assert (a.line, b.line) == (2, 3)
    assert _member_facts(a) == _member_facts(b)


# Check B (b): the first five synthetic sample texts of SHARED_TABLE in test_ported_rules.py (no JWK content).
SAMPLE_TEXTS = [
    "synthetic-0001",
    "    token = synthetic-0001",
    "# synthetic-0001 note",
    "\t// synthetic-0001",
    "é synthetic-0001",
]


@pytest.mark.parametrize("text", SAMPLE_TEXTS)
def test_check_b_the_resolver_changes_no_sample_text_without_jwk_content(monkeypatch, text):
    monkeypatch.setattr(detector, "_native", None)
    per_line = [finding for number, line in enumerate(text.splitlines(), start=1)
                for finding in detector._scan_line(line, number, file=None)]
    assert detector._collect_text_findings(text) == per_line
