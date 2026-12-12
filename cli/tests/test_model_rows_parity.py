"""The Rust model-row rules (harpo_native) give the same answer as the Python reference on synthetic lines."""

import importlib
import itertools
import random
import sys
import time
from pathlib import Path

import pytest

from Harpocrates import envvars
from Harpocrates.ml import model_rows as ref

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def native():
    try:
        return importlib.import_module("harpo_native")
    except ImportError:
        if envvars.getenv("REQUIRE_NATIVE") == "1":
            pytest.fail("HARPO_REQUIRE_NATIVE=1 (or HARPOCRATES_REQUIRE_NATIVE=1) but harpo_native is not installed")
        pytest.skip("harpo_native is not installed (pip install ./core)")


def _canary_lines(out: Path) -> list[tuple[str, str | None]]:
    sys.path.insert(0, str(ROOT))
    try:
        from bench.canary_repo import build
    finally:
        sys.path.remove(str(ROOT))
    build(out, seed=0)
    pairs = []
    for path in sorted(p for p in out.rglob("*") if p.is_file()):
        lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
        pairs += [(line, lines[i - 1] if i else None) for i, line in enumerate(lines)]
    return pairs


def _generated_lines() -> list[str]:
    keys = ["password", "db_pass", "API_KEY", "secretToken", "auth", "cred", "pwd", "x_key", "name", "Key"]
    quotes = ["", '"', "'", "`", '\\"']
    seps = ["=", " = ", ": ", "=>", " := ", "==", ", ", " ", "\t=\t"]
    wrappers = ["", "str(", "os.getenv(", "b", "r", "@"]
    values = ["fake-value-1", "ab", "FAKEFAKEFAKE123", "x y"]
    combos = list(itertools.product(keys, quotes, seps, wrappers, values))
    lines = [f"{q}{k}{q}{s}{w}{q}{v}{q}" for k, q, s, w, v in random.Random(0).sample(combos, 300)]
    lines += [f"cmd {flag} fakepass1" for flag in ("-p", "--password", "--api-key=", "-P", "--user")]
    lines += [f"{word} fakeTokenValue123" for word in ("Basic", "bearer", "NTLM", "Negotiate", "digestx")]
    return lines


# One per input class the brief names; the id says which.
EDGE_CASES = {
    "quoted_key": ('"password": "fake-value-1"', None),
    "json_escaped": ('{\\"api_key\\": \\"fake-value-1\\"}', None),
    "fat_arrow": ("'secret' => 'fake-value-1'", None),
    "walrus": ('token := "fake-value-1"', None),
    "call_wrapper": ('password = str("fake-value-1")', None),
    "prefix_wrapper": ('pwd = r"fake-value-1"', None),
    "cli_long": ("tool --password fakepass1", None),
    "cli_equals": ("tool --api-key=fakekey1", None),
    "cli_short": ("mysql -p fakepass1", None),
    "curl_user": ("curl --user=admin:fakepass https://example.invalid", None),
    "curl_cr": ("curl \r -u admin:fakepass", None),
    "sql": ("CREATE USER x IDENTIFIED BY 'fake-value'", None),
    "pair": ('set("api_token", "fake-value")', None),
    "jwk_kty": ('{"kty": "oct"}', None),
    "jwk_d": ('{"d": "AAAAfakefakefakefake"}', None),
    "nkey": ("SU" + "A" * 56, None),
    "pem_end": ("-----END EC PRIVATE KEY-----", None),
    "pem_body": ("MIIEfakebody", "-----BEGIN OPENSSH PRIVATE KEY-----"),
    "pem_public": ("MIIEfakebody", "-----BEGIN PUBLIC KEY-----"),
    "nonascii_before_keyword": ('éclé_password = "fake-value-1"', None),
    "nonascii_before_scheme": ("ébasic fakeTokenValue123", None),
    "nonascii_after_scheme": ("beareré fakeTokenValue123", None),
    "cyrillic_before_kty": ('кkty: "oct"', None),
    "nonascii_before_nkey": ("ß" + "SU" + "A" * 56, None),
    "nonascii_after_nkey": ("SU" + "A" * 56 + "é", None),
    "nonascii_before_curl": ("écurl -u admin:fakepass", None),
    "superscript_before_scheme": ("\u00b2basic fakeTokenValue123", None),
    "ctrl_1c_assign": ("password\x1c=\x1cfake-value-1", None),
    "ctrl_1d_scheme": ("bearer\x1dfakeTokenValue123", None),
    "ctrl_1e_cli": ("mysql\x1e-p\x1efakepass1", None),
    "ctrl_1f_sql": ("IDENTIFIED\x1fBY 'fake-value'", None),
    "nbsp_assign": ("password\u00a0=\u00a0fake-value-1", None),
    "nel_scheme": ("bearer\x85fakeTokenValue123", None),
    "kelvin_key": ('api_\u212aey = "fake-value-1"', None),
    "kelvin_pair": ('set("\u212aey", "fake-value")', None),
    "long_s_secret": ('\u017fecret = "fake-value-1"', None),
    "long_s_pass": ('pa\u017f\u017f: "fake-value-1"', None),
    "long_s_scheme": ("ba\u017fic fakeTokenValue123", None),
    "truncated": ("é" * 32767 + "€pwd=abc", None),
    "combining_before_scheme": ("\u0301basic fakeTokenValue123", None),
    "combining_after_scheme": ("basic\u0301 fakeTokenValue123", None),
    "combining_inside_keyword": ('pass\u0301word = "fake-value-1"', None),
    "connector_before_scheme": ("\u203fbearer fakeTokenValue123", None),
    "connector_after_curl": ("curl\u203f -u admin:fakepass", None),
    "connector_before_kty": ('\u203fkty: "oct"', None),
    "zwj_before_scheme": ("\u200dbearer fakeTokenValue123", None),
    "zwj_inside_keyword": ('pass\u200dword = "fake-value-1"', None),
    "zwj_after_nkey": ("SU" + "A" * 56 + "\u200d", None),
    "dotted_i_before_scheme": ("\u0130basic fakeTokenValue123", None),
    "dotted_i_inside_scheme": ("bas\u0130c fakeTokenValue123", None),
    "dotted_i_inside_sql": ("\u0130DENTIFIED BY 'fake-value'", None),
    "dotless_i_inside_scheme": ("bas\u0131c fakeTokenValue123", None),
    "dotless_i_inside_api": ('ap\u0131 = "fake-value-1"', None),
    "dotless_i_after_keyword": ('token\u0131 = "fake-value-1"', None),
    "superscript_after_scheme": ("basic\u00b2 fakeTokenValue123", None),
    "superscript_before_nkey": ("\u00b2SU" + "A" * 56, None),
    "half_before_curl": ("\u00bdcurl -u admin:fakepass", None),
    "half_after_nkey": ("SU" + "A" * 56 + "\u00bd", None),
    "nbsp_scheme": ("bearer\u00a0fakeTokenValue123", None),
    "nbsp_cli": ("mysql\u00a0-p\u00a0fakepass1", None),
    "ctrl_1c_pair": ('set("token"\x1c,\x1c"fake-value")', None),
    "ctrl_1d_curl": ("curl\x1d-u\x1dadmin:fakepass", None),
    "ctrl_1e_call": ("password\x1e'fake-value'", None),
    "ctrl_1f_jwk": ('"kty"\x1f:\x1f"oct"', None),
}

# The expected answer for some cases, read off the rules, so both engines being wrong the same way cannot pass.
EXPECTED = {
    # ASCII capitals are lowercased before the folded rules run.
    "uppercase_assign": ('PASSWORD = "fake-value-1"', True),
    "uppercase_scheme": ("Bearer fakeTokenValue123", True),
    "uppercase_cli": ("mysql -P fakepass1", True),
    # Kelvin sign and long s are not folded: no keyword (pass, key, secret, basic) is left on these lines.
    "kelvin_key": ('api_\u212aey = "fake-value-1"', False),
    "kelvin_pair": ('set("\u212aey", "fake-value")', False),
    "long_s_secret": ('\u017fecret = "fake-value-1"', False),
    "long_s_scheme": ("ba\u017fic fakeTokenValue123", False),
    # Dotted and dotless I are not folded to i: no `basic` and no `identified by`.
    "dotted_i_inside_scheme": ("bas\u0130c fakeTokenValue123", False),
    "dotless_i_inside_sql": ("\u0131dentified by 'fake-value'", False),
    # A non-ASCII character is outside [a-z0-9_], so it is a boundary before a scheme and after a seed.
    "superscript_before_scheme": ("\u00b2basic fakeTokenValue123", True),
    "half_after_nkey": ("SU" + "A" * 56 + "\u00bd", True),
    # U+001C-U+001F and NBSP are not separators.
    "ctrl_1c_assign": ("password\x1c=\x1cfake-value-1", False),
    "ctrl_1d_scheme": ("bearer\x1dfakeTokenValue123", False),
    "ctrl_1e_cli": ("mysql\x1e-p\x1efakepass1", False),
    "ctrl_1f_sql": ("IDENTIFIED\x1fBY 'fake-value'", False),
    "nbsp_scheme": ("bearer\u00a0fakeTokenValue123", False),
    # The exact rules keep their case.
    "lowercase_kty": ('{"KTY": "oct"}', False),
}

def test_native_patterns_equal_python(native):
    assert [tuple(p) for p in native.model_row_patterns()] == ref.model_row_patterns()


@pytest.mark.parametrize(("line", "previous"), list(EDGE_CASES.values()), ids=list(EDGE_CASES))
def test_native_model_row_equals_python_on_edge_cases(native, line, previous):
    assert native.model_row(line, previous) == ref.model_row(line, previous)


@pytest.mark.parametrize(("line", "expected"), list(EXPECTED.values()), ids=list(EXPECTED))
def test_both_engines_give_the_expected_answer(native, line, expected):
    assert ref.model_row(line) is expected
    assert native.model_row(line, None) is expected


def test_native_model_row_equals_python_on_synthetic_lines(native, tmp_path):
    pairs = _canary_lines(tmp_path) + [(line, None) for line in _generated_lines()]
    assert len(pairs) > 300
    differing = [i for i, (line, previous) in enumerate(pairs)
                 if native.model_row(line, previous) != ref.model_row(line, previous)]
    assert differing == []  # indexes only: the lines are not printed


@pytest.mark.parametrize("line", [word + filler * ref.LINE_CHARS for word in ("password", "key=", "curl", "-p", "bearer")
                                  for filler in (" ", "\t", "(", "-")]
                         + [fragment * (ref.LINE_CHARS // len(fragment) + 1)
                            for fragment in ('pass"', "key=", '"k":"', "--pass", "curl-", "PASSWORD(", "'token', ")])
def test_python_reference_stays_fast_on_long_runs(line):
    """A hostile line must not stall the Python engine (the first CALL pattern took 3 s on `password` + spaces)."""
    started = time.perf_counter()
    ref.model_row(line, line)
    assert time.perf_counter() - started < 1.0


def test_model_rows_is_the_sorted_union():
    lines = ["plain", "-----BEGIN PRIVATE KEY-----", "MIIEfakebody", "-----END PRIVATE KEY-----", "mysql -p fakepass1"]
    assert ref.model_rows(lines, [2, 1, 5]) == [1, 2, 3, 4, 5]
    assert ref.model_rows(lines, []) == [3, 4, 5]
