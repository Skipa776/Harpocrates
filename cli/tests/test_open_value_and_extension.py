"""REL-11: an unterminated quoted password value is hidden to the end of the text, and the read path gives the line
scanner the file's extension. Every value here is invented or generated; no real secret is used.
"""
from __future__ import annotations

import functools
from pathlib import Path

import pytest
from gate_canaries import known_format

from Harpocrates import hooks, read
from Harpocrates.core.detector import _collect_text_findings
from Harpocrates.core.passwords import UnterminatedPassword
from Harpocrates.gate.finder import Finder, strict_findings
from Harpocrates.ml import text_plan
from Harpocrates.ml.text_verifier import SAFE, RowResult
from Harpocrates.read import Redactor

ORIGINAL = read.file_chunks
OPEN = "zq9Alpha1"
LATER = ["beta-marker-line", "gamma-marker-line"]
FILLER = "lorem ipsum dolor sit amet"
ENV_VALUE = "hunter2-not-a-real-one"


@pytest.fixture(autouse=True)
def _text_model_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HARPO_TEXT_MODEL", raising=False)
    monkeypatch.delenv("HARPOCRATES_TEXT_MODEL", raising=False)


@pytest.fixture
def small_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Treat files over 4096 bytes as large, and make chunks about 128 KiB."""
    monkeypatch.setattr(read, "MAX_BYTES", 4096)
    monkeypatch.setattr(read, "file_chunks", functools.partial(ORIGINAL, memory_cap=1))


# (a) the redaction keeps the line count, hides the value and every later line.
OPEN_CASES = {
    "trailing_newline": 'keep one\npassword="zq9Alpha1\n' + "\n".join(LATER) + "\n",
    "no_trailing_newline": 'keep one\npassword="zq9Alpha1\n' + "\n".join(LATER),
    "open_on_last_line": 'keep one\npassword="zq9Alpha1',
    "earlier_terminated_on_same_line": 'DB_PASSWORD=Qw8Earlier1 and password="zq9Alpha1\n' + "\n".join(LATER),
}


@pytest.mark.parametrize("name", sorted(OPEN_CASES))
def test_open_value_hides_to_end_and_keeps_lines(name: str) -> None:
    text = OPEN_CASES[name]
    redacted = Redactor().redact(text)
    assert len(redacted.splitlines()) == len(text.splitlines())
    original_lines = text.splitlines()
    redacted_lines = redacted.splitlines()
    open_line = next(i for i, line in enumerate(original_lines) if 'password="' in line)
    assert redacted_lines[:open_line] == original_lines[:open_line]
    assert "<<HARPO:password:" in redacted_lines[open_line]
    assert redacted_lines[open_line].startswith("<<HARPO:password:")  # the line is hidden from its first column
    for marker in (OPEN, *LATER):
        assert marker not in redacted
    if name == "earlier_terminated_on_same_line":
        assert "Qw8Earlier1" not in redacted


# (b) a rule secret on a later line is hidden too, and nothing crashes on the overlap.
def test_later_rule_secret_is_hidden_with_open_value() -> None:
    token = known_format(5)["github_token"]
    text = f'password="zq9Alpha1\nGITHUB_TOKEN={token}\n'
    redacted = Redactor().redact(text)
    assert token not in redacted and OPEN not in redacted
    assert len(redacted.splitlines()) == len(text.splitlines())


# (c) with the text model on, the open-value finding comes back and the planner does not block it.
class _FakeVerifier:
    def score(self, lines, rows, path, deadline=None):
        return [RowResult(SAFE, 0.0) for _ in rows]


def test_open_value_with_text_model_on_does_not_raise_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(text_plan, "verifier", lambda: _FakeVerifier())
    monkeypatch.setenv("HARPO_TEXT_MODEL", "1")
    text = 'keep one\npassword="zq9Alpha1\n' + "\n".join(LATER) + "\n"
    found = Redactor()._findings(text)
    opened = [f for f in found if f.type == "PASSWORD_ASSIGNMENT" and f.token and OPEN in f.token]
    assert len(opened) == 1
    assert opened[0].token.startswith("password=") and opened[0].token.endswith(LATER[-1])
    redacted = Redactor().redact(text)  # and with the model on the tail is hidden, not only found
    assert OPEN not in redacted and not any(marker in redacted for marker in LATER)
    assert redacted.splitlines()[0] == "keep one" and len(redacted.splitlines()) == len(text.splitlines())


# (d) the gate: its finder replaces the open value's tail, and no later line survives.
def test_gate_replaces_open_value_tail() -> None:
    text = 'keep one\npassword="zq9Alpha1\n' + "\n".join(LATER) + "\n"
    out = Finder().redact(text, "R")
    assert OPEN not in out
    for marker in LATER:
        assert marker not in out


# (e) the hook reports a type for the open value (so the read is refused) and does not raise.
def test_hook_reports_type_for_open_value() -> None:
    text = 'keep one\npassword="zq9Alpha1\n' + "\n".join(LATER) + "\n"
    types = hooks._found(Redactor(), text)
    assert types and "password" in types


# (f) a file over the limit with an open value at its end is still refused.
def test_large_file_with_open_value_is_refused(tmp_path: Path, small_chunks: None) -> None:
    path = tmp_path / "big.txt"
    lines = [f"{FILLER} {i:06d}" for i in range(6000)]
    path.write_text("\n".join(lines) + '\npassword="zq9Alpha1\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Unterminated quoted password assignment"):
        Redactor().large_values(path)


# (g) the default policy still refuses an open value; the over-limit value raises in every mode.
def test_default_policy_still_raises_for_open_value() -> None:
    with pytest.raises(UnterminatedPassword):
        _collect_text_findings('password="zq9Alpha1\nlater', password_policy=True)


@pytest.mark.parametrize("kwargs", [
    {}, {"open_value_to_end": True}, {"file": "x/.env"}, {"open_value_to_end": True, "file": "x/.env"},
])
def test_oversized_value_raises_in_every_mode(kwargs: dict) -> None:
    text = 'password="' + "A" * 1100 + '"'
    with pytest.raises(ValueError, match="exceeds protection policy limit"):
        _collect_text_findings(text, password_policy=True, **kwargs)


# Part 2: the extension reaches the line scanner; findings still carry file=None.
DOTENV = f"SOMETHING_TOKEN={ENV_VALUE}\n"


def test_env_rule_fires_only_with_the_file_extension() -> None:
    with_file = _collect_text_findings(DOTENV, file="x/.env")
    env = [f for f in with_file if f.type == "ENV_ASSIGNMENT"]
    assert env and all(f.file is None for f in env)
    assert not [f for f in _collect_text_findings(DOTENV) if f.type == "ENV_ASSIGNMENT"]


def test_redact_with_real_path_hides_env_value() -> None:
    assert ENV_VALUE not in Redactor().redact(DOTENV, "x/.env", file="/tmp/x/.env")


def test_redact_without_the_real_path_does_not_fail() -> None:
    """A caller without the real path (the gate) gets the plain scan: no error, the same number of lines. Whether the
    dotenv rule's value is hidden there is not promised; with the real path it is (the test above)."""
    redacted = Redactor().redact(DOTENV, "x/.env")
    assert len(redacted.splitlines()) == len(DOTENV.splitlines())


def test_hook_found_with_real_path_reports_a_type() -> None:
    types = hooks._found(Redactor(), DOTENV, "x/.env", "/tmp/x/.env")
    assert types


@pytest.mark.parametrize("tail", ['password="', "password='", 'password="ab'])
def test_short_open_value_hides_its_line_and_leaves_other_quotes_alone(tail: str) -> None:
    """The token is the whole line, so a lone quote is never a value that would be replaced everywhere, and a short
    open value is still a finding (the hook refuses, as it did when this raised)."""
    text = 'a = "one"\nb = \'two\'\n' + tail
    found = [f for f in _collect_text_findings(text, password_policy=True, open_value_to_end=True)
             if f.type == "PASSWORD_ASSIGNMENT"]
    assert [f.token for f in found] == [tail]
    redacted = Redactor().redact(text).splitlines()
    assert redacted[:2] == ['a = "one"', "b = 'two'"] and redacted[2].startswith("<<HARPO:password:")
    assert hooks._found(Redactor(), text)


def test_a_long_finding_running_into_the_open_value_leaves_no_tail() -> None:
    """Review finding: a longer value that starts before the open value was replaced first and the tail survived."""
    token = known_format(5)["github_token"]
    for text in (f'x={token}password="ab cd', f'x={token}password="ab cd\n{LATER[0]}\n'):
        redacted = Redactor().redact(text)
        assert token not in redacted and "ab cd" not in redacted and LATER[0] not in redacted
        out = Finder().redact(text, "R")
        assert token not in out and "ab cd" not in out and LATER[0] not in out


def test_crlf_text_keeps_its_line_count_and_hides_the_tail() -> None:
    text = 'keep one\r\npassword="zq9Alpha1\r\n' + "\r\n".join(LATER) + "\r\n"
    redacted = Redactor().redact(text)
    assert len(redacted.splitlines()) == len(text.splitlines())
    assert OPEN not in redacted and not any(marker in redacted for marker in LATER)


def test_key_block_across_the_open_line_is_refused() -> None:
    """A private-key block that runs across the open line would be replaced separately: the text is refused, as before."""
    body = "\n".join("QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo" for _ in range(3))
    text = ("-----BEGIN RSA PRIVATE KEY-----\n" + body + '\npassword="zq9Alpha1\n' + body
            + "\n-----END RSA PRIVATE KEY-----\nafter the block\n")
    with pytest.raises(UnterminatedPassword):
        Redactor().redact(text)
    with pytest.raises(UnterminatedPassword):
        Finder().redact(text, "R")
    with pytest.raises(UnterminatedPassword):
        hooks._found(Redactor(), text)


def test_open_line_text_that_also_occurs_earlier_is_refused() -> None:
    """Review finding: replacement takes the leftmost match, so a token that also starts earlier (here after a digit,
    where the policy does not see an assignment) would leave the real tail. Such a text is refused, as before."""
    text = '1password="abc\npassword="abc\npassword="abc'
    with pytest.raises(UnterminatedPassword):
        Redactor().redact(text)
    with pytest.raises(UnterminatedPassword):
        Finder().redact(text, "R")


MARKUP = '<settings>\n  <password>zq9Alpha1Beta2Gamma3Delta4Eps5</password>\n  <key>Zx81Qw92Er73Ty64Ui55Op46As37Df28</key>\n</settings>\n'


@pytest.mark.parametrize("name", ["pom.xml", "page.html", "style.css", "icon.svg", "notes.txt", "app.py"])
def test_a_path_never_removes_candidates(name: str) -> None:
    """Review finding: with the path given, markup files took the scanner's low-noise shortcut and lost candidates.
    Only a high-risk extension is passed on; every other file is scanned as a text without a path."""
    def key(found):
        return sorted((f.type, f.line, f.token) for f in found)
    with_path = _collect_text_findings(MARKUP, password_policy=True, file=f"conf/{name}")
    without = _collect_text_findings(MARKUP, password_policy=True)
    assert key(with_path) == key(without) and without  # the same findings, and there are some
    redactor = Redactor()  # one instance: placeholders are keyed per instance
    redacted = redactor.redact(MARKUP, f"conf/{name}", file=f"/tmp/conf/{name}")
    assert redacted == redactor.redact(MARKUP, f"conf/{name}") and redacted != MARKUP


HIGH_RISK_TEXT = ('SOMETHING_TOKEN=hunter2-not-a-real-one\n'
                  'password="https://example.invalid/' + "path-segment-" * 9 + 'zq9Alpha1Beta2Gamma3 and more words"\n'
                  + MARKUP)


@pytest.mark.parametrize("name", [".env", "prod.env", "server.pem", "id.key", "app.secret", "aws.credentials"])
def test_a_high_risk_path_only_adds_findings(name: str) -> None:
    """With a high-risk extension more rules fire, and nothing the plain scan proposes is lost (review finding: the
    extension also changes URL handling, which could drop a candidate on a long quoted value)."""
    with_path = {(f.line, f.token) for f in _collect_text_findings(HIGH_RISK_TEXT, file=f"conf/{name}")}
    without = {(f.line, f.token) for f in _collect_text_findings(HIGH_RISK_TEXT)}
    assert without <= with_path and without
    assert all(f.file is None for f in _collect_text_findings(HIGH_RISK_TEXT, file=f"conf/{name}"))
