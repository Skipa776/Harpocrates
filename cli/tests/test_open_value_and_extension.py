"""The read path gives the line scanner the file's extension. Every value here is invented or generated; no real secret is
used.
"""
from __future__ import annotations

import pytest

from Harpocrates import hooks
from Harpocrates.core.detector import _collect_text_findings
from Harpocrates.read import Redactor

ENV_VALUE = "hunter2-not-a-real-one"


@pytest.fixture(autouse=True)
def _text_model_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HARPO_TEXT_MODEL", raising=False)
    monkeypatch.delenv("HARPOCRATES_TEXT_MODEL", raising=False)


# The extension reaches the line scanner; findings still carry file=None.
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
