"""Regression fixtures are generated passwords, never live credentials."""
import json
from unittest.mock import patch

import pytest

from Harpocrates import hooks
from Harpocrates.core.detector import _collect_text_findings
from Harpocrates.core.passwords import password_findings
from Harpocrates.core.result import EvidenceType
from Harpocrates.gate.finder import Finder
from Harpocrates.ml import text_plan
from Harpocrates.ml.text_verifier import REVIEW, SAFE, SECRET, RowResult
from Harpocrates.private_claude import launch
from Harpocrates.read import Redactor

VALUE = "p4F8!qR2mT7#zW9x"
POLICY_REASON = "explicit password assignment, proposed to the model"
FLAG = RowResult(SECRET, 0.97)
PASS = RowResult(SAFE, 0.0)
# a row the model flags, and rows it could not score: all three hide the line
HIDING = [FLAG, RowResult(REVIEW, None, "files"), RowResult(REVIEW, None, "timeout")]

# name -> (text, a made-up marker that must vanish when the model flags the line)
CASES = {
    "quoted_literal": (f'password = "{VALUE}"', VALUE),
    "shell_assignment": (f"DB_PASSWORD={VALUE}", VALUE),
    "json_member": (f'"password": "{VALUE}"', VALUE),
    "php_arrow": (f"'password' => '{VALUE}'", VALUE),
    "concatenated_quotes": (f"PGPASSWORD='Zq7'\"{VALUE}\"", VALUE),
    "over_1024": ('password="' + "A" * 1100 + '"', "A" * 64),
    "unterminated_quote": (f'password="{VALUE}', VALUE),
}

NON_VALUES = [
    'PASSWORD="$DB_PASSWORD"', 'PASSWORD="${DB_PASSWORD}"',
    'PASSWORD=${DB_PASSWORD}', 'PGPASSWORD=$DB_PASSWORD python3 app.py',
    'password=os.environ["DB_PASSWORD"]', 'password=get_password()',
    'password="<<HARPO:password:1234>>"', 'password="{{vault.password}}"', 'password="{{ name }}"',
    'password=None', 'password=null', 'password=true', 'password=""', 'password_length=16',
    'export PWD=/home/agent/projects', 'Password: Enter your password',
    'DB_PASSWORD=$(cat f) ./app', 'DB_PASSWORD=`cat f` ./app', 'grep "password=" file',
    'password="x"', 'password=ab',
]


class FakeVerifier:
    """Answers every row the same way: the text model is either flagging all rows or passing all of them."""

    def __init__(self, answer):
        self.answer = answer

    def score(self, lines, rows, path, deadline=None):  # the hook hands its deadline to the planner
        self.rows = list(rows)  # the rows of the last call
        return [self.answer for _ in rows]


@pytest.fixture(autouse=True)
def _text_model_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HARPO_TEXT_MODEL", raising=False)
    monkeypatch.delenv("HARPOCRATES_TEXT_MODEL", raising=False)


def _model(monkeypatch: pytest.MonkeyPatch, answer: RowResult) -> FakeVerifier:
    fake = FakeVerifier(answer)
    monkeypatch.setattr(text_plan, "verifier", lambda: fake)
    monkeypatch.setenv("HARPO_TEXT_MODEL", "1")
    return fake


def _policy_candidates(text: str) -> list:
    return [f for f in _collect_text_findings(text, password_policy=True) if f.category_reason == POLICY_REASON]


@pytest.mark.parametrize("name", sorted(CASES))
def test_policy_proposes_each_kind_as_a_candidate_and_raises_nothing(name: str) -> None:
    found = _collect_text_findings(CASES[name][0], password_policy=True)  # a raise would fail the test here
    assert [f for f in found if f.type == "ML_CANDIDATE" and f.evidence == EvidenceType.ML and f.line == 1]
    assert not [f for f in found if f.type == "PASSWORD_ASSIGNMENT" and f.evidence == EvidenceType.REGEX]


@pytest.mark.parametrize("answer", HIDING, ids=["flagged", "review-files", "review-timeout"])
@pytest.mark.parametrize("name", sorted(CASES))
def test_model_flagged_line_is_hidden_on_every_surface(monkeypatch: pytest.MonkeyPatch, name: str, answer: RowResult) -> None:
    text, marker = CASES[name]
    _model(monkeypatch, answer)
    redacted = Redactor().redact(text)
    assert marker not in redacted and "<<HARPO:" in redacted
    assert hooks._found(Redactor(), text)
    gate = Finder().redact(text, "R")
    assert gate is not None and marker not in gate


@pytest.mark.parametrize("name", sorted(CASES))
def test_model_passed_line_is_left_unchanged_on_every_surface(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    text = CASES[name][0]
    _model(monkeypatch, PASS)
    assert Redactor().redact(text) == text
    assert hooks._found(Redactor(), text) == []
    assert Finder().redact(text, "R") is None


def test_a_line_only_the_policy_proposes_is_scored_and_follows_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """No rule and no row pattern matches this line, so without the policy the model would never be asked about it."""
    text = 'a = 1\n"password": "my pass phrase"\nb = 2'
    assert not _collect_text_findings(text)  # no candidate without the policy
    fake = _model(monkeypatch, PASS)
    assert Redactor().redact(text) == text and fake.rows == [1]  # the line was scored, and shown as the model said
    fake = _model(monkeypatch, FLAG)
    redacted = Redactor().redact(text).split("\n")
    assert fake.rows == [1] and "my pass phrase" not in redacted[1] and (redacted[0], redacted[2]) == ("a = 1", "b = 2")
    monkeypatch.setattr("Harpocrates.core.detector.password_findings", lambda *_: [])  # the policy switched off
    fake = _model(monkeypatch, FLAG)
    assert Redactor().redact(text) == text and not getattr(fake, "rows", [])  # then the line is no row at all


@pytest.mark.parametrize("text", NON_VALUES)
def test_references_and_non_values_get_no_policy_candidate(text: str) -> None:
    assert not _policy_candidates(text)


@pytest.mark.parametrize("flagged", [True, False])
def test_unterminated_quote_hides_nothing_after_its_line(monkeypatch: pytest.MonkeyPatch, flagged: bool) -> None:
    """Accepted limit of the demotion: the policy proposes only the line it could not close. Lines after it are never
    hidden by the policy, whatever the model says about the first line."""
    text = 'password="unterminated\nlater line secret'
    _model(monkeypatch, FLAG if flagged else PASS)
    out = Redactor().redact(text)
    assert "later line secret" in out
    if flagged:
        assert "unterminated" not in out
    else:
        assert out == text


def test_policy_does_not_discard_other_secrets_on_same_line(monkeypatch: pytest.MonkeyPatch):
    """The token rule hides its token whatever the policy proposes. The short password is hidden only when the model
    flags its line; with the model off the policy alarms on nothing (the demotion)."""
    value = "ghp_" + "B" * 36
    text = f'password="short"; token="{value}"'
    assert value not in Redactor().redact(text)
    _model(monkeypatch, FLAG)
    redacted = Redactor().redact(text)
    assert "short" not in redacted and value not in redacted


def test_hook_denies_a_flagged_literal_without_echoing_it(monkeypatch: pytest.MonkeyPatch, tmp_path, capsys):
    _model(monkeypatch, FLAG)
    with patch("Harpocrates.gatecheck.refusal", return_value=None):
        code = hooks.decide(json.dumps({"cwd": str(tmp_path), "tool_name": "Bash",
            "tool_input": {"command": f"PGPASSWORD='{VALUE}' python3 -c 'pass'"},
            "permission_mode": "manual"}), ask=True)
    out = capsys.readouterr().out
    assert code == 0 and json.loads(out)["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert VALUE not in out and "named secret reference" in out


def test_private_launcher_keeps_permissions_and_disables_persistence(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _: "/test/claude")
    with patch("subprocess.call", return_value=7) as call:
        assert launch(["-p", "Use safe_read"]) == 7
    argv = call.call_args.args[0]
    assert "--no-session-persistence" in argv
    assert "--dangerously-skip-permissions" not in argv
    settings = json.loads(argv[argv.index("--settings") + 1])
    assert settings["disableAllHooks"] is False and settings["hooks"]["PreToolUse"]
    assert call.call_args.kwargs["env"]["CLAUDE_CODE_SKIP_PROMPT_HISTORY"] == "1"


def test_private_launcher_refuses_replacement_settings():
    with pytest.raises(ValueError, match="supplies --settings"):
        launch(["--settings={}", "-p", "test"])


@pytest.mark.parametrize("assignment,tail", [
    ('DB_PASSWORD=Zq7&vKx2mP9', 'vKx2mP9'),
    ('DB_PASSWORD=Zq7$vKx2mP9', 'vKx2mP9'),
    ('DB_PASSWORD=Zq7\\!vKx2mP9', 'vKx2mP9'),
    ("PGPASSWORD='Zq7'\"vKx2mP9\"", 'vKx2mP9'),
    ("PGPASSWORD='$Zq7vKx2mP9'", 'Zq7vKx2mP9'),
    ('password="<<HARPO:password:1234>>Zq7vKx2mP9"', 'Zq7vKx2mP9'),
    ('password="Zq7=vKx2mP9Qw"', 'Zq7='),
    ('password="Zq7:vKx2mP9Qw"', 'Zq7:'),
    ('DB_PASSWORD=Zq7,vKx2mP9', 'vKx2mP9'),
    ('DB_PASSWORD=ab,cd9Xyz', 'cd9Xyz'),
    ('DB_PASSWORD=Zq7}vKx2mP9', 'vKx2mP9'),
    ('DB_PASSWORD=Zq7]vKx2mP9', 'vKx2mP9'),
])
def test_punctuation_and_concatenation_never_leave_a_password_tail(monkeypatch: pytest.MonkeyPatch, assignment, tail):
    """Once the model flags the proposed line, the whole line is hidden, so no tail survives."""
    _model(monkeypatch, FLAG)
    assert tail not in Redactor().redact(assignment)
    gate = Finder().redact(assignment, "R")
    assert gate is not None and tail not in gate


def test_private_launcher_rejects_permission_bypass():
    with pytest.raises(ValueError, match="permission-bypass"):
        launch(["-p", "test", "--dangerously-skip-permissions"])


@pytest.mark.parametrize("arguments", [
    ["--permission-mode", "bypassPermissions"], ["--permission-mode=bypassPermissions"],
])
def test_private_launcher_rejects_bypass_modes(arguments):
    with pytest.raises(ValueError, match="permission-bypass"):
        launch(arguments)


def test_private_launcher_rejects_bare_mode():
    with pytest.raises(ValueError, match="disable protection hooks"):
        launch(["--bare", "-p", "test"])


def test_private_launcher_can_start_an_interactive_session(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _: "/test/claude")
    with patch("subprocess.call", return_value=0) as call:
        assert launch([]) == 0
    assert "--no-session-persistence" not in call.call_args.args[0]
    assert call.call_args.kwargs["env"]["CLAUDE_CODE_SKIP_PROMPT_HISTORY"] == "1"


def test_short_literals_do_not_rewrite_unrelated_letters():
    assert not password_findings('password="x"; xylophone example', 1, None)
