"""Regression fixtures are generated passwords, never live credentials."""
import json
from unittest.mock import patch

import pytest

from Harpocrates import hooks
from Harpocrates.core.passwords import password_findings
from Harpocrates.gate.finder import strict_findings
from Harpocrates.private_claude import launch
from Harpocrates.read import Redactor


@pytest.mark.parametrize("text", [
    "PGPASSWORD='{value}' python3 -c 'pass'", "DB_PASSWORD={value}",
    'password="{value}"', "MYSQL_PWD='{value}'", '"password": "{value}"',
    'Bash(PGPASSWORD=\'{value}\' python3 *)', "export service_password='{value}'",
    'self.password = "{value}"', 'dbPassword = "{value}"', "'password' => '{value}'",
])
def test_full_password_is_masked_at_both_boundaries(text):
    value = "p4F8!qR2mT7#zW9x"
    text = text.format(value=value)
    findings = strict_findings(text)
    assert any(f.token == value and f.type == "PASSWORD_ASSIGNMENT" for f in findings)
    redacted = Redactor().redact(text)
    assert value not in redacted and "<<HARPO:password:" in redacted
    assert all(part not in redacted for part in (value[:8], value[8:]))


@pytest.mark.parametrize("text", [
    'PASSWORD="$DB_PASSWORD"', 'PASSWORD="${DB_PASSWORD}"',
    'PASSWORD=${DB_PASSWORD}', 'PGPASSWORD=$DB_PASSWORD python3 app.py',
    'password=os.environ["DB_PASSWORD"]', 'password=get_password()',
    'password="<<HARPO:password:1234>>"', 'password="{{vault.password}}"',
    'password=None', 'password=null', 'password=""', 'password_length=16',
    'export PWD=/home/agent/projects', 'Password: Enter your password',
    'DB_PASSWORD=$(cat f) ./app', 'DB_PASSWORD=`cat f` ./app', 'grep "password=" file',
])
def test_references_and_non_values_are_not_literal_passwords(text):
    assert not password_findings(text, 1, None)


def test_policy_does_not_discard_other_secrets_on_same_line():
    value = "ghp_" + "B" * 36
    text = f'password="short"; token="{value}"'
    redacted = Redactor().redact(text)
    assert "short" not in redacted and value not in redacted


def test_hook_denies_literal_without_echoing_it(tmp_path, capsys):
    value = "p4F8!qR2mT7#zW9x"
    with patch("Harpocrates.gatecheck.refusal", return_value=None):
        code = hooks.decide(json.dumps({"cwd": str(tmp_path), "tool_name": "Bash",
            "tool_input": {"command": f"PGPASSWORD='{value}' python3 -c 'pass'"},
            "permission_mode": "manual"}), ask=True)
    out = capsys.readouterr().out
    assert code == 0 and json.loads(out)["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert value not in out and "named secret reference" in out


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
def test_punctuation_and_concatenation_never_leave_a_password_tail(assignment, tail):
    assert tail not in Redactor().redact(assignment)
    assert any(tail in (f.token or '') for f in strict_findings(assignment))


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


def test_oversized_value_fails_closed():
    with pytest.raises(ValueError):
        strict_findings('password="' + 'A' * 1100 + '"')


def test_unterminated_value_runs_to_end_of_text():
    text = 'password="unterminated\nlater line secret'
    findings = [f for f in strict_findings(text) if f.type == "PASSWORD_ASSIGNMENT"]
    assert len(findings) == 1
    assert findings[0].token == text  # the open token runs from the first column of its line to the end


def test_short_literals_do_not_rewrite_unrelated_letters():
    assert not password_findings('password="x"; xylophone example', 1, None)
