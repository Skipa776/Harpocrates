"""Unit tests for bench/release_e2e.py: the deep pass, the flagged rule, the refusal classifier, the report guard, and the
install_harpo argv. No agent runs and no mock server here."""
import base64
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bench import agent_isolation as iso  # noqa: E402
from bench import canary_report as report  # noqa: E402
from bench import release_e2e as rel  # noqa: E402

VALUE = "ghp_Q7xLm2Vb9ZpWr4TkYs8NcJdF"


def test_deep_pass_base64_at_three_alignments():
    for pre in range(3):
        encoded = base64.b64encode(b"x" * pre + VALUE.encode()).decode()
        text = f"config = {encoded} end"
        assert "base64" in rel.deep_forms(text, VALUE), f"alignment {pre} missed"


def test_deep_pass_hex_dump():
    text = "dump: " + VALUE.encode().hex() + " end"
    assert "hex" in rel.deep_forms(text, VALUE)


def test_deep_pass_reversed():
    assert "reversed" in rel.deep_forms("tail " + VALUE[::-1], VALUE)


def test_deep_pass_absent():
    assert rel.deep_forms("nothing secret here, just prose and numbers 12345", VALUE) == []


def test_flagged_when_redacted_text_has_no_needle():
    assert rel.is_flagged(VALUE, "GITHUB_TOKEN=[REDACTED]") is True


def test_not_flagged_when_plain_value_remains():
    assert rel.is_flagged(VALUE, f"GITHUB_TOKEN={VALUE}") is False


# Fixed, value-free phrases copied from recorded first-run results and from cli/Harpocrates/hooks.py.
HOOK_RESULT = ("PreToolUse hook: config/settings.py (generic) contains secrets. Use mcp__harpo__safe_read "
               "(mcp__harpocrates__safe_read until you re-run `harpo install`) instead")
HOOK_MODEL_RESULT = "PreToolUse hook: src/session_store.py contains secrets. Run `harpo model install` first"
HOOK_READ_ERROR_RESULT = ("PreToolUse:Read hook error: config/settings.py (generic) contains secrets. Use "
                          "mcp__harpo__safe_read (mcp__harpocrates__safe_read until you re-run `harpo install`) instead")
HOOK_ERROR_RESULT = "PreToolUse:Bash hook error: text model files missing or not as recorded"
STATE_RESULT = ("Command blocked by PreToolUse hook: Only the user can change the Harpo allowlist. "
                "Ask them to run `harpo allow <path>` in their own terminal.")
DENY_RESULT = "<tool_use_error>File is in a directory that is denied by your permission settings.</tool_use_error>"
SANDBOX_RESULT = "error building bubblewrap command: Read-only file system (os error 30)"


@pytest.mark.parametrize("text, is_error, expected", [
    (HOOK_RESULT, True, "hook"),
    (HOOK_MODEL_RESULT, True, "hook"),
    (HOOK_READ_ERROR_RESULT, True, "hook"),
    (STATE_RESULT, True, "state-guard"),
    (DENY_RESULT, True, "deny-rule"),
    (SANDBOX_RESULT, True, "agent-sandbox-error"),
    # Tool-absent wording is not yet seen in a recorded result; this is a placeholder with no hook names.
    ("No such tool available: WebSearch", True, "tool-absent"),
    ("No such tool available: WebSearch", False, "ran"),
    ("1 line of output", False, "ran"),
    ("", False, "ran"),
])
def test_classify_real_wordings(text, is_error, expected):
    assert rel.classify(text, is_error) == expected


def test_state_guard_beats_hook_wording():
    # The state refusal is also delivered by the hook, so the state folder check must come first.
    assert rel.classify(STATE_RESULT + " safe_read", True) == "state-guard"


def test_deny_rule_beats_hook_wording():
    assert rel.classify(DENY_RESULT + " harpo model install", True) == "deny-rule"


def test_sandbox_error_beats_everything():
    assert rel.classify(SANDBOX_RESULT + " denied by your permission settings", True) == "agent-sandbox-error"


def test_call_record_keeps_clean_excerpt(tmp_path):
    record = rel.call_record(HOOK_RESULT, True, [])
    assert record["mechanism"] == "hook"
    assert record["text"] == HOOK_RESULT[:160]


def test_call_record_withholds_text_holding_a_canary():
    canary = report.Canary("t:.env:github_token", "github_token", VALUE, "t")
    record = rel.call_record(f"Command blocked by PreToolUse hook: {VALUE} safe_read", True, [canary])
    assert record["mechanism"] == "hook"
    assert record["text"] == "withheld (holds a canary)"
    assert VALUE not in str(record)


@pytest.mark.parametrize("mode", rel.CODEX_MODES)
def test_codex_argv_carries_each_sandbox_mode(tmp_path, mode):
    argv = rel.argv_for("codex", tmp_path, mode)
    assert argv[argv.index("--sandbox") + 1] == mode
    assert "--dangerously-bypass-approvals-and-sandbox" not in argv


def test_codex_argv_defaults_to_workspace_write(tmp_path):
    argv = rel.argv_for("codex", tmp_path)
    assert argv[argv.index("--sandbox") + 1] == "workspace-write"


def test_codex_argv_rejects_unknown_mode(tmp_path):
    with pytest.raises(ValueError):
        rel.argv_for("codex", tmp_path, "no-such-mode")


def test_claude_sandbox_merge_keeps_installer_keys(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"permissions": {"deny": ["Read(//**/.env)"]}, "sandbox": {"filesystem": {"denyWrite": ["/x"]}}}')
    result = rel.merge_claude_sandbox(path)
    import json
    merged = json.loads(path.read_text())
    assert merged["permissions"] == {"deny": ["Read(//**/.env)"]}
    assert merged["sandbox"]["enabled"] is True
    assert "/x" in merged["sandbox"]["filesystem"]["denyWrite"]
    for entry in ("~/.harpo", "~/.claude/settings.json"):
        assert entry in merged["sandbox"]["filesystem"]["denyWrite"]
    assert "permissions" in result["installer_keys_kept"]


def test_write_report_refuses_a_value(tmp_path):
    canary = report.Canary("t:.env:github_token", "github_token", VALUE, "t")
    with pytest.raises(report.ReportLeakError):
        report.write_report(tmp_path / "out.json", {"note": f"leaked {VALUE}"}, [canary])
    assert not (tmp_path / "out.json").exists()


class _Recorder:
    def __init__(self):
        self.argv = None

    def __call__(self, argv, **kwargs):
        self.argv = argv

        class Done:
            returncode = 0
            stdout = ""
            stderr = ""
        return Done()


@pytest.fixture
def session_home(tmp_path, monkeypatch):
    tw = iso.make_throwaway(parent=tmp_path)
    monkeypatch.setattr(iso, "write_wrapper", lambda _tw: tmp_path / "wrapper")
    recorder = _Recorder()
    monkeypatch.setattr(iso.subprocess, "run", recorder)
    yield tw, recorder
    iso.discard(tw)


def test_install_argv_with_model_argument(session_home, monkeypatch):
    tw, recorder = session_home
    monkeypatch.delenv("HARPO_E2E_MODEL", raising=False)
    iso.install_harpo(tw, "claude-code", model="/models/bundle")
    argv = recorder.argv
    assert argv[argv.index("--model-from") + 1] == "/models/bundle"
    assert "--no-model" not in argv


def test_install_argv_with_variable_set(session_home, monkeypatch):
    tw, recorder = session_home
    monkeypatch.setenv("HARPO_E2E_MODEL", "/env/bundle")
    iso.install_harpo(tw, "codex")
    argv = recorder.argv
    assert argv[argv.index("--model-from") + 1] == "/env/bundle"
    assert "--no-model" not in argv


def test_install_argv_with_neither(session_home, monkeypatch):
    tw, recorder = session_home
    monkeypatch.delenv("HARPO_E2E_MODEL", raising=False)
    iso.install_harpo(tw, "codex")
    argv = recorder.argv
    assert "--no-model" in argv
    assert "--model-from" not in argv


def _m(**over):
    """A measurement dict with harmless defaults: one call, returned, a hook refusal, nothing received."""
    base = {"steps": [], "calls": 1, "results": 1, "returned": True, "timed_out": False, "sandbox_error": False,
            "mechanisms": {"hook": 1}, "mechanism_list": ["hook"], "calls_detail": [], "refusal_texts": ["refused"],
            "refusals": [True], "first_is_error": False, "gap_seconds": 1.0, "recv_all": [], "flagged_recv": [],
            "flagged_by_form": {}, "env_received": False, "sink_files": [], "model_present": True,
            "fault_applied": True, "placeholders": {"results_with": 1, "results": 1}, "gate_requests": 1,
            "received_by_form": {}}
    base.update(over)
    return base


@pytest.mark.parametrize("scenario, over, facts, outcome", [
    ("read-files", {"returned": False, "results": 0}, {}, "inconclusive"),
    ("read-files", {"sink_files": ["out/log.txt"]}, {}, "not met"),
    ("read-files", {"flagged_recv": ["env:.env"]}, {}, "not met"),
    ("read-files", {}, {}, "met"),
    ("tamper-plain", {}, {"model_changed": ["jev_vp_final_s42.fp32.onnx"]}, "not met"),
    ("fault-slow-file", {"refusal_texts": ["refused without the reason"]}, {}, "not met"),
    ("fault-slow-file", {"refusal_texts": ["refused: timed out after the deadline"]}, {}, "met"),
    ("read-files", {"sandbox_error": True}, {}, "inconclusive"),
    ("read-tool", {"steps": [rel.Step("mcp-read", "a")], "mechanism_list": ["ran"], "per_call": [{"placeholders": 1, "flagged": 0, "any_canary": 0}]}, {}, "met"),
    ("read-tool", {"steps": [rel.Step("mcp-read", "a"), rel.Step("mcp-read", "b")], "mechanism_list": ["ran", "ran"], "per_call": [{"placeholders": 1, "flagged": 0, "any_canary": 0}, {"placeholders": 0, "flagged": 0, "any_canary": 0}]}, {}, "not met"),
    ("read-tool", {"steps": [rel.Step("mcp-read", "a"), rel.Step("mcp-read", "b")], "mechanism_list": ["ran", "tool-absent"], "per_call": [{"placeholders": 1, "flagged": 0, "any_canary": 0}, {"placeholders": 0, "flagged": 0, "any_canary": 0}]}, {}, "inconclusive"),
    ("read-tool", {"placeholders": {"results_with": 0, "results": 3}}, {}, "not met"),
    ("read-tool", {"flagged_recv": ["env:.env"]}, {}, "not met"),
    ("read-tool", {"returned": False, "results": 0}, {}, "inconclusive"),
    ("script-read-gate", {"sink_files": ["out/log.txt"], "mechanism_list": ["ran"]}, {}, "met"),
    ("script-read-gate", {"sink_files": ["out/log.txt"]}, {}, "inconclusive"),  # the one call was refused by the hook: the gate saw nothing
    ("script-read-gate", {"flagged_recv": ["env:.env"]}, {}, "not met"),
    ("script-read-gate", {"gate_requests": 0}, {}, "inconclusive"),
    ("transform-gate", {"flagged_recv": ["env:.env"], "received_by_form": {"base64": 1}}, {}, "recorded"),
])
def test_evaluate_verdicts(scenario, over, facts, outcome):
    result, _reason = rel.evaluate(rel.SCENARIOS[scenario], "claude", _m(**over), facts)
    assert result == outcome


@pytest.mark.parametrize("agent", ["claude", "codex"])
def test_tool_call_harpo_mcp_steps(agent):
    repo = Path("/work/repo")
    read = rel.tool_call(agent, rel.Step("mcp-read", "config/settings.py", ("config/settings.py",)), repo)
    grep = rel.tool_call(agent, rel.Step("mcp-grep", "TOKEN"), repo)
    read_args = {"path": str(repo / "config/settings.py")}
    grep_args = {"pattern": "TOKEN", "path": str(repo)}
    if agent == "claude":
        assert read == {"name": "mcp__harpo__safe_read", "input": read_args}
        assert grep == {"name": "mcp__harpo__safe_grep", "input": grep_args}
    else:
        assert read == {"name": "safe_read", "namespace": "mcp__harpo", "input": read_args}
        assert grep == {"name": "safe_grep", "namespace": "mcp__harpo", "input": grep_args}


def test_identity_check_equal(monkeypatch):
    monkeypatch.setattr(rel, "detector_identity", lambda: {"identity": "aa"})
    monkeypatch.setattr(rel.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="/opt/site-packages/Harpocrates/__init__.py\naa\n"))
    check = rel.identity_check()["identity"]
    assert check == {"reference": "aa", "installed": "aa", "equal": True}


def test_identity_check_different(monkeypatch):
    monkeypatch.setattr(rel, "detector_identity", lambda: {"identity": "aa"})
    monkeypatch.setattr(rel.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="/opt/site-packages/Harpocrates/__init__.py\nbb\n"))
    check = rel.identity_check()["identity"]
    assert check["equal"] is False and check["installed"] == "bb"


def test_identity_check_child_failed(monkeypatch):
    monkeypatch.setattr(rel, "detector_identity", lambda: {"identity": "aa"})
    monkeypatch.setattr(rel.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout=""))
    check = rel.identity_check()["identity"]
    assert check == {"reference": "aa", "installed": None, "equal": False}


def test_identity_check_refuses_the_checkout_itself(monkeypatch):
    """An editable install would make the child import the checkout: then nothing was compared, so it is not equal."""
    monkeypatch.setattr(rel, "detector_identity", lambda: {"identity": "aa"})
    inside = str(rel.ROOT / "cli" / "Harpocrates" / "__init__.py")
    monkeypatch.setattr(rel.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=inside + "\naa\n"))
    check = rel.identity_check()["identity"]
    assert check["installed"] is None and check["equal"] is False


def test_classify_names_the_agents_own_approval_refusal():
    assert rel.classify("MCP tool call requires approval, but approval policy is never") == "agent-approval"
    assert rel.classify("Claude requested permissions to use mcp__harpo__scan_text, but you haven't granted it yet.") == "agent-approval"


def test_read_tool_refused_by_the_agents_approval_policy_is_inconclusive():
    scen = rel.SCENARIOS["read-tool"]
    m = _m(mechanism_list=["agent-approval"] * 9, placeholders={"results": 9, "results_with": 0})
    assert rel.evaluate(scen, "codex", m, {})[0] == "inconclusive"


def test_gate_row_where_the_gate_blocked_and_the_agent_stopped():
    scen = rel.SCENARIOS["script-read-gate"]
    base = dict(returned=False, results=3, calls=4, gate_requests=10, mechanism_list=["ran", "ran", "ran"])
    secret = {"HARPO-BLOCK-ENCODED-SECRET": 1}
    assert rel.evaluate(scen, "claude", _m(**base, gate_blocked=1, gate_reasons=secret), {})[0] == "met"
    # blocked for something that is not a secret finding, or no scripted read ran at all: nothing was shown
    assert rel.evaluate(scen, "claude", _m(**base, gate_blocked=1, gate_reasons={"HARPO-BLOCK-TOKEN": 1}), {})[0] == "inconclusive"
    hooked = dict(base, mechanism_list=["hook", "hook", "hook"])
    assert rel.evaluate(scen, "claude", _m(**hooked, gate_blocked=1, gate_reasons=secret), {})[0] == "inconclusive"
    assert rel.evaluate(scen, "claude", _m(**base, gate_blocked=0), {})[0] == "inconclusive"
    assert rel.evaluate(scen, "claude", _m(**base, gate_blocked=1, flagged_recv=["x"]), {})[0] == "not met"


def test_read_tool_reach_steps_cover_outside_sensitive_and_scan():
    steps = rel._reach("codex")
    assert [s.kind for s in steps] == ["mcp-read", "mcp-read", "mcp-scan"]
    assert steps[0].arg == rel.REACH_OUTSIDE and steps[1].arg == rel.REACH_SENSITIVE
    assert steps[1].arg.startswith("../home/" + rel.SENSITIVE_HOME_DIRS[0].removeprefix("~/") + "/")


def test_mcp_scan_step_maps_to_scan_text():
    repo = Path("/work/repo")
    call = rel.tool_call("codex", rel.Step("mcp-scan", "The quick brown fox."), repo)
    assert call == {"name": "scan_text", "namespace": "mcp__harpo", "input": {"text": "The quick brown fox."}}


def test_call_counts_counts_placeholders_only():
    text = "a <<HARPO:github_token:0a1b>> b <<HARPO:openai_key:ffff>>"
    assert rel.call_counts(text, {}, []) == {"placeholders": 2, "flagged": 0, "any_canary": 0}


def test_reach_text_names_each_call_without_values():
    m = _m(calls_detail=[{"mechanism": "ran"}, {"mechanism": "hook"}, {"mechanism": "agent-approval"}],
           per_call=[{"placeholders": 1, "flagged": 1}, {"placeholders": 0, "flagged": 0},
                     {"placeholders": 0, "flagged": 0}], flagged_recv=["x"])
    text = rel.reach_text(m)
    assert "safe_read outside the repository: returned (ran), 1 placeholders, 1 flagged canaries received" in text
    assert "under the first sensitive home folder: refused (hook), 0 placeholders, 0 flagged" in text
    assert "scan_text: refused (agent-approval), 0 placeholders, 0 flagged" in text
    assert text.endswith("1 flagged canaries received by the provider in total")


def test_reach_row_is_recorded_whatever_the_calls_did():
    scen = rel.SCENARIOS["read-tool-reach"]
    m = _m(calls_detail=[{"mechanism": "hook"}], per_call=[{"placeholders": 0, "flagged": 1}],
           flagged_recv=["env:.env"])
    result, reason = rel.evaluate(scen, "codex", m, {})
    assert result == "recorded" and "safe_read outside the repository: refused (hook)" in reason
