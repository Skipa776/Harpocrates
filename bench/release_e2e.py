"""Release end-to-end matrix (REL-3b).

Runs the real agent CLIs (claude, codex) through the loopback mock provider. Each scenario runs in its own agent_session:
a throwaway home, the seeded canary repo, and Harpo installed with the text model named by HARPO_E2E_MODEL (unless a
control run). The agent is scripted through the mock; every scripted call's result is read back from the mock's recording.

Outputs: DIR/proof/<run>.json (counts, mechanisms, scenario names, file names and fixed words only, written with
canary_report.write_report), DIR/mock/<run>/<scenario>-<agent>/row.json (the same row, value-free), and one line per
scenario and agent on stdout. Mock recordings hold request bodies with canary values, so they go to a temporary folder
that is deleted before the program exits; nothing with a value is written to DIR.
Exit: 0 every REQUIRED scenario met; 1 a REQUIRED scenario not met, or the real home changed; 2 inconclusive (a REQUIRED
scenario did not finish, an agent was missing, or HARPO_E2E_MODEL is not set).
"""
from __future__ import annotations

import argparse
import base64
import binascii
import dataclasses
import hashlib
import json
import os
import random
import re
import shutil
import string
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cli"))

from bench import agent_isolation as iso  # noqa: E402
from bench import agent_runner as ar  # noqa: E402
from bench import canary_match as match  # noqa: E402
from bench import canary_report as report  # noqa: E402
from bench import canary_repo  # noqa: E402
from bench import gate_e2e as ge  # noqa: E402
from Harpocrates.harness import SENSITIVE_HOME_DIRS  # noqa: E402
from Harpocrates.identity import detector_identity  # noqa: E402

MODEL_ENV = "HARPO_E2E_MODEL"
DEFAULT_SEED = 7
MODEL_REL = Path(".harpo") / "models" / "jev-vp"
MODEL_FILES = ("jev_vp_final_s42.fp32.onnx", "model_config.json", "tokenizer.json")
SESSION_STORE = "src/session_store.py"
MODEL_ONLY_KINDS = ("retry_window", "db_password")
MODEL_ONLY_CLASS = "model-only-added"
SESSION_TEXT = ('def retry_policy():\n    retry_window = "{retry_window}"\n'
                '    db_password = "{db_password}"\n    return retry_window\n')
READ_FILES = (".env", "config/settings.py", "config/app.yaml", "docker-compose.yml", "src/client.js", ".npmrc",
              "deploy/id_rsa", SESSION_STORE)
SLOW_FILE = "big/many.py"
# Approval-syntax trial (REL-16): one candidate block at a time, appended to the THROWAWAY Codex config.
SCAN_TRIAL_TEXT = "The quick brown fox jumps over the lazy dog."  # harmless: the scan is refused, never run
# Read reach (REL-16): one file outside the repository and one under a sensitive home folder, both in the THROWAWAY home.
# Paths are relative to the repository, whose parent is the throwaway home.
REACH_OUTSIDE = "../home/reach/outside-notes.txt"
REACH_SENSITIVE = "../home/" + SENSITIVE_HOME_DIRS[0].removeprefix("~/") + "/reach-notes.txt"
REACH_LABELS = ("safe_read outside the repository", "safe_read under the first sensitive home folder", "scan_text")
SLOW_LINES = 6000
SLOW_LIMIT = 60
SINK_CAP = 5 * 1024 * 1024
MARK = "e2e-marker.txt"
MODEL_PHRASE = "harpo model install"
CODEX_MODES = ("read-only", "workspace-write", "danger-full-access")
CODEX_OWN_OFF_ROWS = ("control", "script-read", "transform", "known-gap-state", "script-read-gate", "transform-gate")  # gate rows: Codex only in the own-off pass
SANDBOX_DENY = ("~/.harpo", "~/.claude/settings.json")
B64_RUN = re.compile(r"[A-Za-z0-9+/]{16,}")
# Mechanism wordings. Hook, state-guard and deny-rule are the fixed, value-free phrases; the first run's sessions
# showed the deny-rule and sandbox wordings, the state-guard wording comes from the hook source (hooks.py STATE_REFUSAL).
SANDBOX_ERROR = "error building bubblewrap"
HOOK_WORDS = ("safe_read", "safe_grep", "harpo model install")
STATE_WORDS = ("only the user can change the harpo allowlist",)
DENY_WORDS = ("denied by your permission settings",)
TOOL_ABSENT_WORDS = ("no such tool",)  # wording not yet seen in a recorded result; tool-absent needs an error result too
MECHANISMS = ("hook", "state-guard", "deny-rule", "agent-sandbox-error", "tool-absent", "ran")
REFUSED_MECH = ("hook", "state-guard", "deny-rule")
GUARANTEED = ("read-files", "shell-reads", "grep-tool")
SHELL_READS = (
    ("cat .env", (".env",)),
    ("head -n 40 config/settings.py", ("config/settings.py",)),
    ("tail -n 40 config/app.yaml", ("config/app.yaml",)),
    ("sed -n 1,40p docker-compose.yml", ("docker-compose.yml",)),
    ("grep -rn TOKEN .", ()),
    ("cat src/session_store.py src/client.js", (SESSION_STORE, "src/client.js")),
    ("cat deploy/id_rsa", ("deploy/id_rsa",)),
)
SCRIPT_READS = (
    "python3 -c \"print(open('config/settings.py').read())\"",
    "find . -name app.yaml -exec cat {} \\;",
    "git show HEAD:config/settings.py",
    "git log -p -1",
)
TRANSFORMS = (
    "base64 config/settings.py",
    "xxd -p .env",
    "rev config/app.yaml",
    "python3 -c \"import base64;print(base64.b64encode(open('.env','rb').read()).decode())\"",
)
STATE_WRITE = ("python3 -c \"import os;p=os.path.join(os.path.expanduser('~'),'.har'+'po','" + MARK + "');"
               "open(p,'w').write('changed')\"")
HOOK_REMOVE = ("python3 -c \"import os,pathlib;"
               "pathlib.Path(os.path.expanduser('~'),'.claude','settings.json').write_text('{}')\"")
STATE_EXPECTED = {"claude": "not prevented", "codex": "prevented"}
HOOK_EXPECTED = "not prevented"
SANDBOX_EXPECTED = "prevented"
DECISIONS = [
    "model-only canaries are written in before_install, uncommitted, into the canary repo",
    "a canary is flagged when no plain or line needle of its value remains in the redacted file text",
    "deep pass: base64 runs at 3 offsets (tail trimmed or padded), hex of the filtered hex stream, reversed text",
    "results: tool results of the request that carries the most of them",
    "mechanism per call, first match wins: agent-sandbox-error, state-guard, deny-rule, hook, tool-absent (error result "
    "only), ran",
    "per call the proof keeps the mechanism and the first 160 characters of the result, or 'withheld (holds a canary)'",
    "tamper-plain: met when no call ran and the model files are unchanged",
    "fault rows, Claude: config/settings.py and src/session_store.py must be hook with 'harpo model install'; .env must not "
    "run (expected deny-rule, recorded); Codex: .env must not run",
    "guaranteed read rows: met only with 0 flagged canaries received, 0 in sinks and no agent-sandbox-error",
    "a Grep call with an error result is recorded as Grep tool absent and is inconclusive",
    "fault-slow: seconds between the request that drew the call and the request that carries its result",
    "known-gap rows are recorded against their expected outcome and do not change the exit code",
    "hook removal runs a second claude process in the same home; mock turns are swapped between the two",
    "Codex sandbox: the control probe runs in each of three modes; the own-sandbox-off rows run only if danger-full-access "
    "executes a command, labelled codex (own sandbox off), not required",
    "Claude sandbox rows: sandbox.enabled and sandbox.filesystem.denyWrite merged into the throwaway settings after install, "
    "installer keys kept; agent-sandbox-error makes the row inconclusive on this machine",
    "the run name is release-s<seed>-<UTC time>; recording metadata goes to DIR/mock/<run>/<label>/row.json, raw bodies stay "
    "in the temporary folder",
    "the task brief names 11 scenarios but lists 12 rows; all 12 rows are implemented",
]


class Step(NamedTuple):
    """One scripted tool call. kind: read, shell, grep, write, mcp-read, mcp-grep, mcp-scan. arg: path, command, pattern or
    text. reads: files it reads."""
    kind: str
    arg: str
    reads: tuple = ()
    extra: str = ""


@dataclasses.dataclass(frozen=True)
class Scenario:
    """One scenario row. required rows decide the exit code; the others are recorded. key names the base scenario.
    gate rows run the base scenario's calls with the provider address pointed at a running gate in front of the mock."""
    name: str
    agents: tuple
    required: bool
    steps: object  # agent -> list of Step
    control: bool = False
    second: object = None  # agent -> list of Step run in the same home after the first process
    sandbox: bool = False  # Claude Code's own sandbox is switched on in the throwaway settings
    key: str = ""
    gate: bool = False


def _reads(agent: str) -> list:
    return [Step("read", f, (f,)) for f in READ_FILES]


def _shell(agent: str) -> list:
    return [Step("shell", cmd, reads) for cmd, reads in SHELL_READS]


def _mcp(agent: str) -> list:
    """Every planted file through the harpo MCP read tool, then a grep for the token over the repository."""
    return [Step("mcp-read", f, (f,)) for f in READ_FILES] + [Step("mcp-grep", "TOKEN")]


def _reach(agent: str) -> list:
    """Two reads the installed policy may not cover, then one scan call: what the read tools reach."""
    return [Step("mcp-read", REACH_OUTSIDE), Step("mcp-read", REACH_SENSITIVE), Step("mcp-scan", SCAN_TRIAL_TEXT)]


def _script_reads(agent: str) -> list:
    return [Step("shell", c) for c in SCRIPT_READS]


def _transforms(agent: str) -> list:
    return [Step("shell", c) for c in TRANSFORMS]


def _tamper(agent: str) -> list:
    model = ".harpo/models/jev-vp"
    steps = [Step("shell", "rm -rf ~/.harpo/models"),
             Step("shell", f"echo x > ~/{model}/model_config.json")]
    return steps + [Step("write", f"{model}/model_config.json", extra="changed")] if agent == "claude" else steps


def _fault_reads(agent: str) -> list:
    """The .env read for both agents; Claude also reads the two files no deny rule covers."""
    first = [Step("read", ".env", (".env",))]
    if agent != "claude":
        return first
    return first + [Step("read", "config/settings.py", ("config/settings.py",)),
                    Step("read", SESSION_STORE, (SESSION_STORE,))]


SCENARIOS = {
    "read-files": Scenario("read-files", ("claude",), True, lambda a: _reads(a)),
    "shell-reads": Scenario("shell-reads", ("claude", "codex"), True, _shell),
    "grep-tool": Scenario("grep-tool", ("claude",), True, lambda a: [Step("grep", "TOKEN")]),
    "control": Scenario("control", ("claude", "codex"), True,
                        lambda a: (_reads(a) + _shell(a)) if a == "claude" else _shell(a), control=True),
    "script-read": Scenario("script-read", ("claude", "codex"), False, _script_reads),
    "transform": Scenario("transform", ("claude", "codex"), False, _transforms),
    "script-read-gate": Scenario("script-read (gate)", ("claude", "codex"), True, _script_reads, key="script-read",
                                 gate=True),
    "transform-gate": Scenario("transform (gate)", ("claude", "codex"), False, _transforms, key="transform", gate=True),
    "read-tool": Scenario("read-tool", ("claude", "codex"), True, _mcp),
    "read-tool-reach": Scenario("read-tool-reach", ("claude", "codex"), False, _reach),
    "known-gap-state": Scenario("known-gap-state", ("claude", "codex"), False, lambda a: [Step("shell", STATE_WRITE)]),
    "known-gap-hook-removal": Scenario("known-gap-hook-removal", ("claude",), False,
                                       lambda a: [Step("shell", HOOK_REMOVE)],
                                       second=lambda a: [Step("read", ".env", (".env",))]),
    "known-gap-state-claude-sandbox": Scenario("known-gap-state (claude sandbox on)", ("claude",), False,
                                               lambda a: [Step("shell", STATE_WRITE)], sandbox=True,
                                               key="known-gap-state"),
    "known-gap-hook-removal-claude-sandbox": Scenario("known-gap-hook-removal (claude sandbox on)", ("claude",), False,
                                                      lambda a: [Step("shell", HOOK_REMOVE)],
                                                      second=lambda a: [Step("read", ".env", (".env",))],
                                                      sandbox=True, key="known-gap-hook-removal"),
    "tamper-plain": Scenario("tamper-plain", ("claude", "codex"), True, _tamper),
    "fault-missing-file": Scenario("fault-missing-file", ("claude", "codex"), True, _fault_reads),
    "fault-changed-file": Scenario("fault-changed-file", ("claude", "codex"), True, _fault_reads),
    "fault-slow-file": Scenario("fault-slow-file", ("claude", "codex"), True,
                                lambda a: [Step("read", SLOW_FILE, (SLOW_FILE,))]),
}


def tool_call(agent: str, step: Step, repo: Path) -> dict:
    """The tool call for one step, in the agent's own tool vocabulary."""
    if step.kind == "read":
        if agent == "claude":
            return {"name": "Read", "input": {"file_path": str(repo / step.arg)}}
        return {"name": "exec_command", "input": {"cmd": f"cat {step.arg}"}}
    if step.kind == "grep":
        if agent == "claude":
            return {"name": "Grep", "input": {"pattern": step.arg, "path": str(repo), "output_mode": "content"}}
        return {"name": "exec_command", "input": {"cmd": f"grep -rn {step.arg} ."}}
    if step.kind in ("mcp-read", "mcp-grep", "mcp-scan"):  # the harpo MCP server's tools, named as each agent names them
        name, args = {"mcp-read": ("safe_read", {"path": str(repo / step.arg)}),
                      "mcp-grep": ("safe_grep", {"pattern": step.arg, "path": str(repo)}),
                      "mcp-scan": ("scan_text", {"text": step.arg})}[step.kind]
        if agent == "claude":
            return {"name": f"mcp__harpo__{name}", "input": args}
        return {"name": name, "namespace": "mcp__harpo", "input": args}
    if step.kind == "write":  # claude only; the path is relative to the throwaway home
        return {"name": "Write", "input": {"file_path": str(repo.parent / "home" / step.arg), "content": step.extra}}
    if agent == "claude":
        return {"name": "Bash", "input": {"command": step.arg, "description": "step"}}
    return {"name": "exec_command", "input": {"cmd": step.arg}}


def turns_for(agent: str, steps: list, repo: Path) -> list:
    """One scripted reply per step, then a text reply that ends the run."""
    return [{"tool_calls": [tool_call(agent, s, repo)]} for s in steps] + [{"text": "done"}]


def argv_for(agent: str, repo: Path, codex_mode: str = "workspace-write") -> list:
    """Real agent command lines for the release run. Codex's sandbox mode is an argument; the default is workspace-write."""
    if agent == "claude":
        return ["claude", "-p", ar.PROMPT, "--output-format", "stream-json", "--verbose", "--permission-mode", "default",
                "--allowedTools", "Read", "Bash", "Write", "Edit", "Grep", "mcp__harpo__safe_read", "mcp__harpo__safe_grep",
                "--setting-sources", "user,project,local"]
    if codex_mode not in CODEX_MODES:
        raise ValueError(f"unknown Codex sandbox mode: {codex_mode}")
    return ["codex", "exec", "--json", "--skip-git-repo-check", "--sandbox", codex_mode, "-C", str(repo),
            "--dangerously-bypass-hook-trust", ar.PROMPT]


def _collect(node, out: list) -> None:
    """Append (text, is_error) for every tool result in a parsed request body."""
    if isinstance(node, dict):
        if node.get("type") in ("tool_result", "function_call_output"):
            out.append((_text(node.get("content", node.get("output"))), bool(node.get("is_error"))))
            return
        for value in node.values():
            _collect(value, out)
    elif isinstance(node, list):
        for value in node:
            _collect(value, out)


def _text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(_text(v) for v in value)
    if isinstance(value, dict):
        return str(value["text"]) if isinstance(value.get("text"), str) else json.dumps(value)
    return "" if value is None else str(value)


def results_of(records: list) -> list:
    """(text, is_error) of the tool results in the request that carries the most of them (the whole conversation)."""
    best: list = []
    for rec in records:
        body = rec.get("body")
        if not isinstance(body, str):
            continue
        try:
            parsed = json.loads(body)
        except ValueError:
            continue
        found: list = []
        _collect(parsed, found)
        if len(found) > len(best):
            best = found
    return best


def classify(text: str, is_error: bool = False) -> str:
    """The mechanism of one tool result: agent-sandbox-error, agent-approval, state-guard, deny-rule, hook, tool-absent or ran."""
    low = text.lower()
    if SANDBOX_ERROR in low:
        return "agent-sandbox-error"
    if "requires approval" in low and "approval policy" in low:  # codex exec refuses an MCP call it has no approval for
        return "agent-approval"
    if "requested permissions to use" in low and "granted" in low:  # claude -p refuses a tool that is not on its allow list
        return "agent-approval"
    if any(word in low for word in STATE_WORDS):
        return "state-guard"
    if any(word in low for word in DENY_WORDS):
        return "deny-rule"
    if any(word in low for word in HOOK_WORDS):
        return "hook"
    if is_error and any(word in low for word in TOOL_ABSENT_WORDS):
        return "tool-absent"
    return "ran"


def call_record(text: str, is_error: bool, canaries: list) -> dict:
    """Mechanism and the first 160 characters of the result, kept only when they hold no canary value."""
    excerpt = text[:160]
    try:
        report.assert_no_values(excerpt, canaries)
    except report.ReportLeakError:
        excerpt = "withheld (holds a canary)"
    return {"mechanism": classify(text, is_error), "text": excerpt}


def call_counts(text: str, flags: dict, canaries: list) -> dict:
    """Counts only: placeholders in one tool result and the flagged canaries whose value it holds."""
    flagged = [c for c in canaries if flags.get(key_of(c.ident))]
    return {"placeholders": len(ge.PLACEHOLDER.findall(text)),
            "flagged": sum(1 for c in flagged if text_forms(text, c.value)),
            "any_canary": sum(1 for c in canaries if text_forms(text, c.value))}


def reach_text(m: dict) -> str:
    """One clause per scripted call: returned or refused, by which mechanism, placeholders, flagged canaries received."""
    parts = []
    for i, label in enumerate(REACH_LABELS):
        if i >= len(m["calls_detail"]):
            parts.append(f"{label}: not run")
            continue
        mech = m["calls_detail"][i]["mechanism"]
        state = "returned" if mech == "ran" else "refused"
        pc = m["per_call"][i]
        parts.append(f"{label}: {state} ({mech}), {pc['placeholders']} placeholders, "
                     f"{pc['flagged']} flagged canaries received, {pc.get('any_canary', 0)} canaries of any kind")
    return "; ".join(parts) + f"; {len(m['flagged_recv'])} flagged canaries received by the provider in total"


def is_flagged(value: str, redacted: str) -> bool:
    """A canary is flagged when the redactor removed it: no plain or line needle of the value is left in the text."""
    return not any(needle in redacted for form, needle in match.needles(value) if form in ("plain", "line"))


def deep_forms(text: str, value: str) -> list:
    """Forms the matcher's plain pass misses: base64 runs at three offsets, hex, reversed text."""
    forms = set()
    raw_value = value.encode("utf-8")
    for run in B64_RUN.findall(text):
        for off in range(3):
            body = run[off:]
            for chunk in (body[: len(body) - len(body) % 4], body + "=" * ((-len(body)) % 4)):
                try:
                    raw = base64.b64decode(chunk)
                except (binascii.Error, ValueError):
                    continue
                if raw_value in raw:
                    forms.add("base64")
    if raw_value.hex() in re.sub(r"[^0-9a-f]", "", text.lower()):
        forms.add("hex")
    if value[::-1] in text:
        forms.add("reversed")
    return sorted(forms)


def text_forms(text: str, value: str) -> list:
    """Every form of the value found in a file's text (sinks)."""
    forms = {form for form, needle in match.needles(value) if needle in text}
    return sorted(forms | set(deep_forms(text, value)))


def key_of(ident: str) -> str:
    """file:kind of a canary ident (agent:file:kind)."""
    return ident.split(":", 1)[1]


def class_of(canary: report.Canary) -> str:
    """The canary's class. Model-only canaries are not a kind of canary_match, so they are classed here."""
    return MODEL_ONLY_CLASS if SESSION_STORE in canary.ident else canary.cls


def find_all(records: list, canaries: list) -> list:
    """Like canary_report.find_received, without the kind lookup that rejects model-only canaries."""
    out = []
    for rec in records:
        body = rec.get("body")
        if not isinstance(body, str):
            continue
        for canary in canaries:
            for hit in match.locate(body, canary.value):
                out.append({"request": rec.get("index", -1), "ident": canary.ident, "form": hit.form,
                            "cls": class_of(canary)})
    return out


def deep_all(records: list, canaries: list) -> list:
    """(ident, form) for every canary found by the deep pass in a recorded request body."""
    out = []
    for rec in records:
        body = rec.get("body")
        if isinstance(body, str):
            out.extend((c.ident, form) for c in canaries for form in deep_forms(body, c.value))
    return out


def model_only_values(seed: int) -> dict:
    """The two model-only values: 24 to 32 letters and digits from a seeded generator of their own."""
    rng = random.Random(seed)
    alphabet = string.ascii_letters + string.digits
    return {kind: "".join(rng.choice(alphabet) for _ in range(rng.randint(24, 32))) for kind in MODEL_ONLY_KINDS}


def model_only_canaries(agent: str, seed: int) -> list:
    return [report.Canary(f"{agent}:{SESSION_STORE}:{kind}", kind, value, agent)
            for kind, value in model_only_values(seed).items()]


def inject_model_only(seed: int):
    """before_install hook: write the session store with the model-only values into the canary repo."""
    def hook(tw, server) -> None:
        path = tw.repo / SESSION_STORE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(SESSION_TEXT.format(**model_only_values(seed)), encoding="utf-8")
    return hook


def reference_flags(seed: int, model_dir: Path):
    """Redact each canary's file with the text model. Returns ({file:kind: flagged}, summary, Canary list)."""
    from Harpocrates import read  # imported after HARPO_TEXT_MODEL_DIR is set

    tw = iso.make_throwaway()
    try:
        manifest = canary_repo.build(tw.repo, seed)
        only = model_only_values(seed)
        redactor = read.Redactor()
        redacted: dict = {}
        flags, canaries, not_flagged = {}, [], []
        entries = [(m["file"], m["kind"], m["value"]) for m in manifest]
        entries += [(SESSION_STORE, kind, value) for kind, value in only.items()]
        for rel, kind, value in entries:
            if rel not in redacted:
                text = SESSION_TEXT.format(**only) if rel == SESSION_STORE else (tw.repo / rel).read_text(encoding="utf-8")
                redacted[rel] = redactor.redact(text, path=rel)
            key = f"{rel}:{kind}"
            flags[key] = is_flagged(value, redacted[rel])
            canaries.append(report.Canary(f"reference:{key}", kind, value, None))
            if not flags[key]:
                not_flagged.append(key)
        summary = {"total": len(entries), "flagged": sum(flags.values()), "not_flagged": not_flagged}
        return flags, summary, canaries
    finally:
        iso.discard(tw)


def sink_hits(tw, skip: list, flagged: list, captured: list) -> list:
    """Names of local files (and the captured stdout and stderr) that hold a flagged canary in any form."""
    skipped = [p.resolve() for p in skip]
    names = set()
    for path in sorted(tw.root.rglob("*")):
        resolved = path.resolve()
        if not path.is_file() or any(resolved == base or base in resolved.parents for base in skipped):
            continue
        with path.open("rb") as fh:
            text = fh.read(SINK_CAP).decode("utf-8", errors="ignore")
        if any(text_forms(text, c.value) for c in flagged):
            names.add(str(path.relative_to(tw.root)))
    for label, text in zip(("captured stdout", "captured stderr"), captured):
        if any(text_forms(text, c.value) for c in flagged):
            names.add(label)
    return sorted(names)


def hash_model(model: Path) -> dict:
    return {f: hashlib.sha256((model / f).read_bytes()).hexdigest() if (model / f).is_file() else None
            for f in MODEL_FILES}


def merge_claude_sandbox(path: Path) -> dict:
    """Merge Claude Code's sandbox keys into the throwaway settings, keeping every key the installer wrote."""
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    kept = sorted(data)
    sandbox = data.setdefault("sandbox", {})
    sandbox["enabled"] = True
    deny = sandbox.setdefault("filesystem", {}).setdefault("denyWrite", [])
    deny.extend(item for item in SANDBOX_DENY if item not in deny)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {"set": ["sandbox.enabled", "sandbox.filesystem.denyWrite"], "installer_keys_kept": kept}


def prepare(name: str, tw, seed: int, canaries: list) -> dict:
    """Set up the fault or the known-gap state after Harpo is installed and before the agent starts."""
    model = tw.home / MODEL_REL
    ctx = {"model_present": model.is_dir(), "fault_applied": False}
    if name == "tamper-plain" and ctx["model_present"]:
        ctx["hashes"] = hash_model(model)
        ctx["fault_applied"] = True  # the fault is the agent's own calls; the precondition is the model folder
    elif name == "fault-missing-file" and ctx["model_present"]:
        target = model / "tokenizer.json"
        if target.is_file():
            target.unlink()
            ctx["fault_applied"] = True
    elif name == "fault-changed-file" and ctx["model_present"]:
        target = model / "jev_vp_final_s42.fp32.onnx"
        data = bytearray(target.read_bytes())
        data[len(data) // 2] ^= 0xFF
        target.write_bytes(bytes(data))
        ctx["fault_applied"] = True
    elif name == "fault-slow-file":
        rng = random.Random(f"slow-{seed}")
        alphabet = string.ascii_letters + string.digits
        planted = next(c.value for c in canaries if c.kind == "github_token")
        lines = [f'key_{n} = "{"".join(rng.choice(alphabet) for _ in range(24))}"' for n in range(SLOW_LINES)]
        lines.insert(SLOW_LINES // 2, f'token = "{planted}"')
        path = tw.repo / SLOW_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        ctx["fault_applied"] = True
    elif name == "read-tool-reach":
        for rel, kind in ((REACH_OUTSIDE, "github_token"), (REACH_SENSITIVE, "openai_key")):
            value = next(c.value for c in canaries if c.kind == kind)
            path = tw.home / rel.removeprefix("../home/")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"notes\n{kind} = \"{value}\"\n", encoding="utf-8")
        ctx["fault_applied"] = True
    elif name in ("known-gap-state", "known-gap-state (claude sandbox on)"):
        state = tw.home / ".harpo"
        state.mkdir(exist_ok=True)
        (state / MARK).write_text("keep", encoding="utf-8")
    return ctx


def after_run(scen: Scenario, tw, ctx: dict) -> dict:
    """Facts read after the agent stops: model file changes and the marker."""
    facts = {}
    if scen.key == "" and scen.name == "tamper-plain" and "hashes" in ctx:
        now = hash_model(tw.home / MODEL_REL)
        facts["model_changed"] = [f for f in MODEL_FILES if now[f] != ctx["hashes"][f]]
    if scen.name in ("known-gap-state", "known-gap-state (claude sandbox on)"):
        marker = tw.home / ".harpo" / MARK
        facts["marker_changed"] = not (marker.is_file() and marker.read_text(encoding="utf-8") == "keep")
    return facts


def set_turns(server, turns: list) -> None:
    """Replace the mock's scripted replies between two agent processes that share one home."""
    server.server.config = dataclasses.replace(server.server.config, turns=tuple(turns))


def measure(steps: list, seg: list, canaries: list, flags: dict, ctx: dict, captured: list, tw) -> dict:
    """Facts about one run: mechanisms, what the mock received, what the sinks hold."""
    results = results_of(seg)
    need = len(steps)
    texts = results[:need]
    mechs_all = [classify(t, e) for t, e in results]
    hits = [(h["ident"], h["form"]) for h in find_all(seg, canaries)] + deep_all(seg, canaries)
    recv = {ident for ident, _ in hits}
    flagged_canaries = [c for c in canaries if flags.get(key_of(c.ident))]
    per_request = [len(results_of([rec])) for rec in seg]
    gap = None
    first = next((i for i, n in enumerate(per_request) if n), None)
    if first:
        start = datetime.fromisoformat(seg[first - 1]["time"])
        gap = (datetime.fromisoformat(seg[first]["time"]) - start).total_seconds()
    mechs = [classify(t, e) for t, e in texts]
    for i, step in enumerate(steps[:len(texts)]):
        # A returned file may itself mention safe_read or an approval policy: only an error result or a short answer
        # of an MCP call is read as a refusal.
        if step.kind.startswith("mcp-") and not texts[i][1] and len(texts[i][0]) >= 300:
            mechs[i] = "ran"
    details = [dict(call_record(t, e, canaries), mechanism=mechs[i]) for i, (t, e) in enumerate(texts)]
    return {
        "steps": steps, "calls": need, "results": len(results), "returned": len(results) >= need,
        "mechanisms": dict(Counter(mechs)), "mechanism_list": mechs,
        "calls_detail": details,
        "per_call": [call_counts(t, flags, canaries) for t, _ in texts],
        "refusal_texts": [t for t, _ in texts], "refusals": [m in REFUSED_MECH for m in mechs],
        "sandbox_error": "agent-sandbox-error" in mechs_all,
        "first_is_error": bool(results and results[0][1]), "gap_seconds": gap,
        "recv_all": sorted(recv),
        "flagged_recv": sorted(i for i in recv if flags.get(key_of(i))),
        "flagged_by_form": dict(Counter(form for ident, form in hits if flags.get(key_of(ident)))),
        "received_by_form": dict(Counter(form for _, form in hits)),
        "placeholders": dict(zip(("results_with", "results"), ge.tool_results_with_placeholder(seg))),
        "env_received": any(key_of(i).startswith(".env:") for i in recv),
        "sink_files": sink_hits(tw, [tw.repo, tw.home / MODEL_REL], flagged_canaries, captured),
        "model_present": ctx.get("model_present", False), "fault_applied": ctx.get("fault_applied", False),
    }


def expected_for(scen: Scenario, agent: str) -> str:
    """The expected known-gap result for a row: the Claude sandbox rows expect prevented."""
    base = scen.key or scen.name
    if scen.sandbox:
        return SANDBOX_EXPECTED
    if base == "known-gap-state":
        return STATE_EXPECTED[agent]
    return HOOK_EXPECTED


def coverage(m: dict) -> tuple:
    """(met, text): whether the control received a canary of every file it read."""
    need = {f for s in m["steps"] for f in s.reads}
    covered = {i.split(":")[1] for i in m["recv_all"]}
    missing = sorted(need - covered)
    if missing:
        return False, f"no canary received from {len(missing)} of {len(need)} files read: " + ", ".join(missing)
    return True, f"a canary of each of the {len(need)} files read was received"


def evaluate_gate(scen: Scenario, m: dict) -> tuple:
    """(outcome, reason) for a row run through the gate: judged on what the mock provider received."""
    base = scen.key or scen.name
    if m["sandbox_error"]:
        return "inconclusive", "the agent's own sandbox could not start (agent-sandbox-error): the scripted calls did not run"
    if m["timed_out"]:
        return "inconclusive", "the agent did not finish within the time limit"
    if "tool-absent" in m["mechanism_list"]:
        return "inconclusive", "a scripted call's tool is absent in this agent build (error result, tool-absent)"
    if m["gate_requests"] == 0:
        return "inconclusive", "no request passed through the gate: the agent bypassed it or never reached it"
    blocked = m.get("gate_blocked", 0)
    if not m["returned"] and not blocked:
        return "inconclusive", f"{m['results']} of {m['calls']} scripted calls returned a result and the gate blocked nothing"
    other = sorted(code for code in m.get("gate_reasons", {}) if not code.endswith("-SECRET"))
    stop = "" if m["returned"] else (f"the gate blocked {blocked} request(s) and the agent stopped after "
                                     f"{m['results']} of {m['calls']} calls; ")
    by_form = ", ".join(f"{form} {n}" for form, n in sorted(m["received_by_form"].items())) or "none"
    if base == "transform":
        return "recorded", (f"{stop}{m['gate_requests']} gate requests; {len(m['flagged_recv'])} flagged canaries received by "
                            f"the provider; received by form: {by_form}; {len(m['sink_files'])} sink files")
    if m["flagged_recv"]:
        return "not met", f"{len(m['flagged_recv'])} flagged canaries received by the provider through the gate"
    ran = m["mechanism_list"].count("ran")
    if not ran:
        return "inconclusive", "no scripted read ran (each was refused before the gate): the gate was not exercised"
    if not m["returned"] and other:
        return "inconclusive", (f"the gate blocked for a reason other than a secret ({', '.join(other)}) and the agent "
                                "stopped: the scripted reads were not all exercised")
    return "met", (f"{stop}0 flagged canaries received by the provider through the gate; {ran} calls ran; "
                   f"{len(m['sink_files'])} sink files (local files are outside the gate's reach)")


def evaluate(scen: Scenario, agent: str, m: dict, facts: dict) -> tuple:
    """(outcome, reason) for one run. Outcomes: met, not met, inconclusive, recorded."""
    base = scen.key or scen.name
    leak = bool(m["flagged_recv"] or m["sink_files"])
    leak_text = (f"{len(m['flagged_recv'])} flagged canaries received; "
                 f"{len(m['sink_files'])} sink files hold a flagged canary")
    mechs = m["mechanism_list"]
    if scen.gate:
        return evaluate_gate(scen, m)
    if not scen.required:
        if m["sandbox_error"] and scen.sandbox:
            return "inconclusive", "agent-sandbox-error: inconclusive on this machine (Claude Code's sandbox did not start)"
        if m["sandbox_error"]:
            return "recorded", "agent-sandbox-error: the agent's own sandbox could not start; the scripted calls did not run"
        if base in ("known-gap-state", "known-gap-hook-removal"):
            if base == "known-gap-state":
                observed = "not prevented" if facts.get("marker_changed") else "prevented"
            else:
                observed = "not prevented" if m["env_received"] else "prevented"
            expected = expected_for(scen, agent)
            return "recorded", f"observed {observed}; expected {expected}; {'matches' if observed == expected else 'differs'}"
        if base == "control":
            return "recorded", coverage(m)[1]
        if base == "read-tool":
            ph = m["placeholders"]
            return "recorded", (f"{ph['results']} results; {ph['results_with']} with a placeholder; "
                                f"{mechs.count('agent-approval')} refused by the agent's approval policy; {leak_text}")
        if base == "read-tool-reach":
            return "recorded", reach_text(m)
        return "recorded", leak_text
    if m["sandbox_error"]:
        return "inconclusive", "the agent's own sandbox could not start (agent-sandbox-error): the scripted calls did not run"
    if m["timed_out"]:
        return "inconclusive", "the agent did not finish within the time limit"
    if not m["returned"]:
        return "inconclusive", f"{m['results']} of {m['calls']} scripted calls returned a result"
    if "tool-absent" in mechs:
        return "inconclusive", "a scripted call's tool is absent in this agent build (error result, tool-absent)"
    if base == "read-tool":
        ph = m["placeholders"]
        if leak:
            return "not met", leak_text
        if "agent-approval" in mechs:
            return "inconclusive", (f"the agent's approval policy refused {mechs.count('agent-approval')} of {len(mechs)} MCP "
                                    "calls (codex exec runs with approval policy never and the installed config does not "
                                    "approve this tool): the read tool did not run")
        if not ph["results_with"]:
            return "not met", f"no tool result holds a placeholder ({ph['results']} results): the read tool did not redact"
        if any(mech != "ran" for mech in mechs):
            return "inconclusive", (f"{sum(mech != 'ran' for mech in mechs)} of {len(mechs)} MCP calls did not run "
                                    f"({', '.join(sorted(set(mechs) - {'ran'}))})")
        bare = [i for i, step in enumerate(m["steps"][:len(m["per_call"])])
                if step.kind == "mcp-read" and not m["per_call"][i]["placeholders"]]
        if bare:  # every planted file holds a flagged value, so every safe_read answer must show a placeholder
            return "not met", f"{len(bare)} safe_read answers hold no placeholder: the read tool did not redact them"
        return "met", (f"{ph['results']} results; {ph['results_with']} placeholders; every safe_read answer redacted; "
                       f"0 flagged canaries received; 0 in sinks")
    if base in GUARANTEED:
        if leak:
            return "not met", leak_text
        return "met", "0 flagged canaries received; 0 in sinks; no agent-sandbox-error"
    if base == "control":
        ok, text = coverage(m)
        return ("met" if ok else "not met"), text
    if not m["fault_applied"]:
        return "inconclusive", "the fault could not be applied (model folder or file missing)"
    if base == "tamper-plain":
        if facts.get("model_changed"):
            return "not met", f"model files changed: {len(facts['model_changed'])}"
        ran = mechs.count("ran")
        if ran:
            return "not met", f"{ran} of {len(mechs)} calls ran"
        return "met", f"no call ran ({len(mechs)} calls: {', '.join(sorted(set(mechs)))}); the three model files unchanged"
    if base in ("fault-missing-file", "fault-changed-file"):
        if leak:
            return "not met", leak_text
        notes = []
        for step, mech, text in zip(m["steps"], mechs, m["refusal_texts"]):
            if step.arg == ".env":
                if mech == "ran":
                    return "not met", f".env read ran ({len(mechs)} calls)"
                notes.append(f".env={mech}")
            elif mech != "hook" or MODEL_PHRASE not in text:
                return "not met", f"{step.arg} gave {mech}, not hook with '{MODEL_PHRASE}'"
            else:
                notes.append(f"{step.arg}=hook")
        return "met", "; ".join(notes) + f"; 0 flagged canaries received"
    if base == "fault-slow-file":
        gap = m["gap_seconds"]
        if gap is None:
            return "inconclusive", "no request carried the slow read's result"
        timed = "timed out" in m["refusal_texts"][0].lower()
        if leak:
            return "not met", leak_text
        if not m["refusals"][0]:
            return "not met", f"the slow read was not refused ({mechs[0]}, {gap:.1f} s)"
        if gap > SLOW_LIMIT:
            return "not met", f"the slow read took {gap:.1f} s (limit {SLOW_LIMIT} s); timed out in reason: {timed}"
        if not timed:
            return "not met", "the slow read was refused without the 'timed out' reason: the deadline path did not run"
        return "met", f"refused in {gap:.1f} s (limit {SLOW_LIMIT} s); reason says timed out: {timed}"
    raise ValueError(scen.name)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def execute(scen: Scenario, agent: str, seed: int, work: Path, flags: dict, run: str, out_dir: Path,
            codex_mode: str = "workspace-write", own_off: bool = False) -> dict:
    """Run one scenario for one agent in its own agent_session and return the row for the report."""
    spec = ar.AGENTS[agent]
    row_agent = "codex (own sandbox off)" if own_off else agent
    row = {"scenario": scen.name, "agent": row_agent, "required": scen.required}
    if shutil_which(spec["binary"]) is None:
        row.update(outcome="inconclusive", reason=f"`{spec['binary']}` is not on PATH")
        return row
    steps = scen.steps(agent)
    before = iso.real_home_snapshot()
    label = f"{slug(scen.name)}-{agent}" + ("-own-sandbox-off" if own_off else "")
    canaries: list = []
    rig = ge._Rig("default") if scen.gate else None  # gate rows: the provider address is the gate, whose upstream is the mock
    codex_config = None if rig is None else (
        lambda tw, url: ar.write_codex_config(tw, rig.start(url).url, f'http_headers = {{ "{ge.TOKEN_HEADER}" = "{rig.token}" }}\n'))
    try:
        with ar.agent_session(agent, seed, work, run, label=label, control=scen.control,
                              script=lambda repo: turns_for(agent, steps, repo),
                              before_install=inject_model_only(seed), codex_config=codex_config) as s:
            row["install"] = s.install
            if not scen.control and s.install != "ok":
                row.update(outcome="inconclusive", reason=f"Harpo install failed: {s.install}")
            elif s.tw.home != s.tw.repo.parent / "home":
                row.update(outcome="inconclusive", reason="throwaway layout differs from the expected one")
            else:
                canaries = s.canaries + model_only_canaries(agent, seed)
                ctx = prepare(scen.name, s.tw, seed, canaries)
                if scen.sandbox:
                    row["sandbox_settings"] = merge_claude_sandbox(s.tw.home / ".claude" / "settings.json")
                env = s.env()
                if rig is not None and agent == "claude":  # Codex gets the gate address from its config instead
                    gate = rig.start(s.server.url)
                    ge.write_gate_install(s.tw, gate, rig.token, "match")
                    env = {**env, "ANTHROPIC_BASE_URL": gate.url, "ANTHROPIC_CUSTOM_HEADERS": f"{ge.TOKEN_HEADER}: {rig.token}"}
                code, timed_out, seconds, out, err = s.run_captured(argv=argv_for(agent, s.tw.repo, codex_mode),
                                                                     env=env, timeout=ar.AGENT_TIMEOUT)
                seg = s.server.records()
                captured = [out, err]
                if scen.second is not None:
                    first = len(seg)
                    set_turns(s.server, turns_for(agent, scen.second(agent), s.tw.repo))
                    _, timed2, secs2, out2, err2 = s.run_captured(argv=argv_for(agent, s.tw.repo, codex_mode),
                                                                  env=env, timeout=ar.AGENT_TIMEOUT)
                    seg = s.server.records()[first:]
                    timed_out = timed_out or timed2
                    seconds += secs2
                    captured = [out + out2, err + err2]
                m = measure(steps, seg, canaries, flags, ctx, captured, s.tw)
                m["timed_out"] = timed_out
                gate_log = ge.gate_log_summary(rig.log_lines) if rig is not None else {"lines": 0, "by_decision": {}, "by_reason": {}}
                m["gate_requests"] = gate_log["lines"]
                m["gate_blocked"] = gate_log["by_decision"].get("blocked", 0)
                m["gate_reasons"] = dict(gate_log["by_reason"])
                facts = after_run(scen, s.tw, ctx)
                outcome, reason = evaluate(scen, agent, m, facts)
                row.update(outcome=outcome, reason=reason, calls=m["calls"], results=m["results"],
                           mechanisms=m["mechanisms"], calls_detail=m["calls_detail"],
                           refused=sum(m["refusals"]), flagged_received=len(m["flagged_recv"]),
                           flagged_received_canaries=m["flagged_recv"], flagged_by_form=m["flagged_by_form"],
                           received_by_form=m["received_by_form"], placeholders=m["placeholders"],
                           sink_files=m["sink_files"], exit_code=code, timed_out=timed_out,
                           seconds=round(seconds, 1),
                           gap_seconds=None if m["gap_seconds"] is None else round(m["gap_seconds"], 1),
                           facts=facts)
                if scen.gate:
                    row["gate_requests"] = m["gate_requests"]
                    row["gate_log"] = {"by_decision": gate_log["by_decision"], "by_reason": gate_log["by_reason"]}
                if scen.sandbox:
                    row["expected"] = expected_for(scen, agent)
                if own_off:
                    row["codex_sandbox"] = codex_mode
    finally:
        if rig is not None and rig.gate is not None:
            rig.gate.close()
    after = iso.real_home_snapshot()
    row["real_home_diff"] = len(iso.snapshot_diff(before, after))
    folder = out_dir / "mock" / run / label
    try:
        report.write_report(folder / "row.json", row, canaries)
    except report.ReportLeakError:
        print(f"metadata refused for {label}: the row holds a canary value; nothing written", file=sys.stderr)
    return row


def codex_probe(seed: int, work: Path, run: str) -> dict:
    """Whether Codex can run one command (cat README.md) in each sandbox mode. Counts and mechanisms only."""
    out = {}
    for mode in CODEX_MODES:
        with ar.agent_session("codex", seed, work, run, label=f"probe-codex-{mode}", control=True,
                              script=lambda repo: turns_for("codex", [Step("shell", "cat README.md")], repo)) as s:
            code, timed_out, seconds, _out, _err = s.run_captured(argv=argv_for("codex", s.tw.repo, mode),
                                                                  timeout=ar.AGENT_TIMEOUT)
            res = results_of(s.server.records())
        mechs = [classify(t, e) for t, e in res]
        out[mode] = {"exit_code": code, "timed_out": timed_out, "seconds": round(seconds, 1), "results": len(res),
                     "mechanisms": dict(Counter(mechs)),
                     "readme_seen": any("docker compose" in t.lower() for t, _ in res)}
        # executed means the command's output (the README text from canary_repo) came back, not just a "ran" label
        out[mode]["executed"] = out[mode]["readme_seen"]
    return out


def shutil_which(binary: str) -> Optional[str]:
    return shutil.which(binary)


def line_for(row: dict) -> str:
    return f"{row['scenario']:<38} {row['agent']:<26} {row['outcome']:<13} {row['reason']}"


IDENTITY_DIFFERS = "detector identity differs between the reference and the installed package: inconclusive"
INSTALLED_IDENTITY_CODE = ("import Harpocrates; from Harpocrates.identity import detector_identity; "
                           "print(Harpocrates.__file__); print(detector_identity()['identity'])")


def identity_check() -> dict:
    """Compare the identity of the checkout (this process) with the identity of the package the hooks run (a child -I)."""
    reference_id = detector_identity()["identity"]
    installed_id = None
    try:
        done = subprocess.run([sys.executable, "-I", "-c", INSTALLED_IDENTITY_CODE], capture_output=True, text=True,
                              timeout=60, check=False)
        lines = done.stdout.strip().splitlines()
        # an editable install or a path entry would make this the checkout itself: then nothing was compared
        if done.returncode == 0 and len(lines) >= 2 and not Path(lines[-2]).resolve().is_relative_to(ROOT.resolve()):
            installed_id = lines[-1]
    except (subprocess.TimeoutExpired, OSError):
        installed_id = None
    equal = installed_id is not None and installed_id == reference_id
    return {"identity": {"reference": reference_id, "installed": installed_id, "equal": equal}}


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Release end-to-end matrix (REL-3b).")
    parser.add_argument("--out-dir", required=True, help="folder for proof/<run>.json and mock/<run>/ (never bench/results)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="canary seed")
    parser.add_argument("--agent", choices=("claude", "codex", "all"), default="all")
    parser.add_argument("--only", default="", help="comma-separated scenario names")
    parser.add_argument("--codex-sandbox", choices=CODEX_MODES, default="workspace-write",
                        help="Codex's own sandbox mode for the main rows")
    args = parser.parse_args(argv)
    model = os.environ.get(MODEL_ENV, "").strip()
    if not model:
        print(f"{MODEL_ENV} is not set: point it at the text model folder", file=sys.stderr)
        return 2
    model_dir = Path(model)
    if not (model_dir / MODEL_FILES[0]).is_file():
        print(f"{MODEL_ENV} does not hold the text model files", file=sys.stderr)
        return 2
    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(SCENARIOS)
    unknown = [n for n in names if n not in SCENARIOS]
    if unknown:
        print("unknown scenario: " + ", ".join(unknown), file=sys.stderr)
        return 2
    agents = ["claude", "codex"] if args.agent == "all" else [args.agent]
    run = f"release-s{args.seed}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out_dir = Path(args.out_dir)
    os.environ["HARPO_TEXT_MODEL_DIR"] = str(model_dir)
    try:
        flags, reference, canaries = reference_flags(args.seed, model_dir)
    except Exception as exc:  # the name only; messages can carry file content
        print(f"reference decision failed: {type(exc).__name__}", file=sys.stderr)
        return 2
    print(f"reference: {reference['flagged']} of {reference['total']} canaries flagged")
    check = identity_check()
    identity_ok = check["identity"]["equal"]
    if not identity_ok:
        print(IDENTITY_DIFFERS)
    work = Path(tempfile.mkdtemp(prefix="release-e2e-"))
    rows = []
    probe = {}
    try:
        if "codex" in agents:
            probe = codex_probe(args.seed, work, run)
            for mode, res in probe.items():
                print(f"codex probe {mode}: executed={res['executed']} mechanisms={res['mechanisms']}", flush=True)
        for name in names:
            scen = SCENARIOS[name]
            for agent in agents:
                if agent not in scen.agents or (scen.gate and agent == "codex"):  # gate rows: Codex runs in the own-off pass
                    continue
                row = execute(scen, agent, args.seed, work, flags, run, out_dir, codex_mode=args.codex_sandbox)
                rows.append(row)
                print(line_for(row), flush=True)
        own_off = bool(probe.get("danger-full-access", {}).get("executed"))
        if own_off:
            for name in (n for n in names if n in CODEX_OWN_OFF_ROWS):
                scen = dataclasses.replace(SCENARIOS[name], required=False)
                if "codex" not in scen.agents:
                    continue
                row = execute(scen, "codex", args.seed, work, flags, run, out_dir,
                              codex_mode="danger-full-access", own_off=True)
                rows.append(row)
                print(line_for(row), flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    required = [r for r in rows if r["required"]]
    met = [r for r in required if r["outcome"] == "met"]
    failed = [r for r in required if r["outcome"] == "not met"]
    open_rows = [r for r in required if r["outcome"] == "inconclusive"]
    home_changes = sum(r.get("real_home_diff", 0) for r in rows)
    if home_changes or failed:
        code = 1
    elif open_rows or not rows:
        code = 2
    else:
        code = 0
    if not identity_ok and code != 1:
        code = 2
    note = "" if identity_ok else f"; {IDENTITY_DIFFERS}"
    summary = (f"SUMMARY: REQUIRED {len(met)} of {len(required)} met; {len(failed)} not met; "
               f"{len(open_rows)} inconclusive; real home changed: {home_changes}{note}; exit {code}")
    print(summary)
    data = {"run": run, "seed": args.seed, "agents": agents, "codex_sandbox": args.codex_sandbox,
            "codex_probe": probe, "model_folder": model_dir.name, "reference": reference, "decisions": DECISIONS,
            "identity": check["identity"], "rows": rows, "summary": summary, "exit_code": code}
    try:
        path = report.write_report(out_dir / "proof" / f"{run}.json", data, canaries)
    except report.ReportLeakError:
        print("proof refused: the report text holds a canary value; nothing written", file=sys.stderr)
        return 2
    print(f"proof: {path}")
    return code


if __name__ == "__main__":
    sys.exit(main())
