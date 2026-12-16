"""Opt-in Claude invocation with native persistence disabled; no history rewriting."""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys


def launch(args: list[str]) -> int:
    """
    Description: Run Claude with invocation-local persistence settings and the Harpo hook. Sets
        CLAUDE_CODE_SKIP_PROMPT_HISTORY=1 in the child environment and passes a --settings value that carries it and the
        PreToolUse hook (the Harpocrates hooks module, run with this Python). With -p or --print it also passes
        --no-session-persistence. Leaves normal permission checks and sandboxing in place. Does not silence stdout,
        third-party logging or old records. Requires an installed Claude CLI.
    Parameters:
        args: the arguments for the Claude CLI, without the program name; --settings, permission-bypass flags and modes,
            and --bare are refused.
    Output: The exit status of the Claude process. Raises ValueError when an argument is refused or the Claude CLI is
        not on PATH.
    """
    if any(a == "--settings" or a.startswith("--settings=") for a in args):
        raise ValueError("private-claude supplies --settings; configure other settings through normal project files")
    if any(a.split("=", 1)[0] in {"--dangerously-skip-permissions", "--allow-dangerously-skip-permissions"}
           for a in args):
        raise ValueError("private-claude does not allow permission-bypass flags")
    if any(a.split("=", 1)[0] == "--bare" for a in args):
        raise ValueError("private-claude cannot use --bare because that mode can disable protection hooks")
    for index, arg in enumerate(args):
        mode = arg.split("=", 1)[1] if arg.startswith("--permission-mode=") else (
            args[index + 1] if arg == "--permission-mode" and index + 1 < len(args) else None)
        if mode == "bypassPermissions":
            raise ValueError("private-claude does not allow permission-bypass modes")
    executable = shutil.which("claude")
    if executable is None:
        raise ValueError("Claude Code CLI is not installed")
    hook = shlex.join([sys.executable, "-m", "Harpocrates.hooks"])
    settings = {
        "env": {"CLAUDE_CODE_SKIP_PROMPT_HISTORY": "1"},
        "disableAllHooks": False,
        "hooks": {"PreToolUse": [{"matcher": "Bash|Read|Grep|Edit|MultiEdit|Write|NotebookEdit",
                                    "hooks": [{"type": "command", "command": hook}]}]},
    }
    environment = os.environ.copy()
    environment["CLAUDE_CODE_SKIP_PROMPT_HISTORY"] = "1"
    persistence = ["--no-session-persistence"] if "-p" in args or "--print" in args else []
    return subprocess.call([executable, "--settings", json.dumps(settings), *persistence, *args], env=environment)
