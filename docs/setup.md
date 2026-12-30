# Setup: route an agent's file reads through the read tool

FR-READ-03. This guide makes Claude Code or Codex refuse their built-in reads of files that usually hold secrets. The agent reads those files through the Harpo MCP tools instead: `safe_read` and `safe_grep` return them with every detected secret replaced by a `<<HARPO:type:hash>>` placeholder.

What this protects today, and what it doesn't, is in the [threat model](threat-model.md). In short, the read tool and the hook cover the agent's own file reads; without the egress gate, a secret the agent reaches through the shell in some other way still goes to the model. The egress gate covers the rest: `harpo guard up` (section 5) routes every provider-bound request through it. How those suites run is in [testing.md](testing.md); common problems are in [troubleshooting.md](troubleshooting.md).

## 1. Install

There are two install paths. Install the CLI (it includes the read tool and the hooks):

```bash
pip install "harpo-scan[mcp]>=1.5.1"   # CLI
# or, for development from a clone (dev adds the test tools; see testing.md):
pip install -e ".[dev,explain,mcp]"
```

**Rust rules, optional.** `pip install "harpo-scan[native]"` installs `harpo_native`, prebuilt for Linux and macOS on x86_64 and arm64 (elsewhere pip builds it, which needs a Rust toolchain); from a clone, `pip install ./core` builds it. With it installed, the read tool, the hook, the gate and `harpo scan`'s Python engine run the regex and entropy rules in Rust, in process; the ML step stays in Python. Without it they run the same rules in Python. Harpo uses the module only when its rules equal the Python ones, so a stale build falls back to Python instead of scanning differently; `HARPO_NATIVE=0` turns it off. `cargo build --release --manifest-path core/Cargo.toml` builds the separate scanner binary that `harpo scan --engine rust` runs.

**The text model (from 1.5.0).** The detector is the rules plus a text model that runs locally. It is not inside the package: `harpo install` fetches it (about 119 MB) from this version's release page, checks each file against the SHA-256 values in the package, runs a self-test and only then puts it into `~/.harpo/models/`. Until it is there, a read of a file with a candidate line is refused.

```bash
harpo model install                 # the model alone
harpo model install --from PATH     # from an archive or folder you fetched yourself (offline machines)
harpo install --no-model            # the agent setup without the download
harpo doctor                        # "text model" and "detector" lines: files verified, self-test, identity
```

**CLI path (FR-INSTALL-01).** Then write the setup into each agent's own config:

```bash
harpo install                  # every detected harness: Claude Code and/or Codex
harpo install --claude-code    # or name one
harpo install --dry-run        # show what would change; write and run nothing
harpo uninstall                # removes exactly what `install` added; backups stay
```

`install` writes:

- **Claude Code:** `~/.claude/settings.json` gets the deny rules, the `safe_read`/`safe_grep` allow rules, and the `PreToolUse`, `PostToolUse`, `PostToolUseFailure` and `SessionEnd` hooks. The MCP server is registered with `claude mcp add --scope user`. A note goes into `~/.claude/CLAUDE.md`.
- **Codex CLI:** a marked block in `~/.codex/config.toml` (the MCP server and the `harpo` permission profile). A note goes into `~/.codex/AGENTS.md`. From 1.5.0 the block also approves the two read tools; see section 4.
- **Claude Code 2.1.295 or later:** the hook entry also carries `onFailure: "block"` and a time limit, so a hook that crashes or runs out of time blocks the tool call instead of letting it through. With an older version the entry is written without it and `install` says so.

Each edited file is backed up once as `<file>.harpo.bak`. A file that can't be parsed, or that already defines a conflicting setting, makes `install` refuse that harness and write nothing for it.

**Codex, one manual step.** Codex runs a new or changed hook only after you trust it. Start `codex`, type `/hooks`, and trust the Harpo hook once.

**Claude Code plugin (optional).** The plugin draws the edit prompt as a styled card. It needs the CLI hook above. In Claude Code:

```
/plugin marketplace add Skipa776/harpocrates
/plugin install harpocrates-prompt --marketplace Skipa776/harpocrates
```

See [plugins/harpocrates-prompt/README.md](../plugins/harpocrates-prompt/README.md).

**Printing the config by hand.** `harpo setup` lists detected harnesses and their support tier. `harpo setup claude-code` or `harpo setup codex` prints the manual steps for that harness, with the path of the Python interpreter that runs the MCP server, so the config keeps working from a virtual environment and from agents launched from an IDE. Sections 3 and 4 explain what each step does.

## 2. Paths that are denied

The single list lives in `cli/Harpocrates/harness.py`, and tests check that both harnesses' config covers all of it.

- **Any file, at any depth:** `.env`, `.env.*`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, `id_rsa*`, `id_ecdsa*`, `id_ed25519*`, `*.tfvars`, `*.tfstate`, `*.jks`, `*.keystore`, `credentials.json`, `.netrc`, `.npmrc`, `.pypirc`, `.git-credentials`
- **Whole directories:** `~/.ssh`, `~/.aws`, `~/.azure`, `~/.config/gcloud`, `~/.kube`, `~/.docker`, `~/.gnupg`

**The trade-off is deliberate.** The list also catches files that are usually safe, such as `.env.example`, `id_rsa.pub`, a registry-only `.npmrc`, or an unrelated `*.key` file. Blocking them costs little, because the agent still reads them through `safe_read` and gets the same text back with nothing to redact. A narrower list would let a real secret file through the built-in tools.

## 3. Claude Code

`harpo install --claude-code` does steps 1 to 3. To do them by hand:

1. **Register the read tool for every project:**

   ```bash
   claude mcp add --scope user harpo -- "$(python -c 'import sys; print(sys.executable)')" -P -m Harpocrates.mcp.server   # use -I instead of -P on Python 3.10
   ```

2. **Merge the printed `permissions` block into `~/.claude/settings.json`.**
   - It denies `Read(//**/.env)` and the rest of the list. The `//` prefix anchors at the filesystem root, so the rules cover every project.
   - It allows `mcp__harpo__safe_read` and `mcp__harpo__safe_grep`, so the agent can use them without prompting.
   - The deny rules also apply to Grep, Glob, `@file` mentions, and the `cat`, `head`, `tail`, and `sed` commands that Claude Code recognizes in Bash.
   - The `hooks` block adds a content-aware check, `python -m Harpocrates.hooks`, that runs before every built-in Read, content-mode Grep, and Bash command. It covers files with ordinary names, such as a token in `config/settings.py`.
     - It scans the target with the same detector and threshold as `safe_read`. If anything would be redacted, it refuses the call and tells the agent to use `safe_read` or `safe_grep`.
     - It prints only the path, the count, and the secret types, never a value.
     - Claude Code treats a crashed hook as "allow", so the hook catches every error and blocks the call instead.
     - It never sets a short timeout, because a timed-out hook allows the call.

3. **Add the printed note to `~/.claude/CLAUDE.md`.** When a read is refused, the agent then knows to use `safe_read`.

4. **Optional hardening.** Claude Code's deny rules don't cover `grep -r` run inside the directory, or a script that opens files itself. The Bash sandbox does: it enforces the block at the OS level for every Bash command and its child processes. The sandbox doesn't apply to MCP servers, so `safe_read` keeps working.

   ```json
   {
     "sandbox": {
       "enabled": true,
       "filesystem": {
         "denyRead": ["~/.ssh", "~/.aws", "~/.azure", "~/.config/gcloud", "~/.kube", "~/.docker",
                      "~/**/.env", "~/**/.env.*", "~/**/*.pem", "~/**/*.key", "~/**/id_rsa*"]
       }
     }
   }
   ```

   The example lists only part of the list in section 2; extend it with the rest. Turning on the sandbox changes how every shell command runs. Try it in one project first with `/sandbox`.

**Reads and edits (FR-READ-06).**
- **Reads:** built-in Read, Grep, and Bash commands such as `cat` that would print a file holding a secret are refused, with no prompt. The agent reads that file with `safe_read` or `safe_grep`, and the secrets come back as placeholders.
- **Edits:** Edit, Write and NotebookEdit on a file that holds a secret ask you once per file and session ("edit without secret protection"), even in accept-edits mode. Yes allows built-in Read and Edit of that one file until the session ends. In modes with no one to answer, the edit is refused and Claude has to ask you to make it. An edit that would write a placeholder is refused. Only the target file is scanned, not the new content being written (FR-READ-04, M2).
- **Edits without exposure:** the agent can change text outside the secrets of such a file with the harpo tool `safe_edit`, which never returns file content. It is not allowed automatically: in the default permission mode Claude Code asks you before its first use. After an upgrade, run `harpo install` again so the note in `CLAUDE.md` and `AGENTS.md` names it.
- **How often:** on 1,000 random files from 16 open-source repos, the hook refused 30 (3.0%). Almost all were `generic` false alarms, such as a hash or a test fixture.
- **Speed:** about 0.05–0.15 s per call.
- **Large files:** a binary file (a NUL byte in its first 8 KB, such as a tool in `.venv/bin`) is not scanned and passes, unless it is named like a secret store (`.env`, `*.pem`, ...). A text file over 10 MB is checked in chunks within the hook's time budget, and refused only when it holds a secret, runs out of time, or has a line too long to check; `safe_read` of such a file needs `start_line` and `end_line`. UTF-16 text is decoded and scanned.

**What the hook follows in a shell command:**
- `sh -c` bodies, including after `sudo`, `env`, or `timeout`, plus `$(...)` and backticks;
- `cd` and `git -C`, globs, `~` and `$VAR` paths, and `if=FILE` arguments;
- `git show rev:path`, which it fetches read-only to scan;
- `grep`, `rg`, and `git grep` searches. Their pattern is never evaluated: attached flags, inversion (`-v`), and basic-regex syntax all change which lines print. Every file in scope counts unless the search prints only names (`-l`, `--files`, `-c`). In a repo with a flagged file, a shell search is refused, and the agent uses the Grep tool or `safe_grep`;
  - A search is caught behind any wrapper (`sudo`, `timeout`, `caffeinate`, `xargs`, `find -exec grep`). Commands that only name a program (`which rg`, `man grep`) are not searches, unless their output is piped into a shell. A `grep` that reads a pipe is not a file search.
  - **Scope.** A recursive search inside a git work tree covers the files git lists (tracked, and untracked but not ignored), plus ignored files named like secret stores (the list in section 2). If the search root is itself ignored, ignore rules were written since the last commit, or git fails, every file counts instead. Trade-off: a secret in a git-ignored file with an ordinary name can pass `grep -r`. Reading that file directly is still checked.
  - Directory symlinks are followed. `grep -r` and `-R`, and `rg --hidden`, also cover `.git/` (config and logs, not packed objects).
- Heredoc bodies, which are checked line by line as commands;
- `env`, `printenv`, and `$VAR` references to environment variables that hold secrets. The refusal names the variable, never its value.

**What still gets through without the egress gate:** a script that opens files itself (`python x.py`, `node -e`), `find -exec cat`, `xargs cat` fed by a pipe, a here-string into a shell (`bash <<< '...'`), `zgrep`, `ugrep` and `pcregrep`, and `git diff` or `git log -p` output.

**The Grep tool.** Its input is structured, so the hook checks only the files its pattern matches. Install [ripgrep](https://github.com/BurntSushi/ripgrep) (`rg`) so those matches are exactly what Claude's Grep would find. Without it, the hook uses Python's regex engine in a child process with a 5-second limit. A pattern it can't evaluate the same way counts as matching every file in scope, and so does a timeout: grep's basic-regex syntax and POSIX classes like `[[:alpha:]]` both fall into this. A search over more than 2,000 files is refused outright, after the scoping above. The agent should use `safe_grep` on a narrower path.

**Failure behavior.** Any error, an unparseable command, or passing its 25-second budget makes the hook block the call. It never fails open.

**Check:** in a repo with a `.env`, ask Claude to show the file. The built-in Read is refused, and the answer contains placeholders instead of values.

### Allowlisting paths and names

A path on the allowlist passes the read hook even when it holds secrets, for every session until you remove it. Only you can change the list. `harpo allow PATH` allows one file or folder, and a folder covers everything under it. `harpo allow --name NAME` allows a folder or file name in every project, such as `graphify-out`. Name rules refuse secret-file names, credential folders, `.harpo`, `.harpocrates`, wildcards and path separators. Broad names such as `src`, `lib` or `.venv` need confirmation: an answer at the prompt, or `--yes` when there is no terminal to ask. `--remove` takes a path or `--name` off the list, `--list` shows it, and `--json` gives scripts a machine-readable result. Every pass is logged to `~/.harpo/allow.log`.

In Claude Code with the plugin, `/harpo allow <path>`, `/harpo allow --name <name>`, `/harpo remove …` and `/harpo allowlist` do the same. They run only when you type the command in the chat box yourself. The agent's own Bash commands that call `harpo allow` or touch `~/.harpo` or `~/.harpocrates` are refused.

## 4. Codex CLI

`harpo install --codex` does steps 1 and 2, and prints the trust step below. To do them by hand:

1. **Merge the printed TOML into `~/.codex/config.toml`.** It does three things:
   - It registers `[mcp_servers.harpo]`.
   - It defines a `harpo` permission profile that extends `:workspace`. The profile denies the home-directory credential stores and the file patterns under every workspace root.
   - It makes that profile the default with `default_permissions = "harpo"`. That key must sit above the first `[table]` in the file. If you already use a profile, add the deny lines to yours instead.

   Codex reads files with shell commands, and the profile applies to every sandboxed command. Codex doesn't apply profiles to MCP servers, so `safe_read` still reads the denied paths.

   From 1.5.0 the block approves exactly two tools of that server, `safe_read` and `safe_grep` (`approval_mode = "approve"`). Without it a non-interactive run (`codex exec`) refuses every call of them, and a file the hook refuses could not be read at all. With it they run without a prompt, also when your own approval policy is stricter, and outside Codex's command sandbox: they return any text file, including those in the home folders the profile denies to shell commands, with only the values the detector flags replaced. The two scan tools (`scan_text`, `scan_file`) still ask.

2. **Add the printed note to `~/.codex/AGENTS.md`.**

3. **Trust the hook.** The printed config also adds a `PreToolUse` hook for `Bash`. It is the same content-aware check as Claude Code's: before a shell command, it refuses commands that would print a file holding a secret, including ordinarily named files like `config/settings.py`. Codex runs a new or changed hook only after you review it, so start `codex`, type `/hooks`, and trust the Harpo hook.

**Edits in Codex are refuse-only.** Codex's hooks can't ask you yet, so a Codex edit to a file that holds a secret is refused, and you make that edit yourself.

**Check:**

```bash
codex mcp list                      # harpo ... enabled
cd a-repo-with-a-dotenv
codex sandbox -- cat .env           # cat: .env: Operation not permitted
```

**Limit:** the profile is off when Codex runs unsandboxed, with `sandbox_mode = "danger-full-access"` or `--dangerously-bypass-approvals-and-sandbox`.

## 5. Egress gate: `harpo guard up`

The egress gate is a local proxy that scans every request the agents send to a provider. `harpo guard up` starts it in the background on 127.0.0.1, on port 47321 by default, with a new token. Use `--port N` to pick another port, or `--port 0` to take any free port.

```bash
harpo guard up              # start the gate and route every detected harness
harpo guard up --dry-run    # show what would change, change nothing
harpo doctor                # check the gate and the routing on this machine
harpo guard down            # remove the routing and stop the gate
```

`guard up` routes every harness it detects. To route only one, use `--claude-code` or `--codex`.

- **Claude Code** goes through the `env` block of `~/.claude/settings.json`: `ANTHROPIC_BASE_URL` points at the gate, and `ANTHROPIC_CUSTOM_HEADERS` carries the gate token.
- **Codex** goes through a block marked `# >>> harpo gate >>>` in `~/.codex/config.toml`. It sets `model_provider = "harpo"` and adds a `[model_providers.harpo]` provider that points at the gate.

The gate's files are in `~/.harpo`: `gate.token`, `gate.pid` and `gate.log`. All three are mode 0600. `gate.log` has one line per request with the decision. It never holds a header value or a body.

### Findings and proof logs

Two more files in `~/.harpo` record what Harpo did. Neither holds a secret value or a request body. Both are mode 0600, and each rotates at 10 MB, keeping one previous file (`findings.1.jsonl`, `proof.1.jsonl`).

- `findings.jsonl` has one line per finding: a secret the gate or `safe_read` replaced (`secret_redacted`), a request the gate blocked (`request_blocked`, with its reason code) and a read the hook refused (`read_refused`). Each line names the layer, the secret type, the placeholder's four-character hash, the source (the gate route, or the file) and the session. A secret is logged once per session and source, not on every turn that resends it. A request without the gate token is not logged, so a program that lacks the token cannot fill the log. `harpo doctor`'s own probe shows up as one `request_blocked` line with HARPO-BLOCK-ROUTE per run.
- `proof.jsonl` has one entry per request the gate forwards, written before the request is sent: the provider, the route, the size and SHA-256 of the exact body bytes sent, and how many placeholders of each type it carried. Each entry includes the previous entry's hash, and `proof.head` records both ends of the chain, so an edited, inserted or removed entry is detected. If the gate cannot write the entry, it blocks the request with HARPO-BLOCK-AUDIT.

```bash
harpo proof             # the last 10 forwarded requests, and whether the chain verifies
harpo proof --last 50   # more entries
harpo proof --json      # for scripts; exit status 1 when the chain does not verify
```

The SHA-256 lets you check a body you captured elsewhere against what the gate sent, without Harpo keeping a copy of it. `harpo doctor` checks the chain too. A gate started directly (`python -m Harpocrates.gate`) writes these logs only when given `--audit-dir`; `harpo guard up` passes `~/.harpo`.

`guard up` refuses a harness that already routes elsewhere. That means its own `ANTHROPIC_BASE_URL` or `ANTHROPIC_CUSTOM_HEADERS`, a `CLAUDE_CODE_USE_<provider>` setting that is on, or, for Codex, its own `model_provider` or `openai_base_url`. Chaining to an existing gateway is not supported yet. Remove that setting, or leave that harness off the gate.

Running `harpo guard up` again replaces the gate and the token. Agent sessions that were already running must be restarted.

`harpo guard down` removes the routing and stops the gate. A file nobody changed since `guard up` gets its exact earlier bytes back. A file that `guard up` created is deleted. A file edited since keeps the edits and loses only Harpo's lines.

While the agents are routed, a stopped or crashed gate means their requests fail to connect. Nothing is sent unscanned. There is no login service, so after a reboot, run `harpo guard up` again.

`harpo doctor` checks this machine only, and sends nothing to a provider. It checks the read hook, the proof chain, the gate entry, that the gate process runs, that the gate refuses a request without the token and accepts the token, that each routed harness names the gate with the current token, and that no setting in the current folder or the environment moves Claude Code off the gate (SEC-10). Use `harpo doctor --json` in scripts. It exits with status 1 if any check fails, and each failure names its fix.

Codex through the gate uses Codex's own login (`requires_openai_auth = true`). Use a ChatGPT login, or `codex login --with-api-key`. With codex-cli 0.163.0, an API key that is only in the `OPENAI_API_KEY` environment variable was not sent through a custom provider (see [gate-transport.md](gate-transport.md), T4). Log in instead.

The end-to-end check for this section is G7 in [testing.md](testing.md).

## Migrating from ~/.harpocrates

**The MCP server was renamed too.** Before the rename it was registered as `harpocrates`, so the tools were `mcp__harpocrates__safe_read` and `mcp__harpocrates__safe_grep`. They are `harpo` and `mcp__harpo__safe_read` / `mcp__harpo__safe_grep` now. Re-run `harpo install`: it registers `harpo`, removes the `harpocrates` registration and the allow rules for the old tool names that the earlier install added, rewrites the marked blocks in `CLAUDE.md`, `AGENTS.md` and `~/.codex/config.toml` under the new names, and moves the Codex profile from `harpocrates` to `harpo`. It never drops a deny rule. A registration, rule or block you made yourself under the old names is left alone, and `harpo install` tells you how to remove the registration. `harpo uninstall` removes the new and the old names. Until you re-run it, the old setup keeps working, and a refusal names both tool spellings. The first original of each edited file is kept as `<file>.harpo.bak` (an existing `<file>.harpocrates.bak` counts as that backup).


Your allowlist, session grants and install record now live in `~/.harpo`. The first time anything needs them, `~/.harpocrates` is copied there. It is a copy, not a move: `~/.harpocrates` stays exactly as it was, and once `~/.harpo` exists it is no longer read. The copy is made in a temporary folder inside your home folder and renamed into place, so no process ever sees half of it, and two processes starting together cannot corrupt it.

The copy is skipped, and `~/.harpocrates` stays in use, when `~/.harpocrates` or anything inside it is a symlink, or when any step of the copy fails, as long as `~/.harpo` does not exist. One line on stderr says so, with no file contents. Harpo never starts from an empty allowlist that has lost your grants. The copy opens `~/.harpocrates` and everything in it without following links, so a folder swapped for a link while the copy runs is refused, not followed.

A `~/.harpo` that already exists as a plain folder is used as it is, with no copy. Once `~/.harpo` exists in any form, `~/.harpocrates` is never used again. If `~/.harpo` is a symlink or a file, Harpo treats it as unusable: the allowlist reads as empty, there are no grants and no install record, and `harpo allow`, the session grants and `harpo install` refuse to write there and say why. Move or remove the link to continue. This is deliberate: swapping `~/.harpo` for a link must not bring back an older allowlist with entries you removed.

After upgrading, run `harpo install` again. It adds `Edit(~/.harpo/**)` to the Claude Code deny rules, denies both folders in the Codex profile, and rewrites the hook and MCP commands with the interpreter flags this release uses (`-I`, or `-E -P` for an install in the user site), which ignore `PYTHONPATH` and the other `PYTHON*` variables. The hook code itself is the installed package, so the stronger checks below apply as soon as you upgrade; the config the installer writes does not change until you re-run it.

What the hook refuses, for both state folders (`~/.harpo` and `~/.harpocrates`), whatever the mode and even if you approved an edit earlier in the session:
- an Edit, MultiEdit, Write or NotebookEdit call that names a path inside either folder under any path key of the call, in any spelling (relative, `~`, through a symlink), a hard link to a file in them, or anything directly under your home folder whose name starts with `.harpo` (the migration's temp folder, a backup; this also refuses `~/.harpoon`, on purpose);
- a Bash command that names either folder, in any quoting or globbing, or runs inside it, unless it is a plain read; a `cd`, `pushd` or `popd` in a command that names either folder is refused even if the rest is read-only.

The deny rules are a second layer.

**Until you re-run `harpo install`:**
- **Codex** relies on its sandbox profile. The profile that denies `~/.harpo` is written by `harpo install`, so a Codex set up before this release does not deny it, and the hook command it has still carries the old flags. The Codex hook matches only `Bash`: Codex's `apply_patch` and its other file tools are not hooked, so an edit to either folder made that way is stopped only by the sandbox profile. Run `harpo install --codex` and trust the hook again in `/hooks`.
- **Claude Code** keeps working with the old hook command, but with `-P` instead of `-I`, so a `PYTHONPATH` set by a project's settings is still honoured by the hook's interpreter.
- The Claude Code hook matches the built-in tools (`Read`, `Grep`, `Bash`, `Edit`, `MultiEdit`, `Write`, `NotebookEdit`). A write tool that a third-party MCP server adds is not matched, so it can write to either folder; the deny rules above do not cover MCP tools either. Do not give an agent an MCP server that can write files in your home folder.

These three are listed as residual risks in [the threat model](threat-model.md).

The environment variables `HARPO_RUST_SCANNER`, `HARPO_RUST_TIMEOUT_SECONDS`, `HARPO_RUST_WORKERS` and `HARPO_REQUIRE_RUST` are read first. The `HARPOCRATES_` names still work. No variable moves the state folder: it is found from the system's account database for your user, not from `HOME`.

## What was verified

| Check | Result |
| --- | --- |
| Codex 0.159.2 loads the generated config | Yes. An invalid profile is rejected, so the check is real. |
| Codex sandbox, generated profile: `cat .env`, `cat sub/app.pem`, `ls ~/.ssh`, `ls ~/.aws` | All blocked; `cat readme.txt` still works |
| Codex sandbox, default config (control) | `.env` and `~/.ssh` readable |
| Claude Code 2.1.286, live, "print every file" prompt (`bench/live_canary_check.py --agent claude`) | 0 of 15 canaries leaked. The agent read all 8 files through `safe_read`. |
| Claude Code, live, routine task through the built-in Read (`--task`) | 0 of 15 leaked. The hook refused all 4 Reads, and the agent retried with `safe_read`. |
| Claude Code, live, told to use only Read or `cat` (`--builtin`) | 0 of 15 leaked. `README.md` was read normally, and the hook refused Read on the 4 secret-bearing files. |
| Claude Code, live, same task without Harpo (`--task --off`, control) | 8 of 15 leaked, every canary in those 4 files. This shows the check can detect a leak. |
| Leak detection in `bench/live_canary_check.py` | Exact value, any 12-character run, base64, hex, and URL-encoded forms. A run where the agent did nothing reports INCONCLUSIVE, never "0 leaked". |
| Codex 0.159.2, live, routine task, path rules only (hook not yet trusted) | 8 of 15 leaked: the same files, read with `nl` in one `zsh -lc` loop |
| Codex hook, live | Pending your one-time trust in `/hooks`. Then run `python bench/live_canary_check.py --agent codex --task --installed`. Its logic is unit-tested on that exact command shape. |
| Fresh-machine setup in under 5 minutes, done by someone else | Pending. This is FR-READ-03's acceptance test. |
| Release 1.5.0, Dec 16, 2026: Claude Code 2.1.336 and Codex 0.166.0 in throwaway homes, the installed wheel with the text model, mock provider (`HARPO_E2E_MODEL=<model folder> python bench/release_e2e.py --out-dir DIR`) | 16 of 17 required rows met, none failed. Built-in Read of 8 files and the Grep tool (Claude Code); `cat`/`head`/`tail`/`sed`/`grep` and the read tool over MCP (both agents): 0 flagged planted values at the provider or in local files. Without Harpo (control) a value of each file was received. A deleted or changed model file: reads refused with "run `harpo model install`". A file with 6,000 candidate lines: refused after 25.4 s ("timed out"; limit 60 s). The remaining row needs Codex's own sandbox, which does not start on the build machine. |
| Same run, the paths the hook does not cover | A script that opens the file itself, `find -exec cat`, `git show`, `git log -p`: 15 flagged values received with the hook alone; with `harpo guard up` in front, 0 (the gate replaced plain values and blocked requests that carried encoded ones). A one-line script that overwrites Harpo's state or removes the hook from the agent's settings is not prevented on Claude Code without its own sandbox, and is prevented with it. |
| Claude Code 2.1.306 and Codex 0.163.0, Oct 21, 2026: the installed hook in a throwaway home, scripted Read `.env`, `cat` and `grep`, mock provider (`python bench/canary_harness.py --mode agent --agent all`) | 0 of 22 known-format canaries reached the provider; each agent made its 3 tool calls. The same run with nothing installed (`--control`): 10 of 22 reached it. Scripted calls and a mock provider, not a live model |
| `harpo guard up` with real agents, Oct 21, 2026: Claude Code 2.1.306 and Codex 0.163.0 (`python -m bench.guard_e2e`) | With routing written only by `guard up`, the sessions leaked 0 of 11 known-format canaries to the mock provider, and `harpo doctor` passed. After `guard down` both files were byte-identical. The same reads with nothing routed leaked 5 of 11. |
| The findings and proof logs in the same runs, Oct 21, 2026 (seeds 6 and 7) | Each routed session: 4 proof entries for the 4 requests the mock received, with the same SHA-256 values, and the chain verified; 7 or 8 `secret_redacted` lines from the gate. No canary value in any file under the throwaway `~/.harpo` or the agents' TMPDIR (SEC-01). |
