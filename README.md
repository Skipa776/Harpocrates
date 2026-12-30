# Harpo

Harpo is a local secrets scanner and a set of redaction tools for AI coding agents. It combines signature rules, entropy/context candidates and a text model that is downloaded once and checked by hash (an older, smaller classifier ships in the package for `harpo scan` without that model). Its read tools replace detected values with placeholders; an optional localhost gate scans supported provider-bound requests.

This checkout declares version **1.5.1**. Detection can miss secrets and report false alarms. Harpo is not a sandbox, and has not had an independent security audit.

Release 1.5.1 is release 1.5.0 with one dependency bound: it requires `tokenizers` below 1.0, because version 1.0 of that library cannot load the text model. The detector is unchanged (same identity), so the figures measured for 1.5.0 apply.

## How it works

A coding agent such as Claude Code or Codex reads files from your disk and sends what it reads to a model provider. Harpo runs on the same machine. Its hook refuses the reads it covers when it detects a secret, and its read tools return the file with detected secrets replaced.

1. Rules read every line. A secret with a fixed shape, such as a cloud key or a private-key block, is flagged by its rule. Other lines that the scanner picks out as possible secrets, including each explicit password assignment, become candidates. The scanner can miss a line.
2. A text model scores each candidate together with the line before it, the line after it and the file's path. A candidate at or above a fixed threshold is flagged. The model has about 32 million parameters and runs on the CPU.
3. The hook, the read tool and the gate act on what is flagged:
   - The hook covers Claude Code's built-in Read, content-mode Grep and Bash, and Codex's Bash. It refuses a covered read of a file with a flagged line and tells the agent to use the read tool.
   - The read tool (`safe_read` and `safe_grep`, served over MCP) returns the file with every detected secret replaced by a placeholder such as `<<HARPO:api_token:abcd>>`.
   - The gate is optional (`harpo guard up`). It is a proxy on localhost that scans supported Anthropic Messages and OpenAI Responses requests on their way to the provider. It rewrites detected secrets or blocks a request it cannot handle.

The scan sends nothing off the machine. If the model is missing or its files do not match the hashes inside the package, a read of a file with a candidate line is refused.

Harpo misses some secrets. In a benchmark of generated secrets placed in open-source files, 1.5.0 found 78.7% of them, and the ones it missed stayed readable. A script that opens a file itself is outside the hook. Figures and limits are in the [model card](https://github.com/Skipa776/Harpocrates/blob/main/docs/model-card.md).

## System requirements

| | |
|---|---|
| Python | 3.10 or later. CI runs 3.10, 3.11 and 3.14. The read tools need a Python version that the `mcp` package supports |
| Operating system | Linux or macOS, on x86_64 or arm64. CI runs the full suite on Linux and unit tests on macOS. Windows is not tested |
| Processor | CPU only. No GPU is used |
| Disk | About 119 MB for the model download, 133 MB unpacked in `~/.harpo/models/`, plus the Python packages |
| Network | Needed to install the package and, once, to fetch the model from this version's release page. `harpo model install --from PATH` installs the model without network access |
| Agents | Claude Code or Codex CLI. Release 1.5.0 was tested end to end against a mock provider with Claude Code 2.1.336 and 2.1.354 and Codex 0.166.0: 16 of 17 required rows met, none failed. The remaining row needs Codex's own sandbox, which does not start on the test machine. With Claude Code 2.1.295 or later, a hook that crashes or times out blocks the call |
| Optional | [ripgrep](https://github.com/BurntSushi/ripgrep), so the hook checks exactly the files Claude Code's Grep tool would match; `harpo-scan[native]` runs the rules in Rust (prebuilt for Linux and macOS) |

A hook call took 0.09 s at the median and 0.49 s at the 95th percentile on 1,014 files without known secrets (one machine, one run). Memory use has not been measured.

## Install

1. Install the package with the read tools:

   ```bash
   python -m pip install "harpo-scan[mcp]>=1.5.1"
   ```

2. Write the agent setup and fetch the model:

   ```bash
   harpo install --dry-run        # shows what would change and writes nothing
   harpo install                  # every detected agent
   ```

   To set up one agent only, add `--claude-code` or `--codex`. `harpo install` downloads the model, checks each file against the SHA-256 values inside the package, runs a self-test of 40 rows and only then puts the files into `~/.harpo/models/`. Each agent file it edits is backed up once as `<file>.harpo.bak`.

3. Codex only: start `codex`, type `/hooks` and trust the Harpo hook. Codex does not run a new hook until you do.

4. Check the installation:

   ```bash
   harpo doctor
   ```

   The text model line must report 3 files verified and a self-test of 40 of 40, and the read hook line must name your agent. If you have not started the optional gate, `harpo doctor` also prints `FAIL` for `gate entry` and exits with status 1. That is expected without the gate.

5. Restart open agent sessions. To check the setup, put a made-up value under a name such as `db_password` in a file such as `settings.py` in an empty test project and ask the agent to show the file. The direct read should be refused, and the read tool should return a placeholder. Harpo can miss a made-up value. If the file is shown unchanged, run `harpo doctor` and try another value. Do not test with real secrets: a value Harpo misses goes to the provider.

`harpo uninstall` removes what `harpo install` added. For a machine without network access, collect the package with its dependencies on a connected machine of the same system and Python version (`python -m pip download "harpo-scan[mcp]>=1.5.1"`), fetch the model archive from the same version's release page, install the Python packages from those files, then run `harpo install --model-from ARCHIVE`. The [setup guide](https://github.com/Skipa776/Harpocrates/blob/main/docs/setup.md) covers each step by hand, and [troubleshooting](https://github.com/Skipa776/Harpocrates/blob/main/docs/troubleshooting.md) covers common problems.

## Scan a project

```bash
harpo scan ./my_project
harpo scan ./my_project --json
harpo scan ./my_project --fail-on high
harpo scan ./my_project --history
```

Filesystem scanning and Git history scanning are separate modes. The scanner uses the model locally; a model-load failure is an error, not a successful regex-only scan. An optional Rust backend accelerates the older rules; ML verification still runs in Python. On protected reads and egress, explicit password assignments are proposed to the text model, which decides; ordinary commit scanning keeps its original detection policy. See [setup](docs/setup.md) for installation and engine details.

The scan exit codes are `0` for no findings at the selected severity, `1` for threshold findings and `2` for handled errors. `--fail-on none` disables finding-based failure. CLI reports mask values but can retain prefixes and suffixes; review reports before sharing them.

### The text model (from 1.5.0)

The hook, the read tool and the gate decide with the rules plus a text model that runs locally on the CPU. The model is a separate download of about 119 MB, checked file by file against SHA-256 values that ship inside the package:

```bash
harpo install            # writes the agent setup and fetches the model
harpo model install      # the model alone; --from PATH takes an archive you downloaded yourself
harpo doctor             # shows the model check and the detector identity
```

Until the model is installed, a read of a file with a candidate line is refused rather than passed. `harpo scan` uses the same detector once the model is there. Figures, limits, licences and file hashes are in the [model card](docs/model-card.md).

[Historical synthetic CLI walkthroughs](docs/demos.md) illustrate scanning and protected reads; they are separate from the full-corpus benchmark.

## Agent integration

After the install steps above, these commands control the optional gate:

```bash
harpo guard up                   # optional provider egress gate
harpo doctor
harpo guard down                 # restore saved agent settings and stop the gate
```

Restart agent sessions after changing routing. Codex additionally requires trusting the installed hook in `/hooks`; follow the [setup instructions](docs/setup.md).

Hook coverage is limited: shell parsing is best effort and scripts or Git-output paths can bypass it. The Codex hook matches Bash, not other file tools such as `apply_patch`, and its permission profile applies only to sandboxed commands. Codex does not receive Claude's interactive edit-grant prompt.

- **Read hook and MCP:** the hook refuses detected secret-bearing reads and directs the agent to `safe_read` or `safe_grep`. These tools return typed placeholders such as `<<HARPO:api_token:abcd>>`.
- **Edit tool (on `main`, not in release 1.5.1):** `safe_edit` makes one exact replacement in the text outside the detected secrets of a file and answers with the path, the line number and a fixed reminder, never file content, so the agent can change a setting beside a secret without its detected secrets going to the provider. It is not allowed automatically: in Claude Code's default permission mode you are asked before the agent uses it, and an unattended session can use it only if you allowed it beforehand. It has been tested with scripted calls. Whether an agent chooses it over its built-in edit, and its effect on task completion and cost, have not been measured. It is untested on Codex. [Limits](docs/threat-model.md).
- **Claude prompt plugin:** the optional `harpocrates-prompt` plugin presents edit-permission cards and `/harpo` allowlist controls. It depends on the CLI hook; it is not a standalone scanner. [Plugin installation and behavior](plugins/harpocrates-prompt/README.md).
- **Egress gate:** scans supported Anthropic Messages and OpenAI Responses routes, rewriting detected secrets or blocking requests it cannot handle. See [transport limits](docs/gate-transport.md). This is not coverage for arbitrary network traffic or every agent endpoint.

The following development command requires this source checkout; it is separate from the measured 1.4.1 baseline. It opts into Claude's native session/prompt-persistence controls:

```bash
harpo private-claude -p 'Inspect the project using safe_read'
```

This development command supplies the protection hook for that invocation and retains normal tool permissions. Detected literal secrets in Bash commands are refused before approval; use named references instead. On protected reads and egress, a line with an explicit password assignment is always given to the text model and is hidden when the model flags it; a weak or default-looking literal that the model scores low is shown. The commit scanner is unchanged. Private mode does not erase old transcripts, suppress terminal output or prevent external logging. The egress gate remains a separate control. [Testing](docs/testing.md).

![CLI detection architecture](docs/blog/assets/cli.svg)

[Interactive CLI diagram](docs/diagrams/cli-reviewed.html) · [Claude integration diagram](docs/diagrams/claude-integration-reviewed.html) · [Diagram provenance](docs/diagrams/README.md)

## Benchmark and evidence status

**Measured comparison:** all five pinned scanners (Harpo at 1.4.1) completed three sequential passes on the full 337-repository CredData reconstruction. The [report and figures](docs/blog/comparison-20261108/index.html) use custom annotated-interval scoring and default traversal that was not harmonized. See [exact results](bench/results/creddata-comparison-20261108/summary.json) and [frozen provenance](bench/results/creddata-comparison-provenance-20261108/preregistered-run.json). These are corpus/default observations, not universal accuracy or equivalent runtime-guard measurements.

**Password-retention baseline:** both SDK approval and native terminal approval saved a generated database password unredacted in command allow rules. In the gated native terminal case, the full transcript and next provider request retained it too. The earlier nested-directory settings check was wrong. The controlled Harpo read also missed that password. [Correction and artifacts](docs/blog/comparison-20261108/README.md). No automatic saved-rule scrubber is established.

The [benchmark protocol](docs/benchmark.md) documents custom scoring, timing and coverage limits. All five CLI adapters passed a live generated-fixture check before the corpus run. Harpo dependencies and exact pinned ONNX weights were installed project-locally.

The follow-up adds a generated-database-password regression and opt-in private session controls. These were development changes after 1.4.1 with unchanged model weights and thresholds, not a new trained model. [Follow-up checks](bench/results/improvement-validation-20261108/privacy-regressions.json) · [Model improvement plan](docs/research/model-and-history-improvement-plan.md).

A later retraining experiment added CredData training repositories and scored a candidate once on held-out CredData repositories, counting credentials only. At the CLI threshold the 1.4.1 model found 18.1% of test credentials at 61.1% precision; the candidate found 21.7% at 74.5% and lost recall on the original test sets. It missed the release target of 95% recall at 90% precision, so 1.4.1 kept its model. Release 1.5.0 added the text model described above. [Report](docs/research/xgboost-retraining-20261109.md) · [results](bench/results/training-20261109/locked-test/test-evaluation.json).

## Limits that matter

Provider authentication headers are forwarded intentionally. The gate also exempts other credential-named headers; a project secret put in such a header may pass. Allowlisted files and approved edit grants weaken read protection. Gate-only redaction does not remove raw tool output already stored in an agent's local transcript.

The gate does not protect an unrelated `curl`, connector, transcript upload or other connection that bypasses its configured API URL. Supported transports, detection failures and unsupported media need separate assessment. Read the [threat model](docs/threat-model.md) before relying on it.

What release 1.5.0 was shown to do, with the real Claude Code and Codex programs against a mock provider: through the built-in reads, the shell reads the hook knows and the read tool, no planted value that the detector flags reached the provider. A value the detector misses is returned as it is. A script that opens a file itself is not stopped by the hook; with the gate in front the provider received none of the flagged values, while local files the agent wrote still held them. On Claude Code without its own sandbox a command can overwrite Harpo's state or remove the hook; on Codex with its own sandbox off, a command that overwrites Harpo's state was not prevented either. The read tool has no path limits of its own: it returns any text file with the detector's replacements, and for Codex the installer approves it, so that it runs without a prompt and outside Codex's command sandbox. The effect on an agent's task success and cost in live sessions has not been measured.

The [HTML/CSS article](docs/blog/index.html) includes measured comparisons, controlled Claude receiver/transcript evidence and the corrected saved-password finding. The article separates frozen measurements from the development follow-up and documents remaining GUI, history, shell and traversal limits. [Outside-VM LM Studio capture procedure](docs/lm-studio-evidence.md).

## License

[MIT](LICENSE). CredData source files retain their original project licenses and are not redistributed here.

## Renamed from Harpocrates

The package is `harpo-scan`; the commands are `harpo` and `harpo-mcp`. The MCP server uses `id: harpo`, and state lives in `~/.harpo`. Re-run `harpo install` to update an older agent integration. The old command names remain deprecated aliases during the documented migration period.
