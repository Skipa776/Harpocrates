# Harpo

Harpo is a local secrets scanner and a set of redaction tools for AI coding agents. It combines signature rules, entropy/context candidates and a text model that is downloaded once and checked by hash (an older, smaller classifier ships in the package for `harpo scan` without that model). Its read tools replace detected values with placeholders; an optional localhost gate scans supported provider-bound requests.

This checkout declares version **1.5.0**. Detection can miss secrets and report false alarms. Harpo is not a sandbox, and has not had an independent security audit.

## Install and scan

Requires Python 3.10+ and a working pip environment. For MCP tools, Python must also meet the MCP package's requirements.

```bash
python -m pip install "harpo-scan[mcp]"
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

Run these setup commands on the machine where you use the agent:

```bash
harpo install --dry-run
harpo install --claude-code       # or --codex
harpo guard up                   # optional provider egress gate
harpo doctor
harpo guard down                 # restore saved agent settings and stop the gate
```

Restart agent sessions after changing routing. Codex additionally requires trusting the installed hook in `/hooks`; follow the [setup instructions](docs/setup.md).

Hook coverage is limited: shell parsing is best effort and scripts or Git-output paths can bypass it. The Codex hook matches Bash, not other file tools such as `apply_patch`, and its permission profile applies only to sandboxed commands. Codex does not receive Claude's interactive edit-grant prompt.

- **Read hook and MCP:** the hook refuses detected secret-bearing reads and directs the agent to `safe_read` or `safe_grep`. These tools return typed placeholders such as `<<HARPO:api_token:abcd>>`.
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

**Measured comparison:** all five pinned scanners completed three sequential passes on the full 337-repository CredData reconstruction. The [report and figures](docs/blog/comparison-20261108/index.html) use custom annotated-interval scoring and default traversal that was not harmonized. See [exact results](bench/results/creddata-comparison-20261108/summary.json) and [frozen provenance](bench/results/creddata-comparison-provenance-20261108/preregistered-run.json). These are corpus/default observations, not universal accuracy or equivalent runtime-guard measurements.

**Password-retention baseline:** both SDK approval and native terminal approval saved a generated database password unredacted in command allow rules. In the gated native terminal case, the full transcript and next provider request retained it too. The earlier nested-directory settings check was wrong. The controlled Harpo read also missed that password. [Correction and artifacts](docs/blog/comparison-20261108/README.md). No automatic saved-rule scrubber is established.

The [benchmark protocol](docs/benchmark.md) documents custom scoring, timing and coverage limits. All five CLI adapters passed a live generated-fixture check before the corpus run. Harpo dependencies and exact pinned ONNX weights were installed project-locally.

The follow-up adds a generated-database-password regression and opt-in private session controls. These are development changes with unchanged model weights and thresholds, not a new trained model. [Follow-up checks](bench/results/improvement-validation-20261108/privacy-regressions.json) · [Model improvement plan](docs/research/model-and-history-improvement-plan.md).

A later retraining experiment added CredData training repositories and scored a candidate once on held-out CredData repositories, counting credentials only. At the CLI threshold the shipped model found 18.1% of test credentials at 61.1% precision; the candidate found 21.7% at 74.5% and lost recall on the original test sets. It missed the release target of 95% recall at 90% precision, so the shipped model is unchanged. [Report](docs/research/xgboost-retraining-20261109.md) · [results](bench/results/training-20261109/locked-test/test-evaluation.json).

## Limits that matter

Provider authentication headers are forwarded intentionally. The gate also exempts other credential-named headers; a project secret put in such a header may pass. Allowlisted files and approved edit grants weaken read protection. Gate-only redaction does not remove raw tool output already stored in an agent's local transcript.

The gate does not protect an unrelated `curl`, connector, transcript upload or other connection that bypasses its configured API URL. Supported transports, detection failures and unsupported media need separate assessment. Read the [threat model](docs/threat-model.md) before relying on it.

What release 1.5.0 was shown to do, with the real Claude Code and Codex programs against a mock provider: through the built-in reads, the shell reads the hook knows and the read tool, no planted value that the detector flags reached the provider. A value the detector misses is returned as it is. A script that opens a file itself is not stopped by the hook; with the gate in front the provider received none of the flagged values, while local files the agent wrote still held them. On Claude Code without its own sandbox a command can overwrite Harpo's state or remove the hook; on Codex with its own sandbox off, a command that overwrites Harpo's state was not prevented either. The read tool has no path limits of its own: it returns any text file with the detector's replacements, and for Codex the installer approves it, so that it runs without a prompt and outside Codex's command sandbox. The effect on an agent's task success and cost in live sessions has not been measured.

The [HTML/CSS article](docs/blog/index.html) includes measured comparisons, controlled Claude receiver/transcript evidence and the corrected saved-password finding. The article separates frozen measurements from the development follow-up and documents remaining GUI, history, shell and traversal limits. [Outside-VM LM Studio capture procedure](docs/lm-studio-evidence.md).

## License

[MIT](LICENSE). CredData source files retain their original project licenses and are not redistributed here.

## Renamed from Harpocrates

The package is `harpo-scan`; the commands are `harpo` and `harpo-mcp`. The MCP server uses `id: harpo`, and state lives in `~/.harpo`. Re-run `harpo install` to update an older agent integration. The old command names remain deprecated aliases during the documented migration period.
