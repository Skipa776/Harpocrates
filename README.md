# Harpocrates (Harpo)

Harpo is a local secrets scanner and a set of redaction tools for AI coding agents. It combines signature rules, entropy/context candidates and a bundled ONNX classifier. Its read tools replace detected values with placeholders; an optional localhost gate scans supported provider-bound requests.

This checkout declares version **1.4.1**. Detection can miss secrets and report false alarms. Harpo is not a sandbox, and has not had an independent security audit.

## Install and scan

Requires Python 3.10+ and a working pip environment. For MCP tools, Python must also meet the MCP package's requirements.

```bash
python -m pip install "harpo-scan[mcp]"
harpo scan ./my_project
harpo scan ./my_project --json
harpo scan ./my_project --fail-on high
harpo scan ./my_project --history
```

Filesystem scanning and Git history scanning are separate modes. The scanner uses the model locally; a model-load failure is an error, not a successful regex-only scan. An optional Rust backend accelerates the rules; ML verification still runs in Python. See [setup](docs/setup.md) for installation and engine details.

The scan exit codes are `0` for no findings at the selected severity, `1` for threshold findings and `2` for handled errors. `--fail-on none` disables finding-based failure. CLI reports mask values but can retain prefixes and suffixes; review reports before sharing them.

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

![CLI detection architecture](docs/blog/assets/cli.svg)

[Interactive CLI diagram](docs/diagrams/cli-reviewed.html) · [Claude integration diagram](docs/diagrams/claude-integration-reviewed.html) · [Diagram provenance](docs/diagrams/README.md)

## Benchmark and evidence status

**No new CredData accuracy or speed comparison has been measured.** The current environment cannot resolve GitHub/PyPI and lacks the comparison tools, pip bootstrap and ML runtime. The checkout's `model.onnx` is also a Git LFS pointer, not materialized weights; source installs require Git LFS retrieval and hash verification before scanning. No ranking against TruffleHog, Gitleaks, CredSweeper or detect-secrets is claimed.

The [benchmark protocol and run instructions](docs/benchmark.md) define a common, full-file input and a custom annotated-interval scoring rule. The new [runner](bench/creddata_benchmark.py) has synthetic scoring tests; its five real CLI adapters and traversal coverage still need live validation. [Machine-readable preflight](bench/results/creddata-preflight-final-20261108/summary.json).

Locally verified: seven assertions on **one generated GitHub-shaped token** exercised the production read function, request scan step and header builder. The value became a placeholder; duplicate JSON keys and a secret in a non-credential header were blocked. An ambiguous candidate requiring unavailable ML produced `HARPO-BLOCK-SCAN-ERROR`. These checks establish neither general detection accuracy nor receipt by a real provider. [Saved evidence and exact request bodies](bench/results/publication-final-20261108/summary.json).

```bash
python3 -m unittest discover -s bench/tests -v
python3 bench/creddata_benchmark.py --check --out bench/results/my-preflight
python3 bench/publication_evidence.py --out bench/results/my-synthetic-run
```

Each output directory must be new. Earlier generated-data accuracy figures are documented in [data provenance](docs/data.md) and the [detector report](docs/detector-report.md); they are not a reproduced CredData head-to-head result.

## Limits that matter

Provider authentication headers are forwarded intentionally. The gate also exempts other credential-named headers; a project secret put in such a header may pass. Allowlisted files and approved edit grants weaken read protection. Gate-only redaction does not remove raw tool output already stored in an agent's local transcript.

The gate does not protect an unrelated `curl`, connector, transcript upload or other connection that bypasses its configured API URL. Supported transports, detection failures and unsupported media need separate assessment. Read the [threat model](docs/threat-model.md) before relying on it.

The [HTML/CSS article](docs/blog/index.html) explains the boundaries, synthetic checks and planned comparison. It is an evidence draft while CredData measurements and Claude preview/transcript tests remain pending. [Outside-VM LM Studio capture procedure](docs/lm-studio-evidence.md).

## License

[MIT](LICENSE). CredData source files retain their original project licenses and are not redistributed here.
