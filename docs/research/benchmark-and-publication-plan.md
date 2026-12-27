# Benchmark and publication plan (research note)

- Date: 2026-11-07
- Source checkout: fd57be34b2fa9f48e773ef8a1b65b6f17760cc6c
- Stage: the user explicitly authorized a task-specific exception allowing Codex implementation in the existing sandbox, with independent Haiku review. Offline deliverables and a reviewed synthetic function run are available. Full CredData and agent/receiver experiments remain blocked by unavailable dependencies/data, DNS/socket restrictions and the worker Bash sandbox. Earlier approval-gate wording below is historical and superseded.
- Latest checkpoint: `.handoffs/2026-11-08-reviewed-draft-blockers.md`. Both independent Haiku reviews are delivered and their findings addressed. Actual commands and limitations: `../benchmark.md`; resolutions: `review-resolution-20261108.md`. The overall task is incomplete: comparative measurements, receiver/agent experiments and browser QA remain blocked. The intended ONNX weights are absent (Git LFS pointer only).
- Current checkpoint: `.handoffs/2026-11-07-benchmark-execution-blocked.md`. The user approved the final scope, free project-local downloads and independent review. LM Studio will be conducted by the user outside the VM and does not block the VM deliverables. No renewed scope confirmation is required.
- No new measurements have been run. The methods below are proposals. None of them is an achieved result.

## User outcome

The user wants five things: an accurate, finished, product-focused README; a reproducible benchmark report with raw evidence; a 5 to 10 minute blog post about Harpocrates (1300 to 1800 words is suggested, but audience and examples must be confirmed); GIFs or animations and Archify diagrams that explain the CLI and the Claude plugin; and synthetic examples of the server request bytes and the model-visible text. Each item needs questions, examples and final confirmation before work starts.

Completion check for this note: the file exists at the path above, and each claim maps to a local file or a listed source.

## Existing local evidence

- `bench/compare_scanners.py` writes one file per labeled record, with limited context. It is a snippet evaluation, not a benchmark on the original CredData files. It calls Harpo through Python APIs while TruffleHog and gitleaks run as CLIs, so it must be audited before any CLI speed comparison.
- `bench/benchmark_scanner.py` times directory work and ONNX inference. It does not establish cross-tool accuracy by itself.
- `docs/data.md` says the evaluation sets are generated. The raw JSONL files and the training pipeline are not in published main; the scripts are referenced at tag v1.3.0. It states that no external real-world test set exists. Its training list does not name CredData, which is not proof of no overlap. Do not claim unseen or independent data until provenance is checked.
- `docs/data.md` says the evaluation sets are never tuned on. `docs/detector-report.md` says the first per-type run that exposed a problem was on `test_v5`. These statements conflict and must be reconciled before any held-out claim is published. This is recorded as disclosed test-informed type-rule development that needs clarification, not as a newly proven training contamination.
- Documented thresholds are commit 0.5559 (CLI default) and gate 0.1904 (read tool and egress gate). The effective runtime behavior must be confirmed from code and recorded.
- `plugins/harpocrates-prompt/README.md` says the plugin draws the edit-permission card and provides the `/harpo` allowlist commands. It depends on the installed CLI hook and is not an independent detector. Protection comes from the read hook and MCP tool, and optionally the provider egress gate.
- `cli/Harpocrates/gate/request_scan.py` skips scanning for credential-named headers (names containing auth, key, token, cookie or secret, plus `anthropic-`, `openai-` and `ChatGPT-Account-ID`). `cli/Harpocrates/gate/headers.py` preserves authentication headers while removing hop-by-hop and gate-only headers and rebuilding fields such as content length. Provider authentication is sent on purpose, which is distinct from a project secret in a prompt body; show the two separately.
- `docs/threat-model.md` (residual risks 2 and 3) says local transcripts keep raw shell output, and traffic that does not pass the API base URL is outside the gate.
- Release status is inconsistent. `docs/threat-model.md` says the egress gate is built on a branch and not yet in a release. The README and other docs must be checked against source and release tags before any status claim.
- `docs/tapes/scan.tape`, `docs/tapes/safe-read.tape` and their GIFs are scripted. They are not proof of live provider behavior.
- `bench/demos_measure.py` records two caveats: the AWS key canary is not base32-valid, so gitleaks cannot match it, and the database password sits inside a database URL, so one finding covers both. No comparative claim may be made from these demos without those qualifications.

## External primary sources

The coordinator fetched and inspected the linked primary sources during research on 2026-11-07. The note-writing workers did not independently fetch them. These references describe upstream source at research time; pinned dataset downloads, installed CLI behavior and benchmark results remain unverified.

a. [Samsung CredData](https://github.com/Samsung/CredData) and its [README](https://raw.githubusercontent.com/Samsung/CredData/main/README.md): manual true, false and unknown metadata with file, line and value bounds; unknown counted as false; credential and path obfuscation; a downloader that reconstructs files; a comparison dated April 2022; generated files keep the licenses of their source projects. Corpus counts must be recomputed from a pinned download. README numbers are not measured facts here.

b. [benchmark/scanner/trufflehog3.py](https://github.com/Samsung/CredData/blob/main/benchmark/scanner/trufflehog3.py) pins Python trufflehog3 2.0.7. It is not the current Truffle Security Go CLI v3.

c. [benchmark/scanner/scanner.py](https://github.com/Samsung/CredData/blob/main/benchmark/scanner/scanner.py) uses position-sensitive matching, deduplication and handling of unmatched results. The scorer must be audited before adoption. Official adapters do not guarantee one token-span rule.

d. [TruffleHog](https://github.com/trufflesecurity/trufflehog) and its [README](https://github.com/trufflesecurity/trufflehog/blob/main/README.md): filesystem mode, JSON output, `--no-verification` and `--no-update` are documented, and default results include verified, unverified and unknown. The pinned CLI flags must be checked on the installed binary before any run. A static obfuscated corpus cannot measure credential validity or verification quality, and no real service would be contacted.

e. [gitleaks](https://github.com/gitleaks/gitleaks) and its [README](https://github.com/gitleaks/gitleaks/blob/master/README.md): `dir` and `git` are different scopes, and reports are JSON. Config search order and ignore or baseline controls change results. The version and config must be pinned and recorded, and file skips and decoding settings must be visible. Optional competitors are now selected: Yelp detect-secrets and Samsung CredSweeper are included alongside TruffleHog and Gitleaks. This is resolved. No capability is claimed for them.

## Proposed methodology (recommendations, not approved requirements)

- Freeze before any result is seen: Harpo code and model hashes, thresholds, comparator releases with checksums and configs, the CredData commit or snapshot and obfuscation seed, and file and metadata checksums. Do not tune on the scored test set. If detector fixes are wanted, keep the baseline and define development and holdout splits before tuning.
- Scan the same reconstructed, obfuscated original files in filesystem mode. Do not use metadata alone, selected positive snippets alone, or git-history scanning against directory input. Record intended and actual file manifests, skips, failures, missing downloads, sizes and timeouts. Keep the out-of-box run separate from any run with harmonized file coverage.
- Publish precision, recall, F1 and TP, FP and FN counts on declared labeled units, with per-category, per-file-type and test-versus-source splits where feasible. Fix the T/F/X policy, identity rules, multiline coordinates, duplicate handling and one-to-one matching in advance. Use one rule for every tool, or label line-level results separately. Detections outside labeled spans are unjudged, not false. Do not headline overall accuracy or a manufactured true-negative count. Call scoring official only if the CredData-compatible scorer is reproduced; otherwise label it custom. Review disputed labels by a fixed, tool-neutral rule.
- Measure end-to-end CLI wall time, including process and model startup. Repeat scans sequentially on one machine, and declare warm-up and cache state. Report median, range, peak RSS, hardware, OS, concurrency, commands and exit codes. Report warm in-process timings separately. Repeat count and time budget are open.
- Keep the provider-boundary suite separate from the corpus benchmark. A local receiver captures the exact sanitized request. Compare gate off, gate on, `safe_read`, the shell-output path and any explicitly approved override, in project-owned isolated state, then inspect logs and transcripts for the caveats above. A mock receipt proves forwarded bytes only. It does not prove real-provider integration or model comprehension. Real-provider runs, spending and authentication need separate scope, and no host credential is read.
- Keep normalized results, counts, manifests, command logs and checksums in the project, without secret values. Do not publish real tokens or a raw unreviewed corpus. Any claim needs a reproducibility package and rerun instructions.
- Visuals: a CLI detection flow, and a diagram of the plugin, hook, MCP and gate path with the local and provider boundary. Archify source JSON and locally rendered HTML must record the source commit, and offline rendering is claimed only if it can be enforced. Terminal demos use generated fake credentials, with a transcript, a still fallback and captions, and each is labeled scripted or live. The humanizer pass runs only after the facts are settled, and it must not change commands or numbers.

## User responses and revised scope

1. Scope is benchmark and documentation only. Freeze the Harpo detector, regex, weights and thresholds. No retraining and no product fixes. Benchmark-harness or scoring corrections may be necessary for validity; they are proposed for final approval and must never tune the model from results.
2. The benchmark tool set is Harpo plus modern Go TruffleHog, Gitleaks, Samsung CredSweeper and Yelp detect-secrets (four competitors). "All competitors" means those discussed in this note, not unbounded tool discovery.
3. The user may supply LM Studio receiver or log files. No such evidence has been received. There is no access to the user's machine, personal histories or the real `.bashrc`. Paid or cloud-provider experiments are excluded from the default. After approval, build a local mock proof; LM Studio evidence is optional pending the files. A local model is not proof of Claude-model behavior.
4. Audience: developers looking for redaction tools, and reviewers reading the portfolio or blog. Use "Harpocrates" for the project and "Harpo" for the CLI, pending a naming correction.
5. Blog deliverable: a standalone HTML/CSS article template for a forthcoming personal website. No examples are available; the user selected the Anthropic blog format as the reference. Requirements: original article text and local assets; Anthropic-inspired editorial structure (warm neutral background, large headline, narrow readable column, restrained colors, wide diagrams, code and charts, section navigation, mobile layout). No site deployment. "Ready to publish" means local artifacts only.
6. The user specifically asked for investigation of two behaviors: secret-bearing file permission previews, and `.bashrc` or environment expansion appearing in Claude history. The exact preview-only behavior is a hypothesis until reproduced.

## Additional primary-source research

Paraphrases only. Each one is a research summary of the cited page, not a measured result.

- [Claude Code directory: application data](https://code.claude.com/docs/en/claude-directory#application-data) and [plaintext storage](https://code.claude.com/docs/en/claude-directory#plaintext-storage) (same page): the docs say tool file contents and command output can be stored in plaintext in `projects/<project>/<session>.jsonl`. `history.jsonl` holds typed prompts, which is distinct from the full session transcript. `file-history` holds pre-edit snapshots; shell snapshots are separate. The coordinator verified this page during research. A UI-only preview does not automatically become tool output or cloud transmission.
- [Tools reference: Bash tool behavior](https://code.claude.com/docs/en/tools-reference#bash-tool-behavior): the docs describe loading shell startup configuration (`.bashrc`, `.zshrc`, `.profile`), alias, function and option snapshots, output returned to the agent, and large-output spill files plus an excerpt. Inheriting a variable is different from expanding or printing it. The docs do not show that every environment value is model-visible.
- [How Claude Code works: the context window](https://code.claude.com/docs/en/how-claude-code-works#the-context-window): file contents and command outputs are model context. This is documentation, not empirical evidence for the tested pinned versions.
- [LM Studio CLI: log stream](https://lmstudio.ai/docs/cli/serve/log-stream): the model source logs expose formatted model input and output; `--source server` gives HTTP server operational logs. Proposed evidence command, NOT executed: `lms log stream --source model --filter input,output --json`. Confirm the installed version and help output before any collection. Receiver request JSON, the model-rendered prompt and the generated answer are distinct. An echo in model output alone cannot prove absence of leakage.
- [LM Studio Anthropic-compatible Messages](https://lmstudio.ai/docs/developer/anthropic-compat/messages) and [LM Studio server](https://lmstudio.ai/docs/developer/core/server): LM Studio provides local compatibility endpoints. Exact compatibility with Harpo and the chosen Claude versions is untested.
- [detect-secrets README](https://raw.githubusercontent.com/Yelp/detect-secrets/master/README.md): documents plugins and filters, `scan --all-files`, and `--no-verify`, which disables network verification. Use disabled verification for the obfuscated benchmark, and pin the actual CLI and config. The existing local comparator uses only line matching because reports are hashed. Either normalize hashes against candidate spans if feasible, or report uniform line-level scoring for all tools, kept separate from span-level evaluation.
- [CredSweeper README](https://raw.githubusercontent.com/Samsung/CredSweeper/main/README.md): describes regex and ML detection and JSON output with path, line and value offsets. It declares a connection to CredData benchmarking. Document that dataset and tool relationship, and investigate training or evaluation exposure before calling CredData an independent unseen dataset for every competitor.
- [Anthropic: effective context engineering for AI agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents): chosen article layout reference only. It is not a source of benchmark or privacy evidence.

## Proposed empirical transcript experiment (NOT executed)

Nothing in this section has been run. It is a proposal for final approval.

Setup:
- Generated fake fixtures under the project, a fixture `.bashrc` and synthetic environment values. No real startup files are read or changed.
- Pin Claude Code and Harpo versions and settings, and record them before the run.
- Use a project-owned isolated session configuration through a supported isolation mechanism. Rewriting `HOME` alone is not sufficient. Whether the existing harness provides this isolation needs verification.
- Capture the outgoing request body at a local receiver. Use user-supplied LM Studio formatted input only if it is provided.

Cases:
- (a) a denied file read or pre-execution permission preview
- (b) an approved built-in read
- (c) a shell command that uses a variable without printing it
- (d) shell expands and prints the fake value, compared as output-preview versus full output
- (e) `safe_read` redaction
- (f) gate-only redaction of raw tool output

Artifacts: for each case, inspect only test-owned transcript JSONL, prompt-history, tool spill and file-history or shell-snapshot artifacts created by the test session. Record, per artifact, whether the fake value is present or absent, and state the limitations. Separately record the receiver body and, if supplied, the LM Studio formatted input.

Limitations:
- A gate may redact network content while raw local tool output remains on disk.
- The preview-only behavior is a hypothesis until reproduced.
- The local receiver proves forwarded bytes only. It does not prove model comprehension or provider behavior.
- A local model is not proof of Claude-model behavior.
- No mass reading of host logs. No raw authentication headers in any artifact; the harness must check this.

## Open questions

1. Freeze the current product, or allow limited correctness fixes? Answered in part: freeze the detector (see User responses and revised scope).
2. Which benchmark tools are in scope? Resolved: Harpo, TruffleHog, Gitleaks, Samsung CredSweeper and Yelp detect-secrets.
3. Offline or mock testing only, or real-provider testing? What budget?
4. Target audience and name: the repository name Harpocrates or the CLI name Harpo? Audience answered; naming correction pending.
5. Blog platform, style and examples. Answered in part: Anthropic blog format as reference; no examples yet.
6. Which downloadable assets are expected?
7. Time, hardware and download budget.
8. What is the completion goal for the current session?

## Next step

The user must answer the open questions and give explicit final confirmation before any execution. This note does not authorize benchmarking, implementation, README or blog writing, diagram rendering, commits, pull requests or publication.
