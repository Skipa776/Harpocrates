# CredData benchmark protocol and current evidence

Status, 2026-11-08: **preflight only; the comparative benchmark has not run**. All five scanner entries are `not_run`, not zero detections. No detector, rule, model or threshold change is part of this work.

## Observed blockers

On Python 3.12.3, a four-CPU aarch64 Linux VM:

| Command or check | Actual outcome |
| --- | --- |
| `curl --disable -I -L --max-time 5 https://pypi.org/simple/pip/` | Exit 6: could not resolve pypi.org; captured output linked below |
| `curl --disable -I -L --max-time 5 https://github.com/Samsung/CredData` | Exit 6: could not resolve github.com; captured output linked below |
| `python3 -m ensurepip --version` | Exit 1: no ensurepip module; captured output linked below |
| `python3 -m venv .venv` | Earlier coordinator observation, exit 1; original raw output not retained. Incomplete ignored environment left in place |
| Tool/dependency inventory | No comparator executables; typer, NumPy and ONNX Runtime unavailable |
| Local HTTP receiver attempt | `PermissionError: [Errno 1] Operation not permitted` creating a socket; no request sent |
| Claude worker `pwd` | Delegated-worker report: sandbox setup failed before execution; not an independently captured command |
| ONNX artifact | Git LFS pointer text, not materialized weights; actual weights hash is not measured |

Web research tools can retrieve documentation, but that does not supply runnable packages or reconstructed files to this filesystem. No privileges, firewall rules or global permissions were changed to work around the restrictions.

The [environment capture](../bench/results/environment-capture-20261108/summary.json) stores the curl/ensurepip commands, exits and outputs, and attributes the historical coordinator/worker observations separately. The [latest inventory](../bench/results/creddata-preflight-final-20261108/summary.json) distinguishes the checkout-file hash from the expected LFS object hash. `weights_sha256` is null: the 2,176,160-byte weights are absent. The older preflight's `model_sha256` field hashed pointer text and must not be cited as a model fingerprint. These are availability observations, not scanner results.

## Input and scoring contract

Use [Samsung CredData](https://github.com/Samsung/CredData), pinned to a commit, and reconstruct its obfuscated `data/` from its metadata and downloader. Downloading the repository alone does not reconstruct the corpus. Preserve `meta/`, snapshot, obfuscation settings, seed where applicable, source licenses and the checksums of the realized files. Audit the downloader before executing it. Never include its metadata or scanner outputs in the scan target.

The upstream README's comparison dates to April 2022. Its Python `trufflehog3==2.0.7` adapter is not the modern Truffle Security Go CLI. Fresh versioned runs are required. [Upstream adapter](https://github.com/Samsung/CredData/blob/main/benchmark/scanner/trufflehog3.py).

The runner defines **custom annotated-interval scoring**, rather than claiming to reproduce CredData's official scorer:

1. A unit is the exact tuple `(relative file path, LineStart, LineEnd)`. Multiple values/categories on that interval collapse to one unit; any `T` label makes it positive. `F` and `X` are negative. This is a line-interval task, not token-level classification.
2. A hit occurs when any reported finding **start line** falls inside that unit. The same start-line rule applies to all tools, including detect-secrets' hashed reports. Paths retain their full relative hierarchy; identical basenames in different directories are distinct.
3. Findings are deduplicated by full relative path and start line. Unannotated hits remain **unjudged**. They are excluded from annotated-interval precision, not assumed false. A broad multiline report starting outside an interval can miss it under this rule; findings on unrelated values on a positive line can count. Publish these limitations with every result.
4. Report TP, FP, FN, annotated-interval precision, recall and F1. Undefined precision is `null`, never zero or 100%. Labeled TN may be retained for bookkeeping, but no overall accuracy or repository-wide false-positive rate is inferred.
5. Report categories separately. Their labels can overlap, so category counts do not sum to the overall total. Unjudged counts are reported only overall, not against a category subset. A finding can match multiple overlapping annotated intervals; this is not one-to-one span scoring. An additional sensitivity result excludes intervals labeled only `X`; mixed intervals with a `T` or `F` remain.

No thresholds are selected using the scored corpus. Harpo's shipped commit profile is 0.5559 and gate profile 0.1904; the CLI's extra confidence floor is a separate check. This filesystem comparison uses the CLI's unchanged commit behavior. The gate is assessed separately.

## Prepare and run in an environment with the prerequisites

Keep the corpus and tool installations inside this checkout. A working Python venv/pip environment must already be available; these commands do not repair this VM's missing ensurepip.

1. Prepare `bench/.creddata-work/CredData/` with pinned upstream source, `meta/*.csv` and fully reconstructed `data/`. Record the CredData commit and reconstruction settings in a run manifest before seeing scores.
2. With Git LFS available, retrieve the model using `git lfs pull --include="cli/Harpocrates/ml/models/model.onnx"`. Verify the materialized file against `onnx_model_hashes.json`; a pointer or mismatch makes Harpo unavailable in the runner. Then install this checkout with `python -m pip install -e '.[mcp]'` in a project-local environment. Install pinned detect-secrets and CredSweeper packages and pinned, architecture-appropriate Gitleaks and TruffleHog binaries. Record exact releases, artifact SHA-256 values, package lock and configs before running. This task could not download or validate those pins; do not use floating `latest` for a published run.
3. Check each installed CLI's help and JSON schema. The adapters are based on upstream documented flags but are **not live-validated** in this environment. Treat argument/schema failures as failures, never as empty findings. Disable credential verification for the obfuscated corpus (`--no-verification` for TruffleHog, `--no-verify` for detect-secrets).
4. Audit file coverage and config selection. Default ignore rules, baselines, test-file filtering, size limits, decoding and archives differ. The runner's manifest describes intended input; it does not prove what every scanner traversed. Default-traversal results must not be described as equal-coverage results. A harmonized comparison needs a separately verified file audit before publication.

```bash
python3 -m unittest discover -s bench/tests -v
python3 bench/creddata_benchmark.py --check --out bench/results/preflight-new
python3 bench/creddata_benchmark.py \
  --dataset bench/.creddata-work/CredData \
  --out bench/results/creddata-new --repeats 3 --timeout 1800
```

The runner refuses missing labeled files and path escapes. Every result directory is new. Raw obfuscated-corpus reports stay under ignored `bench/.creddata-work/`; published locations contain no values or snippets. Review paths and artifacts before sharing.

Runs are sequential, include process/model startup and do not flush OS caches. Three measured samples provide median and range, **not a useful p95 estimate**. `/usr/bin/time`, when available, records peak RSS in KiB. Timeouts terminate the scanner process group. Record hardware, OS, concurrency, installed versions, exact commands and exit states. Compare warm in-process measurements separately.

The runner captures actual CLI version output, model hashes and corpus manifest. It retains Harpo's reported `scanned_files` per sample, when available; other adapters do not yet expose reliable traversal counts. Counts alone do not establish equal coverage. It does not yet generate a package lock, verify external binary checksums, capture the CredData Git commit or certify traversal coverage automatically. Those are required run-provenance steps above, not completed features.

## Evidence collected locally

[publication_evidence.py](../bench/publication_evidence.py) calls the real `Redactor.safe_read`, `RequestScanner`, `run_scan` and upstream header builder. It does not stub detection or replace the model with a classifier that always accepts. One repeated-character, generated `ghp_`-shaped value exercises the regex path, which does not need ML. The script explicitly reads only its project-owned fixture and source/dependencies; it does not open a user startup file or agent transcript. This is a description of the exercised code path, not a system-wide file-access trace.

The final run passed seven assertions: the input included the fixture; safe_read and the scan step removed it; the fixture-file hash stayed unchanged; the header builder preserved synthetic authentication; duplicate JSON keys and a detected secret in a non-credential header produced the specific parse and header-secret block reasons. Generic scanner crashes cannot pass those two assertions. The ambiguous-candidate probe returned `HARPO-BLOCK-SCAN-ERROR`; a direct call recorded `MLVerificationError` in this runtime with missing ML dependencies. That observation is not an ML accuracy result.

| Artifact | Meaning |
| --- | --- |
| [input.txt](../bench/results/publication-final-20261108/input.txt) | Generated fixture, not a live token |
| [safe-read.txt](../bench/results/publication-final-20261108/safe-read.txt) | Actual production read-function output |
| [request-before.json](../bench/results/publication-final-20261108/request-before.json) | Synthetic request supplied to the scan step |
| [request-after-scan.json](../bench/results/publication-final-20261108/request-after-scan.json) | Actual bytes returned for forwarding; not a receiver capture |
| [summary.json](../bench/results/publication-final-20261108/summary.json) | Assertions, block reasons and forward-body hash |

The read function and scanner used different random session keys, so their four-character placeholder suffixes differ. Matching suffixes across those two independent instances are not an expected invariant.

## What remains before publication

Run the full corpus, audit traversal and review labels/training exposure, especially CredSweeper's declared relationship to CredData. Capture a real local HTTP receiver and a controlled Claude session when the environment permits both. Test denied preview-only, approved read, non-printing environment use, printed shell output, safe_read and gate-only cases. Never equate a displayed preview, a local transcript and an outbound request.

Independent review and local function tests do not substitute for these missing checks. Leave the article's evidence-draft notice in place until the relevant claims have actual supporting artifacts.
