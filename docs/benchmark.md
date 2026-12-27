# CredData benchmark protocol and measured evidence

Status, November 8, 2026: **five pinned scanners measured, three passes each**. The full pinned reconstruction completed for all 337 source repositories. No detector, rule, model or threshold was changed to improve the measured scores.

[Readable report and figures](blog/comparison-20261108/index.html) · [Measured JSON](../bench/results/creddata-comparison-20261108/summary.json) · [Independent recomputation](../bench/results/creddata-comparison-20261108/independent-verification.json) · [Frozen provenance](../bench/results/creddata-comparison-provenance-20261108/preregistered-run.json)

| Scanner | Precision¹ | Recall¹ | F1¹ | Median seconds² | Unjudged locations |
|---|---|---|---|---|---|
| Harpo | 82.36% | 12.50% | 21.71% | 554.123 | 4898 |
| Gitleaks | 86.07% | 45.76% | 59.75% | 16.748 | 244 |
| TruffleHog | 59.25% | 2.16% | 4.17% | 74.872 | 200 |
| CredSweeper | 99.21% | 99.02% | 99.12% | 662.436 | 0 |
| detect-secrets | 49.55% | 25.31% | 33.50% | 1088.318 | 7068 |

¹ Custom annotated-interval start-line scoring: T positive, F/X negative; unannotated findings are unjudged. This is not official CredData token/span scoring or repository-wide accuracy. Defaults and semantic traversal were not harmonized. CredSweeper has a documented development/evaluation relationship with CredData; training overlap was not independently ruled out. ² Three sequential startup-inclusive runs, no warmup or cache flush; median and observed range, not p95. Harpo used the unchanged Python engine and commit profile, not the separate read/gate profile.

The intended corpus has 11,565 files and 1,019,491,443 bytes, 64,797 unique annotated intervals and 15,280 positive intervals. Harpo reported 10,880 scanned files per pass. Default traversal has not been harmonized or certified equal. Category scores, X-only-label sensitivity, TP/FP/FN, unjudged locations, three individual time/RSS samples and exact commands are in the JSON. Raw reports with corpus values remain in ignored VM work; published findings contain only relative paths and line numbers.

## Reproduce the pinned run

The project-local toolchain is `bench/.creddata-work/comparison-tools-20261108`; Harpo uses `bench/.evidence-work/venv`. Pinned versions: Harpo 1.4.1, Gitleaks 8.30.1, TruffleHog 3.99.8, CredSweeper 1.19.6 and detect-secrets 1.5.0. The source/model/config hashes, dependency install report, binary/archive hashes, upstream metadata hashes and noise-0 reconstruction record were frozen before scoring. Upstream obfuscation seeds are derived from annotation coordinates and noise. All 337 source repos mapped; no labels or source repos were dropped.

```sh
export PATH="$PWD/bench/.creddata-work/comparison-tools-20261108/bin:$PWD/bench/.creddata-work/comparison-tools-20261108/venv/bin:$PWD/bench/.evidence-work/venv/bin:/usr/bin:/bin"
bench/.evidence-work/venv/bin/python bench/creddata_benchmark.py \
  --dataset bench/.creddata-work/CredData \
  --out bench/results/creddata-new --repeats 3 --timeout 1800
```

Use a new result directory; the runner refuses overwrite. Three scans were sequential, startup-inclusive, without cache flushing or a dedicated warmup; corpus hashing preceded timing and can populate the page cache. Each tool retained its default internal parallelism. GNU time peak RSS is not summed child-process memory. Normalized findings were identical across each scanner’s three passes. The ten existing harness/publication tests passed before scanning. A separate bisect-based implementation recomputed overall/category/X-only scores and timing summaries, and rehashed the complete corpus after timing. This validates the declared scoring contract and unchanged files, not annotation correctness or semantic traversal.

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


## Database-password and model-input evidence

The [approval/transcript supplement](blog/evidence-20261108/index.html) retains six actual Claude Code harness runs against a scripted local provider, plus separate actual LM Studio/Gemma input captures. Known-format safe_read and gate cases removed the generated token at the tested boundary; gate-only protection left the raw local transcript. No cloud Claude model inference or human GUI save is claimed.

The saved-command follow-up disproved the earlier no-settings-file interpretation: SDK approval persisted the generated database password unredacted at the enclosing Git root. A controlled safe_read copy missed the same password. Only the two exact synthetic rules were captured and removed; other settings were preserved. See the [password finding](blog/comparison-20261108/README.md) and [actual saved-rule record](../bench/results/database-password-persisted-rule-20261108-v2/summary.json). The corrected reproducers initialize their own Git roots and assert parent settings do not change.

Still open: human-operated GUI previews, secret-bearing typed prompts, non-printing versus printed environment use, shell startup behavior, harmonized traversal and a common unseen holdout. Do not claim that Harpo automatically scrubs persisted command permissions or protects every secret.

## Historical restricted-runtime preflight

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

The [environment capture](../bench/results/environment-capture-20261108/summary.json) stores the curl/ensurepip commands, exits and outputs, and attributes the historical coordinator/worker observations separately. The [historical inventory](../bench/results/creddata-preflight-final-20261108/summary.json) distinguishes the checkout-file hash from the expected LFS object hash. `weights_sha256` is null: the 2,176,160-byte weights are absent. The older preflight's `model_sha256` field hashed pointer text and must not be cited as a model fingerprint. These are availability observations, not scanner results.


The block above is historical. Ordinary SSH networking and loopback sockets subsequently worked. A project-local Python environment, verified actual ONNX weights, the reconstructed corpus and all four comparator installations resolved those setup blockers. No sudo, firewall changes or sandbox bypass was used. Historical preflight JSON remains unchanged.

A later native terminal dialog was operated with automated keys. Its saved rule, full transcript and next request through the gate retained the generated password; its prompt-history file contained only the submitted prompt, which did not include that password. See the actual terminal case in the comparison report.

## Follow-up protection candidate

The final commit-profile parity check reproduced all 7,180 baseline locations
and every overall score. Explicit-password policy is now enabled only for
protected reads and strict egress, not ordinary filesystem/commit scanning.
Since release 1.5.0 it no longer alarms by itself there: it proposes its lines
to the text model, which decides (see the [model card](model-card.md)). A
global policy was rejected after one full pass reduced precision to 49.66%;
that interrupted experiment is not a three-pass comparison or speedup claim.
See [execution evidence](research/model-history-execution-report.md) and the
[testing handoff](testing-handoff-20261108.md). TP/FP count annotated intervals,
while locations count distinct file/start-line pairs; overlapping intervals
mean TP + FP + unjudged locations need not equal total locations.
