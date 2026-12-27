# Model card: the Harpo text model (jev-vp)

Harpo's detector is a set of rules plus this model. The rules recognise secrets with a fixed shape (cloud keys, tokens with a known prefix, private-key blocks) and raise an alarm on their own. Every other line that could hold a secret, every explicit password assignment included, is given to the model, which answers with a score. A line at or above the threshold is treated as a secret and hidden whole.

A detector is not a guarantee. It misses secrets and it raises false alarms. The figures and the limits are below.

## What it is

| | |
|---|---|
| Name and version | `jev-vp-final-s42-fp32` (release 1.5.0) |
| Type | Text classifier: one line in, one score out |
| Base | The encoder of `knowledgator/gliclass-edge-v3.0` (Apache-2.0), which builds on `jhu-clsp/ettin-encoder-32m` (MIT); about 32 million parameters; fine-tuned by this project and exported to ONNX (32-bit floats) |
| Input | One line of a file (its first 600 characters), the line before and the line after (200 characters each), and the file's path inside its repository (at most 120 characters); 128 tokens at most |
| Output | A score between 0 and 1 |
| Threshold | 0.018510818481445312, fixed. It was chosen on the validation repositories of CredData as the largest score that kept unit recall at 0.98 with the proposals used at the time |
| Runs | Locally, on the CPU, with `onnxruntime` and `tokenizers`. Nothing is sent anywhere |
| Size | About 119 MB as a download |

## Files and hashes

`harpo model install` downloads the archive `harpo-model-jev-vp-c2d4fefe515b.zip` from this version's release page, or takes it from a path with `--from`, checks each file against the SHA-256 values that ship inside the package, runs a self-test of 40 rows, and only then puts the files in place. `harpo doctor` repeats the check and prints the detector identity: one hash over these values, the rule text and the source files that decide what is hidden.

| File | SHA-256 |
|---|---|
| `jev_vp_final_s42.fp32.onnx` | `c2d4fefe515be002f5b288380faa27423103d2549548b7c9fbf178995558be99` |
| `model_config.json` | `b60995e40e0935bc12dbe5a44b667d795fd87acd78b42b06ad8ee89fea10c83c` |
| `tokenizer.json` | `7c1979be5ac04a6681dbfbb98a2b01b176883a298f2a7240c93048b244118a01` |

The hashes of the archive and of the wheels are in `SHA256SUMS` and `release-manifest.json` on the release page.

## Training data and licences

- **Training:** the training repositories of Samsung CredData (Apache-2.0), a public corpus of code with labelled credentials whose values its authors have obfuscated. The model has not been trained on any private code, and not on the planted benchmark below.
- **Rules:** Harpo's own signatures, and rules ported from Samsung CredSweeper 1.19.6 (MIT).
- **The model files** are distributed under the Apache License 2.0; the archive carries the licence text and a notice. **Harpo's code** is under the MIT License.

## How well it works

All figures are for release 1.5.0 as the installed package decides, not for a research setup. A "unit" is one labelled credential or one labelled non-credential.

### Real code: CredData validation

2,588 files from repositories the model never saw in training; 9,286 units, 1,058 of them credentials. This set was also used to choose the threshold and to compare model candidates, so the figures are descriptive and somewhat favourable.

| Detector | Precision | Recall | F1 | F2 | MCC | False-positive rate | TP / FP / FN |
|---|---|---|---|---|---|---|---|
| As installed (rules or model) | 0.745 | 0.968 | 0.842 | 0.913 | 0.828 | 0.043 | 1,024 / 350 / 34 |
| Rules alone | 0.902 | 0.130 | 0.228 | 0.157 | 0.321 | 0.002 | 138 / 15 / 920 |
| Model alone | 0.746 | 0.964 | 0.841 | 0.911 | 0.827 | 0.042 | 1,020 / 347 / 38 |

The model alone, as a ranker over the same units: PR-AUC 0.930, ROC-AUC 0.978. At recall 0.98 its precision is 0.42; at precision 0.80 its recall is 0.93; its best F1 at any threshold is 0.876. 98.8% of the credentials have a line that is given to the model, so no threshold can find more than that.

**Explicit password assignments.** Earlier development versions hid the value of every assignment to a name ending in `password`, `passwd` or `_pwd`, whatever the model said. On this set that rule found one more credential and raised 371 more false alarms (precision 0.587, recall 0.969), mostly on placeholder and test passwords, so release 1.5.0 does not ship it. Such a line is always given to the model, and the model decides. A literal password that the model scores low is shown.

The project's target is recall 0.98 with precision of at least 0.80. It is not met.

### Planted benchmark: secrets placed in code the detector had never seen

Planted benchmark: generated secret-like values placed in real open-source host files; one run; 61 repositories. The run was registered before it happened: the scripts, the wheel and the text of the plan were hashed and committed in public ([the freeze entry](model/release-test-freeze.json)), and the seed for the planting came from a round of the public randomness beacon drand that did not exist yet at that time, so nobody could know which values would be planted where. The files were planted once and scored once, on 16 December 2026.

5,491 files; 2,191 planted secrets and 3,000 benign values that look like secrets. The ratio of the two is constructed, so the precision below is a challenge precision, not the precision of a normal working day.

| Detector | Precision | Recall | F1 | F2 | MCC | False-positive rate | TP / FP / FN / TN |
|---|---|---|---|---|---|---|---|
| As installed (rules or model) | 0.953 (0.940 to 0.963) | 0.787 (0.760 to 0.810) | 0.862 | 0.816 | 0.786 | 0.029 (0.022 to 0.035) | 1,725 / 86 / 466 / 2,914 |
| Model alone | 0.948 | 0.721 | 0.819 | 0.757 | 0.733 | 0.029 | 1,580 / 86 / 611 / 2,914 |

The intervals are 95% intervals from a bootstrap over the 61 repositories. With 61 repositories they are approximate, and they describe these hosts, not every code base. The model alone, as a ranker over the same values: PR-AUC 0.938, ROC-AUC 0.938; at precision 0.80 its recall is 0.90; its best F1 at any threshold is 0.874. 97.0% of the planted secrets have a line that is given to the model, so the model alone cannot reach recall 0.98 at any threshold.

| Kind of planted secret | Number | Recall (95% interval) |
|---|---|---|
| Under a name that points to a secret | 1,100 | 0.895 (0.875 to 0.916) |
| Under a neutral name | 880 | 0.682 (0.649 to 0.714) |
| Under a misleading name | 211 | 0.664 (0.613 to 0.714) |
| Without a recognisable shape, under a telling or neutral name | 1,080 | 0.637 (0.588 to 0.681) |
| Without a recognisable shape, under a neutral name | 480 | 0.419 (0.376 to 0.461) |

**What is flagged is hidden.** Of 1725 planted secrets with a finding on their lines, 0 stayed readable in the read tool's answer and 0 sat in files the hook let a built-in read through (required: 0 and 0); 0 more sat in files the read tool refused whole. Of 466 planted secrets without a finding, 466 stayed readable. 0 positives in a not-observed file were let through by the hook's built-in read.

**The project's target** (recall 0.98 with precision of at least 0.80): not met on this benchmark.

How it was measured: the installed wheel; the repository root was supplied by the measurement because the planted copies have no `.git` folder, so the model's path equals that of a normal checkout. In a folder without `.git` the model gets another path and decisions can differ (three validation units did). The shipped model was not trained on output of the generator that planted these values. No planted file was larger than the read tool's whole-file limit, so reading a file in ranges was not exercised here.

Release 1.5.0 demoted the explicit-password alarm to a proposer of lines for the text model: the policy raises no finding of its own. This benchmark measures only that shipped configuration; it cannot estimate what the demotion costs in detection, protection or false alarms. The comparison with the former alarm comes from sets used before and is descriptive (CredData validation: true positives 1,025 with it and 1,024 without, false positives 721 and 350).

In the host files themselves, outside the planted values, 24 files per 1,000 had a flagged line (133 files, 233 lines). The hook refused the built-in read of 110 of the 3,000 files that held only a benign planted value.

### Clean code: what it costs

1,014 files from open-source repositories without known secrets, one machine, one run:

- 12.8 reads per 1,000 are refused by the hook (13 of the 1,014 files); each costs the agent one more turn through the read tool.
- The hook takes 0.09 s at the median, 0.49 s at the 95th percentile and 2.3 s at most per tool call. A file with no candidate line costs under 0.1 s; the model adds about 0.3 s for the first ten candidate lines.
- The read tool changes 20 of 152,657 lines (0.013%), in 13 of the files.

The effect on an agent's task success and on its provider bill in live sessions has not been measured.

## Limits

- **Misses.** Secrets under names that say nothing (`data`, `value`, `x`) with no recognisable shape are the weak spot: on the planted benchmark 42% of those were found. A secret the detector misses is returned as it is.
- **An empty line cannot be hidden.** When the model's only alarm inside a multi-line secret falls on an empty line, nothing is hidden.
- **False alarms.** Placeholder passwords, example keys in documentation and long random-looking identifiers are flagged.
- **The path matters.** The model reads the file's path inside its repository. In a folder that is not a repository the path it gets is different, and a few decisions can differ.
- **Text only.** Binary files, images and archives are not scored. A file over 10 MiB is read in pieces.
- **Not a sandbox.** The model only decides which lines are hidden on the paths Harpo guards. A script that opens a file itself is outside the hook; see the set-up guide for what the gate adds.
