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

### Clean code: what it costs

1,014 files from open-source repositories without known secrets, one machine, one run:

- 23.7 reads per 1,000 are refused by the hook; each costs the agent one more turn through the read tool.
- The hook takes 0.11 s at the median and 0.52 s at the 95th percentile per tool call.
- The read tool changes 0.11% of the lines.

The effect on an agent's task success and on its provider bill in live sessions has not been measured.

## Limits

- **Misses.** Secrets under names that say nothing (`data`, `value`, `x`) with no recognisable shape are the weak spot: on planted validation data about half of those were found. A secret the detector misses is returned as it is.
- **An empty line cannot be hidden.** When the model's only alarm inside a multi-line secret falls on an empty line, nothing is hidden.
- **False alarms.** Placeholder passwords, example keys in documentation and long random-looking identifiers are flagged.
- **The path matters.** The model reads the file's path inside its repository. In a folder that is not a repository the path it gets is different, and a few decisions can differ.
- **Text only.** Binary files, images and archives are not scored. A file over 10 MiB is read in pieces.
- **Not a sandbox.** The model only decides which lines are hidden on the paths Harpo guards. A script that opens a file itself is outside the hook; see the set-up guide for what the gate adds.
