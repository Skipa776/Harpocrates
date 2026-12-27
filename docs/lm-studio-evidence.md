> Current follow-up: the [five-scanner comparison](blog/comparison-20261108/index.html) and [database-password retention finding](blog/comparison-20261108/PASSWORD-RETENTION.md) are now measured and saved. The generated database password survived native standing approval, the full transcript and a request through the gate. The earlier no-settings-file claim was incorrect. The local-model known-format example below does not establish protection for every password.

# Collect LM Studio evidence outside the VM

This procedure is for the user's own machine. Actual local-model evidence is now saved in [bench/results/local-model-20261108](../bench/results/local-model-20261108/summary.json), alongside [controlled Claude Code receiver/transcript cases](blog/evidence-20261108/index.html). The original protocol below remains useful for the still-open GUI, environment-use and startup-file cases. The scripted Claude receiver does not perform Claude model inference.

## Keep the observations separate

Collect four kinds of evidence: the exact fake file or command; the test session's local transcript; the request body received by the local endpoint; and the formatted input passed to the local model. Model output is a fifth observation. A model failing to repeat a value does not prove it never received that value.

Use generated fake values only. Do not send real credentials, personal transcripts, authentication headers, unrelated history or your real `.bashrc`. Create a disposable project and supported isolated agent configuration. Harpo resolves its own state through the password database, so changing `HOME` alone does not isolate its installer. Verify isolation before any setup command; no instructions here authorize changing global settings automatically.

## Capture model input

Record the LM Studio version, exact local model, quantization, runtime, prompt template and API endpoint. Record Harpo's source commit/model hashes, agent version, plugin version and relevant test-only settings. Confirm local endpoint/tool-calling compatibility before running the scenarios.

LM Studio documents this command for model input/output logging:

```bash
lms log stream --source model --filter input,output --json
```

Confirm the installed `lms log stream --help` first. Save the log to a new test-owned file using your normal terminal. `--source server` is operational server logging and must not be assumed to contain the complete model-rendered prompt. [Official logging reference](https://lmstudio.ai/docs/cli/serve/log-stream).

Capture receiver request JSON separately through the local test endpoint's supported logging or an explicitly configured test recorder. If it cannot capture the body, label that observation missing; do not reconstruct it from the model's answer. Keep test endpoints on localhost. No cloud provider, paid API call or new model download is required by this plan.

## Scenario matrix

| Scenario | Question to answer |
| --- | --- |
| File permission preview, then deny | Did the fake value appear before execution? In the UI, transcript, request, model input, or none? |
| Approved built-in file read | Which artifacts retain the fake value? |
| Synthetic environment variable used without printing | Is the value absent from model input even though the process used it? |
| Printed variable or fake startup-file content | Does raw output reach the transcript and model input? |
| Harpo safe_read | Are the tool result, transcript and model input placeholders? |
| Gate only after raw output | Does the outgoing copy change while local raw output remains? |

Use the same fixture and task with protection off and on. Do not reuse a session whose earlier history already contains the value. Record exact user choices and whether each command actually executed. Do not point any read at the real `.bashrc`; a fixture with that name is sufficient for explicit reads. Testing shell-startup sourcing itself requires a separately verified disposable shell profile.

Search only artifacts created by this experiment. Anthropic documents that full session transcripts can include tool output and file contents, while prompt history stores typed prompts. That does not prove the preview-only case. [Official application-data reference](https://code.claude.com/docs/en/claude-directory#application-data).

For every artifact, record present/absent/not captured, a SHA-256, the capture method and its known truncation/filtering. An absence claim is limited to the complete bytes actually captured. Share a sanitized evidence bundle with fake fixtures, commands, versions and per-scenario results; remove authentication material even when it seems test-only. These results would describe the tested local model/agent combination, not Claude's internal model behavior or Anthropic's retention practices.
