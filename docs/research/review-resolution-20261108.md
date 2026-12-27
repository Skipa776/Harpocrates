# Independent code review and resolutions

Two independent Haiku reviewers read the code and documentation/architecture respectively without executing commands. Neither claimed browser or full application verification. Both reviews are now delivered; the coordinator addressed the findings below. These resolutions are not a claim that blocked experiments ran.

## Required findings

- **R1, false-pass assertions:** fixed. The evidence harness now requires the exact `PARSE` and `HEADER_SECRET` block reasons. A regression test makes each negative case return a generic scanner error and confirms `collect()` raises without publishing a summary.
- **R2, malformed scanner schemas:** fixed. TypeError and AttributeError are recorded as individual scanner failures. An end-to-end fixture CLI emits JSON null, exits nonzero, or exceeds a timeout. Each case preserves a five-scanner summary; the timeout test confirms the delayed child does not survive to write its completion marker.
- **R3, offline-filter evidence:** a baseline/filtered negative probe observed IPv4 and IPv6 socket creation returning EPERM and Unix socket creation succeeding. The baseline is also restricted; the documentation explicitly does not attribute the result solely to the wrapper. The wrapper's claim is narrowed to the covered fresh-socket/connect/send syscalls. Inherited descriptors and alternate kernel interfaces are outside that claim. No pinned Archify/runtime code or VM permissions were changed.

## Additional observations addressed

Harpo's reported scanned_files is retained where available, but equal file coverage remains unverified. Category summaries omit misleading category-relative unjudged counts; only overall unjudged counts are published. An X-only-interval-excluded sensitivity score is included. The ML-unavailable probe records the directly observed `MLVerificationError`; no inference-accuracy claim follows from it.

The reviewed synthetic run is `bench/results/publication-reviewed-20261108/`. Older artifacts are retained as history. The article's example placeholder suffixes were updated from the reviewed files; each instance uses a different random key. No real credential, session history or provider capture was read.

## Actual verification after fixes

`python3 -m unittest discover -s bench/tests -v`: eight tests passed, including the real fixture-subprocess error/timeout cases and crash-versus-specific-block regression. `python3 bench/publication_evidence.py --out bench/results/publication-reviewed-20261108`: six assertions passed, with exact parse/header block reasons and an MLVerificationError diagnostic. GIF checks passed for both 7.20-second, approximately 887-KiB scripted figures. A local HTML link/fragment check found 41 references and no missing targets. Diagram source paths exist and original/render JSON have identical nodes/relationships. `git diff --check` passed; `git diff --exit-code -- cli/Harpocrates core plugins` passed.

These checks do not validate the five real scanner CLIs, corpus reconstruction or traversal, HTTP receiver, Claude permission preview/history, outside-VM LM Studio, or browser layout. Those paths remain untested and blocked as documented.

## Documentation/evidence review resolutions

- **D1, Git LFS pointer:** confirmed. The original `model_sha256` was the pointer-file hash. Model provenance now distinguishes pointer text, expected weights hash, actual verified weights and config hash. The final preflight reports `git_lfs_pointer` and null `weights_sha256`, and the runner marks Harpo unavailable. A regression test covers this error. Public setup now requires Git LFS retrieval/hash verification. Historical preflight data is annotated, not rewritten; no download was possible.
- **D2, exact bytes:** fixed. Request artifacts no longer gain a trailing LF. Both final files' SHA-256 values were independently recomputed against the saved summary. The article labels its pretty-printed JSON as formatted for readability. Historical request directories are explicitly annotated.
- **D3, hook scope:** README/article now describe best-effort Bash parsing, script/Git-output bypasses, Codex's Bash-only hook, sandboxed permission-profile scope and absence of Claude's edit-grant card. The diagram card also notes the shell limit. The stale release-status sentence in the threat model was replaced with current checkout/evidence scope without asserting a verified release.
- **D4, unchanged file:** before/after fixture hashes are retained and checked. The final evidence run has seven assertions rather than six, and current public links/counts were updated.
- **D5, header policy:** the diagram now describes the actual name-based exemption, including matching words, provider prefixes and ChatGPT-Account-ID.
- **D6, raw observations:** bounded curl/ensurepip outputs are saved in `bench/results/environment-capture-20261108/summary.json`. Older venv and worker-shell observations are separately attributed and explicitly lack an original raw capture. No missing trace was invented.
- **D7, rendering provenance:** latest `*-reviewed.html` artifacts have exact commands, installed-runtime paths, exit codes and stdout/stderr in `*.render-log.json`. Public links target these artifacts. The renderer exited 0 for both. SVG exports were subsequently fixed to use a namespace and CDATA-escaped CSS and now parse as standalone XML.

Public protocol no longer contains internal approval/model-delegation language. The repeated-character fixture and estimated reading-rate method are explicit; code-path file-access descriptions do not claim a system-wide access trace. GIF images use lazy loading; toggling animation off returns to the static image, and reduced motion forces it. The asset generator intentionally regenerates its owned publication assets in place, not benchmark history.

The coordinator rechecked primary sources through the available web research tool on 2026-11-08: CredData's README still labels its table April 2022; its Python trufflehog3 adapter specifies 2.0.7; LM Studio documents model source/filter/json flags; Claude Code's directory page has both application-data and plaintext-storage sections. Source URLs are in the public documents. This documentation lookup did not provide executable packages or a dataset to this sandbox.

Final local checks after these fixes: ten unittest cases passed; seven production-function assertions passed; both saved body-file hashes and unchanged fixture hashes matched; both GIFs passed size/duration checks; both SVGs parsed with the SVG namespace; both recorded Archify commands exited 0. Full scanner accuracy, actual receiver/agent behavior and browser appearance remain unverified.
