# Historical synthetic CLI walkthroughs

These VHS recordings show generated fixtures, not the CredData comparison or
the current development candidate. The saved Harpo 1.3.0 scene found **14 of 15**
canaries; Gitleaks 8.30.1 found **11 of 15**. One AWS-shaped fixture is not valid
for Gitleaks' AWS rule, and a database URL and password share a detection.
Do not use this small authored scene as a scanner ranking or current accuracy
estimate. [Original counts and per-case caveats](../bench/results/demos/scan-vs-gitleaks.json).

[Scan recording](assets/demo-scan.gif) · [Protected-read recording](assets/demo-safe-read.gif).
The source tapes and CI rendering workflow remain unchanged.

For measured results and current behavior, use the [benchmark protocol](benchmark.md)
and [testing handoff](testing-handoff-20261108.md).
