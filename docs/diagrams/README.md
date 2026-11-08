# Architecture diagrams and provenance

The two views explain filesystem scanning and the Claude hook/plugin/MCP/egress path: [CLI](cli-reviewed.html) and [Claude integration](claude-integration-reviewed.html). The plugin is a permission/allowlist interface, not a detector. A hook refusal directs the agent toward safe_read; it does not itself invoke MCP. Best-effort shell coverage, header-name exemptions and local transcript limitations are called out explicitly.

Source revision: `fd57be34b2fa9f48e773ef8a1b65b6f17760cc6c`. The original `cli.json` and `claude-integration.json` contain source references. Companion `*.provenance.json` files retain component/source mappings. Connections were derived from the referenced source calls and documentation; they are architectural explanations, not network traces.

Archify 3.2.0's automatic repository check failed because Node's `spawnSync git` reported `EPERM`, even while returning exit status 0 and the correct revision. A direct Node probe produced the same result both with and without the filter; this was not attributed solely to the wrapper. No pinned runtime code was changed. For rendering, `*.render.json` preserves the topology and labels while moving the source annotations to the companion provenance file. **Automatic Git/source verification is unavailable; source provenance is manually reviewed.**

The renderer ran under an inherited, process-local libseccomp filter that restricts fresh socket creation and connect/send syscalls. A [negative probe](../../bench/results/offline-render-probe-20261108/summary.json) observed IPv4 and IPv6 creation denied with EPERM and Unix socket creation succeeding. The unfiltered baseline had those same outcomes, so this demonstrates the effective environment restriction, not the filter's independent causal contribution. The filter changes no VM privileges. It is not a general-purpose sandbox: inherited sockets and alternate kernel interfaces are outside its claim. Inputs here are reviewed, local JSON without remote brand references.

The installed runtime is `/home/agent/.local/opt/archify/3.2.0`; the CLI resolves to its `bin/archify.mjs`. These exact commands produced the latest artifacts, with stdout, stderr, exit status and output path retained in [CLI render log](cli.render-log.json) and [integration render log](claude-integration.render-log.json):

```bash
python3 scripts/offline_exec.py archify render architecture \
  docs/diagrams/cli.render.json docs/diagrams/cli-reviewed.html --quality standard
python3 scripts/offline_exec.py archify render architecture \
  docs/diagrams/claude-integration.render.json \
  docs/diagrams/claude-integration-reviewed.html --quality standard
```

To repeat, select new output filenames and retain the new command logs. Both recorded commands exited 0 after the renderer's layout checks. SVGs in `docs/blog/assets/` are static exports of those generated figures, with a standalone XML namespace and escaped style content. `python3 bench/publication_media.py` regenerates only these owned publication assets in place and validates SVG XML. It does not overwrite benchmark evidence directories. Scripted GIFs are authored explanatory figures, not CLI/session recordings; they have PNG/text fallbacks. Their scenes distinguish exercised function paths from pending full-scanner, transcript and receiver tests.

Repeat the fresh-socket observation with `python3 bench/check_offline_render.py --out bench/results/offline-probe-new`. The probe makes no network connection and publishes the unfiltered baseline alongside the filtered result.
