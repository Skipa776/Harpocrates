# harpocrates-prompt

A Claude Code plugin that keeps the secret values it recognizes out of what
Claude Code stores and sends, on the channels listed below, and draws the Harpo
edit question as a styled card.

## Leak guard

Claude Code writes what passes through a session to plaintext files under
`~/.claude`:

- prompt history, including `!` shell commands and `/command` arguments;
- transcripts;
- the paste cache;
- saved "don't ask again" permission rules.

It also sends all of that to the model. The guard finds secret values (provider key formats, private keys, URL
passwords, and `password = "..."`-style assignments) and replaces them before
they are stored or sent:

- **The prompt box:** a secret typed (or pasted into an ordinary prompt) is
  replaced with `HARPO_WITHHELD_N` as you type, and a notice says so. This is the only point
  that reaches `!` and `/command` input before Claude Code saves it to
  history. Two limits apply:
  - drafts over 64 KB are not checked;
  - the check must finish within Claude Code's 50 ms limit for this event.
    If Claude Code skips it, which was seen once on a heavily loaded machine,
    the typing passes through and a `!` or `/command` secret can reach
    history. The transcript copy is still rewritten.
- **Submitted prompts:** rewritten before history, the paste cache, the
  transcript and the model see them.
- **Slash-command arguments:** rewritten before the transcript and the model
  see them. Their history entry is covered only by the prompt-box rewrite.
- **Tool output:** rewritten to `<<HARPO:type:id-N>>` before Claude reads
  it, which also covers the transcript's raw `toolUseResult` copy.
  - Bash and Read were run end to end, including an 11-second command.
  - MCP, PowerShell and subagent calls go through the same hook, but were not
    run end to end.
- **Files Claude Code re-attaches after `/compact`:** rewritten before
  Claude reads them. The hook rewrites the rendered `text`, the one shape
  observed; any other shape passes unchanged.
- **`@`-mentioned files** that hold secrets are not attached. Ask Claude to
  read them instead.
- **Bash, PowerShell and MCP calls whose input holds a secret literal** are
  refused before the permission dialog, so the literal is never run and never
  saved as a permission rule. Claude is told to use an environment variable.
- **Edits that would write a Harpo placeholder** into a file are refused, so
  the real value is never overwritten.

If the guard cannot check something, it withholds it. If a tool already ran,
Claude is told not to run it again. The one exception is the prompt box: a
failure there lets the typing through.

Handing Claude a literal secret on purpose is not supported. Put it in an
environment variable and refer to it by name (`$DB_PASSWORD`).

### What it cannot reach

The first group was measured with Claude Code 2.1.321; the details are in
`docs/leak-guard/EVIDENCE.md`. The second comes from Claude Code's
documentation and was not measured here.

| Measured channel | Why | What limits it |
| --- | --- | --- |
| A secret the model itself writes into a tool call | Stored before any hook can change it (the call is refused) | — |
| A `!` command still runs with `HARPO_WITHHELD_N` in place of the secret | No hook fires before bash mode runs | Use `$VAR` |
| A paste into a `!` command | Claude Code keeps the original pasted text and uses it for the history entry and the paste cache, past the prompt-box rewrite. The transcript copy is still rewritten | Type the command, or use `$VAR` |
| Large tool output spilled to `tool-results/` | Written before the hook runs; the guard does not rewrite Claude Code's files | `cleanupPeriodDays` |
| Files re-attached after `/compact`: the transcript's attachment copy, and a token-count request to the provider | No hook reaches them; Claude itself gets the rewritten text | Harpo's gate for the request |
| Pre-edit snapshots in `file-history/` | No hook | `CLAUDE_CODE_DISABLE_FILE_CHECKPOINTING=1` |
| A secret in a `!` or `/command` draft when the 50 ms check is skipped, or a draft over 64 KB | The hook fails open; it cannot block typing | — |

| Documented, not measured | Why | What limits it |
| --- | --- | --- |
| Uploads, OpenTelemetry content, `/heapdump`, debug logs, MCP config, auto memory, background-task output files, data from before install | Outside the plugin API | `DISABLE_FEEDBACK_COMMAND`, `CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY`; leave `OTEL_LOG_*` unset |
| `CLAUDE.md` and other instruction files sent with the first message | Reachable through `prompt.context`, but not handled | Keep secrets out of instruction files |
| A Harpo placeholder written back through Bash (`cat > .env <<EOF`) | The write-back check covers Edit, MultiEdit, Write and NotebookEdit only | — |
| Machines with managed settings or a Team or Enterprise login | Per the docs, Claude Code's built-in guard skips a user plugin's hooks on attachments, compaction and hook context. Not tested | — |

The detector is regex only. Besides provider formats it misses these:

- all-letter passwords and passphrases, and all-digit values;
- values under 6 characters or over 512;
- bare values containing `. $ ( ) [ ] { } < > | &`, and the part of a bare
  value after a `,` or `;` (`password=abc123,def456` withholds `abc123`
  only);
- double-quoted values with a backslash;
- prose-like values (identifiers, sentences of five or more words);
- `Authorization: Bearer` headers, JWTs and PGP key blocks;
- an unterminated private key with bare carriage-return line ends;
- a secret inside a well-formed base64 payload (1 KB or more) of an image or
  base64 block, which is left unscanned so the image is not corrupted.

Not tested:

- whether a paste into `/command` arguments bypasses the prompt-box rewrite
  the way a `!` paste does;
- whether a pasted `!` command runs with the raw value or the placeholder.

To keep no transcripts or prompt history at all, set
`CLAUDE_CODE_SKIP_PROMPT_HISTORY=1`.

## Edit question

Harpo keeps files that contain secrets out of the model's context: Claude
reads them through `mcp__harpo__safe_read`, which replaces each secret with
a placeholder. When Claude wants to **edit** such a file with its built-in tools,
the Harpo hook asks first (reads of secret files never ask). This plugin
replaces the plain permission text with a card that says which file, which kinds
of secret, and what allowing means, above a two-option choice.

The plugin only changes how the question looks and how the answer is read. It
never weakens the hook's verdict:

- Only the exact choice **Allow edits this session** allows the edit.
- **Keep secrets protected**, a dismissed question, a typed answer under "Other"
  and any error all deny, and the denial tells Claude to use `safe_read` and to
  ask you to make the edit.
- The plugin draws its card only for a real Edit, Write, MultiEdit or
  NotebookEdit call whose own file path is the one the hook's reason names, and
  only for a reason that matches the hook's wording exactly. For anything else (a
  different tool, a different path, a changed message, a verdict from a settings
  rule, a query rather than a real call) it steps aside and Claude Code shows its
  own dialog.
- The card shows the tool and the target path, and nothing else from the tool's
  input: the text being written is never drawn. Control, bidirectional and
  zero-width characters in a path are shown as `?`.

Other plugins that hook `AskUserQuestion` could answer this question on your
behalf, so install only plugins you trust.

## Requirements

The leak guard needs nothing else. The edit question and `/harpo` need the
Harpo CLI hook, because it produces the verdict the card asks about. Install
the CLI (it includes the read tool and the hooks):

```
pip install "harpo-scan[mcp]>=1.5.1"
harpo install
```

Without it the edit card and `/harpo` do nothing; the guard still runs.

## Install

In a Claude Code terminal session:

```
/plugin marketplace add Skipa776/harpocrates
/plugin install harpocrates-prompt --marketplace Skipa776/harpocrates
```

Then choose a scope. The plugin is active in that session straight away, and
under the user scope in every session after.

## Manage the allowlist from the chat box

The plugin adds a `/harpo` slash command that drives the Harpo CLI's
allowlist (the paths and names Claude may read even when they hold secrets):

```
Harpo allowlist (only you can change it; every use is logged)
/harpo allow <path>            allow one file or folder
/harpo allow --name <name>     allow a folder or file name in every project
/harpo remove <path>           remove a path
/harpo remove --name <name>    remove a name
/harpo allowlist               show the list
```

`/harpo` alone (or `help`) prints this help. A relative path is resolved
against the session's folder and a leading `~` against your home folder. Put a
path that contains spaces in quotes: `/harpo allow "My Project/.env"`.
`allow --name` for a broad name such as `src` asks you first ("Allow it
everywhere" or "Cancel"); only that exact choice goes ahead.

**Only you can change the allowlist.** `allow` and `remove` run only when you
press Enter in the chat box. Any other origin (another plugin, the SDK, the
Remote Control bridge, a run started by the model, a background task or a
schedule) gets "Only you can change the Harpo allowlist: type /harpo
in the chat box." and nothing is changed. Help and the listing change nothing,
so they run for any origin. The plugin never writes the allowlist itself: it
runs the CLI with the Python interpreter that `harpo install` recorded
(`"python"` and `"python_args"`, `-I`, `-P`, or `-E -P`, in the install record
`~/.harpo/install.json`, or `~/.harpocrates/install.json` while `~/.harpo` does not exist; the folder must be a
plain folder and the record a plain file, never a symlink, or the plugin reads nothing and does not fall back to the
other folder), as `<python> <flag> -m Harpocrates.cli allow ...` (the flags
keep the project folder and `PYTHONPATH` off the import path), started by argument list and not
through a shell, and shows its answer as plain text. It never looks for
`harpo` on your `PATH`, so a look-alike earlier in `PATH` or in a project
cannot run. With no record, or no absolute `python` in it, it replies "Run
`harpo install` first" and runs nothing. The answer is never put in front
of the model.

## What it looks like

```
╭──────────────────────────────────────────────────╮
│ 🔒 Harpo — edit a file that holds secrets  │
│ Edit  config/settings.py                         │
│ Claude wants to edit config/settings.py, which   │
│ contains secrets (api_token, password).          │
│ Allowing lets Claude read and edit this file     │
│ with built-in tools this session. Secrets the    │
│ plugin recognizes stay hidden; others go to the  │
│ provider as-is.                                  │
│ Claude can still read it with safe_read without  │
│ this.                                            │
╰──────────────────────────────────────────────────╯
Allow Claude to edit settings.py, which holds secrets?

 1. Keep secrets protected
    Claude keeps using safe_read; the file stays unedited
 2. Allow edits this session
    Built-in Read and Edit of this file this session; recognized secrets stay hidden
```

A call made by a subagent adds ` · from a subagent` to the header. The card is
kept inside the engine's row limit: when space is short the last line (the dim
hint) goes first, then part of the call line, then the left end of a long path.

## Develop

```
claude plugin validate plugins/harpocrates-prompt
claude plugin test plugins/harpocrates-prompt
```

The tests cover the following:

- **The edit card:**
  - parsing the reason;
  - each answer;
  - the cases where the plugin steps aside;
  - fitting the card;
  - that no tool input except the target path is drawn.
- **The guard:**
  - the detector's positive and negative vectors;
  - linear-time checks on adversarial input;
  - each hook;
  - the withholding path of every hook except the prompt box, which passes
    typing through by design;
  - typing a secret key by key, including shell operators typed after it.

`docs/leak-guard/e2e/leak_e2e.py` runs real Claude Code against the local mock
provider, with synthetic secrets, in print and terminal modes. It then
searches every file the session wrote:

```
python3 -B docs/leak-guard/e2e/leak_e2e.py --mode tty --plugin-dir plugins/harpocrates-prompt
```

## License

MIT, as the rest of the repository.
