// The leak guard: keeps secret values out of what Claude Code stores (history.jsonl, transcripts, paste-cache) and
// sends (the model request). Each hook covers a measured channel; docs/leak-guard/EVIDENCE.md has the probes and
// DECISIONS.md the reviewed design. Values never leave this file except as placeholders, and nothing here logs one.

import type { Hook, On } from 'claude-code'

import { HAS_PLACEHOLDER, MAX_SCAN, findSecrets, isCredentialKey, isQuotedLiteral, replaceSpans } from './detect'
import type { Span } from './detect'
import { sanitize } from './parse'

const MAX_NODES = 100_000
const MAX_DEPTH = 64
/** Drafts longer than this are not scanned: prompt.edit has 50 ms (residual, listed in the README). */
const MAX_DRAFT = 64 * 1024

/** Thrown when a payload cannot be checked within budget or names a secret in an object key: it is withheld whole. */
class Withhold extends Error {}

// Labels: <<HARPO:type:NONCE-N>> for text Claude reads, HARPO_WITHHELD_N (shell-inert) for the prompt box. N counts
// distinct values for this load of the mod, so equal values get equal labels; the nonce keeps labels from a previous
// load from looking equal. The map holds values only in this process's memory, as Claude Code itself does.
const NONCE = Array.from(crypto.getRandomValues(new Uint8Array(2)), b => b.toString(16).padStart(2, '0')).join('')
const numbers = new Map<string, number>()
function numberOf(value: string): number {
  let n = numbers.get(value)
  if (n === undefined) numbers.set(value, (n = numbers.size + 1))
  return n
}
export const placeholderFor = (value: string, type: string): string => `<<HARPO:${type}:${NONCE}-${numberOf(value)}>>`
export const withheldFor = (value: string): string => `HARPO_WITHHELD_${numberOf(value)}`

export const RAN_WITHHELD =
  'The tool ran, but Harpo withheld its output because it could not be checked for secrets. Do not run it again.'
export const NOT_CHECKED = 'Harpo could not check this call for secrets, so it was not run.'
export const WRITE_BACK =
  'Harpo blocked this edit: it would write a Harpo placeholder into the file and replace the real value. ' +
  'Leave the lines that hold secrets unchanged, or ask the user to edit them.'
export const PROMPT_UNCHECKED = 'Harpo could not check this prompt for secrets, so it was not sent. Shorten it or try again.'
export const WITHHELD_ROW = '[Harpo withheld this content: it could not be checked for secrets]'
export const inputDeny = (types: Iterable<string>): string =>
  `Harpo blocked this call: its input holds a secret (${[...types].join(', ')}). ` +
  'Use an environment variable or a secret-store reference instead of the literal value.'
export const mentionDeny = (file: string, why: string): string =>
  `Harpo kept ${sanitize(file)} out of the conversation because ${why}. ` +
  'Ask Claude to read it instead; its secret values will be withheld.'

/** Per-event work limit (A10): total characters scanned, objects visited and nesting depth. */
class Budget {
  private chars = 0
  private nodes = 0
  take(text: string): void {
    this.chars += text.length
    if (this.chars > MAX_SCAN) throw new Withhold()
  }
  node(depth: number): void {
    this.nodes += 1
    if (this.nodes > MAX_NODES || depth > MAX_DEPTH) throw new Withhold()
  }
}

/** `text` with every secret replaced by `label`; `found` collects the types. */
function scrubText(text: string, budget: Budget, found: Set<string>, label = placeholderFor): string {
  budget.take(text)
  const spans = findSecrets(text)
  if (spans.length === 0) return text
  for (const s of spans) found.add(s.type)
  return replaceSpans(text, spans, label)
}

// Image and base64 blocks: their payload (a well-formed base64 string of 1 KB or more under `data` or `base64`) is not
// text, and a scan of random base64 can match a key format and corrupt the image. Anything else, a caption, a short or
// malformed payload, is scanned as usual. Residual (README): a secret hidden inside such a payload is not scanned.
const isBinary = (o: Record<string, unknown>): boolean => o.type === 'image' || o.type === 'base64'
const BINARY_FIELDS = new Set(['data', 'base64'])
const BASE64 = /^[A-Za-z0-9+/]+={0,2}$/
const isPayload = (v: unknown): boolean => {
  if (typeof v !== 'string') return false
  const b = v.replace(/\r?\n/g, '')
  return b.length >= 1024 && b.length % 4 === 0 && BASE64.test(b)
}

/** A structured value with every secret withheld; the same object when nothing changed. Shapes are kept. */
function scrubValue(value: unknown, budget: Budget, found: Set<string>, depth = 0): unknown {
  budget.node(depth)
  if (typeof value === 'string') return scrubText(value, budget, found)
  if (Array.isArray(value)) {
    let changed = false
    const out = value.map(item => {
      const next = scrubValue(item, budget, found, depth + 1)
      changed ||= next !== item
      return next
    })
    return changed ? out : value
  }
  if (value === null || typeof value !== 'object') return value
  const binary = isBinary(value as Record<string, unknown>)
  let changed = false
  const out: Record<string, unknown> = {}
  for (const [key, item] of Object.entries(value)) {
    if (binary && BINARY_FIELDS.has(key) && isPayload(item)) {
      out[key] = item
      continue
    }
    budget.take(key)
    if (findSecrets(key).length > 0) throw new Withhold() // a secret as a key cannot be relabelled without collisions
    let next: unknown
    if (typeof item === 'string' && isCredentialKey(key) && isQuotedLiteral(item)) {
      found.add('assigned_secret')
      next = placeholderFor(item, 'assigned_secret')
    } else next = scrubValue(item, budget, found, depth + 1)
    changed ||= next !== item
    out[key] = next
  }
  return changed ? out : value
}

type Block = Record<string, unknown> & { type?: unknown }

/** A row's content with text blocks and tool_result content scrubbed; other blocks (tool_use, thinking) untouched. */
function scrubContent(content: unknown, budget: Budget, found: Set<string>): unknown {
  if (typeof content === 'string') return scrubText(content, budget, found)
  if (!Array.isArray(content)) return content
  return content.map((b: Block) => {
    if (b?.type === 'text' && typeof b.text === 'string') return { ...b, text: scrubText(b.text, budget, found) }
    if (b?.type === 'tool_result') return { ...b, content: scrubContent(b.content, budget, found) }
    return b
  })
}

/** The same shape with every text replaced by a notice; runs no detector (the failure path). */
function withheldContent(content: unknown): unknown {
  if (typeof content === 'string') return WITHHELD_ROW
  if (!Array.isArray(content)) return content
  return content.map((b: Block) => {
    if (b?.type === 'text') return { ...b, text: WITHHELD_ROW }
    if (b?.type === 'tool_result') return { ...b, content: WITHHELD_ROW }
    return b
  })
}

type Api = Parameters<Hook<'prompt.submit'>>[0]

/** Tells the person, never with a value: a toast, or a transcript notice when toasts are unavailable. */
async function tell($: Api, text: string): Promise<void> {
  try {
    await $.ui.toast(text)
  } catch {
    try {
      await $.ui.log(text)
    } catch {
      // nothing left to try; the rewrite itself already happened
    }
  }
}

const listOf = (found: Set<string>): string => [...found].join(', ')

const TOKEN_AT_END = /HARPO_WITHHELD_\d+$/
// The rest of a secret typed straight after its token: stops at whitespace, quotes and shell operators or delimiters,
// so `;`, `|`, `&&` and brackets typed next are kept.
const TAIL = /^[^\s'"`;|&()<>{}[\],]+/

/**
 * The prompt-box draft after an edit, with each secret withheld (A11). Returns null when nothing changes.
 * `text` is the draft before the edit, `inputText` the inserted text and start..end the range it replaces. Text typed
 * straight after a withheld token, up to whitespace, a quote or a shell operator, is the rest of that secret, so it
 * is dropped.
 */
export function withholdInDraft(
  e: { text: string; inputText: string; start: number; end: number; cursor: number },
): { text: string; inputText: string; start: number; end: number; cursor: number; types: Set<string> } | null {
  const before = e.text.slice(0, e.start)
  const after = e.text.slice(e.end)
  const input = TOKEN_AT_END.test(before) ? e.inputText.replace(TAIL, '') : e.inputText
  const draft = before + input + after
  if (draft.length > MAX_DRAFT) return null
  const spans: Span[] = findSecrets(draft)
  if (spans.length === 0) return input === e.inputText ? null : { ...e, inputText: input, types: new Set() }
  const caret = before.length + input.length
  let text = ''
  let at = 0
  let shift = 0
  let cursor = -1
  for (const s of spans) {
    const label = withheldFor(draft.slice(s.start, s.end))
    text += draft.slice(at, s.start) + label
    if (s.end <= caret) shift += label.length - (s.end - s.start)
    else if (s.start < caret) cursor = text.length // the caret was inside the secret: put it after the label
    at = s.end
  }
  text += draft.slice(at)
  if (cursor < 0) cursor = caret + shift
  return { text, inputText: '', start: cursor, end: cursor, cursor, types: new Set(spans.map(s => s.type)) }
}

const IMAGE = /\.(?:png|jpe?g|gif|webp|bmp|ico)$/i
const INPUT_GUARDED = (tool: string): boolean => tool === 'Bash' || tool === 'PowerShell' || tool.startsWith('mcp__')
const EDIT_TOOLS = ['Edit', 'MultiEdit', 'Write', 'NotebookEdit']

const PLACEHOLDERS = new RegExp(HAS_PLACEHOLDER.source, 'g')

/** Whether `next` would add a placeholder that `previous` does not already hold (one already in the file is kept). */
function addsPlaceholder(next: unknown, previous: unknown = ''): boolean {
  if (typeof next !== 'string') return false
  const kept = typeof previous === 'string' ? previous : ''
  return (next.match(PLACEHOLDERS) ?? []).some(p => !kept.includes(p))
}

/** Whether an edit tool's call would write a new Harpo placeholder into the file. */
function writesBack(input: Record<string, unknown>): boolean {
  const edits = Array.isArray(input.edits) ? (input.edits as Record<string, unknown>[]) : []
  return (
    addsPlaceholder(input.new_string, input.old_string) ||
    addsPlaceholder(input.content) ||
    addsPlaceholder(input.new_source) ||
    edits.some(x => addsPlaceholder(x?.new_string, x?.old_string))
  )
}

type Loose = Record<string, any> // eslint-disable-line @typescript-eslint/no-explicit-any -- engine events, checked field by field

export function registerGuard(on: On): void {
  // Typed prompts, `!` commands and `/command` arguments are saved to history.jsonl from the draft, and only this
  // event sees `!` and `/` input before that (EVIDENCE.md, probe round 2). It cannot block typing, so a failure
  // passes the edit through (residual).
  on('prompt.edit', async ($, e, next) => {
    const ev = e as unknown as Loose
    if (typeof ev.text !== 'string' || typeof ev.inputText !== 'string') return next(e)
    const changed = withholdInDraft(ev as Parameters<typeof withholdInDraft>[0])
    if (!changed) return next(e)
    const { types, ...edit } = changed
    const result = await next({ ...e, ...edit } as typeof e)
    if (types.size > 0) {
      await tell($, `Harpo withheld a secret (${listOf(types)}) from your prompt. A ! command would run with the placeholder in its place; use an environment variable instead.`)
    }
    return result
  }).catch(($, e, next) => next(e))

  // Prompts and pastes: history, paste-cache, transcript and the model all take the rewritten text.
  on('prompt.submit', async ($, e, next) => {
    const ev = e as unknown as Loose
    const found = new Set<string>()
    const budget = new Budget()
    let text: unknown
    let context: unknown
    try {
      text = typeof ev.text === 'string' ? scrubText(ev.text, budget, found) : ev.text
      context = Array.isArray(ev.context) ? ev.context.map((c: unknown) => scrubValue(c, budget, found)) : ev.context
    } catch (err) {
      if (err instanceof Withhold) return { drop: PROMPT_UNCHECKED }
      throw err
    }
    if (found.size === 0) return next(e)
    const result = await next({ ...e, text, ...(ev.context === undefined ? {} : { context }) } as typeof e)
    await tell($, `Harpo withheld a secret (${listOf(found)}) from your prompt.`)
    return result
  }).catch(($, e, next) => (next.called ? next(e) : { drop: PROMPT_UNCHECKED }))

  // Slash-command arguments reach the model and the transcript without prompt.submit (`/compact <text>`).
  on('command.run', async ($, e, next) => {
    const ev = e as unknown as Loose
    if (typeof ev.args !== 'string' || ev.args === '') return next(e)
    const found = new Set<string>()
    let args: string
    try {
      args = scrubText(ev.args, new Budget(), found)
    } catch (err) {
      if (err instanceof Withhold) return { text: PROMPT_UNCHECKED }
      throw err
    }
    return found.size === 0 ? next(e) : next({ ...e, args } as typeof e)
  }).catch(($, e, next) => (next.called ? next(e) : { text: PROMPT_UNCHECKED }))

  // An @-mentioned file is attached raw to the transcript's attachment row, past session.append (probe round 2).
  on('prompt.mention', async ($, e, next) => {
    const path = (e as unknown as Loose).path
    if (typeof path !== 'string') return next(e)
    const name = path.split(/[\\/]/).pop() || path
    let stat: { kind: string; size: number }
    try {
      stat = await $.fs.stat(path)
    } catch (error) {
      if (/ENOENT/.test(String(error))) return next(e) // missing: Claude Code reports it
      return { deny: mentionDeny(name, 'it could not be checked for secrets') }
    }
    if (stat.kind !== 'file' || IMAGE.test(name)) return next(e) // an image is attached as an image, not as text
    if (stat.size > MAX_SCAN) return { deny: mentionDeny(name, 'it is too large to check for secrets') }
    let body: string
    try {
      body = String(await $.fs.read(path))
    } catch {
      return { deny: mentionDeny(name, 'it could not be checked for secrets') }
    }
    const types = new Set(findSecrets(body).map(s => s.type))
    return types.size === 0 ? next(e) : { deny: mentionDeny(name, `it holds secrets (${listOf(types)})`) }
  }).catch(($, e, next) => (next.called ? next(e) : { deny: 'Harpo could not check that file for secrets, so it was not attached.' }))

  on('tool.call', async ($, e, next) => {
    const { tool, tool_use_id: _id, ...input } = e as unknown as Loose
    if (typeof tool !== 'string') return next(e)

    // Before the permission check (probe round 3): a denied call never reaches the dialog, so no "don't ask again"
    // rule is saved with the literal, and the command never runs with it.
    if (INPUT_GUARDED(tool)) {
      const found = new Set<string>()
      try {
        scrubValue(input, new Budget(), found)
      } catch (err) {
        if (err instanceof Withhold) return { deny: NOT_CHECKED }
        throw err
      }
      if (found.size > 0) return { deny: inputDeny(found) }
    }
    // Claude only ever sees placeholders, so writing one back would replace the real value in the file.
    if (EDIT_TOOLS.includes(tool) && writesBack(input)) return { deny: WRITE_BACK }

    const r = (await next(e)) as unknown as Loose
    if (r === null || typeof r !== 'object' || 'deny' in r) return r as Awaited<ReturnType<typeof next>>
    const found = new Set<string>()
    const budget = new Budget()
    let result: unknown
    let text: unknown
    try {
      result = 'result' in r ? scrubValue(r.result, budget, found) : undefined
      text = typeof r.text === 'string' ? scrubText(r.text, budget, found) : r.text
    } catch (err) {
      if (err instanceof Withhold) return { deny: RAN_WITHHELD }
      throw err
    }
    // Rewriting the result itself (not only the stored row) also clears the transcript's raw toolUseResult copy.
    if (found.size === 0) return r as Awaited<ReturnType<typeof next>>
    return ('result' in r ? { ...r, result, text } : { ...r, text }) as Awaited<ReturnType<typeof next>>
  }).catch(($, e, next) => ({ deny: next.called ? RAN_WITHHELD : NOT_CHECKED }))

  // What Claude reads in Claude Code's own messages, such as the files it re-attaches after /compact (probe round 5).
  // The model gets the rewritten text; the transcript row keeps its own raw copy (residual).
  on('prompt.attachment', async ($, e, next) => {
    const r = (await next(e)) as unknown as Loose
    if (r === null || typeof r !== 'object' || typeof r.text !== 'string') return r as Awaited<ReturnType<typeof next>>
    const found = new Set<string>()
    let text: string
    try {
      text = scrubText(r.text, new Budget(), found)
    } catch {
      return { ...r, text: WITHHELD_ROW } as Awaited<ReturnType<typeof next>> // could not be checked: withheld
    }
    return (found.size === 0 ? r : { ...r, text }) as Awaited<ReturnType<typeof next>>
  }).catch(($, e, next) => (next.called ? { text: WITHHELD_ROW } : next(e)))

  // Second layer for every stored row: `!` command input and output, the model's own text, notices, subagent rows.
  on('session.append', async ($, e, next) => {
    const message = (e as unknown as Loose).message as Loose | undefined
    if (!message || message.content === undefined) return next(e)
    const found = new Set<string>()
    let content: unknown
    try {
      content = scrubContent(message.content, new Budget(), found)
    } catch (err) {
      if (!(err instanceof Withhold)) throw err
      content = withheldContent(message.content)
      found.add('unchecked')
    }
    return found.size === 0 ? next(e) : next({ ...e, message: { ...message, content } } as typeof e)
  }).catch(($, e, next) => {
    if (next.called) return next(e)
    const message = (e as unknown as Loose).message as Loose | undefined
    return message ? next({ ...e, message: { ...message, content: withheldContent(message.content) } } as typeof e) : next(e)
  })
}
