// Finds secret values in text, in process and in time linear in the text (plus sorting the spans found), so the guard can withhold them before Claude Code
// stores or sends them. Regex only: a false positive changes what Claude reads, so every rule is anchored.
// Nothing here logs, and values never leave this module except as the spans the caller replaces.

export type Span = { readonly start: number; readonly end: number; readonly type: string }

/** Strings longer than this are not scanned; the caller withholds them whole. */
export const MAX_SCAN = 8 * 1024 * 1024

// Ported from cli/Harpocrates/detectors/regex_patterns.py (CRITICAL and HIGH). OPENAI_API_KEY_LEGACY is tightened:
// a 32+ character body with a digit and a letter, so a CSS class such as sk-folding-cube-container cannot match.
const SIGNATURES: ReadonlyArray<readonly [string, RegExp, ((match: string) => boolean)?]> = [
  ['aws_access_key_id', /\b(?:AKIA|A3T|AGPA|AIDA|AROA|AIPA|ANPA|ANVA|ASIA)[A-Z0-9]{16}\b/g],
  ['github_pat', /\b(?:gh[pousr]_[a-zA-Z0-9]{36}|github_pat_[a-zA-Z0-9]{22}_[a-zA-Z0-9]{59})\b/g],
  ['slack_token', /\bxox[pboar]-[0-9]{10,13}-[a-zA-Z0-9-]{24,48}\b/g],
  ['stripe_key', /\b[rs]k_(?:live|test)_[a-zA-Z0-9]{24,99}\b/g],
  ['openai_api_key', /\b(?:sk-[a-zA-Z0-9]{48}|sk-proj-[a-zA-Z0-9]{20}T3[a-zA-Z0-9]{20,})\b/g],
  ['anthropic_api_key', /\bsk-ant-api03-[a-zA-Z0-9_-]{93,}/g],
  ['gcp_api_key', /\bAIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z_-])/g],
  ['npm_token', /\bnpm_[a-zA-Z0-9]{36}\b/g],
  ['pypi_token', /\bpypi-[a-zA-Z0-9_-]{50,}/g],
  ['telegram_bot_token', /(?<![0-9])[0-9]{8,10}:[A-Za-z0-9_-]{35}(?![A-Za-z0-9_-])/g],
  ['slack_webhook', /\bhttps:\/\/hooks\.slack\.com\/services\/T[a-zA-Z0-9_]{8,10}\/B[a-zA-Z0-9_]{8,10}\/[a-zA-Z0-9_]{24}\b/g],
  ['discord_webhook', /\bhttps:\/\/discord\.com\/api\/webhooks\/[0-9]{17,19}\/[a-zA-Z0-9_-]{68}(?![a-zA-Z0-9_-])/g],
  ['sendgrid_api_key', /\bSG\.[a-zA-Z0-9_-]{22}\.[a-zA-Z0-9_-]{43}(?![a-zA-Z0-9_-])/g],
  ['twilio_api_key', /\bSK[0-9a-fA-F]{32}\b/g],
  ['databricks_token', /\bdapi[a-f0-9]{32}\b/g],
  ['vault_token', /\bhvs\.[a-zA-Z0-9_-]{90,}/g],
  // The whole run is matched once and the letter-and-digit test is done in code: lookaheads here were quadratic.
  ['openai_api_key', /\bsk-(?!proj-|ant-)[A-Za-z0-9_-]{32,}(?![A-Za-z0-9_-])/g, (m: string) => /[0-9]/.test(m.slice(3)) && /[A-Za-z]/.test(m.slice(3))],
]

const PEM_BEGIN = /-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----/g
const PEM_END = /-----END (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----/g
const PEM_MAX = 64 * 1024
const LINE_MAX = 1024

// scheme://user:password@host. The password is the span.
const URL_CREDS = /\b[a-zA-Z][a-zA-Z0-9+.-]{1,20}:\/\/([^\s:/@'"`<>]{1,128}):([^\s/@'"`<>]{1,256})@[^\s/'"`<>]/g
const URL_DEFAULTS = new Set(['password', 'pass', 'secret', 'postgres', 'root', 'admin', 'guest', 'user', 'changeme', 'example'])

// A key that ends with a credential word, then an operator (or a --flag and a space), then a quoted literal or a bare
// run. A bare run must end at a delimiter: `response.json()` disqualifies rather than matching `response`.
const KEY_WORD = '(?:password|passwd|pwd|secret|token|api[_-]?key|apikey|access[_-]?key|private[_-]?key|client[_-]?secret|credential)s?'
const VALUE = `(?:"([^"\\n\\\\]{6,512})"|'([^'\\n]{6,512})'|([^\\s()\\[\\]{}.,;$<>"'\`|&]{6,512})(?=$|[\\s,;)\\]}'"\`|&<>]))`
const ASSIGN = new RegExp(
  `(?<![A-Za-z0-9_])["']?([A-Za-z0-9_.-]{0,64}?${KEY_WORD})["']?\\s*(?::=|=>|=|:)\\s*${VALUE}` +
    `|(?<![A-Za-z0-9_-])--([A-Za-z0-9-]{0,64}?${KEY_WORD})(?:=| +)${VALUE}`,
  'gi',
)
const PLACEHOLDER = /^(?:<<HARPO:[A-Za-z0-9_]+:[0-9a-f]{4}(?:-\d+)?>>|HARPO_WITHHELD_\d+)$/
const REFERENCE = /^(?:\$[A-Za-z_][A-Za-z0-9_]*|\$\{[^}]*\}|%[A-Za-z_][A-Za-z0-9_]*%|\{\{.*\}\}|\{[A-Za-z_][A-Za-z0-9_.\[\]'"]*\})$/
// Identifiers and prose, not secrets: words of letters joined by space, _ . - or :, with no digit or other symbol
// ("github_token", "cloud-key", "Enter your password."), single lowercase words ("generic"), and sentences of five or
// more words (corpus run, A13). Documented miss: all-letter passwords and passphrases.
const WORDS = /^[[(<]?[A-Za-z]+(?:[ _.:-]+[A-Za-z]+)+[\])>]?[.!?]?$|^[a-z]+$/
const SENTENCE = /(?:\S+\s+){4}\S/
const DUMMY = /^(?:changeme|change_me|password|passw0rd|secret|token|example|sample|dummy|placeholder|redacted|x{3,}|\*{3,}|\.{3,}|null|none|nil|true|false|undefined|string|number|boolean|bytes|your[_-].*|<[^>]*>)$/i
// Keys that end in a credential word but name something else: the shell's working directory, and paging cursors.
const NOT_A_SECRET_KEY = /^(?:pwd|oldpwd)$|(?:page|next|continuation|sync|csrf|xsrf)_?tokens?$/i

const snake = (key: string): string => key.replace(/([a-z0-9])([A-Z])/g, '$1_$2').replace(/-/g, '_')
const KEY_NAME = new RegExp(`${KEY_WORD}$`, 'i')

/** Whether a key names a credential (assignments, flags and structured tool results). */
export const isCredentialKey = (key: string): boolean => {
  const k = snake(key.replace(/^["'-]+|["']+$/g, ''))
  return KEY_NAME.test(k) && !NOT_A_SECRET_KEY.test(k)
}

/** A quoted (or structured) value that is a real literal: not a reference, a placeholder or a dummy. */
export const isQuotedLiteral = (value: string): boolean =>
  value.length >= 6 && value.length <= 512 && !REFERENCE.test(value) && !PLACEHOLDER.test(value) && !DUMMY.test(value.trim()) &&
  !WORDS.test(value) && !SENTENCE.test(value)

/** A bare value that is a real literal: also needs a letter and a digit, and is not a path or URL. */
const isBareLiteral = (value: string): boolean =>
  isQuotedLiteral(value) && /[A-Za-z]/.test(value) && /[0-9]/.test(value) && !/^(?:\/|~\/|\.\/|http)/i.test(value)

/** A Harpo placeholder (this plugin's or safe_read's) or withheld token anywhere in a text. */
export const HAS_PLACEHOLDER = /<<HARPO:[A-Za-z0-9_]+:[0-9a-f]{4}(?:-\d+)?>>|HARPO_WITHHELD_\d+/

function pemSpans(text: string, out: Span[]): void {
  PEM_BEGIN.lastIndex = 0
  let endFrom = -1 // where the cached END search started, and what it found: one search serves every later BEGIN
  let endAt: number | null = null
  for (let m = PEM_BEGIN.exec(text); m; m = PEM_BEGIN.exec(text)) {
    const bodyStart = m.index + m[0].length
    if (endFrom < 0 || (endAt !== null && endAt < bodyStart)) {
      PEM_END.lastIndex = bodyStart
      endAt = PEM_END.exec(text)?.index ?? null
      endFrom = bodyStart
    }
    let stop: number
    let keyLines = 1 // with an END in reach, everything between is the key
    if (endAt !== null && endAt - bodyStart <= PEM_MAX) stop = endAt
    else {
      // No END in reach: take the following key-looking lines. A body still going at 100 lines or PEM_MAX cannot be
      // bounded, so the whole string is withheld; a lone header followed by ordinary text withholds only key lines.
      stop = bodyStart
      let lines = 0
      let bounded = false
      keyLines = 0 // blank lines never end the walk (CRLF ends, double spacing); only key lines make a span
      while (stop < text.length) {
        if (lines >= 100 || stop - bodyStart >= PEM_MAX) {
          bounded = keyLines > 0 // a header followed only by blank lines is not a key
          break
        }
        // Look for the line end within LINE_MAX only, so a header in a long line-less text costs a bounded scan.
        const window = text.slice(stop + 1, stop + 1 + LINE_MAX)
        const rel = window.indexOf('\n')
        if (rel === -1 && stop + 1 + LINE_MAX < text.length) {
          // A line longer than the window: a base64 run is a key body that cannot be bounded, so withhold it all;
          // anything else ends the walk.
          bounded = /^\r?\n?[A-Za-z0-9+/=]+$/.test(text.slice(stop, stop + 1 + LINE_MAX))
          keyLines += bounded ? 1 : 0
          break
        }
        const lineEnd = rel === -1 ? text.length : stop + 1 + rel
        const line = text.slice(stop, lineEnd).replace(/^\r?\n/, '').replace(/\r$/, '')
        // Key lines are base64; RFC 1421 header lines (Proc-Type: ...) only right after BEGIN.
        const blank = line === ''
        const keyLine = /^[A-Za-z0-9+/=]+$/.test(line) || (lines < 3 && /^[A-Za-z-]{1,40}: [^\n]{0,200}$/.test(line))
        if (!blank && !keyLine) break
        if (keyLine) keyLines += 1
        stop = lineEnd
        lines += 1
      }
      if (bounded) {
        out.push({ start: 0, end: text.length, type: 'private_key' })
        return
      }
    }
    if (keyLines > 0 && stop > bodyStart) out.push({ start: bodyStart, end: stop, type: 'private_key' })
    PEM_BEGIN.lastIndex = Math.max(stop, bodyStart)
  }
}

/** Every secret span in `text`, sorted and merged. Throws RangeError past MAX_SCAN (the caller withholds the text). */
export function findSecrets(text: string): Span[] {
  if (text.length > MAX_SCAN) throw new RangeError('text too large to scan')
  const found: Span[] = []
  for (const [type, rx, check] of SIGNATURES) {
    rx.lastIndex = 0
    for (let m = rx.exec(text); m; m = rx.exec(text)) {
      if (!check || check(m[0])) found.push({ start: m.index, end: m.index + m[0].length, type })
    }
  }
  pemSpans(text, found)
  URL_CREDS.lastIndex = 0
  for (let m = URL_CREDS.exec(text); m; m = URL_CREDS.exec(text)) {
    const [, user, pass] = m
    if (!user || !pass || pass.length < 4 || pass === user || URL_DEFAULTS.has(pass.toLowerCase()) || REFERENCE.test(pass) || PLACEHOLDER.test(pass)) continue
    const start = m.index + m[0].indexOf(':', m[0].indexOf('://') + 3) + 1
    found.push({ start, end: start + pass.length, type: 'url_password' })
  }
  ASSIGN.lastIndex = 0
  for (let m = ASSIGN.exec(text); m; m = ASSIGN.exec(text)) {
    const flag = m[1] === undefined
    const key = flag ? m[5]! : m[1]!
    const [q2, q1, bare] = flag ? [m[6], m[7], m[8]] : [m[2], m[3], m[4]]
    const value = q2 ?? q1 ?? bare ?? ''
    if (!isCredentialKey(key) || !(bare !== undefined ? isBareLiteral(value) : isQuotedLiteral(value))) continue
    const end = m.index + m[0].length - (bare !== undefined ? 0 : 1)
    found.push({ start: end - value.length, end, type: 'assigned_secret' })
  }
  return merge(found)
}

function merge(spans: Span[]): Span[] {
  spans.sort((a, b) => a.start - b.start || b.end - a.end)
  const out: Span[] = []
  for (const s of spans) {
    const last = out[out.length - 1]
    if (last && s.start < last.end) {
      if (s.end > last.end) out[out.length - 1] = { ...last, end: s.end }
    } else out.push(s)
  }
  return out
}

/** Replaces each span with `label(value, type)`. */
export function replaceSpans(text: string, spans: readonly Span[], label: (value: string, type: string) => string): string {
  let out = ''
  let at = 0
  for (const s of spans) {
    out += text.slice(at, s.start) + label(text.slice(s.start, s.end), s.type)
    at = s.end
  }
  return out + text.slice(at)
}
