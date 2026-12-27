import { expect, test } from 'claude-code/testing'

import { MAX_SCAN } from '../hooks/detect'
import { PROMPT_UNCHECKED, RAN_WITHHELD, WITHHELD_ROW, WRITE_BACK, withholdInDraft } from '../hooks/guard'

// Synthetic, format-valid values built at run time; never real credentials.
const pick = (n: number, alphabet: string, seed = 5) =>
  Array.from({ length: n }, (_, i) => alphabet[(i * seed + 11) % alphabet.length]).join('')
const AWS = 'AKIA' + pick(16, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ234567')
const GH = 'ghp_' + pick(36, 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJ0123456789', 7)
const LABEL = /<<HARPO:[a-z_]+:[0-9a-f]{4}-\d+>>/

type Ran = { count: number }
// The engine beneath the guard: a tool that counts its runs and answers with `answer`.
function tool(on: never, answer: (e: Record<string, unknown>) => unknown): Ran {
  const ran = { count: 0 }
  ;(on as (event: string, hook: unknown) => void)('tool.call', (_$: unknown, e: Record<string, unknown>) => {
    ran.count += 1
    return answer(e)
  })
  return ran
}
type Call = { tool: { call: (e: object) => Promise<Record<string, unknown>> } }
const call = ($: unknown, e: object) => ($ as Call).tool.call({ tool_use_id: 'tu1', ...e })

test('a Bash call holding a secret literal is denied before it runs, with no permission prompt', async ($, on) => {
  const ran = tool(on as never, () => ({ result: { stdout: '' }, text: '' }))
  const r = await call($, { tool: 'Bash', command: `PGPASSWORD='Zq9xLm2Kp7w' psql -h db` })
  expect(ran.count).toBe(0)
  expect(String(r.deny)).toContain('input holds a secret (assigned_secret)')
  expect(JSON.stringify(r)).not.toContain('Zq9xLm2Kp7w')
})

test('an MCP call holding a signature is denied; a benign one runs', async ($, on) => {
  const ran = tool(on as never, () => ({ result: 'ok', text: 'ok' }))
  expect(String((await call($, { tool: 'mcp__x__send', body: `key ${AWS}` })).deny)).toContain('aws_access_key_id')
  expect((await call($, { tool: 'mcp__x__send', body: 'token = get_token()' })).deny).toBeUndefined()
  expect(ran.count).toBe(1)
})

test('tool output is redacted in result and text, once, keeping the shape', async ($, on) => {
  const ran = tool(on as never, () => ({
    result: { stdout: `aws_key=${AWS}\nplain line`, stderr: '', interrupted: false },
    text: `aws_key=${AWS}\nplain line`,
  }))
  const r = await call($, { tool: 'Bash', command: 'cat creds' })
  expect(ran.count).toBe(1)
  const result = r.result as Record<string, unknown>
  expect(JSON.stringify(r)).not.toContain(AWS)
  expect(String(result.stdout)).toMatch(LABEL)
  expect(String(result.stdout)).toContain('plain line')
  expect(result.interrupted).toBe(false)
  expect(String(r.text)).toMatch(LABEL)
})

test('equal values get equal labels; a benign result is returned untouched', async ($, on) => {
  tool(on as never, e => (e.command === 'twice' ? { result: `${GH} ${GH}`, text: '' } : { result: 'token = get_token()', text: 'x' }))
  const twice = String((await call($, { tool: 'Bash', command: 'twice' })).result)
  const [a, b] = twice.split(' ')
  expect(a).toMatch(LABEL)
  expect(a).toBe(b)
  expect((await call($, { tool: 'Bash', command: 'benign' })).result).toBe('token = get_token()')
})

test('structured results: a credential key has its value withheld; a reference is kept', async ($, on) => {
  tool(on as never, () => ({ result: { items: [{ apiKey: 'q8Wz3xLp9Rt2', name: 'svc', token: '${TOKEN}' }] }, text: '' }))
  const r = await call($, { tool: 'mcp__vault__list' })
  const item = (r.result as { items: Record<string, string>[] }).items[0]!
  expect(item.apiKey).toMatch(LABEL)
  expect(item.name).toBe('svc')
  expect(item.token).toBe('${TOKEN}')
})

test('a secret used as an object key withholds the whole result, after one run', async ($, on) => {
  const ran = tool(on as never, () => ({ result: { [AWS]: 'x' }, text: '' }))
  const r = await call($, { tool: 'Read', file_path: '/w/a.json' })
  expect(ran.count).toBe(1)
  expect(r.deny).toBe(RAN_WITHHELD)
})

test('a result over the per-event budget is withheld whole, after one run', async ($, on) => {
  const ran = tool(on as never, () => ({ result: 'a'.repeat(MAX_SCAN / 2 + 1), text: 'b'.repeat(MAX_SCAN / 2 + 1) }))
  const r = await call($, { tool: 'Bash', command: 'big' })
  expect(ran.count).toBe(1)
  expect(r.deny).toBe(RAN_WITHHELD)
})

test('a refusal from beneath passes through untouched', async ($, on) => {
  tool(on as never, () => ({ deny: 'blocked by a rule' }))
  expect((await call($, { tool: 'Bash', command: 'x' })).deny).toBe('blocked by a rule')
})

test('an edit that would write a placeholder back is denied; one that only matches against it is not', async ($, on) => {
  const ran = tool(on as never, () => ({ result: 'edited', text: 'edited' }))
  const placeholder = '<<HARPO:aws_access_key_id:ab12-1>>'
  expect((await call($, { tool: 'Edit', file_path: '/w/s.py', old_string: 'A=1', new_string: `K='${placeholder}'` })).deny).toBe(WRITE_BACK)
  expect((await call($, { tool: 'Write', file_path: '/w/s.py', content: 'x HARPO_WITHHELD_3' })).deny).toBe(WRITE_BACK)
  expect((await call($, { tool: 'MultiEdit', file_path: '/w/s.py', edits: [{ old_string: 'a', new_string: '<<HARPO:password:9f3c>>' }] })).deny).toBe(WRITE_BACK)
  expect((await call($, { tool: 'Edit', file_path: '/w/s.py', old_string: placeholder, new_string: 'DEBUG = False' })).deny).toBeUndefined()
  // A placeholder already in the replaced text (an edit to a file that legitimately holds one) is kept, not added.
  expect((await call($, { tool: 'Edit', file_path: '/w/t.ts', old_string: `a ${placeholder}`, new_string: `b ${placeholder}` })).deny).toBeUndefined()
  expect(ran.count).toBe(2)
})

test('AskUserQuestion runs as asked; a secret typed as an answer is withheld from the result', async ($, on) => {
  const ran = tool(on as never, e => {
    const q = (e.questions as { question: string }[])[0]!.question
    return { result: { questions: e.questions, answers: { [q]: q.startsWith('Keep') ? 'Keep secrets protected' : `use ${AWS}` } }, text: '' }
  })
  const plain = await call($, { tool: 'AskUserQuestion', questions: [{ question: 'Keep it?', header: 'H', options: [] }] })
  expect(JSON.stringify(plain)).toContain('Keep secrets protected')
  const typed = await call($, { tool: 'AskUserQuestion', questions: [{ question: 'Which key?', header: 'H', options: [] }] })
  expect(ran.count).toBe(2)
  expect(JSON.stringify(typed)).not.toContain(AWS)
})

test('image and base64 blocks: a real payload is left alone; a caption, a short or malformed payload is scanned', async ($, on) => {
  // A well-formed payload (length a multiple of 4, 1 KB or more) that holds a key-shaped run between `+` signs: a scan
  // would rewrite it, so an unchanged payload proves it was skipped.
  const filler = pick(1200, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 3)
  const raw = `${filler}+${AWS}+${filler}`
  const payload = raw + 'A'.repeat((4 - (raw.length % 4)) % 4)
  expect(payload.length % 4).toBe(0)
  tool(on as never, () => ({ result: [{ type: 'image', source: { type: 'base64', data: payload }, caption: `k ${AWS}` }], text: '' }))
  const r = await call($, { tool: 'mcp__img__get' })
  const block = (r.result as Record<string, unknown>[])[0]!
  expect((block.source as Record<string, string>).data).toBe(payload)
  expect(String(block.caption)).not.toContain(AWS)
  expect(String((await call($, { tool: 'mcp__img__put', image: { type: 'image', caption: AWS } })).deny)).toContain('aws_access_key_id')
  // A payload field that is not a base64 string is scanned like anything else.
  expect(String((await call($, { tool: 'mcp__img__put', image: { type: 'image', data: { caption: AWS } } })).deny)).toContain('aws_access_key_id')
  expect(String((await call($, { tool: 'mcp__img__put', image: { type: 'base64', data: `not base64: ${AWS}` } })).deny)).toContain('aws_access_key_id')
  // A short base64-alphabet string, or one with bad padding, is not a payload: an AWS key ID there is found.
  expect(String((await call($, { tool: 'mcp__img__put', image: { type: 'image', data: AWS } })).deny)).toContain('aws_access_key_id')
  expect(String((await call($, { tool: 'mcp__img__put', image: { type: 'image', data: AWS + '='.repeat(5) } })).deny)).toContain('aws_access_key_id')
})

test('a failure after the tool ran withholds the output and says not to re-run', async ($, on) => {
  const ran = tool(on as never, () => ({
    get result(): never {
      throw new Error('boom')
    },
    text: '',
  }))
  const r = await call($, { tool: 'Bash', command: 'git push' })
  expect(ran.count).toBe(1)
  expect(r.deny).toBe(RAN_WITHHELD)
})

// -- the prompt box ------------------------------------------------------

const type = (text: string) => {
  let draft = ''
  let cursor = 0
  for (const ch of text) {
    const out = withholdInDraft({ text: draft, inputText: ch, start: cursor, end: cursor, cursor })
    if (out === null) {
      draft = draft.slice(0, cursor) + ch + draft.slice(cursor)
      cursor += 1
    } else {
      draft = out.text.slice(0, out.start) + out.inputText + out.text.slice(out.end)
      cursor = out.cursor + out.inputText.length
    }
  }
  return draft
}

test('draft: a bare secret typed key by key leaves no tail', () => {
  const secret = 'ab12cd34ef56gh78'
  const draft = type(`export API_TOKEN=${secret} && echo done`)
  expect(draft).toMatch(/^export API_TOKEN=HARPO_WITHHELD_\d+ && echo done$/)
  expect(draft).not.toContain(secret.slice(6))
})

test('draft: a quoted secret with spaces is withheld whole when the quote closes', () => {
  const draft = type(`!export PGPASSWORD='hunter2x pass1 word' ; ls`)
  expect(draft).toMatch(/^!export PGPASSWORD='HARPO_WITHHELD_\d+' ; ls$/)
})

test('draft: a pasted signature is withheld with the caret after it; plain text is untouched', () => {
  const out = withholdInDraft({ text: 'curl -H "x: ', inputText: `${GH}" api`, start: 12, end: 12, cursor: 12 })!
  expect(out.text).toMatch(/^curl -H "x: HARPO_WITHHELD_\d+" api$/)
  expect(out.cursor).toBe(out.text.length)
  expect(out.inputText).toBe('')
  expect(withholdInDraft({ text: 'hello', inputText: ' world', start: 5, end: 5, cursor: 5 })).toBeNull()
})

test('draft: shell operators typed straight after a withheld secret are kept', () => {
  for (const [tail, expected] of [[';echo done', ';echo done'], ['|wc -c', '|wc -c'], ['&& ls', '&& ls'], [')', ')']]) {
    const draft = type(`x API_TOKEN=ab12cd34ef56gh78${tail}`)
    expect(draft).toMatch(new RegExp(`^x API_TOKEN=HARPO_WITHHELD_\\d+${expected.replace(/[|&()]/g, '\\$&')}$`))
  }
})

test('draft: text typed after moving away from a token is kept', () => {
  const out = withholdInDraft({ text: 'a HARPO_WITHHELD_1 b', inputText: 'xyz', start: 1, end: 1, cursor: 1 })
  expect(out).toBeNull()
})

test('draft: a secret before the caret shifts the caret by the label length', () => {
  const text = `k ${AWS} tail`
  const out = withholdInDraft({ text, inputText: '!', start: text.length, end: text.length, cursor: text.length })!
  expect(out.text).toMatch(/^k HARPO_WITHHELD_\d+ tail!$/)
  expect(out.cursor).toBe(out.text.length)
})

// -- prompts, commands, mentions and stored rows ------------------------

test('prompt.submit: text and context are rewritten before they go on', async ($, on) => {
  const seen: Record<string, unknown>[] = []
  on('prompt.submit' as never, ((_$: unknown, e: Record<string, unknown>) => {
    seen.push(e)
    return { text: e.text }
  }) as never)
  on('ui.toast' as never, (() => ({ value: undefined })) as never)
  await ($ as { prompt: { submit: (e: object) => Promise<unknown> } }).prompt.submit({ text: `use ${AWS} now`, context: [`k=${GH}`], origin: { kind: 'composer' } })
  expect(JSON.stringify(seen)).not.toContain(AWS)
  expect(JSON.stringify(seen)).not.toContain(GH)
  expect(String(seen[0]?.text)).toMatch(LABEL)
})

test('command.run: slash-command arguments are rewritten', async ($, on) => {
  const seen: Record<string, unknown>[] = []
  on('command.run' as never, ((_$: unknown, e: Record<string, unknown>) => {
    seen.push(e)
    return { text: 'ok' }
  }) as never)
  await ($ as { command: { run: (e: object) => Promise<unknown> } }).command.run({ command: 'compact', args: `keep ${AWS}` })
  expect(String(seen[0]?.args)).toMatch(/^keep <<HARPO:aws_access_key_id:/)
})

test('prompt.mention: a file holding a secret is kept out; a clean one or a folder passes', async ($, on) => {
  const files: Record<string, { kind: string; size: number; body?: string }> = {
    '/w/.env': { kind: 'file', size: 30, body: `AWS=${AWS}` },
    '/w/ok.txt': { kind: 'file', size: 5, body: 'hello' },
    '/w/dir': { kind: 'dir', size: 0 },
  }
  on('fs.stat' as never, ((_$: unknown, e: { path: string }) => ({ value: files[e.path] })) as never)
  on('fs.read' as never, ((_$: unknown, e: { path: string }) => ({ value: files[e.path]?.body })) as never)
  const passed: string[] = []
  on('prompt.mention' as never, ((_$: unknown, e: { path: string }) => {
    passed.push(e.path)
    return { type: 'file' }
  }) as never)
  const mention = (path: string) =>
    ($ as { prompt: { mention: (e: object) => Promise<Record<string, unknown>> } }).prompt.mention({ mention: path, path })
  const denied = await mention('/w/.env')
  expect(String(denied.deny)).toContain('holds secrets (aws_access_key_id)')
  expect(String(denied.deny)).not.toContain(AWS)
  await mention('/w/ok.txt')
  await mention('/w/dir')
  expect(passed).toEqual(['/w/ok.txt', '/w/dir'])
})

test('session.append: text and tool_result content are rewritten; tool_use is left alone', async ($, on) => {
  const seen: Record<string, unknown>[] = []
  on('session.append' as never, ((_$: unknown, e: Record<string, unknown>, next: (e: unknown) => unknown) => {
    seen.push(e)
    return next(e)
  }) as never)
  const message = {
    role: 'user',
    content: [
      { type: 'text', text: `out ${AWS}` },
      { type: 'tool_result', tool_use_id: 't', content: [{ type: 'text', text: `k=${GH}` }] },
      { type: 'tool_use', id: 'u', name: 'Bash', input: { command: 'x' } },
    ],
  }
  await ($ as { session: { append: (e: object) => Promise<unknown> } }).session.append({ message, door: 'command', origin: { kind: 'engine' }, uuid: 'u1' })
  const stored = JSON.stringify(seen)
  expect(stored).not.toContain(AWS)
  expect(stored).not.toContain(GH)
  expect(stored).toContain('"tool_use"')
})

// -- failure paths: a payload over the per-event budget is withheld, never passed raw -----------------

const HUGE = `${AWS} ` + 'x'.repeat(MAX_SCAN)

test('failure: an unscannable prompt is dropped, not sent', async ($, on) => {
  const seen: unknown[] = []
  on('prompt.submit' as never, ((_$: unknown, e: { text: string }) => (seen.push(e), { text: e.text })) as never)
  const r = await ($ as { prompt: { submit: (e: object) => Promise<Record<string, unknown>> } }).prompt.submit({ text: HUGE, origin: { kind: 'composer' } })
  expect(r.drop).toBe(PROMPT_UNCHECKED)
  expect(seen).toEqual([])
})

test('failure: an unscannable row is stored as a withheld notice with its blocks kept', async ($, on) => {
  const seen: Record<string, unknown>[] = []
  on('session.append' as never, ((_$: unknown, e: Record<string, unknown>, next: (e: unknown) => unknown) => (seen.push(e), next(e))) as never)
  const message = { role: 'user', content: [{ type: 'tool_result', tool_use_id: 't', content: HUGE }] }
  await ($ as { session: { append: (e: object) => Promise<unknown> } }).session.append({ message, door: 'tool-result', origin: { kind: 'engine' }, uuid: 'u2' })
  const stored = JSON.stringify(seen)
  expect(stored).not.toContain(AWS)
  expect(stored).toContain(WITHHELD_ROW)
  expect(stored).toContain('"tool_use_id":"t"')
})

test('failure: unscannable command arguments are answered in place, not run', async ($, on) => {
  const seen: unknown[] = []
  on('command.run' as never, ((_$: unknown, e: unknown) => (seen.push(e), { text: 'ran' })) as never)
  const r = await ($ as { command: { run: (e: object) => Promise<Record<string, unknown>> } }).command.run({ command: 'compact', args: HUGE })
  expect(r.text).toBe(PROMPT_UNCHECKED)
  expect(seen).toEqual([])
})

test('failure: an unscannable re-attached file is withheld', async ($, on) => {
  on('prompt.attachment' as never, ((_$: unknown, e: { text: string }) => ({ text: e.text })) as never)
  const r = await ($ as { prompt: { attachment: (e: object) => Promise<{ text: string }> } }).prompt.attachment({ type: 'file', text: HUGE })
  expect(r.text).toBe(WITHHELD_ROW)
})

test('failure: an unreadable or oversized mention is kept out; an image mention passes', async ($, on) => {
  const files: Record<string, { kind: string; size: number }> = {
    '/w/locked.env': { kind: 'file', size: 10 },
    '/w/huge.log': { kind: 'file', size: MAX_SCAN + 1 },
    '/w/shot.png': { kind: 'file', size: 10 },
  }
  on('fs.stat' as never, ((_$: unknown, e: { path: string }) => ({ value: files[e.path] })) as never)
  on('fs.read' as never, (() => ({ deny: 'EACCES' })) as never)
  const passed: string[] = []
  on('prompt.mention' as never, ((_$: unknown, e: { path: string }) => (passed.push(e.path), { type: 'file' })) as never)
  const mention = (path: string) =>
    ($ as { prompt: { mention: (e: object) => Promise<Record<string, unknown>> } }).prompt.mention({ mention: path, path })
  expect(String((await mention('/w/locked.env')).deny)).toContain('could not be checked')
  expect(String((await mention('/w/huge.log')).deny)).toContain('too large')
  await mention('/w/shot.png')
  expect(passed).toEqual(['/w/shot.png'])
})

test('prompt.attachment: a re-attached file is rewritten before Claude reads it; others pass untouched', async ($, on) => {
  on('prompt.attachment' as never, ((_$: unknown, e: { text: string }) => ({ text: e.text })) as never)
  const attach = (type: string, text: string) =>
    ($ as { prompt: { attachment: (e: object) => Promise<{ text: string }> } }).prompt.attachment({ type, text })
  const file = await attach('file', `GITHUB_TOKEN=${GH}\nDEBUG=1`)
  expect(file.text).not.toContain(GH)
  expect(file.text).toMatch(/GITHUB_TOKEN=<<HARPO:github_pat:/)
  expect(file.text).toContain('DEBUG=1')
  expect((await attach('date', 'Today is a date.')).text).toBe('Today is a date.')
})
