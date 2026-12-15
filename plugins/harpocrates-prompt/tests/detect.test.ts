import { expect, test } from 'claude-code/testing'
import { MAX_SCAN, findSecrets, replaceSpans } from '../hooks/detect'

// Synthetic values only, built from fixed patterns. These vectors diverge on purpose from regex_patterns.py: the
// legacy OpenAI rule is tightened and contextual rules are added (docs/leak-guard/DECISIONS.md).

const R = (t: string) => replaceSpans(t, findSecrets(t), (_v, ty) => `<${ty}>`)
const rand = (n: number, a = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789') => Array.from({ length: n }, (_, i) => a[(i * 7 + 3) % a.length]).join('')

test('signatures', () => {
  expect(R(`key AKIA${rand(16)} end`)).toBe('key <aws_access_key_id> end')
  expect(R(`t=ghp_${rand(36, 'abcdefghijklmnopqrstuvwxyz0123456789')}`)).toBe('t=<github_pat>')
  expect(R('class="sk-folding-cube-container"')).toBe('class="sk-folding-cube-container"')
})
test('assignments: positives', () => {
  expect(R("PGPASSWORD='hunter2abc' psql")).toBe("PGPASSWORD='<assigned_secret>' psql")
  expect(R('{"password": "correct horse 9 battery"}')).toBe('{"password": "<assigned_secret>"}')
  expect(R('{"password": "Tr0ub4dor&3"}')).toBe('{"password": "<assigned_secret>"}')
  expect(R('export API_TOKEN=ab12cd34ef56')).toBe('export API_TOKEN=<assigned_secret>')
  // How the transcript stores a ! command (found by the end-to-end run).
  expect(R('<bash-input>export API_TOKEN=ab12cd34ef56</bash-input>')).toBe('<bash-input>export API_TOKEN=<assigned_secret></bash-input>')
  expect(R('mysql --password=s3cretPass1 db')).toBe('mysql --password=<assigned_secret> db')
  expect(R('db_password: Zq9xLm2Kp7')).toBe('db_password: <assigned_secret>')
  expect(R('postgres://app:S3cr3tPw9@db.local/x')).toBe('postgres://app:<url_password>@db.local/x')
})
test('assignments: negatives (N3)', () => {
  for (const t of [
    'token = response.json()["access_token"]', 'secret_key = os.environ["X"]', 'PWD=/tmp/claude-1001', 'OLDPWD=/home/a1',
    'password: should be rotated', 'token: string', '--password PASSWORD', 'nextPageToken: abc123def456', 'max_tokens: 100000',
    'password = getpass()', 'API_TOKEN=$API_TOKEN', 'token: ${TOKEN}', 'password = "<<HARPO:password:ab12-3>>"',
    'postgres://postgres:postgres@localhost/db', 'password: changeme', 'token = "your_token_here"', 'csrf_token = a1b2c3d4e5',
    'secret = config.get_secret1()', 'path_token = ./bin/x1y2z3', 'api_key: /etc/keys/app1.pem',
    'auth_token = http://example.com/a1', 'password = hunterpass', 'pin_secret = 123456789',
    'GITHUB_TOKEN = "github_token"', '{"aws_access_key": "cloud_key"}', '"password": "Enter your password."',
    'ERR_SECRET = "[SECRET BLOCK REMOVED]"', "snippet = f'api_secret = \"{value}\"'", 'remote = f"https://probeuser:{fake_pw}@h/x"',
    'docs: postgres://user:pw@localhost/db', 'API_TOKEN=HARPO_WITHHELD_4|wc -c', 'k=AKIA|x', '{"generic_secret": "generic"}', '{"password": "correct horse battery staple"}', '"db_password": "placeholder only, not evidence of anything real"',
  ]) expect(R(t)).toBe(t)
})
test('B1: an unclosed quote never starts a bare match, typed char by char', () => {
  const full = "export PGPASSWORD='hunter2x pass1 word'"
  for (let i = 1; i < full.length; i++) expect(findSecrets(full.slice(0, i))).toEqual([])
  expect(R(full)).toBe("export PGPASSWORD='<assigned_secret>'")
})
test('PEM: block and unterminated', () => {
  const body = 'MIIEow' + rand(200, 'ABCDEFabcdef0123456789+/')
  expect(R(`-----BEGIN RSA PRIVATE KEY-----\n${body}\n-----END RSA PRIVATE KEY-----`)).toBe('-----BEGIN RSA PRIVATE KEY-----<private_key>-----END RSA PRIVATE KEY-----')
  expect(R(`x\n-----BEGIN PRIVATE KEY-----\n${body}\n`)).not.toContain(body.slice(10, 40))
})
// Linear work grows 4x when the input grows 4x and quadratic work 16x; the bound sits between, with room for a loaded
// machine. The sk- case was quadratic before the round-5 fix (0.7 s, 3 s, 14 s for 20k, 40k, 80k repeats).
for (const unit of ['sk-', 'password=', 'AKIA', 'postgres://a:', 'xoxb-1234567890-', '-----BEGIN PRIVATE KEY-----\n', '-----BEGIN PRIVATE KEY-----x\n', '-----BEGIN PRIVATE KEY-----.', '-----BEGIN PRIVATE KEY-----\n' + '\r'.repeat(200) + '.', 'token: "', '--password ']) {
  test(`adversarial repeats scan in linear time: ${JSON.stringify(unit)}`, () => {
    const time = (n: number) => { const t = performance.now(); findSecrets(unit.repeat(n)); return performance.now() - t }
    const small = Math.min(time(8000), time(8000), time(8000))
    const large = Math.min(time(32000), time(32000), time(32000))
    expect(large).toBeLessThan(Math.max(small, 5) * 9 + 80) // generous: this machine's load spikes skew small timings
  })
}
test('PEM: a lone header in long ordinary text withholds no ordinary text; an unbounded body withholds all', () => {
  const prose = 'see the docs below.\n' + 'ordinary log line here\n'.repeat(4000)
  const lone = `-----BEGIN PRIVATE KEY-----\n${prose}`
  expect(R(lone)).toBe(lone)
  const body = Array.from({ length: 200 }, () => 'MIIEow' + rand(58, 'ABCDEFabcdef0123456789+/')).join('\n')
  expect(R(`x\n-----BEGIN PRIVATE KEY-----\n${body}\nmore`)).toBe('<private_key>')
  // A lone header followed by ordinary log lines (spaces, colons, dashes) withholds nothing.
  const log = `-----BEGIN PRIVATE KEY-----\n${'2026-11-13 10:00:00 INFO started\n'.repeat(150)}`
  expect(R(log)).toBe(log)
  // CRLF line ends, a blank line after the header and double spacing: an unterminated body is still withheld.
  expect(R(`x\r\n-----BEGIN PRIVATE KEY-----\r\n${body.replace(/\n/g, '\r\n')}\r\nmore`)).toBe('<private_key>')
  const crlfShort = Array.from({ length: 10 }, (_, i) => 'MIIEow' + rand(48, 'ABCDEFabcdef0123456789+/') + i).join('\r\n')
  expect(R(`-----BEGIN PRIVATE KEY-----\r\n${crlfShort}\r\n`)).not.toContain(crlfShort.slice(0, 30))
  const lfShort = crlfShort.replace(/\r\n/g, '\n')
  expect(R(`-----BEGIN PRIVATE KEY-----\n\n${lfShort}\n`)).not.toContain(lfShort.slice(0, 30))
  expect(R(`-----BEGIN PRIVATE KEY-----\n${lfShort.replace(/\n/g, '\n\n')}\n`)).not.toContain(lfShort.slice(-30))
  // A body written as one line longer than the scan window still withholds the string; blank lines alone do not.
  const oneLine = 'MIIEow' + rand(3000, 'ABCDEFabcdef0123456789+/')
  expect(R(`k\n-----BEGIN PRIVATE KEY-----\n${oneLine}`)).toBe('<private_key>')
  const blanks = `-----BEGIN PRIVATE KEY-----\n${'\n'.repeat(150)}tail`
  expect(R(blanks)).toBe(blanks)
  // An encrypted key's header lines right after BEGIN are part of the key.
  const enc = `-----BEGIN RSA PRIVATE KEY-----\nProc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,ABCDEF0123456789\n\n${body.slice(0, 640)}\n`
  expect(R(enc)).not.toContain(body.slice(0, 40))
})
test('the scan refuses text over the cap', () => {
  expect(() => findSecrets('x'.repeat(MAX_SCAN + 1))).toThrow()
})
test('speed: 8 MB adversarial and a 64 KB draft', () => {
  const big = ('password = a1' + ' '.repeat(50) + 'AKIA' + '-----BEGIN PRIVATE KEY-----').repeat(Math.floor(MAX_SCAN / 100))
  let t = Date.now(); findSecrets(big.slice(0, MAX_SCAN)); const bigMs = Date.now() - t
  const draft = 'export TOKEN=' + 'x'.repeat(64 * 1024)
  t = Date.now(); findSecrets(draft); const draftMs = Date.now() - t
  console.log(`8MB ${bigMs} ms, 64KB draft ${draftMs} ms`)
  expect(bigMs).toBeLessThan(1000)
  expect(draftMs).toBeLessThan(50)
})
