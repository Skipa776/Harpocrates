//! Model rows: the lines of a file the Jev text model is given. A line is one when the scan has a finding on it, when
//! one of eight line patterns matches its first 32,768 characters, when it is a PEM private-key END footer, or when
//! the line before it is a PEM private-key BEGIN header. This module holds the last three rules; the pattern texts are
//! `cli/Harpocrates/ml/model_rows.py`'s, and a Python test compares the two.

use crate::{LinePieces, ScanError, piece_bytes};
use regex::{Regex, RegexSet};
use std::borrow::Cow;
use std::io::{self, BufRead};
use std::sync::OnceLock;

// The rules use explicit ASCII classes and no flags, so Python `re` and the Rust `regex` crate read them the same way
// (`\s`, `\b`, `\w` and `(?i)` differ between the two on some Unicode characters). The folded rules are matched
// against the head with ASCII A-Z lowercased; the exact rules against the head as it is.

// A keyword-named variable (bare or quoted, JSON-escaped or not), a separator, an optional call
// wrapper and quote, a value.
const ASSIGN: &str = r#"(?:pass|pwd|secret|token|key|auth|cred|api)[a-z0-9_.\-]{0,40}[\\"'`\]\) \t\n\r\f\v]{0,6}(?::=|=>|={1,3}|:)[ \t\n\r\f\v]*(?:[a-z0-9_.]{1,30}\([ \t\n\r\f\v]*)?[bruf@]{0,2}\\{0,2}["'`]?[^ \t\n\r\f\v"'`]{3,}"#;
// Command-line options: -p value, --password value, --api-key=value.
const CLI: &str = r#"(?:^|[ \t\n\r\f\v"'`])(?:-p|--?[a-z0-9_\-]{0,20}(?:pass|pwd|secret|token|key|auth|cred)[a-z0-9_\-]{0,20})[ \t\n\r\f\v=]+["']?[^ \t\n\r\f\v"'`]{3,}"#;
// Authentication schemes followed by a credential.
const SCHEME: &str = r#"(?:^|[^a-z0-9_])(?:basic|bearer|ntlm|negotiate|digest)[ \t\n\r\f\v]+["']?[a-z0-9+/=_\-.~]{8,}"#;
// SQL and call forms: IDENTIFIED BY 'x', PASSWORD('x'), password "x". The optional `(` owns the spaces after it, so
// Python's backtracking stays linear on a long run of spaces.
const CALL: &str = r#"(?:identified[ \t\n\r\f\v]+by|pass(?:word|wd)?|pwd|secret|token)[ \t\n\r\f\v]*(?:\([ \t\n\r\f\v]*)?["'][^"']{3,}["']"#;
// A keyword-named string and a string value as two arguments: ("password", "x").
const PAIR: &str = r#"(?:pass|pwd|secret|token|key|auth|cred)[a-z0-9_.\-]{0,40}\\?["'`][ \t\n\r\f\v]*,[ \t\n\r\f\v]*\\?["'`][^"'` \t\n\r\f\v]{3,}"#;
// curl -u user:password.
const CURL: &str = r#"(?:^|[^a-z0-9_])curl(?:[ \t\n\r\f\v]|[^a-z0-9_].{0,199}?[ \t\n\r\f\v])(?:-u|--user)[ \t\n\r\f\v=]+["']?[^ \t\n\r\f\v"']{3,}"#;
// JSON Web Key members.
const JWK: &str = r#"(?:^|[^A-Za-z0-9_])kty["']?[ \t\n\r\f\v]*[:=][ \t\n\r\f\v]*["']|["'](?:d|k)["'][ \t\n\r\f\v]*:[ \t\n\r\f\v]*["'][A-Za-z0-9_\-+/=]{16,}"#;
// NATS seeds.
const NKEY: &str = r#"(?:^|[^A-Za-z0-9_])S[ACNOUX][A-Z2-7]{50,60}(?:[^A-Za-z0-9_]|$)"#;
const PEM: &str = r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----";
const PEM_END: &str = r"-----END (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----";
/// The characters of a line the rules read.
const LINE_CHARS: usize = 32_768;

/// Matched against the head with ASCII A-Z lowercased.
const FOLDED_RULES: [&str; 6] = [ASSIGN, CLI, SCHEME, CALL, PAIR, CURL];
/// Matched against the head as it is.
const EXACT_RULES: [&str; 3] = [JWK, NKEY, PEM_END];

/// Every model-row pattern by its Python name, so Python can check it runs the same rules.
pub fn model_row_patterns() -> Vec<(&'static str, String)> {
    [
        ("assign", ASSIGN),
        ("cli", CLI),
        ("scheme", SCHEME),
        ("call", CALL),
        ("pair", PAIR),
        ("jwk", JWK),
        ("curl", CURL),
        ("nkey", NKEY),
        ("PEM", PEM),
        ("PEM_END", PEM_END),
    ]
    .into_iter()
    .map(|(name, pattern)| (name, pattern.to_owned()))
    .collect()
}

/// The line rules as two sets, so a line is searched once per set, and the BEGIN header.
struct Rules {
    folded: RegexSet,
    exact: RegexSet,
    begin: Regex,
}

static RULES: OnceLock<Result<Rules, String>> = OnceLock::new();

fn rules() -> Result<&'static Rules, ScanError> {
    RULES
        .get_or_init(|| {
            Ok(Rules {
                folded: RegexSet::new(FOLDED_RULES).map_err(|error| error.to_string())?,
                exact: RegexSet::new(EXACT_RULES).map_err(|error| error.to_string())?,
                begin: Regex::new(PEM).map_err(|error| error.to_string())?,
            })
        })
        .as_ref()
        .map_err(|message| {
            ScanError::new(format!("failed to compile model-row regexes: {message}"))
        })
}

/// The first LINE_CHARS characters of a line.
fn head(line: &str) -> &str {
    match line.char_indices().nth(LINE_CHARS) {
        Some((end, _)) => &line[..end],
        None => line,
    }
}

/// Whether a line's head matches a folded or an exact rule.
fn line_rule(rules: &Rules, head: &str) -> bool {
    let folded = if head.bytes().any(|byte| byte.is_ascii_uppercase()) {
        Cow::Owned(head.to_ascii_lowercase())
    } else {
        Cow::Borrowed(head)
    };
    rules.folded.is_match(&folded) || rules.exact.is_match(head)
}

/// Whether a line is a model row by the pattern rules (not by a finding); `previous` is the line before it.
pub fn model_row(line: &str, previous: Option<&str>) -> Result<bool, ScanError> {
    let rules = rules()?;
    Ok(line_rule(rules, head(line))
        || previous.is_some_and(|previous| rules.begin.is_match(head(previous))))
}

/// The 1-based numbers of the lines read from `reader` that are model rows by the pattern rules, numbered as the scan
/// numbers them. Only the first piece of a long line is read, and it holds at least LINE_CHARS characters.
pub(crate) fn rule_lines<R: BufRead>(reader: R, memory_cap: usize) -> io::Result<Vec<usize>> {
    let rules = rules().map_err(|error| io::Error::other(error.to_string()))?;
    let mut pieces = LinePieces::new(reader, piece_bytes(memory_cap));
    // Whether the line before is a BEGIN header: the same answer as `model_row(line, Some(previous))`.
    let (mut lines, mut after_begin) = (Vec::new(), false);
    while let Some(piece) = pieces.next_piece()? {
        if piece.offset > 0 {
            continue;
        }
        let line = head(&piece.text);
        if after_begin || line_rule(rules, line) {
            lines.push(piece.line);
        }
        after_begin = rules.begin.is_match(line);
    }
    Ok(lines)
}
