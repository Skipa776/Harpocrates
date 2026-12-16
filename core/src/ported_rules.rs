//! Ported rules: detectors taken from CredSweeper, in the same form in the Rust core and the Python reference
//! (`cli/Harpocrates/detectors/ported_rules.py`). `RULES` lists the ported rules; each rule is a record and
//! its findings are appended after the line's own findings, so they never change phases 1 and 2.

use std::collections::HashSet;
use std::sync::OnceLock;

use regex::{Captures, Regex};

use crate::candidates::{Bounded, CharIndex};
use crate::{RawFinding, ScanError};

/// Raised whenever a filter's code changes, so the two engines disagree and the Python side falls back.
pub(crate) const FILTERS_REVISION: &str = "8";

/// The filter names a rule may use. A rule naming any other filter is an error when the rules are compiled.
const FILTERS: &[&str] = &[
    "ValueGrafanaServiceCheck",
    "ValueMorphemesCheck",
    "ValuePatternCheck",
];

/// The parameter that means the dynamic threshold (ValueMorphemesCheck) or pattern length (ValuePatternCheck).
const DYNAMIC: i64 = -1;

/// Upstream's dynamic threshold of ValueMorphemesCheck (threshold None), indexed by the value's bit length, capped at
/// the last entry. Same as the Python reference: max(1, x - 4) for x in range(13).
const DYNAMIC_THRESHOLDS: [i64; 13] = [1, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8];

/// The morpheme list of `ValueMorphemesCheck`, one entry per line; the Python reference reads the same file.
const MORPHEMES_TEXT: &str = include_str!("../../cli/Harpocrates/detectors/data/morphemes.txt");

/// The distinct morphemes of the list (upstream `set(read_text().split())`), split as Python's `str.split()` splits.
fn morphemes() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| {
        MORPHEMES_TEXT
            .split(is_py_space)
            .filter(|m| !m.is_empty())
            .collect()
    })
}

/// Upstream constants of `ValuePatternCheck` (CredSweeper 1.19.6, `common/constants.py`, `filters/value_pattern_check.py`).
const MAX_PATTERN_LENGTH: usize = 13; // int(MAX_LINE_LENGTH = 8000).bit_length()
const DEFAULT_PATTERN_LEN: usize = 4;
const MIN_DATA_LEN: usize = 8;

/// Whitespace as Python's `str.strip()` and `str.isspace()` see it: `char::is_whitespace()` and U+001C to U+001F.
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// One ported rule. `pattern` is Python syntax with a named group `value`, with at most a trailing look-ahead.
pub(crate) struct Rule {
    pub(crate) name: &'static str,
    pub(crate) upstream: &'static str,
    pub(crate) pattern: &'static str,
    pub(crate) min_line_len: usize,
    pub(crate) required: &'static [&'static str],
    pub(crate) filters: &'static [(&'static str, i64)],
    /// (marker name, window in lines): this rule's findings pair with a marker finding (`resolve_pairs`).
    pub(crate) near: Option<(&'static str, usize)>,
    /// The type of a signature finding that covers the same span: a finding of this rule that overlaps one is dropped
    /// (`unshadowed`), so the span has one finding and the existing name wins.
    pub(crate) shadowed_by: Option<&'static str>,
}

/// Ported from CredSweeper 1.19.6, MIT licence, credsweeper/rules/config.yaml ("PASERK Keys", "NTLM Token",
/// "Twilio Credentials", "JWK", "Grafana Service Account Token"). The TokenPattern group's ValueNumberCheck and ValueCamelCaseCheck are not ported: they
/// cannot drop a 34-character value that starts with two capitals (credsweeper/filters/value_number_check.py,
/// value_camel_case_check.py).
/// "JWK" is two records: the marker JWK_KTY (its first pattern, the kty line) is never reported; the member JWK (its
/// second pattern) is reported only with a marker within 10 lines (`resolve_pairs`). Divergence from upstream: upstream
/// pairs one member per marker and reports the marker line too; here every member that passes the filters near a
/// marker is reported. ValueSearchCheck cannot drop a pair of this rule: the marker value is at most 16 characters and
/// holds a separator outside [0-9A-Za-z_-], while the member value is at least 22 characters of [0-9A-Za-z_-].
pub(crate) const RULES: &[Rule] = &[
    Rule {
        name: "PASERK_KEYS",
        upstream: "PASERK Keys",
        pattern: r"(?P<value>k[1-4]\.(local|secret)(-pw)?\.[0-9A-Za-z_-]{15,8000})",
        min_line_len: 64,
        required: &["local", "secret"],
        filters: &[("ValuePatternCheck", -1)],
        near: None,
        shadowed_by: None,
    },
    Rule {
        name: "NTLM_TOKEN",
        upstream: "NTLM Token",
        pattern: r"(?P<value>TlRMTVNTUAA[BCD]AAAA[=0-9A-Za-z_/+-]{28,8000})(?![0-9A-Za-z_/+-])",
        min_line_len: 44,
        required: &["tlrmtvntuaa"],
        filters: &[("ValueMorphemesCheck", 2), ("ValuePatternCheck", -1)],
        near: None,
        shadowed_by: None,
    },
    Rule {
        name: "TWILIO_CREDENTIALS",
        upstream: "Twilio Credentials",
        pattern: r"(?:^|/|[^\\0-9A-Za-z+_-]|\\[0abfnrtv]|(?:%|\\x)[0-9A-Fa-f]{2}|\\[0-7]{3}|\\[Uu][0-9A-Fa-f]{4}|\x1B\[[0-9;]{0,80}m)(?P<value>(AC|AD|AL|CA|CF|CL|CN|CR|FW|IP|KS|MM|NO|PK|PN|QU|RE|SC|SD|SK|SM|TR|UT|XE|XR)([0-9A-F]{32}|[0-9a-f]{32}))(?![0-9A-Za-z_+-])",
        min_line_len: 34,
        required: &[
            "ac", "ad", "al", "ca", "cf", "cl", "cn", "cr", "fw", "ip", "ks", "mm", "no", "pk",
            "pn", "qu", "re", "sc", "sd", "sk", "sm", "tr", "ut", "xe", "xr",
        ],
        filters: &[("ValueMorphemesCheck", 2), ("ValuePatternCheck", -1)],
        near: None,
        shadowed_by: None,
    },
    Rule {
        name: "JWK_KTY",
        upstream: "JWK",
        pattern: r#"(?P<value>['\"]?\b(?P<variable>kty)[^0-9A-Za-z_-]{1,8}(RSA|EC|oct)\b['\"]?)"#,
        min_line_len: 8,
        required: &["kty"],
        filters: &[
            ("ValuePatternCheck", DYNAMIC),
            ("ValueMorphemesCheck", DYNAMIC),
        ],
        near: None,
        shadowed_by: None,
    },
    Rule {
        name: "JWK",
        upstream: "JWK",
        pattern: r#"(?P<variable>\b[dk])[^0-9A-Za-z_-]{1,8}(?P<value>[0-9A-Za-z_-]{22,8000})(?![=0-9A-Za-z_-])"#,
        min_line_len: 0,
        required: &[],
        filters: &[
            ("ValuePatternCheck", DYNAMIC),
            ("ValueMorphemesCheck", DYNAMIC),
        ],
        near: Some(("JWK_KTY", 10)),
        shadowed_by: None,
    },
    // ValueNumberCheck and ValueCamelCaseCheck are not needed: every value starts with 'x', so neither the hexadecimal
    // nor the decimal test matches, and the value holds '-', which the letters-only camel-case patterns never match.
    Rule {
        name: "SLACK_TOKEN_UPSTREAM",
        upstream: "Slack Token",
        pattern: r"(?P<value>(xapp|xox[a-z])\-[0-9A-Za-z-]{10,250})(?![0-9A-Za-z_-])",
        min_line_len: 15,
        required: &["xox", "xapp"],
        filters: &[
            ("ValueMorphemesCheck", DYNAMIC),
            ("ValuePatternCheck", DYNAMIC),
        ],
        near: None,
        shadowed_by: Some("SLACK_TOKEN"),
    },
    Rule {
        name: "GRAFANA_SERVICE_ACCOUNT_TOKEN",
        upstream: "Grafana Service Account Token",
        pattern: r"(?P<value>glsa_[0-9A-Za-z_-]{32}_[0-9A-Fa-f]{8})",
        min_line_len: 46,
        required: &["glsa_"],
        filters: &[("ValueGrafanaServiceCheck", 0)],
        near: None,
        shadowed_by: None,
    },
];

/// The (name, text) pairs of the rules, the known filter names and the filter revision, appended to `patterns()`.
pub(crate) fn records() -> Vec<(&'static str, String)> {
    records_of(RULES, FILTERS)
}

fn records_of(rules: &[Rule], filters: &[&str]) -> Vec<(&'static str, String)> {
    let mut out: Vec<(&'static str, String)> = rules
        .iter()
        .map(|rule| (rule.name, rule_text(rule, rules)))
        .collect();
    let mut names = filters.to_vec();
    names.sort_unstable();
    out.push(("_PORTED_FILTERS", names.join(",")));
    out.push(("_PORTED_MORPHEMES", morpheme_digest()));
    out.push(("_PORTED_FILTERS_REVISION", FILTERS_REVISION.to_owned()));
    out
}

/// The stale-build guard of the morpheme list, so a build with another list falls back to the Python rules.
fn morpheme_digest() -> String {
    let entries: Vec<&str> = morphemes().iter().copied().collect();
    digest_of(&entries)
}

/// 64-bit FNV-1a of the UTF-8 bytes of the entries, sorted and joined by a single `\n`, as 16 lower-case hex digits.
/// The Python reference computes the same value (`_digest_of`).
fn digest_of(entries: &[&str]) -> String {
    let mut sorted = entries.to_vec();
    sorted.sort_unstable();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in sorted.join("\n").bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// `["<upstream>","<pattern>",<min_line_len>,["<required>",...],[["<filter>",<param>],...],<near>,<is marker>]` with no
/// spaces, where <near> is null or `["<marker>",<window>]`, and non-ASCII escaped as UTF-16 `\uXXXX`, as Python's
/// `json.dumps(..., ensure_ascii=True)` writes it.
fn rule_text(rule: &Rule, rules: &[Rule]) -> String {
    let is_marker = rules
        .iter()
        .any(|other| other.near.is_some_and(|(marker, _)| marker == rule.name));
    let json = serde_json::json!([
        rule.upstream,
        rule.pattern,
        rule.min_line_len,
        rule.required,
        rule.filters,
        rule.near,
        is_marker,
        rule.shadowed_by
    ]);
    let text =
        serde_json::to_string(&json).expect("a JSON value of strings and numbers serialises");
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut units = [0u16; 2];
            for unit in c.encode_utf16(&mut units).iter() {
                out.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    out
}

struct CompiledRule {
    name: &'static str,
    min_line_len: usize,
    required: &'static [&'static str],
    pattern: Bounded,
    /// How many `\b` the Python pattern has; each is checked after the match (see `python_boundaries`).
    boundaries: usize,
    value_group: usize,
    filters: &'static [(&'static str, i64)],
}

/// The rules, compiled once with the engine.
pub(crate) struct Compiled {
    rules: Vec<CompiledRule>,
}

/// One accepted match: the rule's name, the `value` text, and its character offsets in the line.
pub(crate) struct Hit<'a> {
    pub(crate) name: &'static str,
    pub(crate) token: &'a str,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

pub(crate) fn compile(rules: &[Rule]) -> Result<Compiled, ScanError> {
    let mut compiled = Vec::with_capacity(rules.len());
    for rule in rules {
        // Upstream strips and lower-cases each needle when it loads a rule; a needle not in that form never matches.
        for needle in rule.required {
            if needle.trim_matches(is_py_space).to_lowercase() != *needle {
                return Err(ScanError::new(format!(
                    "ported rule {} has a required needle that is not stripped and lower-case",
                    rule.name
                )));
            }
        }
        // `python_boundaries` splits the pattern at `\b`: an escaped backslash before a `b`, or `\b` inside a class
        // (a backspace for Python), would be misread, so a rule with either form is refused.
        if rule.pattern.contains("\\\\b") || rule.pattern.contains("[\\b") {
            return Err(ScanError::new(format!(
                "ported rule {} has a pattern with an escaped backslash before b or a backspace in a class",
                rule.name
            )));
        }
        for (filter, param) in rule.filters {
            if !FILTERS.contains(filter) {
                return Err(ScanError::new(format!(
                    "ported rule {} names unknown filter {filter}",
                    rule.name
                )));
            }
            // ValuePatternCheck takes DYNAMIC (upstream passes none: the pattern length depends on the value);
            // ValueGrafanaServiceCheck takes no parameter, so 0; ValueMorphemesCheck takes DYNAMIC or a non-negative
            // threshold. Any other parameter is refused.
            let valid = match *filter {
                "ValuePatternCheck" => *param == DYNAMIC,
                "ValueGrafanaServiceCheck" => *param == 0,
                _ => *param == DYNAMIC || *param >= 0,
            };
            if !valid {
                return Err(ScanError::new(format!(
                    "ported rule {} gives filter {filter} the parameter {param}, which is not valid for it",
                    rule.name
                )));
            }
        }
        if let Some((marker, _)) = rule.near {
            let known = rules.iter().any(|other| other.name == marker);
            if !known {
                return Err(ScanError::new(format!(
                    "ported rule {} is paired with an unknown marker",
                    rule.name
                )));
            }
        }
        let pattern = Bounded::new(&python_boundaries(rule.pattern)).map_err(|error| {
            ScanError::new(format!(
                "ported rule {} does not compile: {error}",
                rule.name
            ))
        })?;
        let value_group = pattern
            .body()
            .capture_names()
            .position(|group| group == Some("value"))
            .ok_or_else(|| {
                ScanError::new(format!("ported rule {} has no value group", rule.name))
            })?;
        compiled.push(CompiledRule {
            name: rule.name,
            min_line_len: rule.min_line_len,
            required: rule.required,
            pattern,
            boundaries: rule.pattern.matches("\\b").count(),
            value_group,
            filters: rule.filters,
        });
    }
    Ok(Compiled { rules: compiled })
}

impl Compiled {
    /// Whether `kind` is the type name of one of these rules; its findings are not model-row lines.
    pub(crate) fn is_ported(&self, kind: &str) -> bool {
        self.rules.iter().any(|rule| rule.name == kind)
    }

    /// Every accepted match of every rule on the raw line, in rule order then line order. As upstream, the length
    /// limit counts the stripped line in characters and `required` is matched in its lower-case form.
    pub(crate) fn hits<'a>(&self, line: &'a str) -> Vec<Hit<'a>> {
        let mut out = Vec::new();
        let stripped = line.trim_matches(is_py_space);
        let stripped_chars = stripped.chars().count();
        let lower = stripped.to_lowercase();
        for rule in &self.rules {
            let required = rule.required.is_empty()
                || rule.required.iter().any(|needle| lower.contains(needle));
            if stripped_chars < rule.min_line_len || !required {
                continue;
            }
            // CharIndex only moves forward, and spans come in order, so each rule starts its own walk.
            let mut index = CharIndex::new(line);
            let spans = rule
                .pattern
                .spans_checked(line, rule.value_group, |captures| {
                    boundaries_hold(line, captures, rule.boundaries)
                });
            for (start, end) in spans {
                let token = &line[start..end];
                if rule
                    .filters
                    .iter()
                    .all(|(filter, param)| accepts(filter, *param, token))
                {
                    out.push(Hit {
                        name: rule.name,
                        token,
                        start: index.at(start),
                        end: index.at(end),
                    });
                }
            }
        }
        out
    }
}

/// The Python pattern with each `\b` replaced by an empty group `wbK`, so the position is in the match's captures.
///
/// The regex crate's `\b` uses its own Unicode word set, which differs from Python's `re` (Python: `str.isalnum()` or
/// `_`). `boundaries_hold` applies Python's test after the match instead.
fn python_boundaries(python: &str) -> String {
    let mut out = String::new();
    let mut parts = python.split("\\b");
    out.push_str(parts.next().unwrap_or(""));
    for (index, part) in parts.enumerate() {
        out.push_str(&format!("(?P<wb{index}>)"));
        out.push_str(part);
    }
    out
}

/// Whether each of the `count` recorded boundaries of a match is a boundary for Python: the characters on its two sides
/// are one word and one non-word character (the start and the end of the line are non-word). The word class is
/// `[\p{L}\p{N}_]`, which equals Python's `str.isalnum() or "_"` on every code point of Unicode 15.0.0 (Python 3.12.3).
/// Each engine carries its own Unicode tables (the regex crate's, and those of the Python that runs: 13.0 for Python
/// 3.10 up to 16.0 for 3.14), so a letter or number assigned in a newer version can be a word character in one engine
/// only. The class is not pinned to one version because the supported Pythons differ among themselves.
fn boundaries_hold(text: &str, captures: &Captures, count: usize) -> bool {
    (0..count).all(|index| {
        let at = captures
            .name(&format!("wb{index}"))
            .expect("a recorded boundary always participates in the match")
            .start();
        python_word(text[..at].chars().next_back()) != python_word(text[at..].chars().next())
    })
}

/// Whether `c` is a word character for Python's `re`: a letter or number of any kind, or the underscore.
fn python_word(c: Option<char>) -> bool {
    static WORD: OnceLock<Regex> = OnceLock::new();
    let word =
        WORD.get_or_init(|| Regex::new(r"^[\p{L}\p{N}_]$").expect("the word class compiles"));
    c.is_some_and(|c| word.is_match(c.encode_utf8(&mut [0; 4])))
}

/// Whether `kind` is the marker of a paired rule (its findings are never reported).
fn is_marker(kind: &str) -> bool {
    RULES
        .iter()
        .any(|rule| rule.near.is_some_and(|(marker, _)| marker == kind))
}

/// Whether `kind` is a rule paired with a marker (its findings are kept only near one).
fn is_member(kind: &str) -> bool {
    RULES
        .iter()
        .any(|rule| rule.name == kind && rule.near.is_some())
}

/// Pairs the member findings with their marker: drops every marker finding, and every member finding with no marker
/// finding of its marker within its window (`abs(member line - marker line) <= window`, the same line counts). Other
/// findings keep their order; a list with no paired type is returned unchanged.
pub(crate) fn resolve_pairs(findings: Vec<RawFinding>) -> Vec<RawFinding> {
    if !findings
        .iter()
        .any(|finding| is_marker(&finding.kind) || is_member(&finding.kind))
    {
        return findings;
    }
    let keep: Vec<bool> = {
        let marker_lines: Vec<(&str, usize)> = findings
            .iter()
            .filter(|finding| is_marker(&finding.kind))
            .map(|finding| (finding.kind.as_str(), finding.line))
            .collect();
        findings
            .iter()
            .map(|finding| {
                if is_marker(&finding.kind) {
                    return false;
                }
                match RULES
                    .iter()
                    .find(|rule| rule.name == finding.kind)
                    .and_then(|rule| rule.near)
                {
                    Some((marker, window)) => marker_lines.iter().any(|&(name, line)| {
                        name == marker && finding.line.abs_diff(line) <= window
                    }),
                    None => true,
                }
            })
            .collect()
    };
    findings
        .into_iter()
        .zip(keep)
        .filter_map(|(finding, kept)| kept.then_some(finding))
        .collect()
}

/// The ported findings of one line that no finding of `existing` shadows. A ported rule with `shadowed_by = X` is
/// dropped when a finding of type X among `existing` covers its span, so each span has one finding and the existing
/// name wins. Other findings keep their order. `existing` and `ported` must use the same offsets: the same line.
pub(crate) fn unshadowed(existing: &[RawFinding], ported: Vec<RawFinding>) -> Vec<RawFinding> {
    if existing.is_empty() {
        return ported;
    }
    ported
        .into_iter()
        .filter(|finding| {
            let shadow = RULES
                .iter()
                .find(|rule| rule.name == finding.kind)
                .and_then(|rule| rule.shadowed_by);
            match shadow {
                Some(kind) => !existing
                    .iter()
                    .any(|other| other.kind == kind && covers(other, finding)),
                None => true,
            }
        })
        .collect()
}

/// Whether `existing` covers the span of `ported`. Both spans are target-relative on the same line, so they overlap
/// when neither ends before the other starts. With a missing offset, the tokens decide: one contains the other.
fn covers(existing: &RawFinding, ported: &RawFinding) -> bool {
    match (
        existing.token_start,
        existing.token_end,
        ported.token_start,
        ported.token_end,
    ) {
        (Some(es), Some(ee), Some(ps), Some(pe)) => es < pe && ps < ee,
        _ => ported.token.contains(&existing.token) || existing.token.contains(&ported.token),
    }
}

/// Whether a filter keeps a value (parameters are checked in compile).
fn accepts(filter: &str, param: i64, value: &str) -> bool {
    match filter {
        "ValuePatternCheck" => value_pattern_accepts(value),
        "ValueMorphemesCheck" => value_morphemes_accepts(value, param),
        "ValueGrafanaServiceCheck" => value_grafana_service_accepts(value),
        _ => false,
    }
}

/// Ported from CredSweeper 1.19.6, MIT licence, credsweeper/filters/value_grafana_service_check.py: keeps the value when
/// the CRC-32 of the text before its last 9 characters equals its last 8 characters read as little-endian hexadecimal.
/// Any error (a non-ASCII value, a bad checksum) drops the value, as upstream's suppressed exception does.
fn value_grafana_service_accepts(value: &str) -> bool {
    if !value.is_ascii() || value.len() < 9 {
        return false;
    }
    let (data, tail) = (&value[..value.len() - 9], &value[value.len() - 8..]);
    // from_str_radix reads the tail as a big-endian number; the little-endian reading of its bytes is its byte swap.
    u32::from_str_radix(tail, 16)
        .is_ok_and(|checksum| checksum.swap_bytes() == crc32(data.as_bytes()))
}

/// CRC-32 as zlib and Python's binascii.crc32 compute it: reflected polynomial 0xEDB88320, initial value and final
/// XOR 0xFFFFFFFF. Bitwise, so no table and no dependency.
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 == 1 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// Ported from CredSweeper 1.19.6, MIT licence, credsweeper/filters/value_morphemes_check.py and
/// credsweeper/common/keyword_checklist.py (check_morphemes): keeps the value when at most `threshold` distinct
/// morphemes of the list are substrings of its lower-case form.
fn value_morphemes_accepts(value: &str, threshold: i64) -> bool {
    let threshold = if threshold == DYNAMIC {
        dynamic_threshold(value.chars().count())
    } else {
        threshold
    };
    let lower = value.to_lowercase();
    let count = morphemes()
        .iter()
        .filter(|morpheme| lower.contains(*morpheme))
        .count();
    (count as i64) <= threshold
}

/// Upstream's dynamic threshold for a value of `length` characters: indexed by the bit length of the length (Python
/// `len(value).bit_length()`), past the end of the list the last entry.
fn dynamic_threshold(length: usize) -> i64 {
    let bit_length = (usize::BITS - length.leading_zeros()) as usize;
    DYNAMIC_THRESHOLDS[bit_length.min(DYNAMIC_THRESHOLDS.len() - 1)]
}

/// Ported from CredSweeper 1.19.6, MIT licence, credsweeper/filters/value_pattern_check.py (dynamic pattern length).
/// Returns true to keep the value; upstream's `run` returns true to reject it.
fn value_pattern_accepts(value: &str) -> bool {
    let chars: Vec<char> = value.chars().collect();
    let length = chars.len();
    let bit = ((usize::BITS - length.leading_zeros()) as usize).max(DEFAULT_PATTERN_LEN);
    if MAX_PATTERN_LENGTH < bit {
        return true; // huge values may contain anything
    }
    if length < bit {
        return false; // too short
    }
    if check_val(&chars, bit) {
        return false;
    }
    !(2 * bit <= length && duple_check(&chars, bit))
}

/// Upstream `check_val`: an equal run, then an ascending run, then a descending run, each of exactly `bit` characters.
fn check_val(chars: &[char], bit: usize) -> bool {
    equal_run(chars, bit) || monotone_run(chars, bit, false) || monotone_run(chars, bit, true)
}

/// A run of at least `bit` equal characters. For `bit` >= MIN_DATA_LEN the run may not be whitespace, `A`, `/` or `_`
/// (upstream `([^\sA/_])\1{n,}`); below it may not be whitespace (upstream `(\S)\1{n,}`).
fn equal_run(chars: &[char], bit: usize) -> bool {
    let mut run = 0;
    let mut previous = None;
    for &c in chars {
        run = if previous == Some(c) { run + 1 } else { 1 };
        previous = Some(c);
        let excluded = bit >= MIN_DATA_LEN && matches!(c, 'A' | '/' | '_');
        if run >= bit && !is_py_space(c) && !excluded {
            return true;
        }
    }
    false
}

/// A run of exactly `bit` characters, each one code point above the last (`descending` false) or below it.
fn monotone_run(chars: &[char], bit: usize, descending: bool) -> bool {
    let mut count = 1;
    for pair in chars.windows(2) {
        let (first, second) = (u32::from(pair[0]) as i64, u32::from(pair[1]) as i64);
        let step = if descending {
            first - second
        } else {
            second - first
        };
        if step == 1 {
            count += 1;
            if count == bit {
                return true;
            }
        } else {
            count = 1;
        }
    }
    false
}

/// Upstream `duple_pattern_check`: the even-index and the odd-index characters each contain a run.
fn duple_check(chars: &[char], bit: usize) -> bool {
    let even: Vec<char> = chars.iter().step_by(2).copied().collect();
    let odd: Vec<char> = chars.iter().skip(1).step_by(2).copied().collect();
    check_val(&even, bit) && check_val(&odd, bit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Engine, Evidence, RawFinding, ScanOptions, finding_lines, scan_line, scan_reader,
        scan_target, scan_text_in,
    };
    use std::io::BufReader;

    const MADE_UP: Rule = Rule {
        name: "SYNTHETIC_TOKEN",
        upstream: "Synthetic Rule",
        pattern: r"(?P<value>synthetic-[0-9]{4})(?![0-9])",
        min_line_len: 12,
        required: &["synthetic"],
        filters: &[],
        near: None,
        shadowed_by: None,
    };

    /// The expected (token, start, end) entries of one line.
    type Spans = [(&'static str, usize, usize)];

    /// The same table as `cli/tests/test_ported_rules.py`: each line with its expected (token, start, end) in the
    /// line's scan target (the line trimmed and without its comment prefix).
    const SHARED_TABLE: &[(&str, &Spans)] = &[
        ("synthetic-0001", &[("synthetic-0001", 0, 14)]),
        ("    token = synthetic-0001", &[("synthetic-0001", 8, 22)]),
        ("# synthetic-0001 note", &[("synthetic-0001", 0, 14)]),
        ("\t// synthetic-0001", &[("synthetic-0001", 0, 14)]),
        ("é synthetic-0001", &[("synthetic-0001", 2, 16)]),
        (
            "x synthetic-0001 and synthetic-0002",
            &[("synthetic-0001", 2, 16), ("synthetic-0002", 21, 35)],
        ),
        ("synthetic-00012", &[]),
    ];

    fn made_up() -> Compiled {
        compile(&[MADE_UP]).expect("the made-up rule compiles")
    }

    fn engine_with_made_up() -> Engine {
        Engine::compile_with(&[MADE_UP]).expect("the engine with the made-up rule compiles")
    }

    fn tokens(hits: &[Hit<'_>]) -> Vec<(&'static str, String, usize, usize)> {
        hits.iter()
            .map(|hit| (hit.name, hit.token.to_owned(), hit.start, hit.end))
            .collect()
    }

    /// The made-up rule's findings as (token, token_start, token_end).
    fn synthetic(findings: &[RawFinding]) -> Vec<(String, usize, usize)> {
        findings
            .iter()
            .filter(|finding| finding.kind == "SYNTHETIC_TOKEN")
            .map(|finding| {
                (
                    finding.token.clone(),
                    finding.token_start.expect("a ported finding has a start"),
                    finding.token_end.expect("a ported finding has an end"),
                )
            })
            .collect()
    }

    #[test]
    fn records_text_joins_the_rule_fields() {
        let rule = Rule {
            name: "SYNTHETIC_TOKEN",
            upstream: "Synthetic é",
            pattern: "(?P<value>a+)",
            min_line_len: 10,
            required: &["x", "y"],
            filters: &[("len", 3), ("other", -1)],
            near: None,
            shadowed_by: None,
        };
        assert_eq!(
            records_of(&[rule], &["other", "len"]),
            vec![
                (
                    "SYNTHETIC_TOKEN",
                    r#"["Synthetic \u00e9","(?P<value>a+)",10,["x","y"],[["len",3],["other",-1]],null,false,null]"#.to_owned()
                ),
                ("_PORTED_FILTERS", "len,other".to_owned()),
                ("_PORTED_MORPHEMES", morpheme_digest()),
                ("_PORTED_FILTERS_REVISION", "8".to_owned()),
            ]
        );
    }

    #[test]
    fn a_unit_separator_before_the_value_is_whitespace_in_the_length_check() {
        const LONG: Rule = Rule {
            pattern: r"(?P<value>synthetic-[0-9]{4})",
            min_line_len: 64,
            ..MADE_UP
        };
        let compiled = compile(&[LONG]).expect("compiles");
        // U+001F then 63 characters: the stripped line has 63 characters, under the limit; with 64 it passes.
        let under = format!("\u{1f}synthetic-0001{}", "x".repeat(49));
        let at = format!("\u{1f}synthetic-0001{}", "x".repeat(50));
        assert_eq!(under.trim_matches(is_py_space).chars().count(), 63);
        assert!(compiled.hits(&under).is_empty());
        assert_eq!(compiled.hits(&at).len(), 1);
    }

    #[test]
    fn a_required_needle_that_is_not_stripped_and_lower_case_is_refused_when_compiled() {
        const UPPER: Rule = Rule {
            required: &["Secret"],
            ..MADE_UP
        };
        const PADDED: Rule = Rule {
            required: &[" local"],
            ..MADE_UP
        };
        const TRAILING: Rule = Rule {
            required: &["local\t"],
            ..MADE_UP
        };
        for rule in [UPPER, PADDED, TRAILING] {
            let error = compile(&[rule])
                .err()
                .expect("a needle not in stripped lower-case form is refused");
            assert!(
                error.to_string().contains("ported rule SYNTHETIC_TOKEN has a required needle that is not stripped and lower-case"),
                "{error}"
            );
        }
    }

    #[test]
    fn min_line_len_counts_the_limit_itself() {
        // "synthetic-0001" is 14 characters: the limit itself passes, one more character above it does not.
        const AT_LIMIT: Rule = Rule {
            min_line_len: 14,
            ..MADE_UP
        };
        const ABOVE_LIMIT: Rule = Rule {
            min_line_len: 15,
            ..MADE_UP
        };
        let at = compile(&[AT_LIMIT]).expect("compiles");
        let above = compile(&[ABOVE_LIMIT]).expect("compiles");
        assert_eq!(at.hits("synthetic-0001").len(), 1);
        assert!(above.hits("synthetic-0001").is_empty());
    }

    #[test]
    fn required_substring_must_be_present() {
        const CODE_ONLY: Rule = Rule {
            pattern: r"(?P<value>[0-9]{4})",
            min_line_len: 4,
            required: &["code"],
            ..MADE_UP
        };
        let compiled = compile(&[CODE_ONLY]).expect("compiles");
        assert_eq!(compiled.hits("code 0001").len(), 1);
        assert!(compiled.hits("count 0001").is_empty());
    }

    #[test]
    fn a_rule_without_required_substrings_has_no_such_condition() {
        const NO_REQUIRED: Rule = Rule {
            required: &[],
            ..MADE_UP
        };
        let compiled = compile(&[NO_REQUIRED]).expect("compiles");
        assert_eq!(compiled.hits("value synthetic-0001").len(), 1);
    }

    #[test]
    fn two_matches_on_one_line_give_two_hits() {
        let compiled = made_up();
        let hits = compiled.hits("synthetic-0001 and synthetic-0002");
        assert_eq!(
            tokens(&hits),
            vec![
                ("SYNTHETIC_TOKEN", "synthetic-0001".to_owned(), 0, 14),
                ("SYNTHETIC_TOKEN", "synthetic-0002".to_owned(), 19, 33),
            ]
        );
    }

    #[test]
    fn trailing_look_ahead_rejects_a_longer_match() {
        let compiled = made_up();
        assert!(compiled.hits("synthetic-00012").is_empty());
        assert_eq!(compiled.hits("synthetic-0001x").len(), 1);
    }

    #[test]
    fn offsets_are_characters_after_a_non_ascii_prefix() {
        let compiled = made_up();
        // "é" is two bytes and one character, so the match starts at byte 3 and character 2, and ends at character 16.
        let line = "é synthetic-0001";
        let hits = compiled.hits(line);
        assert_eq!(
            tokens(&hits),
            vec![("SYNTHETIC_TOKEN", "synthetic-0001".to_owned(), 2, 16)]
        );
    }

    #[test]
    fn an_unknown_filter_is_an_error_when_the_rules_are_compiled() {
        const FILTERED: Rule = Rule {
            filters: &[("no_such_filter", 1)],
            near: None,
            ..MADE_UP
        };
        let error = compile(&[FILTERED])
            .err()
            .expect("an unknown filter is refused");
        assert!(error.to_string().contains("no_such_filter"), "{error}");
    }

    #[test]
    fn a_rule_without_a_value_group_is_refused_when_compiled() {
        const NO_VALUE: Rule = Rule {
            pattern: r"synthetic-[0-9]{4}",
            ..MADE_UP
        };
        let error = compile(&[NO_VALUE])
            .err()
            .expect("a rule without a value group is refused");
        assert!(
            error
                .to_string()
                .contains("ported rule SYNTHETIC_TOKEN has no value group"),
            "{error}"
        );
    }

    #[test]
    fn a_pattern_that_does_not_compile_is_refused_when_compiled() {
        const BROKEN: Rule = Rule {
            pattern: r"(?P<value>synthetic-[0-9",
            ..MADE_UP
        };
        let error = compile(&[BROKEN])
            .err()
            .expect("a pattern that does not compile is refused");
        assert!(
            error
                .to_string()
                .contains("ported rule SYNTHETIC_TOKEN does not compile"),
            "{error}"
        );
    }

    #[test]
    fn the_shipped_rules_end_with_the_filter_and_revision_records_and_ignore_a_benign_line() {
        let all = records();
        let tail = &all[all.len() - 3..];
        assert_eq!(
            tail,
            [
                (
                    "_PORTED_FILTERS",
                    "ValueGrafanaServiceCheck,ValueMorphemesCheck,ValuePatternCheck".to_owned()
                ),
                ("_PORTED_MORPHEMES", "125828dcf0f8751f".to_owned()),
                ("_PORTED_FILTERS_REVISION", "8".to_owned()),
            ]
        );
        let compiled = compile(RULES).expect("the shipped rules compile");
        assert!(
            compiled
                .hits("synthetic-0001 AKIAIOSFODNN7EXAMPLE")
                .is_empty()
        );
    }

    #[test]
    fn the_morpheme_filter_keeps_a_value_with_at_most_the_threshold_of_distinct_morphemes() {
        let morphemes = morphemes();
        assert_eq!(morphemes.len(), 1605);
        // A value containing no morpheme is kept at threshold 0; with two morphemes it is kept at 2 and dropped at 1.
        let mut one_of: Vec<&str> = morphemes.iter().copied().filter(|m| m.len() >= 4).collect();
        one_of.sort_unstable();
        let first = one_of[0];
        let second = one_of
            .iter()
            .copied()
            .find(|m| !first.contains(*m) && !m.contains(first))
            .expect("a second");
        assert!(value_morphemes_accepts("zzzzzzzzzzzzzzzzzzzz", 0));
        assert!(value_morphemes_accepts(
            &format!("{first}{}", "Q".repeat(9)),
            1
        ));
        let two = format!("{first}{second}{}", "Q".repeat(9));
        assert!(!value_morphemes_accepts(&two, 1));
        assert!(value_morphemes_accepts(&two, 2));
        // Case is checked in one direction only: the value is lower-cased, and the entries are lower-case by
        // construction (the list is lower-case), so an upper-case entry cannot occur and needs no test.
        assert!(!value_morphemes_accepts(&two.to_uppercase(), 1));
        assert!(value_morphemes_accepts(&two.to_uppercase(), 2));
    }

    fn finding(kind: &str, line: usize) -> RawFinding {
        RawFinding {
            kind: kind.to_owned(),
            line,
            snippet: String::new(),
            token: String::new(),
            token_start: None,
            token_end: None,
            evidence: crate::Evidence::Regex,
            severity: "info".to_owned(),
            confidence: 0.5,
            entropy: 0.0,
            in_comment: None,
            var_name: None,
            context: None,
        }
    }

    #[test]
    fn the_dynamic_threshold_changes_at_each_power_of_two_of_the_length() {
        let table = [
            (0, 1),
            (21, 1),
            (22, 1),
            (31, 1),
            (32, 2),
            (43, 2),
            (63, 2),
            (64, 3),
            (86, 3),
            (127, 3),
            (128, 4),
            (172, 4),
            (255, 4),
            (256, 5),
            (342, 5),
            (511, 5),
            (512, 6),
            (1023, 6),
            (1024, 7),
            (2047, 7),
            (2048, 8),
            (4095, 8),
            (4096, 8),
            (usize::MAX, 8),
        ];
        for (length, expected) in table {
            assert_eq!(dynamic_threshold(length), expected, "length {length}");
        }
    }

    #[test]
    fn the_dynamic_morpheme_filter_drops_two_morphemes_below_length_32_and_keeps_them_from_32() {
        let mut short: Vec<&str> = morphemes()
            .iter()
            .copied()
            .filter(|m| m.len() >= 4)
            .collect();
        short.sort_unstable_by_key(|m| (m.len(), *m));
        let first = short[0];
        let second = short
            .iter()
            .copied()
            .find(|m| !first.contains(*m) && !m.contains(first))
            .expect("a second");
        for length in [22, 31, 32, 43, 63] {
            let value = format!(
                "{first}{second}{}",
                "Q".repeat(length - first.len() - second.len())
            );
            assert_eq!(value.chars().count(), length);
            assert_eq!(
                value_morphemes_accepts(&value, DYNAMIC),
                length >= 32,
                "length {length}"
            );
        }
    }

    #[test]
    fn the_resolver_drops_markers_and_keeps_members_within_ten_lines_of_a_marker() {
        let findings = vec![
            finding("JWK_KTY", 10),
            finding("JWK", 1),
            finding("JWK", 0),
            finding("AKIA", 3),
            finding("JWK", 20),
            finding("JWK", 21),
            finding("JWK", 22),
            finding("JWK_KTY", 30),
            finding("JWK", 19),
        ];
        let kept: Vec<(String, usize)> = resolve_pairs(findings)
            .into_iter()
            .map(|f| (f.kind, f.line))
            .collect();
        assert_eq!(
            kept,
            vec![
                ("JWK".to_owned(), 1),
                ("JWK".to_owned(), 0),
                ("AKIA".to_owned(), 3),
                ("JWK".to_owned(), 20),
                ("JWK".to_owned(), 21),
                ("JWK".to_owned(), 22),
                ("JWK".to_owned(), 19),
            ]
        );
    }

    #[test]
    fn the_resolver_returns_a_list_without_paired_types_unchanged() {
        let findings = vec![finding("AKIA", 5), finding("AKIA", 1)];
        assert_eq!(resolve_pairs(findings.clone()), findings);
    }

    #[test]
    fn a_member_at_distance_eleven_from_its_marker_is_dropped_and_at_ten_is_kept() {
        let kept = resolve_pairs(vec![
            finding("JWK_KTY", 50),
            finding("JWK", 40),
            finding("JWK", 61),
        ]);
        assert_eq!(kept.len(), 1);
        assert_eq!((kept[0].kind.as_str(), kept[0].line), ("JWK", 40));
    }

    #[test]
    fn the_morpheme_digest_is_fnv1a_over_the_sorted_entries() {
        // Standard FNV-1a 64-bit of "a" is af63dc4c8601ec8c; the shipped list has the digest the Python side expects.
        assert_eq!(digest_of(&["a"]), "af63dc4c8601ec8c");
        assert_eq!(morpheme_digest(), "125828dcf0f8751f");
    }

    #[test]
    fn changing_one_letter_of_one_morpheme_changes_the_digest() {
        assert_ne!(digest_of(&["abc", "def"]), digest_of(&["abd", "def"]));
        assert_eq!(digest_of(&["def", "abc"]), digest_of(&["abc", "def"]));
    }

    #[test]
    fn a_grafana_filter_parameter_other_than_zero_is_refused_when_compiled() {
        const ONE: Rule = Rule {
            filters: &[("ValueGrafanaServiceCheck", 1)],
            near: None,
            ..MADE_UP
        };
        let error = compile(&[ONE])
            .err()
            .expect("ValueGrafanaServiceCheck takes only 0");
        assert!(
            error
                .to_string()
                .contains("gives filter ValueGrafanaServiceCheck the parameter 1"),
            "{error}"
        );
    }

    #[test]
    fn a_morpheme_parameter_that_is_negative_is_refused_when_compiled() {
        const NEGATIVE: Rule = Rule {
            filters: &[("ValueMorphemesCheck", -2)],
            near: None,
            ..MADE_UP
        };
        const PATTERN_WITH_TWO: Rule = Rule {
            filters: &[("ValuePatternCheck", 2)],
            near: None,
            ..MADE_UP
        };
        let error = compile(&[NEGATIVE])
            .err()
            .expect("a negative threshold is refused");
        assert!(
            error
                .to_string()
                .contains("ported rule SYNTHETIC_TOKEN gives filter ValueMorphemesCheck"),
            "{error}"
        );
        let error = compile(&[PATTERN_WITH_TWO])
            .err()
            .expect("ValuePatternCheck takes only -1");
        assert!(
            error.to_string().contains("gives filter ValuePatternCheck"),
            "{error}"
        );
    }

    #[test]
    fn the_ntlm_fixture_gives_the_crednsweeper_line_set() {
        check_fixture("ntlm_token.json");
    }

    #[test]
    fn the_paserk_fixture_gives_the_crednsweeper_line_set() {
        check_fixture("paserk_keys.json");
    }

    #[test]
    fn the_twilio_fixture_gives_the_crednsweeper_line_set() {
        check_fixture("twilio_credentials.json");
    }

    #[test]
    fn the_grafana_service_fixture_gives_the_crednsweeper_line_set() {
        check_fixture("grafana_service_account_token.json");
    }

    #[test]
    fn crc32_gives_the_check_value_and_the_binascii_values() {
        // Python: binascii.crc32(b"123456789") == 0xCBF43926, b"" == 0x0, b"abc" == 0x352441C2,
        // b"The quick brown fox jumps over the lazy dog" == 0x414FA339.
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0x0);
        assert_eq!(crc32(b"abc"), 0x3524_41C2);
        assert_eq!(
            crc32(b"The quick brown fox jumps over the lazy dog"),
            0x414F_A339
        );
    }

    /// Synthetic lines and the 1-based line numbers CredSweeper 1.19.6 reports for the rule on them.
    fn check_fixture(file: &str) {
        let (text, own_rule) = match file {
            "ntlm_token.json" => (
                include_str!("../../cli/tests/fixtures/ported_rules/ntlm_token.json"),
                "NTLM_TOKEN",
            ),
            "twilio_credentials.json" => (
                include_str!("../../cli/tests/fixtures/ported_rules/twilio_credentials.json"),
                "TWILIO_CREDENTIALS",
            ),
            "grafana_service_account_token.json" => (
                include_str!(
                    "../../cli/tests/fixtures/ported_rules/grafana_service_account_token.json"
                ),
                "GRAFANA_SERVICE_ACCOUNT_TOKEN",
            ),
            _ => (
                include_str!("../../cli/tests/fixtures/ported_rules/paserk_keys.json"),
                "PASERK_KEYS",
            ),
        };
        let fixture: serde_json::Value = serde_json::from_str(text).expect("the fixture is JSON");
        let lines: Vec<&str> = fixture["lines"]
            .as_array()
            .expect("the fixture has a lines array")
            .iter()
            .map(|line| line.as_str().expect("each line is a string"))
            .collect();
        let expected: Vec<usize> = fixture["expected_lines"]
            .as_array()
            .expect("the fixture has an expected_lines array")
            .iter()
            .map(|number| number.as_u64().expect("each expected line is an integer") as usize)
            .collect();
        let compiled = compile(RULES).expect("the shipped rules compile");
        let got: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter(|(_, line)| compiled.hits(line).iter().any(|hit| hit.name == own_rule))
            .map(|(index, _)| index + 1)
            .collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn the_jwk_fixture_gives_the_expected_member_lines_through_scan_text() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../cli/tests/fixtures/ported_rules/jwk.json"
        ))
        .expect("the fixture is JSON");
        let text = fixture["lines"]
            .as_array()
            .expect("the fixture has a lines array")
            .iter()
            .map(|line| line.as_str().expect("each line is a string"))
            .collect::<Vec<&str>>()
            .join("\n")
            + "\n";
        let expected: Vec<usize> = fixture["expected_lines"]
            .as_array()
            .expect("the fixture has an expected_lines array")
            .iter()
            .map(|number| number.as_u64().expect("each expected line is an integer") as usize)
            .collect();
        let findings = crate::scan_text(&text, &crate::ScanOptions::default())
            .expect("the shipped rules scan");
        assert!(
            findings.iter().all(|finding| finding.kind != "JWK_KTY"),
            "a marker is never reported"
        );
        let mut got: Vec<usize> = findings
            .iter()
            .filter(|finding| finding.kind == "JWK")
            .map(|finding| finding.line)
            .collect();
        got.sort_unstable();
        got.dedup();
        assert_eq!(got, expected);
    }

    #[test]
    fn is_ported_names_only_the_rules_of_the_compiled_set() {
        assert!(made_up().is_ported("SYNTHETIC_TOKEN"));
        assert!(!made_up().is_ported("AKIA"));
        assert!(
            !compile(RULES)
                .expect("compiles")
                .is_ported("SYNTHETIC_TOKEN")
        );
    }

    #[test]
    fn the_record_text_is_exact_for_a_made_up_rule() {
        assert_eq!(
            records_of(&[MADE_UP], FILTERS),
            vec![
                (
                    "SYNTHETIC_TOKEN",
                    r#"["Synthetic Rule","(?P<value>synthetic-[0-9]{4})(?![0-9])",12,["synthetic"],[],null,false,null]"#.to_owned()
                ),
                ("_PORTED_FILTERS", "ValueGrafanaServiceCheck,ValueMorphemesCheck,ValuePatternCheck".to_owned()),
                ("_PORTED_MORPHEMES", "125828dcf0f8751f".to_owned()),
                ("_PORTED_FILTERS_REVISION", "8".to_owned()),
            ]
        );
    }

    #[test]
    fn a_signature_value_in_a_later_piece_has_one_slack_finding() {
        // A line of about 165 KB is scanned in pieces (scan_reader, the file loop). The value starts at byte 165 000,
        // so only the second piece holds it, and both lists are piece-relative (base 0): one SLACK_TOKEN, no other.
        // Built from two pieces so that the source holds no token-shaped literal (a made-up value for this test).
        let token = ["xox", "b-1234567890-abcdefghijklmnopqrstuvwxyz"].concat();
        let text = format!("{}{token}\n", "0123456789 ".repeat(15_000));
        let engine = crate::engine().expect("the engine compiles");
        let (findings, _, _) =
            crate::scan_reader(engine, text.as_bytes(), 0, None).expect("the text scans");
        let slack: Vec<&RawFinding> = findings
            .iter()
            .filter(|finding| finding.kind.starts_with("SLACK"))
            .collect();
        assert_eq!(slack.len(), 1, "one Slack finding for the value");
        assert_eq!(slack[0].kind, "SLACK_TOKEN");
        assert_eq!(slack[0].token, token);
    }

    #[test]
    fn ported_offsets_are_target_relative_on_indented_and_comment_lines() {
        let engine = engine_with_made_up();
        // (raw line, start and end of the token in the scan target)
        let cases = [
            ("    token = synthetic-0001", 8, 22),
            ("# synthetic-0001 note", 0, 14),
            ("\t// synthetic-0001", 0, 14),
        ];
        for (line, start, end) in cases {
            let findings = scan_line(&engine, line, 1, "");
            assert_eq!(
                synthetic(&findings),
                vec![("synthetic-0001".to_owned(), start, end)],
                "line {line:?}"
            );
            let (_, target, _) = scan_target(&engine, line);
            let target: &str = &target;
            assert_eq!(&target[start..end], "synthetic-0001", "line {line:?}");
        }
    }

    #[test]
    fn a_hit_before_the_scan_target_is_clamped_to_zero() {
        const HASH: Rule = Rule {
            pattern: r"(?P<value>#[0-9]{4})",
            min_line_len: 4,
            ..MADE_UP
        };
        let engine = Engine::compile_with(&[HASH]).expect("compiles");
        // The scan target of "#0001 synthetic" is "0001 synthetic" (one character after the comment prefix is
        // dropped), so the hit "#0001" starts before it: start clamps to 0, and the end is computed the same way.
        let findings = scan_line(&engine, "#0001 synthetic", 1, "");
        assert_eq!(synthetic(&findings), vec![("#0001".to_owned(), 0, 4)]);
    }

    #[test]
    fn a_long_line_in_pieces_reports_each_hit_once_with_whole_line_offsets() {
        let engine = engine_with_made_up();
        // Four spaces of indentation, then hits at about 1 000 (first piece), 70 000 (in the overlap of the first two
        // pieces) and 200 000 (a later piece) bytes; the line is longer than two 128 KiB pieces.
        let mut line = "    ".to_owned();
        let mut expected = Vec::new();
        for at in [1_000usize, 70_000, 200_000] {
            while line.len() < at {
                line.push_str("x ");
            }
            let start = line.len() - 4;
            line.push_str("synthetic-0001");
            expected.push(("synthetic-0001".to_owned(), start, start + 14));
            line.push(' ');
        }
        while line.len() < 300_000 {
            line.push_str("x ");
        }
        let text = format!("{line}\n");
        let (findings, lines, _) = scan_reader(&engine, BufReader::new(text.as_bytes()), 0, None)
            .expect("the piece scan reads the line");
        assert_eq!(lines, 1);
        let target = line.trim();
        for (token, start, end) in &expected {
            assert_eq!(&target[*start..*end], token.as_str());
        }
        assert_eq!(synthetic(&findings), expected);
    }

    #[test]
    fn a_ported_hit_leaves_the_other_findings_unchanged() {
        let text =
            "password = \"Zq8vT3nLp0Wx9Rb2\"\nkey = AKIAIOSFODNN7EXAMPLE\nnote synthetic-0001\n";
        let plain = scan_text_in(
            &Engine::compile_with(&[]).expect("compiles"),
            text,
            &ScanOptions::default(),
        );
        let ruled = scan_text_in(&engine_with_made_up(), text, &ScanOptions::default());
        assert!(
            !plain.is_empty(),
            "the text must give findings without the made-up rule"
        );
        let others: Vec<RawFinding> = ruled
            .iter()
            .filter(|finding| finding.kind != "SYNTHETIC_TOKEN")
            .cloned()
            .collect();
        assert_eq!(others, plain);
        assert_eq!(synthetic(&ruled).len(), 1);
    }

    #[test]
    fn a_ported_finding_in_a_block_comment_has_the_same_flag_as_the_other_findings() {
        let text = "/*\nsynthetic-0001 AKIAIOSFODNN7EXAMPLE\n*/\n";
        let findings = scan_text_in(&engine_with_made_up(), text, &ScanOptions::default());
        let ported = findings
            .iter()
            .find(|finding| finding.kind == "SYNTHETIC_TOKEN")
            .expect("the ported hit is found");
        let tier = findings
            .iter()
            .find(|finding| finding.kind != "SYNTHETIC_TOKEN" && finding.line == 2)
            .expect("a tier hit is found on line 2");
        assert_eq!(ported.in_comment, Some(true));
        assert_eq!(ported.in_comment, tier.in_comment);
    }

    #[test]
    fn a_line_with_only_a_ported_finding_is_not_a_model_row_line() {
        let engine = engine_with_made_up();
        let text = "synthetic-0001 here\nkey = AKIAIOSFODNN7EXAMPLE\n";
        let findings = scan_text_in(&engine, text, &ScanOptions::default());
        assert!(
            findings
                .iter()
                .any(|finding| finding.kind == "SYNTHETIC_TOKEN" && finding.line == 1)
        );
        let lines = finding_lines(&engine, &findings);
        assert!(!lines.contains(&1));
        assert!(lines.contains(&2));
    }

    #[test]
    fn the_shared_table_gives_the_offsets_the_python_reference_gives() {
        let engine = engine_with_made_up();
        for (line, expected) in SHARED_TABLE {
            let findings = scan_line(&engine, line, 1, "");
            let want: Vec<(String, usize, usize)> = expected
                .iter()
                .map(|(token, start, end)| (token.to_string(), *start, *end))
                .collect();
            assert_eq!(synthetic(&findings), want, "line {line:?}");
        }
    }

    #[test]
    fn a_look_ahead_backs_off_into_a_repetition_that_ends_before_equals() {
        // python3 -c "import re;print([(m.group('v'), m.start('v'), m.end('v')) for m in re.finditer(r'(?P<v>ab[=a-z]{3,6})(?![a-z])', 'abxyz=pqrs ')])"
        // -> [('abxyz', 0, 5)]
        const BACKOFF: Rule = Rule {
            name: "SYNTHETIC_BACKOFF",
            upstream: "Synthetic Rule",
            pattern: r"(?P<value>ab[=a-z]{3,6})(?![a-z])",
            min_line_len: 5,
            required: &["ab"],
            filters: &[],
            near: None,
            shadowed_by: None,
        };
        let compiled = compile(&[BACKOFF]).expect("the made-up rule compiles");
        let hits = compiled.hits("abxyz=pqrs ");
        assert_eq!(
            tokens(&hits),
            vec![("SYNTHETIC_BACKOFF", "abxyz".to_owned(), 0, 5)]
        );
    }

    #[test]
    fn a_twilio_value_backs_off_into_the_percent_alternative() {
        // The line is '%' + 'AC' + 'CA' + 32 hex digits + ' '. The 'AC' reading fails the look-ahead (two more hex
        // digits follow the value), so the '%AC' alternative gives the value 'CA...' at characters 3 to 37.
        // The body is a seeded synthetic value that the Python filters and hits() accept (checked with the Python engine).
        let compiled = compile(RULES).expect("the shipped rules compile");
        let line = "%ACCA4283FEFC63F0CD0E873A0000C6D07EF7 ";
        let hits = compiled.hits(line);
        assert_eq!(
            tokens(&hits),
            vec![(
                "TWILIO_CREDENTIALS",
                "CA4283FEFC63F0CD0E873A0000C6D07EF7".to_owned(),
                3,
                37
            )]
        );
    }

    /// Expected answers are Python's `re` on the rule's own pattern, one line per case, for example:
    /// python3 -I -c "import re,sys; sys.path.insert(0,'cli'); from Harpocrates.detectors.ported_rules import RULES;
    /// p={r.name: r.pattern for r in RULES}; print(re.search(p['JWK'], '\u200dd: Q2x7Lp0ZkW9rTb3Vn6Yc8S') is not None)"
    /// Python's hits() gives the same answer for all 21 lines. Accepted: U+200D, U+0301, U+203F (non-word for Python).
    /// Refused: U+00B2 (a digit, word for Python), U+00E9 (a letter), ASCII 'x'.
    const BOUNDARY_CASES: &[(&str, &str, bool)] = &[
        ("JWK", "\u{200D}d: Q2x7Lp0ZkW9rTb3Vn6Yc8S", true),
        ("JWK", "\u{301}d: Q2x7Lp0ZkW9rTb3Vn6Yc8S", true),
        ("JWK", "\u{203F}d: Q2x7Lp0ZkW9rTb3Vn6Yc8S", true),
        ("JWK", "\u{B2}d: Q2x7Lp0ZkW9rTb3Vn6Yc8S", false),
        ("JWK", "\u{E9}d: Q2x7Lp0ZkW9rTb3Vn6Yc8S", false),
        ("JWK", "xd: Q2x7Lp0ZkW9rTb3Vn6Yc8S", false),
        ("JWK_KTY", "\u{200D}kty: RSA", true),
        ("JWK_KTY", "\u{301}kty: RSA", true),
        ("JWK_KTY", "\u{203F}kty: RSA", true),
        ("JWK_KTY", "\u{B2}kty: RSA", false),
        ("JWK_KTY", "\u{E9}kty: RSA", false),
        ("JWK_KTY", "xkty: RSA", false),
        ("JWK_KTY", "kty: RSA\u{200D}", true),
        ("JWK_KTY", "kty: RSA\u{301}", true),
        ("JWK_KTY", "kty: RSA\u{203F}", true),
        ("JWK_KTY", "kty: RSA\u{B2}", false),
        ("JWK_KTY", "kty: RSA\u{E9}", false),
        ("JWK_KTY", "kty: RSAx", false),
        // A four-byte word character (U+1D7CE, a mathematical digit: a number for both engines).
        ("JWK", "\u{1D7CE}d: Q2x7Lp0ZkW9rTb3Vn6Yc8S", false),
        ("JWK_KTY", "\u{1D7CE}kty: RSA", false),
        ("JWK_KTY", "kty: RSA\u{1D7CE}", false),
    ];

    #[test]
    fn a_pattern_the_boundary_rewrite_would_misread_is_refused() {
        const ESCAPED: Rule = Rule {
            name: "SYNTHETIC_ESCAPED",
            upstream: "Synthetic Rule",
            pattern: r"(?P<value>a\\b[a-z]{3})",
            min_line_len: 0,
            required: &[],
            filters: &[],
            near: None,
            shadowed_by: None,
        };
        const BACKSPACE: Rule = Rule {
            name: "SYNTHETIC_BACKSPACE",
            pattern: r"(?P<value>a[\b][a-z]{3})",
            ..ESCAPED
        };
        assert!(compile(&[ESCAPED]).is_err());
        assert!(compile(&[BACKSPACE]).is_err());
    }

    #[test]
    fn python_word_boundaries_decide_the_jwk_rules_next_to_six_neighbours() {
        let compiled = compile(RULES).expect("the shipped rules compile");
        for (rule, line, accepted) in BOUNDARY_CASES {
            let found = compiled.hits(line).iter().any(|hit| hit.name == *rule);
            assert_eq!(found, *accepted, "{rule} on {line:?}");
        }
    }

    fn raw(kind: &str, token: &str, span: Option<(usize, usize)>) -> RawFinding {
        RawFinding {
            kind: kind.to_owned(),
            line: 1,
            snippet: token.to_owned(),
            token: token.to_owned(),
            token_start: span.map(|(start, _)| start),
            token_end: span.map(|(_, end)| end),
            evidence: Evidence::Regex,
            severity: "medium".to_owned(),
            confidence: 0.9,
            entropy: 0.0,
            in_comment: None,
            var_name: None,
            context: None,
        }
    }

    #[test]
    fn unshadowed_returns_the_ported_list_when_either_list_is_empty() {
        let ported = vec![raw("SLACK_TOKEN_UPSTREAM", "xoxb-abc", Some((0, 8)))];
        assert_eq!(unshadowed(&[], ported.clone()), ported);
        assert!(unshadowed(&[raw("SLACK_TOKEN", "xoxb-abc", Some((0, 8)))], Vec::new()).is_empty());
        assert!(unshadowed(&[], Vec::new()).is_empty());
    }

    #[test]
    fn spans_that_only_touch_do_not_shadow() {
        let existing = raw("SLACK_TOKEN", "xoxb-abc", Some((0, 8)));
        let ported = raw("SLACK_TOKEN_UPSTREAM", "xoxb-def", Some((8, 16)));
        assert!(!covers(&existing, &ported));
        assert!(!covers(&ported, &existing));
        assert_eq!(
            unshadowed(std::slice::from_ref(&existing), vec![ported.clone()]),
            vec![ported]
        );
    }

    #[test]
    fn overlapping_spans_of_the_shadowing_type_shadow() {
        let existing = raw("SLACK_TOKEN", "xoxb-abc", Some((0, 8)));
        let ported = raw("SLACK_TOKEN_UPSTREAM", "xoxb-abcdef", Some((4, 16)));
        assert!(covers(&existing, &ported));
        assert!(unshadowed(&[existing], vec![ported]).is_empty());
    }

    #[test]
    fn an_overlap_with_another_type_does_not_shadow() {
        let existing = raw("JWK", "xoxb-abc", Some((0, 8)));
        let ported = raw("SLACK_TOKEN_UPSTREAM", "xoxb-abcdef", Some((4, 16)));
        assert!(covers(&existing, &ported));
        assert_eq!(
            unshadowed(std::slice::from_ref(&existing), vec![ported.clone()]),
            vec![ported]
        );
    }

    #[test]
    fn without_offsets_one_token_containing_the_other_shadows_in_either_direction() {
        let shorter_existing = [raw("SLACK_TOKEN", "xoxb-abc", None)];
        let longer_ported = vec![raw("SLACK_TOKEN_UPSTREAM", "xoxb-abc-def", None)];
        assert!(unshadowed(&shorter_existing, longer_ported).is_empty());

        let longer_existing = [raw("SLACK_TOKEN", "xoxb-abc-def", None)];
        let shorter_ported = vec![raw("SLACK_TOKEN_UPSTREAM", "xoxb-abc", None)];
        assert!(unshadowed(&longer_existing, shorter_ported).is_empty());
    }

    #[test]
    fn without_offsets_unrelated_tokens_do_not_shadow() {
        let existing = [raw("SLACK_TOKEN", "xoxb-abc", None)];
        let ported = vec![raw("SLACK_TOKEN_UPSTREAM", "xoxp-zzz", None)];
        assert_eq!(unshadowed(&existing, ported.clone()), ported);
    }

    #[test]
    fn the_unshadowed_findings_keep_their_order() {
        let existing = [raw("SLACK_TOKEN", "xoxb-abc", Some((0, 8)))];
        let ported = vec![
            raw("JWK", "one", Some((20, 23))),
            raw("SLACK_TOKEN_UPSTREAM", "xoxb-abc", Some((0, 8))),
            raw("PASERK_KEYS", "two", Some((30, 33))),
            raw("SLACK_TOKEN_UPSTREAM", "xoxp-zzz", Some((40, 48))),
        ];
        let kept: Vec<String> = unshadowed(&existing, ported)
            .into_iter()
            .map(|finding| finding.token)
            .collect();
        assert_eq!(kept, ["one", "two", "xoxp-zzz"]);
    }

    #[test]
    fn a_rule_without_shadowed_by_is_kept_even_over_a_shadowing_type() {
        let existing = [raw("SLACK_TOKEN", "xoxb-abc", Some((0, 8)))];
        let ported = vec![raw("JWK", "xoxb-abc", Some((0, 8)))];
        assert_eq!(unshadowed(&existing, ported.clone()), ported);
    }
}
