"""Model rows: the lines of a file the Jev text model is given.

A line is a model row when the scan has a finding on it, when one of eight line patterns matches its first 32,768
characters, when it is a PEM private-key END footer, or when the line before it is a PEM private-key BEGIN header.
The Rust scanner (core/src/model_rows.rs) mirrors these rules with the same pattern texts; a test compares the two.
The rules and their evidence are recorded in the training project's DECISIONS.md (2026-12-12).
"""
from __future__ import annotations

import re
import string
from typing import Iterable, List, Optional, Sequence, Tuple

# The rules use explicit ASCII classes and no flags, so Python `re` and the Rust `regex` crate read them the same way
# (`\s`, `\b`, `\w` and `(?i)` differ between the two on some Unicode characters). The folded rules are matched against
# the head with ASCII A-Z lowercased; the exact rules against the head as it is.

# a keyword-named variable (bare or quoted, JSON-escaped or not), a separator, an optional call wrapper and quote, a value
ASSIGN = r"""(?:pass|pwd|secret|token|key|auth|cred|api)[a-z0-9_.\-]{0,40}[\\"'`\]\) \t\n\r\f\v]{0,6}(?::=|=>|={1,3}|:)[ \t\n\r\f\v]*(?:[a-z0-9_.]{1,30}\([ \t\n\r\f\v]*)?[bruf@]{0,2}\\{0,2}["'`]?[^ \t\n\r\f\v"'`]{3,}"""
# command-line options: -p value, --password value, --api-key=value
CLI = r"""(?:^|[ \t\n\r\f\v"'`])(?:-p|--?[a-z0-9_\-]{0,20}(?:pass|pwd|secret|token|key|auth|cred)[a-z0-9_\-]{0,20})[ \t\n\r\f\v=]+["']?[^ \t\n\r\f\v"'`]{3,}"""
# authentication schemes followed by a credential
SCHEME = r"""(?:^|[^a-z0-9_])(?:basic|bearer|ntlm|negotiate|digest)[ \t\n\r\f\v]+["']?[a-z0-9+/=_\-.~]{8,}"""
# SQL and call forms: IDENTIFIED BY 'x', PASSWORD('x'), password "x". The optional `(` owns the spaces after it
# (`\s*\(?\s*` matched the same lines but backtracked quadratically on a long run of spaces: seconds per line).
CALL = r"""(?:identified[ \t\n\r\f\v]+by|pass(?:word|wd)?|pwd|secret|token)[ \t\n\r\f\v]*(?:\([ \t\n\r\f\v]*)?["'][^"']{3,}["']"""
# a keyword-named string and a string value as two arguments: ("password", "x")
PAIR = r"""(?:pass|pwd|secret|token|key|auth|cred)[a-z0-9_.\-]{0,40}\\?["'`][ \t\n\r\f\v]*,[ \t\n\r\f\v]*\\?["'`][^"'` \t\n\r\f\v]{3,}"""
# curl -u user:password
CURL = r"""(?:^|[^a-z0-9_])curl(?:[ \t\n\r\f\v]|[^a-z0-9_].{0,199}?[ \t\n\r\f\v])(?:-u|--user)[ \t\n\r\f\v=]+["']?[^ \t\n\r\f\v"']{3,}"""
# JSON Web Key members
JWK = r"""(?:^|[^A-Za-z0-9_])kty["']?[ \t\n\r\f\v]*[:=][ \t\n\r\f\v]*["']|["'](?:d|k)["'][ \t\n\r\f\v]*:[ \t\n\r\f\v]*["'][A-Za-z0-9_\-+/=]{16,}"""
# NATS seeds
NKEY = r"""(?:^|[^A-Za-z0-9_])S[ACNOUX][A-Z2-7]{50,60}(?:[^A-Za-z0-9_]|$)"""
PEM = r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"
PEM_END = r"-----END (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"
LINE_CHARS = 32768

_FOLDED_RX = [re.compile(pattern) for pattern in (ASSIGN, CLI, SCHEME, CALL, PAIR, CURL)]
_EXACT_RX = [re.compile(pattern) for pattern in (JWK, NKEY, PEM_END)]
_PEM_RX = re.compile(PEM)
# ASCII A-Z only: str.lower() would also fold non-ASCII letters, which the Rust side leaves as they are
_ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


def model_row_patterns() -> List[Tuple[str, str]]:
    """
    Description: Every model-row pattern by name, in the order harpo_native.model_row_patterns() lists them.
    Parameters: None
    Output: A list of (name, pattern text) pairs for the ten patterns.
    """
    return [("assign", ASSIGN), ("cli", CLI), ("scheme", SCHEME), ("call", CALL), ("pair", PAIR), ("jwk", JWK),
            ("curl", CURL), ("nkey", NKEY), ("PEM", PEM), ("PEM_END", PEM_END)]


def model_row(line: str, previous: Optional[str] = None) -> bool:
    """
    Description: Whether a line is a model row by the pattern rules, not by a finding. Only the first 32,768 characters
        of the line are matched. The folded patterns run on the head with ASCII A-Z lowercased; the exact patterns run on
        the head as it is. A line also counts when the line before it is a PEM private-key BEGIN header.
    Parameters:
        line: the line to test.
        previous: the line before it, or None for the first line.
    Output: True when the line is a model row by the pattern rules, otherwise False.
    """
    head = line[:LINE_CHARS]
    folded = head.translate(_ASCII_LOWER)
    if any(rx.search(folded) for rx in _FOLDED_RX) or any(rx.search(head) for rx in _EXACT_RX):
        return True
    return previous is not None and _PEM_RX.search(previous[:LINE_CHARS]) is not None


def model_rows(lines: Sequence[str], finding_lines: Iterable[int]) -> List[int]:
    """
    Description: The model rows of a file: the lines that have a finding, joined with every line that model_row() accepts
        (each line is tested with the line before it).
    Parameters:
        lines: the lines of the file.
        finding_lines: the 1-based numbers of the lines that have a finding.
    Output: The sorted list of 1-based model row numbers, with no repeats.
    """
    rows = set(finding_lines)
    rows.update(number for number, line in enumerate(lines, 1)
                if model_row(line, lines[number - 2] if number > 1 else None))
    return sorted(rows)
