"""Explicit password assignments are protection policy, independent of ML scores."""
from __future__ import annotations

import re

from Harpocrates.core.result import EvidenceType, Finding, Severity

# Do not treat the shell's PWD directory variable as a password.
_ASSIGNMENT = re.compile(
    r'''(?ix)(?<!\w)(?:PGPASSWORD|MYSQL_PWD|password|passwd|
    [a-z_]\w{0,48}(?:password|passwd|_pwd))["']?\s*(?P<operator>=>|=|:)\s*'''
)
_REFERENCE = re.compile(r'\$(?:[A-Za-z_]\w*|\{[A-Za-z_]\w*\})')
_PLACEHOLDER = re.compile(r'<<HARPO:[a-z_]+:[0-9a-f]{4}>>|\{\{[^{}\r\n]+\}\}')
_CODE_REFERENCE = re.compile(r'(?:os\.environ\b|(?:[A-Za-z_]\w*\.)*(?:get\w*|load\w*|env)\s*\()')
# category_reason of the one finding that stands for an unterminated quoted value (core/detector.py makes it).
OPEN_VALUE_REASON = 'Explicit password protection policy: unterminated value, hidden from its line to the end of the text'


class UnterminatedPassword(ValueError):  # a refusal, named for what it is  # noqa: N818
    """
    Description: An explicit quoted password value that is still open at the end of its line. Carries the position only,
        never the value or the line text.
    Parameters:
        lineno: the 1-based line number of the open value.
        start: the column (0-based character offset in the line) where the value starts.
    Output: A ValueError with the message 'Unterminated quoted password assignment'.
    """

    def __init__(self, lineno: int, start: int):
        """
        Description: Set the message and keep the position of the open value.
        Parameters:
            lineno: the 1-based line number of the open value.
            start: the column (0-based character offset in the line) where the value starts.
        Output: None. The message is fixed and holds no part of the value.
        """
        super().__init__('Unterminated quoted password assignment')
        self.lineno = lineno
        self.start = start


def password_findings(line: str, lineno: int, file: str | None) -> list[Finding]:
    """
    Description: Find explicit password assignments on one line and return a PASSWORD_ASSIGNMENT finding for each value
        kept. Keeps whole assignment values, including shell quote concatenation. This conservative policy supports
        single-line shell/dotenv and quoted JSON/Python/PHP assignments. It is not a shell evaluator. Ambiguous bare
        punctuation is kept as one value rather than leaking a suffix. Oversized or unterminated quoted values fail
        closed; no value enters the exception.
    Parameters:
        line: the source line.
        lineno: the 1-based line number, stored on each finding.
        file: the file name stored on each finding, or None.
    Output: A list of Finding, in line order (empty when there is no kept assignment). Raises UnterminatedPassword for a
        quoted value still open at the end of the line, and ValueError when a value is longer than 1024 characters.
    """
    findings = []
    consumed_until = 0
    for match in _ASSIGNMENT.finditer(line):
        if match.start() < consumed_until:
            continue
        start = match.end()
        if start == len(line) or _CODE_REFERENCE.match(line, start):
            continue
        if (match.group('operator') == '=' and match.start() > 0
                and line[start] in "\"'" and line[match.start() - 1] == line[start]
                and (start + 1 == len(line) or line[start + 1].isspace())):
            continue  # grep "password=" has an empty assignment inside a search pattern.
        if line.startswith(('$(', '`'), start):
            continue  # A shell substitution is a reference; the hook checks its read scope separately.
        reference = _REFERENCE.match(line, start)
        if reference and (reference.end() == len(line) or line[reference.end()] in ' \t;,)}&|'):
            consumed_until = reference.end()
            continue
        at = start
        quote = None
        segments = 0
        while at < len(line):
            char = line[at]
            if quote:
                if char == '\\' and at + 1 < len(line):
                    at += 2
                    continue
                if char == quote:
                    quote = None
            elif char in "\"'":
                quote = char
                segments += 1
            elif char.isspace():
                break
            elif char in ',;}])' and line[start] in "\"'":
                break
            at += 1
            if at - start > 1024:
                raise ValueError('Explicit password value exceeds protection policy limit')
        if quote:
            raise UnterminatedPassword(lineno, start)
        end = at
        consumed_until = end
        original_quote = line[start] if line[start] in "\"'" else None
        if original_quote and segments == 1 and end > start + 1 and line[end - 1] == original_quote:
            start += 1
            end -= 1
        value = line[start:end]
        if len(value) < 3 or not value.strip():
            continue
        if _PLACEHOLDER.fullmatch(value):
            continue
        if original_quote != "'" and _REFERENCE.fullmatch(value):
            continue
        if original_quote is None and value.lower() in {'none', 'null', 'true', 'false'}:
            continue
        if match.group('operator') == ':' and original_quote is None:
            # Avoid prose such as "Password: Enter your password".
            if not (any(c.isalpha() for c in value) and any(c.isdigit() for c in value)):
                continue
        findings.append(Finding(
            type='PASSWORD_ASSIGNMENT', snippet=line[:200], evidence=EvidenceType.REGEX,
            file=file, line=lineno, token=value, token_start=start, token_end=end,
            severity=Severity.HIGH, confidence=None, category='password',
            category_reason='Explicit password protection policy; not an ML probability',
        ))
    return findings
