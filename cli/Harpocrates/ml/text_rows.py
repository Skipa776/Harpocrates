"""Row text for the Jev text model: what the model read in training, reproduced exactly.

One row is one line of a file with its two neighbours and its path:

    QUESTION </s> line[:600] </s> previous[:200] | next[:200] </s> path[:120]

When the value on the line would not be among the 128 tokens the model reads, the line is cut to a 300-character
window around the value instead (the V' window). Deployment has no parser span, so the value start is always the text
fallback of training. A test compares the text and the token IDs with the training project's 128 synthetic fixtures;
the training sources are named in that project's design/verifier-i2-i3-groundwork-20261213.md.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List, Sequence, Tuple

QUESTION = "Does this line contain a real credential (password, API key, token, private key or secret)?"
MAX_TOKENS = 128
LINE_CHARS, CONTEXT_CHARS, PATH_CHARS = 600, 200, 120
WINDOW_CHARS = 300  # the V' window; it starts a quarter of its width before the value
PAD = "[PAD]"

_QUOTED = re.compile(r"[\"'`]([^\"'`]{1,512})[\"'`]")
_ASSIGN = re.compile(r"(:=|=>|==|!=|<=|>=|=|:)")
_TOKEN = re.compile(r"\S+")
_PREFIX_CHARS = len(f"{QUESTION} </s> ")


def load_tokenizer(path: Path):
    """
    Description: Load the model's tokenizer from its tokenizer.json and set it to cut and pad every text to 128 tokens,
        as training did. The tokenizers package is imported only when this is called.
    Parameters:
        path: the tokenizer.json file.
    Output: The configured tokenizer (see configure()).
    """
    from tokenizers import Tokenizer  # lazy: only the text model needs it

    return configure(Tokenizer.from_file(str(path)))


def configure(tok):
    """
    Description: Set a loaded tokenizer to cut and pad every text to 128 tokens, as training did: truncation and padding
        both on the right, with type ID 0 for padding. Raises when the tokenizer has no [PAD] token.
    Parameters:
        tok: the loaded tokenizer.
    Output: The same tokenizer object, now configured. Raises ValueError when it has no [PAD] token.
    """
    pad_id = tok.token_to_id(PAD)
    if pad_id is None:
        raise ValueError("the tokenizer has no [PAD] token")
    # as training's call (truncation=True, max_length=128, padding="max_length"): both on the right, type ID 0
    tok.enable_truncation(max_length=MAX_TOKENS, direction="right")
    tok.enable_padding(direction="right", length=MAX_TOKENS, pad_id=pad_id, pad_type_id=0, pad_token=PAD)
    return tok


def value_start(line: str) -> int:
    """
    Description: Where the value on a line starts. Uses the earliest occurrence of the longest quoted string; otherwise
        the text after the first assignment sign; otherwise the earliest longest word. Returns 0 for an empty line.
    Parameters:
        line: the line.
    Output: The character offset of the value in the line.
    """
    best = None
    for m in _QUOTED.finditer(line):
        if best is None or len(m.group(1)) > len(best.group(1)):
            best = m
    if best is not None:
        return best.start(1)
    m = _ASSIGN.search(line)
    if m:
        rest = line[m.end():]
        stripped = rest.lstrip()
        if stripped.strip().strip(";,"):
            return m.end() + len(rest) - len(stripped)
    words = [(t.start(), len(t.group())) for t in _TOKEN.finditer(line)]
    return max(words, key=lambda w: (w[1], -w[0]))[0] if words else 0


def _text(anchor: str, lines: Sequence[str], index: int, path: str) -> str:
    """
    Description: Build the text of one row: the question, the anchor, the neighbouring lines and the path. The previous
        and next lines are each cut to 200 characters and joined with " | "; a neighbour that does not exist is left out.
        The path is cut to 120 characters.
    Parameters:
        anchor: the text that stands for the line (the line itself, or a window of it).
        lines: the lines of the file.
        index: the 0-based index of the row.
        path: the file's path inside its repository.
    Output: The row text, in the form question </s> anchor </s> context </s> path.
    """
    context = " | ".join(lines[index + d][:CONTEXT_CHARS] for d in (-1, 1) if 0 <= index + d < len(lines))
    return f"{QUESTION} </s> {anchor} </s> {context} </s> {path[:PATH_CHARS]}"


def row_text(lines: Sequence[str], index: int, path: str, tokenizer) -> str:
    """
    Description: The text of one row. The anchor is the line cut to 600 characters when the value starts before
        character 600 and a token of the encoded text starts at or after the value start. Otherwise the anchor is a
        300-character window (the V' window) that
        starts a quarter of its width before the value start, clamped at 0.
    Parameters:
        lines: the file's lines.
        index: the 0-based index of the row; a negative index is refused because it would read from the end.
        path: the file's path inside its repository ("" when the text has no file).
        tokenizer: a tokenizer configured by configure().
    Output: The row text (see _text()). Raises IndexError when the index is outside the file.
    """
    if not 0 <= index < len(lines):
        raise IndexError("row index outside the file")  # a negative index would silently read from the end
    line = lines[index]
    text = _text(line[:LINE_CHARS], lines, index, path)
    start = value_start(line)
    if start < LINE_CHARS:
        at = _PREFIX_CHARS + start
        if any(end > begin >= at for begin, end in tokenizer.encode(text).offsets):
            return text  # a kept token starts at or after the value: the model sees it
    a = max(0, start - WINDOW_CHARS // 4)
    return _text(line[a:a + WINDOW_CHARS], lines, index, path)


def encode_rows(lines: Sequence[str], rows: Sequence[int], path: str, tokenizer) -> Tuple[List[List[int]], List[List[int]]]:
    """
    Description: Encode the given rows of one file for the model, with row_text() as the text of each row.
    Parameters:
        lines: the file's lines.
        rows: the 0-based indexes of the rows to encode.
        path: the file's path inside its repository ("" when the text has no file).
        tokenizer: a tokenizer configured by configure().
    Output: Two lists, token IDs and attention masks, one per row, each 128 long.
    """
    encoded = tokenizer.encode_batch([row_text(lines, i, path, tokenizer) for i in rows])
    return [e.ids for e in encoded], [e.attention_mask for e in encoded]
