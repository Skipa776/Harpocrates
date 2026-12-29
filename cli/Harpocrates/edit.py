"""safe_edit: change visible text in a file that holds detected secrets, without the agent seeing the secrets.

The file is read and its secret values are found with the redactor's public functions. The edit must match exactly
once in the visible text (text outside every secret value), the edited text must keep the same secret values, and the
file must not have changed since it was read. The file and the edited text must be UTF-8 without NUL characters and within
the read limit, so the readers read them as this tool does. It refuses while the text model is not loaded,
because it cannot then tell whether the edit changes what the model flags. Every refusal raises ValueError with a fixed
message that never contains file content.
"""
from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path
from typing import List

from Harpocrates import allowlist, read
from Harpocrates.audit import PLACEHOLDER
from Harpocrates.ml import text_plan
from Harpocrates.read import Redactor

_REFUSED_PATH = "safe_edit refuses this path."
_REFUSED_TEXT = "safe_edit changes only UTF-8 text without NUL characters, within the read limit."
_PLACEHOLDER_MSG = "Use only the text beside the placeholder: a placeholder is not the real value."
_NO_SECRET_MSG = (
    "No detected secret in this file: safe_edit changes only files that hold one. Use the built-in edit tool, or ask "
    "the user if it is refused."
)
_ONCE_MSG = "old_string must match exactly once in the visible text of the file."
_CHANGED_DETECTION_MSG = "This edit would change which values are detected as secrets."
_CHANGED_FILE_MSG = "The file changed while it was being edited: read it again."
_NO_MODEL_MSG = "The text model is not loaded, so safe_edit cannot check the edit: run `harpo doctor`, then restart the session."
_FORBIDDEN_PARTS = {".git", ".claude", ".codex"}
_FORBIDDEN_NAME = ".mcp.json"


def _hidden_values(text: str, path: str, file: str) -> dict:
    """
    Description: The secret values in a text, found with the redactor's public secret_values, as the read tool finds
        them; the model path is the text model's path when the text model is on.
    Parameters:
        text: the text to inspect.
        path: the file's path inside its repository, or "" (the model path of the text).
        file: the real path of the file.
    Output: {value: secret type}, longest first, as Redactor.secret_values returns it. Detection errors propagate.
    """
    return Redactor().secret_values(text, path=path, file=file)


def _starts(text: str, needle: str) -> List[int]:
    """
    Description: Every position where needle occurs in text, overlapping occurrences included.
    Parameters:
        text: the text to search.
        needle: the non-empty string to find.
    Output: The start positions, in order.
    """
    found = []
    i = text.find(needle)
    while i != -1:
        found.append(i)
        i = text.find(needle, i + 1)
    return found


def _covered(text: str, values: dict) -> List[bool]:
    """
    Description: Mark each character of text that lies inside an occurrence of a secret value.
    Parameters:
        text: the text.
        values: the secret values, as _hidden_values returns them.
    Output: A list of booleans, one per character of text; True where a secret value covers the character.
    """
    covered = [False] * len(text)
    for value in values:
        for start in _starts(text, value):
            for k in range(start, start + len(value)):
                covered[k] = True
    return covered


def _uncovered_starts(text: str, needle: str, values: dict) -> List[int]:
    """
    Description: The positions where needle occurs entirely outside every secret value of text.
    Parameters:
        text: the text.
        needle: the non-empty string to find.
        values: the secret values of text, as _hidden_values returns them.
    Output: The start positions, in order; empty when needle occurs only inside or across secret values, or not at all.
    """
    covered = _covered(text, values)
    return [s for s in _starts(text, needle) if not any(covered[s : s + len(needle)])]


def _check_path(path: str) -> Path:
    """
    Description: Apply the path rules: a regular file, not a symlink, exactly one hard link, inside the working folder,
        not in Harpo's state folder, no .git, .claude or .codex part, not .mcp.json, and no larger than MAX_BYTES.
    Parameters:
        path: the path the agent gave, relative to the working folder or absolute.
    Output: The resolved path. Raises ValueError with a fixed message when a rule fails.
    """
    given = Path(path)
    if given.is_symlink():
        raise ValueError(_REFUSED_PATH)
    try:
        st = given.stat()
        full = given.resolve()
        rel = full.relative_to(Path.cwd().resolve())
    except (OSError, RuntimeError, ValueError):
        raise ValueError(_REFUSED_PATH) from None
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise ValueError(_REFUSED_PATH)
    if _FORBIDDEN_PARTS & {part.casefold() for part in rel.parts} or full.name.casefold() == _FORBIDDEN_NAME:
        raise ValueError(_REFUSED_PATH)
    try:
        in_state = allowlist.inside_state_dir(full)
    except (OSError, RuntimeError):
        in_state = True  # unresolvable: refuse
    if in_state or st.st_size > read.MAX_BYTES:
        raise ValueError(_REFUSED_PATH)
    return full


def safe_edit(path: str, old_string: str, new_string: str) -> str:
    """
    Description: Replace the one visible occurrence of old_string with new_string in a file that holds detected secrets,
        without returning or showing the secret values. It refuses while the text model is not loaded. Every
        refusal is a ValueError with a fixed message.
    Parameters:
        path: the file's path, relative to the working folder or absolute.
        old_string: visible text to replace; non-empty, must occur exactly once outside every secret value.
        new_string: the replacement text; must differ from old_string.
    Output: "Edited <path>: 1 replacement at line <n>. Check it with safe_read: a shell command that prints the file or its
        diff shows the secrets." The file is replaced atomically with the same mode. Raises
        ValueError for refused edits (fixed messages, no file content), including text that is not UTF-8, holds a NUL
        character or is over the read limit; detection errors propagate and nothing is written.
    """
    if not old_string or old_string == new_string:
        raise ValueError("old_string must not be empty and must differ from new_string.")
    if PLACEHOLDER.search(old_string) or PLACEHOLDER.search(new_string):
        raise ValueError(_PLACEHOLDER_MSG)

    full = _check_path(path)
    raw = full.read_bytes()
    if b"\x00" in raw:
        raise ValueError(_REFUSED_TEXT)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(_REFUSED_TEXT) from None

    model = text_plan.model_path(full) if text_plan.enabled() else ""
    if text_plan.enabled() and text_plan.verifier().threshold is None:
        raise ValueError(_NO_MODEL_MSG)
    values = _hidden_values(text, model, str(full))
    if not values:
        raise ValueError(_NO_SECRET_MSG)

    starts = _uncovered_starts(text, old_string, values)
    if len(starts) != 1:
        raise ValueError(_ONCE_MSG)
    visible = starts[0]
    new_text = text[:visible] + new_string + text[visible + len(old_string) :]
    try:
        data = new_text.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(_REFUSED_TEXT) from None
    if b"\x00" in data or len(data) > read.MAX_BYTES:
        raise ValueError(_REFUSED_TEXT)

    new_values = _hidden_values(new_text, model, str(full))
    if set(new_values) != set(values):
        raise ValueError(_CHANGED_DETECTION_MSG)

    if full.read_bytes() != raw:
        raise ValueError(_CHANGED_FILE_MSG)
    _replace_file(full, data)
    line = text.count("\n", 0, visible) + 1
    return (f"Edited {path}: 1 replacement at line {line}. Check it with safe_read: a shell command that prints the file "
            "or its diff shows the secrets.")


def _replace_file(full: Path, data: bytes) -> None:
    """
    Description: Write data to a temporary file in the same folder with the original mode, then move it over the target.
    Parameters:
        full: the file to replace.
        data: the new bytes.
    Output: None. Removes the temporary file on any failure, so none is left behind.
    """
    mode = stat.S_IMODE(full.stat().st_mode)
    fd, tmp = tempfile.mkstemp(dir=str(full.parent), prefix=".harpo-edit-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.chmod(tmp, mode)
        os.replace(tmp, full)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
