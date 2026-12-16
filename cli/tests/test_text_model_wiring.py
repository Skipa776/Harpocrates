"""The text model wired into the read tool, the hooks and the egress gate, on synthetic text only.

Every value here is invented (synthetic-value-NNNN). The text model is replaced by a fake that answers from a table,
except in the test that runs with no model files at all.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from Harpocrates import hooks
from Harpocrates.gate.finder import strict_findings
from Harpocrates.ml import text_plan
from Harpocrates.ml.text_verifier import REVIEW, SAFE, SECRET, RowResult
from Harpocrates.read import Redactor


class FakeVerifier:
    """Answers each row from a table (the first key found in the row's line wins; default SAFE) and records each path."""

    def __init__(self, table=()):
        self.table = dict(table)
        self.paths: list[str] = []

    def score(self, lines, rows, path, deadline=None):  # the hook hands its deadline to the planner
        self.paths.append(path)
        return [next((result for key, result in self.table.items() if key in lines[row]), RowResult(SAFE, 0.0))
                for row in rows]


@pytest.fixture(autouse=True)
def _text_model_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HARPO_TEXT_MODEL", raising=False)
    monkeypatch.delenv("HARPOCRATES_TEXT_MODEL", raising=False)


def _on(monkeypatch: pytest.MonkeyPatch, table=()) -> FakeVerifier:
    fake = FakeVerifier(table)
    monkeypatch.setattr(text_plan, "verifier", lambda: fake)
    monkeypatch.setenv("HARPO_TEXT_MODEL", "1")
    return fake


def _repo_file(tmp_path: Path, text: str) -> Path:
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    file_path = tmp_path / "repo" / "src" / "app.py"
    file_path.parent.mkdir(parents=True)
    file_path.write_text(text, encoding="utf-8")
    return file_path


PASSWORD_LINE = 'password = "synthetic-value-0002"'
SECRET_ROW = {"synthetic-value-0002": RowResult(SECRET, 0.97)}


def test_off_by_default_text_model_is_not_called(monkeypatch: pytest.MonkeyPatch) -> None:
    def fails(*_args):
        raise AssertionError("findings_for must not be called when the text model is off")

    monkeypatch.setattr(text_plan, "findings_for", fails)
    Redactor().redact('password = "synthetic-value-0001"\n')
    Redactor().redact("hello world, this is plain prose.\n")


def test_on_model_only_line_is_redacted_and_other_lines_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, SECRET_ROW)
    text = "a = 1\n" + PASSWORD_LINE + "\nb = 2"
    out = Redactor().redact(text)
    assert "synthetic-value-0002" not in out
    lines = out.split("\n")
    assert len(lines) == 3
    assert lines[0] == "a = 1" and lines[2] == "b = 2"


def test_on_whole_stripped_line_is_a_value_without_prefix_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, SECRET_ROW)
    values = Redactor().secret_values("a = 1\n" + PASSWORD_LINE + "\nb = 2")
    assert PASSWORD_LINE in values


def test_on_two_secrets_on_one_line_are_both_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, {"synthetic-value-0004": RowResult(SECRET, 0.97)})
    text = 'user = "synthetic-value-0004" password = "synthetic-value-0005"\n'
    out = Redactor().redact(text)
    assert "synthetic-value-0004" not in out
    assert "synthetic-value-0005" not in out


def test_on_safe_row_line_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, {"synthetic-value-0005": RowResult(SAFE, 0.01)})
    text = 'note = "synthetic-value-0005"\n'
    assert Redactor().redact(text) == text


def test_on_model_files_absent_review_is_redacted_prose_is_not(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HARPO_TEXT_MODEL", "1")
    monkeypatch.setenv("HARPO_TEXT_MODEL_DIR", str(tmp_path / "absent"))
    text_plan.verifier.cache_clear()
    try:
        out = Redactor().redact(PASSWORD_LINE.replace("0002", "0003") + "\nhello world\n")
    finally:
        text_plan.verifier.cache_clear()
    assert "synthetic-value-0003" not in out
    assert "hello world" in out


def test_path_for_file_in_repository_is_repo_relative(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake = _on(monkeypatch, SECRET_ROW)
    file_path = _repo_file(tmp_path, PASSWORD_LINE + "\n")
    Redactor()._redact_file(file_path.read_text(encoding="utf-8"), file_path)
    assert fake.paths and set(fake.paths) == {"src/app.py"}


def test_hooks_types_pass_the_repo_relative_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake = _on(monkeypatch, SECRET_ROW)
    file_path = _repo_file(tmp_path, PASSWORD_LINE + "\n")
    types = hooks._types(file_path, Redactor())
    assert types
    assert set(fake.paths) == {"src/app.py"}


def test_found_works_with_a_one_argument_redactor() -> None:
    class OneArgument:
        def redact(self, text):
            return text.replace("x", "redacted")

    assert hooks._found(OneArgument(), "x") == ["generic"]


def test_large_values_pass_the_repo_relative_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake = _on(monkeypatch, SECRET_ROW)
    file_path = _repo_file(tmp_path, PASSWORD_LINE + "\n")
    values = Redactor().large_values(file_path)
    assert set(fake.paths) == {"src/app.py"}
    assert PASSWORD_LINE in values


def test_egress_gate_returns_text_model_finding_and_propagates_block(monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, SECRET_ROW)
    assert any(f.type == "TEXT_MODEL" for f in strict_findings("a = 1\n" + PASSWORD_LINE + "\n"))

    def blocked(*_args):
        raise text_plan.TextModelBlocked("x")

    monkeypatch.setattr(text_plan, "findings_for", blocked)
    with pytest.raises(text_plan.TextModelBlocked):
        strict_findings("a = 1\n" + PASSWORD_LINE + "\n")


# Lines no rule matches (the password line above is a row twice over: a row pattern matches it and the password policy proposes it).
# The older verifier redacts a value and leaves its name; only the text model hides the whole line.
MODEL_ONLY_LINE = "keyring_label: synthetic-label-0007"  # a model row; at most a candidate, never a rule finding
CANDIDATE_LINE = 'service_token_name = "synthetic-value-0008"'  # a model row with a candidate, no rule finding


def test_a_flagged_line_is_hidden_whole_name_included(monkeypatch: pytest.MonkeyPatch) -> None:
    text = f"a = 1\n{MODEL_ONLY_LINE}\nb = 2"
    _on(monkeypatch, {"synthetic-label-0007": RowResult(SECRET, 0.9)})
    redacted = Redactor().redact(text).split("\n")
    assert redacted[0] == "a = 1" and redacted[2] == "b = 2" and len(redacted) == 3
    assert "synthetic-label-0007" not in redacted[1] and "keyring_label" not in redacted[1]  # the whole line, name included


def test_a_line_only_the_model_can_flag_is_hidden_for_review_too(monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, {"synthetic-label-0007": RowResult(REVIEW, None, "files")})
    assert "synthetic-label-0007" not in Redactor().redact(f"a = 1\n{MODEL_ONLY_LINE}")


def test_a_candidate_follows_the_models_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    text = f"{CANDIDATE_LINE}\nb = 2"
    _on(monkeypatch)  # every row SAFE
    assert Redactor().redact(text) == text  # a SAFE row drops its candidate
    _on(monkeypatch, {"synthetic-value-0008": RowResult(SECRET, 0.9)})
    assert "synthetic-value-0008" not in Redactor().redact(text)


# ---- added after the independent review ----
import json  # noqa: E402

TWO_VALUES_LINE = "keyring_label: synthetic-label-0010 backup synthetic-label-0011"  # no rule matches either value


def _decide(event: dict, capsys: pytest.CaptureFixture) -> tuple[int, str]:
    code = hooks.decide(json.dumps(event))
    return code, capsys.readouterr().out


def _denied(out: str) -> bool:
    return bool(out) and json.loads(out)["hookSpecificOutput"]["permissionDecision"] == "deny"


def _read_event(file_path: Path) -> dict:
    return {"tool_name": "Read", "cwd": str(file_path.parents[1]), "tool_input": {"file_path": "src/app.py"}}


def test_off_never_looks_up_a_path_or_a_verifier(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fails(*_args, **_kwargs):
        raise AssertionError("the text model was touched while off")

    monkeypatch.setattr(text_plan, "model_path", fails)
    monkeypatch.setattr(text_plan, "verifier", fails)
    monkeypatch.setattr(text_plan, "findings_for", fails)
    file_path = _repo_file(tmp_path, f"a = 1\n{MODEL_ONLY_LINE}\n")
    Redactor()._redact_file(file_path.read_text(), file_path)
    Redactor().large_values(file_path)
    hooks._types(file_path, Redactor())
    hooks._chunked_types(file_path, Redactor())


def test_two_values_on_a_line_no_rule_matches_are_both_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, {"synthetic-label-0010": RowResult(SECRET, 0.9)})
    redacted = Redactor().redact(f"a = 1\n{TWO_VALUES_LINE}\nb = 2")
    assert "synthetic-label-0010" not in redacted and "synthetic-label-0011" not in redacted and redacted.count("\n") == 2


def test_model_files_absent_hides_a_model_only_line_whole(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HARPO_TEXT_MODEL", "1")
    monkeypatch.setenv("HARPO_TEXT_MODEL_DIR", str(tmp_path / "absent"))
    text_plan.verifier.cache_clear()
    try:
        redacted = Redactor().redact(f"hello world\n{MODEL_ONLY_LINE}").split("\n")
    finally:
        text_plan.verifier.cache_clear()
    assert redacted[0] == "hello world" and "synthetic-label-0007" not in redacted[1] and "keyring_label" not in redacted[1]


def test_chunked_reading_passes_the_path_and_flags(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake = _on(monkeypatch, {"synthetic-label-0007": RowResult(SECRET, 0.9)})
    file_path = _repo_file(tmp_path, f"a = 1\n{MODEL_ONLY_LINE}\nb = 2\n")
    assert hooks._chunked_types(file_path, Redactor()) and set(fake.paths) == {"src/app.py"}


def test_the_hook_denies_a_read_the_model_flags_and_allows_a_safe_one(monkeypatch, tmp_path, capsys) -> None:
    file_path = _repo_file(tmp_path, f"a = 1\n{MODEL_ONLY_LINE}\nb = 2\n")
    _on(monkeypatch, {"synthetic-label-0007": RowResult(SECRET, 0.9)})
    code, out = _decide(_read_event(file_path), capsys)
    assert code == 0 and _denied(out) and "synthetic-label-0007" not in out
    _on(monkeypatch)  # every row SAFE: the candidate on that line is dropped
    assert _decide(_read_event(file_path), capsys) == (0, "")


def test_the_hook_denies_a_read_when_the_model_files_are_absent(monkeypatch, tmp_path, capsys) -> None:
    file_path = _repo_file(tmp_path, f"a = 1\n{MODEL_ONLY_LINE}\nb = 2\n")
    monkeypatch.setenv("HARPO_TEXT_MODEL", "1")
    monkeypatch.setenv("HARPO_TEXT_MODEL_DIR", str(tmp_path / "absent"))
    text_plan.verifier.cache_clear()
    try:
        code, out = _decide(_read_event(file_path), capsys)
    finally:
        text_plan.verifier.cache_clear()
    assert code == 0 and _denied(out)


def test_a_blocked_plan_refuses_in_the_hook_and_in_the_read_tool(monkeypatch, tmp_path, capsys) -> None:
    def blocked(*_args):
        raise text_plan.TextModelBlocked("x")

    file_path = _repo_file(tmp_path, f"a = 1\n{MODEL_ONLY_LINE}\nb = 2\n")
    monkeypatch.setenv("HARPO_TEXT_MODEL", "1")
    monkeypatch.setattr(text_plan, "findings_for", blocked)
    code, out = _decide(_read_event(file_path), capsys)
    assert _denied(out) or code != 0  # refused either way: never an empty allow
    with pytest.raises(text_plan.TextModelBlocked):
        Redactor().safe_read(str(file_path))
