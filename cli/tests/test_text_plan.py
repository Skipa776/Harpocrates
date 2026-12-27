"""The text planner (ml/text_plan.py) on synthetic text: which findings stand and which lines get a finding."""

import json
from pathlib import Path

import pytest

from Harpocrates import envvars
from Harpocrates.core.result import EvidenceType, Finding
from Harpocrates.ml import text_plan
from Harpocrates.ml import text_verifier as tv
from Harpocrates.ml.text_plan import (
    TextModelBlocked,
    findings_for,
    model_path,
    plan,
    split_lines,
    status,
)
from Harpocrates.ml.text_verifier import REVIEW, SAFE, SECRET, RowResult, TextVerifier

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "text_model" / "fixtures.json").read_text(encoding="utf-8"))["fixtures"]


class FakeVerifier:
    """Answers each row from a table (the first key found in the row's line wins; default SAFE) and records its calls."""

    def __init__(self, table=(), reply=None):
        self.table, self.reply, self.calls = dict(table), reply, []

    def score(self, lines, rows, path, deadline=None):  # the hook hands its deadline to the planner
        self.calls.append((list(lines), list(rows), path))
        if self.reply is not None:
            return list(self.reply)
        return [next((result for key, result in self.table.items() if key in lines[row]), RowResult(SAFE, 0.0))
                for row in rows]


def secret(p=0.97):
    return RowResult(SECRET, p)


def review():
    return RowResult(REVIEW)


def candidate(token, line=None):
    return Finding(type="GENERIC_SECRET", snippet="", evidence=EvidenceType.ENTROPY, line=line, token=token)


def rule(token, line=None):
    return Finding(type="RULE_TEST", snippet="", evidence=EvidenceType.REGEX, line=line, token=token)


def model_only(token, line, verdict_type="TEXT_MODEL", confidence=0.97):
    return Finding(type=verdict_type, snippet="", evidence=EvidenceType.ML, line=line, token=token, confidence=confidence)


def kinds(findings):
    return [(f.type, f.line, f.token) for f in findings]


@pytest.fixture(scope="module")
def bundle():
    pytest.importorskip("tokenizers")
    pytest.importorskip("onnxruntime")
    folder = envvars.getenv("TEXT_MODEL_DIR")
    if not folder or not all((Path(folder) / n).is_file() for n in (tv.MODEL, tv.CONFIG, tv.TOKENIZER)):
        pytest.skip("HARPO_TEXT_MODEL_DIR does not hold the model files: the text model is NOT tested")
    return Path(folder)


def test_rule_finding_stands_on_a_safe_row_and_candidates_follow_their_rows():
    text = 'token = "synthetic-value-0001"\npassword = "synthetic-value-0002"\napi_key = "synthetic-value-0003"'
    fake = FakeVerifier({"0001": secret()})
    cand_secret, rule_safe, cand_safe = candidate("synthetic-value-0001", 1), rule("synthetic-value-0002", 2), candidate("synthetic-value-0003", 3)
    got = plan(text, "app/config.py", [cand_safe, rule_safe, cand_secret], fake)
    assert got.findings == [rule_safe, cand_secret, model_only('token = "synthetic-value-0001"', 1)]
    assert got.verdict == SECRET and got.review == 0 and got.rows == 3
    assert fake.calls[0][1] == [0, 1, 2]


def test_a_model_only_secret_row_gets_a_text_model_finding():
    text = '  password = "synthetic-value-0002"  '
    got = plan(text, "a.py", [], FakeVerifier({"0002": secret(0.93)}))
    assert got.findings == [model_only('password = "synthetic-value-0002"', 1, confidence=0.93)]
    assert got.verdict == SECRET and got.review == 0 and got.rows == 1


def test_a_secret_row_with_a_candidate_keeps_it_and_gets_a_line_finding():
    text = 'token = "synthetic-value-0020"'
    cand = candidate("synthetic-value-0020", 1)
    got = plan(text, "a.py", [cand], FakeVerifier({"0020": secret()}))
    assert got.findings == [cand, model_only('token = "synthetic-value-0020"', 1)]
    assert got.verdict == SECRET


def test_two_secrets_on_one_line_give_one_line_finding_holding_both_values():
    text = 'password = "synthetic-value-0021"; other = "synthetic-value-0022"'
    got = plan(text, "a.py", [rule("synthetic-value-0021", 1)], FakeVerifier({"0021": secret()}))
    assert got.verdict == SECRET
    line_findings = [f for f in got.findings if f.type == "TEXT_MODEL"]
    assert len(line_findings) == 1 and line_findings[0].line == 1
    assert "synthetic-value-0021" in line_findings[0].token and "synthetic-value-0022" in line_findings[0].token


def test_review_rows_keep_candidates_and_give_text_model_review():
    text = 'token = "synthetic-value-0003"\npassword = "synthetic-value-0004"'
    got = plan(text, "a.py", [candidate("synthetic-value-0003", 1)],
               FakeVerifier({"0003": review(), "0004": review()}))
    assert got.findings == [candidate("synthetic-value-0003", 1),
                            model_only('token = "synthetic-value-0003"', 1, "TEXT_MODEL_REVIEW", None),
                            model_only('password = "synthetic-value-0004"', 2, "TEXT_MODEL_REVIEW", None)]
    assert got.verdict == REVIEW and got.review == 2 and got.rows == 2


def test_everything_safe_and_no_rule_finding_gives_safe():
    text = 'x = 1\npassword = "synthetic-value-0005"'
    got = plan(text, "a.py", [], FakeVerifier())
    assert got.findings == [] and got.verdict == SAFE and got.review == 0 and got.rows == 1


def test_a_wrong_line_number_is_corrected_by_the_token():
    text = 'alpha = 1\npassword = "synthetic-value-0006"\nbeta = 2'
    fake = FakeVerifier({"0006": secret()})
    cand = candidate("synthetic-value-0006", 3)
    got = plan(text, "a.py", [cand], fake)
    assert got.findings == [cand, model_only('password = "synthetic-value-0006"', 2)]
    assert fake.calls[0][1] == [1]  # placed on line 2, so row 1 is the one scored


def test_the_containing_line_nearest_the_given_number_wins():
    text = 'token = "synthetic-value-0006"\na = 1\nb = 2\nkey = "synthetic-value-0006"\nc = 3'
    cand = candidate("synthetic-value-0006", 5)  # nearest holder is line 4 (index 3), not line 1
    got = plan(text, "a.py", [cand], FakeVerifier({"key =": secret()}))
    assert got.findings == [cand, model_only('key = "synthetic-value-0006"', 4)] and got.verdict == SECRET


def test_an_unplaced_candidate_blocks_the_plan_and_is_not_in_the_findings():
    text = "x = 1\ny = 2"
    cand = candidate("synthetic-value-0010", None)
    got = plan(text, "a.py", [cand], FakeVerifier())
    assert got.blocked is True and got.findings == [] and got.verdict == REVIEW and got.rows == 0 and got.review == 0


def test_an_unplaced_rule_finding_blocks_the_plan_and_is_still_in_the_findings():
    unplaced = rule("synthetic-value-0041", None)
    got = plan("x = 1\ny = 2", "a.py", [unplaced], FakeVerifier())
    assert got.blocked is True and got.findings == [unplaced] and got.verdict == SECRET


def test_crlf_and_lone_cr_give_the_same_lines_and_rows_are_zero_based():
    crlf = 'a = 1\r\npassword = "synthetic-value-0002"\r\nb = 2\r'
    lf = 'a = 1\npassword = "synthetic-value-0002"\nb = 2\n'
    cr = 'a = 1\rpassword = "synthetic-value-0002"\rb = 2\r'
    expected = ["a = 1", 'password = "synthetic-value-0002"', "b = 2", ""]
    assert split_lines(crlf) == split_lines(lf) == split_lines(cr) == expected
    fake = FakeVerifier()
    results = [plan(text, "a.py", [], fake) for text in (crlf, lf)]
    assert results[0] == results[1]
    assert fake.calls[0][1] == [1] and fake.calls[1][1] == [1]  # the password line is row 1 (0-based)
    assert fake.calls[0][0] == expected


def test_too_few_results_make_every_row_review():
    text = 'token = "synthetic-value-0011"\npassword = "synthetic-value-0012"'
    got = plan(text, "a.py", [candidate("synthetic-value-0011", 1)], FakeVerifier(reply=[secret()]))
    assert got.verdict == REVIEW and got.review == 2 and got.rows == 2
    assert [f.type for f in got.findings] == ["GENERIC_SECRET", "TEXT_MODEL_REVIEW", "TEXT_MODEL_REVIEW"]


def test_too_many_results_make_every_row_review():
    text = 'token = "synthetic-value-0011"\npassword = "synthetic-value-0012"'
    got = plan(text, "a.py", [], FakeVerifier(reply=[secret(), secret(), secret()]))
    assert got.verdict == REVIEW and got.review == 2 and got.rows == 2
    assert [f.type for f in got.findings] == ["TEXT_MODEL_REVIEW", "TEXT_MODEL_REVIEW"]


def test_a_flagged_whitespace_line_gets_no_made_up_finding_but_the_verdict_reflects_it():
    text = "a = 1\n   \nb = 2"
    cand = candidate("   ", 2)
    got = plan(text, "a.py", [cand], FakeVerifier({"   ": secret()}))
    assert got.findings == [cand] and got.verdict == SECRET and got.rows == 1


def test_a_whitespace_row_after_a_private_key_header_gets_no_finding_and_the_verdict_is_secret():
    text = "-----BEGIN PRIVATE KEY-----\n   \nx"
    fake = FakeVerifier({"   ": secret()})
    got = plan(text, "a.py", [], fake)
    assert fake.calls[0][1] == [1]  # the line after the header is a row
    assert got.findings == [] and got.verdict == SECRET


def test_the_path_is_passed_to_the_verifier_unchanged():
    fake = FakeVerifier()
    plan('password = "synthetic-value-0013"', "src/deep/Settings.py", [], fake)
    assert fake.calls[0][2] == "src/deep/Settings.py"


def test_a_rule_finding_on_a_secret_row_gets_a_text_model_line_finding():
    text = 'password = "synthetic-value-0014"'
    fake_rule = rule("synthetic-value-0014", 1)
    got = plan(text, "a.py", [fake_rule], FakeVerifier({"0014": secret()}))
    assert got.findings == [fake_rule, model_only(text, 1)] and got.verdict == SECRET and got.rows == 1


def test_a_rule_finding_on_a_safe_row_with_an_unusable_token_gets_a_rule_line_finding():
    text = "x = 1\ny = 2\nz = 3"
    got = plan(text, "a.py", [rule(None, 1), rule("synthetic-value-0031", 2)], FakeVerifier())
    assert kinds(got.findings[2:]) == [("TEXT_MODEL_RULE_LINE", 1, "x = 1"), ("TEXT_MODEL_RULE_LINE", 2, "y = 2")]
    assert got.verdict == SECRET  # a rule finding is always SECRET


def test_a_rule_finding_with_an_unusable_token_on_a_secret_row_gets_only_the_text_model_line_finding():
    got = plan("x = 1", "a.py", [rule(None, 1)], FakeVerifier({"x = 1": secret()}))
    assert kinds(got.findings) == [("RULE_TEST", 1, None), ("TEXT_MODEL", 1, "x = 1")]


def test_without_model_files_every_row_is_review_and_candidates_stand(tmp_path):
    text = 'token = "synthetic-value-0007"\npassword = "synthetic-value-0009"'
    cand = candidate("synthetic-value-0007", 1)
    got = plan(text, "a.py", [cand], TextVerifier(tmp_path / "absent"))
    assert got.findings == [cand, model_only('token = "synthetic-value-0007"', 1, "TEXT_MODEL_REVIEW", None),
                            model_only('password = "synthetic-value-0009"', 2, "TEXT_MODEL_REVIEW", None)]
    assert got.verdict == REVIEW and got.review == 2 and got.rows == 2


def test_a_real_fixture_line_gets_a_text_model_finding(bundle):
    verifier = TextVerifier(bundle)
    threshold = verifier.threshold
    assert threshold is not None
    f = next(item for item in FIXTURES if item["p_fp32"] >= threshold)
    got = plan("\n".join(f["source_lines"]), f["rel"].split("/", 1)[-1], [], verifier)
    assert any(x.type == "TEXT_MODEL" and x.line == f["line"] + 1 for x in got.findings)
    assert got.verdict == SECRET


def test_model_path_inside_a_repository_with_a_git_folder(tmp_path):
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    assert model_path(root / "src" / "app.py", cwd=tmp_path) == "src/app.py"


def test_model_path_inside_a_repository_whose_git_is_a_file(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    assert model_path(root / "a.txt", cwd=tmp_path) == "a.txt"


def test_model_path_uses_the_nearest_git(tmp_path):
    outer, inner = tmp_path / "outer", tmp_path / "outer" / "inner"
    (outer / ".git").mkdir(parents=True)
    inner.mkdir(parents=True)
    (inner / ".git").write_text("gitdir: x\n", encoding="utf-8")
    assert model_path(inner / "deep" / "x.py", cwd=tmp_path) == "deep/x.py"


def test_model_path_without_git_is_relative_to_cwd_when_inside_it(tmp_path):
    work = tmp_path / "work"
    assert model_path(work / "sub" / "f.py", cwd=work) == "sub/f.py"


def test_model_path_outside_cwd_is_the_file_name(tmp_path):
    assert model_path(tmp_path / "elsewhere" / "f.py", cwd=tmp_path / "work") == "f.py"


def test_model_path_relative_argument_is_made_absolute_against_cwd(tmp_path):
    work = tmp_path / "work"
    assert model_path("sub/f.py", cwd=work) == "sub/f.py"


def test_model_path_is_cut_to_120_characters_and_never_absolute(tmp_path):
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    rel = "d" * 200 + "/f.py"
    got = model_path(root / rel, cwd=tmp_path)
    assert got == rel[:120] and len(got) == 120
    assert model_path("", cwd=tmp_path) == ""
    for value in (model_path(root / "a.py", cwd=tmp_path), model_path(tmp_path / "x" / "y.py", cwd=tmp_path / "w")):
        assert not value.startswith("/")


def test_findings_for_returns_the_plan_findings(monkeypatch):
    fake = FakeVerifier({"0050": secret()})
    monkeypatch.setattr(text_plan, "verifier", lambda: fake)
    assert findings_for('password = "synthetic-value-0050"', "a.py", []) == [model_only('password = "synthetic-value-0050"', 1)]


def test_findings_for_raises_when_blocked_and_the_message_holds_no_input_text(monkeypatch):
    monkeypatch.setattr(text_plan, "verifier", lambda: FakeVerifier())
    with pytest.raises(TextModelBlocked) as excinfo:
        findings_for('secret = "synthetic-value-0051"', "a.py", [candidate("synthetic-value-0052", None)])
    message = str(excinfo.value)
    assert "synthetic-value-0051" not in message and "secret" not in message


def test_status_is_text_mode_and_reports_missing_files(monkeypatch, tmp_path):
    monkeypatch.setenv("HARPO_TEXT_MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("HARPOCRATES_TEXT_MODEL_DIR", raising=False)
    assert status() == {"mode": "text", "files_present": False}
