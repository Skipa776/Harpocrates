"""The text model's row text and token IDs equal the training project's 128 synthetic fixtures (I2)."""

import json
from pathlib import Path

import pytest

from Harpocrates import envvars
from Harpocrates.ml import text_rows

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "text_model" / "fixtures.json").read_text(encoding="utf-8"))["fixtures"]


@pytest.fixture(scope="module")
def tokenizer():
    pytest.importorskip("tokenizers")
    folder = envvars.getenv("TEXT_MODEL_DIR")
    if not folder or not (Path(folder) / "tokenizer.json").is_file():
        pytest.skip("HARPO_TEXT_MODEL_DIR has no tokenizer.json: parity with training is NOT tested")
    return text_rows.load_tokenizer(Path(folder) / "tokenizer.json")


def _path(rel: str) -> str:
    return rel.split("/", 1)[-1]  # a fixture path starts with its repository folder, which the model never saw


def test_fixture_set_is_the_exported_one():
    assert len(FIXTURES) == 128 and len({f["kind"] for f in FIXTURES}) == 16
    assert sum(f["vprime"] for f in FIXTURES) == 16


def test_text_and_token_ids_equal_training_on_every_fixture(tokenizer):
    for f in FIXTURES:
        lines, i, path = f["source_lines"], f["line"], _path(f["rel"])
        assert text_rows.row_text(lines, i, path, tokenizer) == f["text"], f["kind"]
        ids, mask = text_rows.encode_rows(lines, [i], path, tokenizer)
        assert ids[0] == f["input_ids"], f["kind"]
        assert mask[0] == [1] * f["length"] + [0] * (text_rows.MAX_TOKENS - f["length"]), f["kind"]  # padded on the right


def test_rows_come_back_in_the_order_asked_for(tokenizer):
    f = FIXTURES[0]
    lines, path = f["source_lines"], _path(f["rel"])
    one = {i: text_rows.encode_rows(lines, [i], path, tokenizer)[0][0] for i in range(len(lines))}
    rows = [2, 0, 1, 1, 0]  # reordered and repeated
    ids, mask = text_rows.encode_rows(lines, rows, path, tokenizer)
    assert ids == [one[i] for i in rows] and len(mask) == len(rows)
    assert one[f["line"]] == f["input_ids"] and len({tuple(v) for v in one.values()}) == len(lines)


@pytest.mark.parametrize("index", [-1, 3, 99])
def test_a_row_outside_the_file_is_refused(index):
    with pytest.raises(IndexError):
        text_rows.row_text(["a", "b", "c"], index, "f", _Offsets(10_000))
    with pytest.raises(IndexError):
        text_rows.row_text([], 0, "f", _Offsets(10_000))


@pytest.mark.parametrize("line, start", [
    ('a = "short" + "longer one"', 15),  # the longest quoted string
    ('"abc" "xyz"', 1),  # a tie: the earliest
    ("password = hunter2", 11),  # no quotes: the text after the first assignment sign
    ("retries := 3", 11),
    ("key = ;", 0),  # nothing but punctuation after the sign: the earliest longest word
    ("just some words here", 10),
    ("", 0),
    ("   ", 0),
])
def test_value_start(line, start):
    assert text_rows.value_start(line) == start


class _Offsets:
    """A stand-in tokenizer: one token per character up to `kept` characters (what a 128-token cut does to a long text)."""

    def __init__(self, kept):
        self.kept = kept

    def encode(self, text):
        return type("E", (), {"offsets": [(0, 0)] + [(i, i + 1) for i in range(min(len(text), self.kept))]})()


def test_neighbours_and_path_are_cut_and_a_missing_neighbour_is_left_out():
    q, tok = text_rows.QUESTION, _Offsets(10_000)
    assert text_rows.row_text(["x = 1"], 0, "", tok) == f"{q} </s> x = 1 </s>  </s> "
    assert text_rows.row_text(["a", "x = 1"], 1, "p.py", tok) == f"{q} </s> x = 1 </s> a </s> p.py"
    assert text_rows.row_text(["x = 1", "b"], 0, "p.py", tok) == f"{q} </s> x = 1 </s> b </s> p.py"
    long = text_rows.row_text(["p" * 300, "x = 1", "n" * 300], 1, "d/" + "f" * 200, tok)
    assert long == f"{q} </s> x = 1 </s> {'p' * 200} | {'n' * 200} </s> {('d/' + 'f' * 200)[:120]}"


def test_a_value_the_model_would_not_see_gets_the_window():
    q = text_rows.QUESTION
    line = "k" * 400 + ' = "' + "v" * 400 + '"'
    start = text_rows.value_start(line)
    assert start == 404
    seen = text_rows.row_text([line], 0, "f", _Offsets(len(q) + 6 + start + 1))  # the value's first character is kept
    assert seen == f"{q} </s> {line[:600]} </s>  </s> f"
    cut = text_rows.row_text([line], 0, "f", _Offsets(len(q) + 6 + start))  # the cut falls just before the value
    assert cut == f"{q} </s> {line[start - 75:start + 225]} </s>  </s> f"


@pytest.mark.parametrize("pad, windowed", [(595, False), (596, True)])  # the value starts at 599 and at 600
def test_a_value_from_600_characters_on_always_gets_the_window(pad, windowed):
    line = "k" * pad + ' = "' + "v" * 50 + '"'
    start = text_rows.value_start(line)
    text = text_rows.row_text([line], 0, "f", _Offsets(10_000))  # every character kept: only the 600 rule can window it
    anchor = line[start - 75:start + 225] if windowed else line[:600]
    assert start == pad + 4 and text == f"{text_rows.QUESTION} </s> {anchor} </s>  </s> f"
