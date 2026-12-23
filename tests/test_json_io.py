"""The shared JSON reader and writer refuse duplicate fields and NaN/Infinity both ways."""

import pytest

import json_io


@pytest.mark.parametrize(("text", "error"), [
    ('{"a": 1, "a": 2}', "Duplicate JSON field 'a'"),
    ('{"outer": [{"b": 1, "b": 1}]}', "Duplicate JSON field 'b'"),
    ('{"a": NaN}', "Nonstandard JSON constant NaN"),
    ('[Infinity]', "Nonstandard JSON constant Infinity"),
    ('-Infinity', "Nonstandard JSON constant -Infinity"),
    ('{"a": 1e999}', "Number 1e999 is out of range"),
    ('[-1e999]', "Number -1e999 is out of range"),
])
def test_loads_refuses_duplicate_fields_and_non_finite_numbers(text, error) -> None:
    with pytest.raises(ValueError, match=error):
        json_io.loads(text)


def test_loads_refuses_json_nested_too_deeply() -> None:
    with pytest.raises(ValueError, match="^JSON is nested too deeply to parse$"):
        json_io.loads("[" * 1_000_000 + "]" * 1_000_000)


def test_load_names_the_file(tmp_path) -> None:
    path = tmp_path / "card.json"
    path.write_text('{"seed": 1, "seed": 2}')
    with pytest.raises(ValueError, match=r"card\.json: Duplicate JSON field 'seed'"):
        json_io.load(path)


def test_load_lines_skips_blank_lines_and_names_the_bad_line(tmp_path) -> None:
    path = tmp_path / "episodes.jsonl"
    path.write_bytes(b'\xef\xbb\xbf{"a": 1}\n\n{"a": 2}\n\n')
    assert json_io.load_lines(path) == [{"a": 1}, {"a": 2}]
    path.write_text('{"a": 1}\n{"a": NaN}\n')
    with pytest.raises(ValueError, match=r"episodes\.jsonl:2: Nonstandard JSON constant NaN"):
        json_io.load_lines(path)


def test_load_reads_utf8_with_or_without_a_byte_order_mark(tmp_path) -> None:
    plain, marked, utf16 = tmp_path / "plain.json", tmp_path / "marked.json", tmp_path / "utf16.json"
    plain.write_bytes(b'{"a": 1}')
    marked.write_bytes(b'\xef\xbb\xbf{"a": 1}')
    utf16.write_text('{"a": 1}', encoding="utf-16")
    assert json_io.load(plain) == json_io.load(marked) == {"a": 1}
    with pytest.raises(ValueError):
        json_io.load(utf16)


@pytest.mark.parametrize(("value", "error"), [
    ({"history": [{"loss": 0.5}, {"loss": float("nan")}]}, r"history\[1\]\.loss is nan"),
    ((1, float("inf")), r"\[1\] is inf"),
    (float("-inf"), "the value is -inf"),
])
def test_dumps_refuses_non_finite_numbers_and_says_where(value, error) -> None:
    with pytest.raises(ValueError, match=f"^{error}; JSON has no NaN or Infinity$"):
        json_io.dumps(value)


def test_dumps_refuses_keys_that_collide_and_keeps_other_errors() -> None:
    with pytest.raises(ValueError, match="cannot be read back: Duplicate JSON field '1'"):
        json_io.dumps({1: "a", "1": "b"})
    loop: list = []
    loop.append(loop)
    with pytest.raises(ValueError, match="^Circular reference detected$"):
        json_io.dumps(loop)


def test_dumps_round_trips_through_loads() -> None:
    value = {"b": [1, 2.5, None, True, "x", 1.5e308], "a": {"nested": -0.0}}
    assert json_io.loads(json_io.dumps(value, indent=2, sort_keys=True)) == value
