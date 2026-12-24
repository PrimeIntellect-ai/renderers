"""Schema-aware XML argument coercion and Qwen extraction."""

from __future__ import annotations

import pytest

from renderers.parsing import _coerce_arg_value


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("true", True),
        ("True", True),
        ("TRUE", True),
        ("false", False),
        ("False", False),
        ("FALSE", False),
    ],
)
def test_boolean_accepts_case_insensitive(raw, expected):
    value, used_fallback = _coerce_arg_value(raw, {"type": "boolean"})
    assert value is expected
    assert used_fallback is False


@pytest.mark.parametrize("declared", ["boolean", "bool"])
def test_boolean_type_aliases_all_accepted(declared):
    value, used_fallback = _coerce_arg_value("True", {"type": declared})
    assert value is True
    assert used_fallback is False


def test_boolean_garbage_keeps_raw_text_with_invalid_flag():
    value, used_fallback = _coerce_arg_value("yes", {"type": "boolean"})
    assert value == "yes"
    assert used_fallback is True


@pytest.mark.parametrize(
    "declared",
    [["boolean", "null"], ["integer", "null"], ["number", "null"], ["object", "null"]],
)
def test_null_coerces_when_null_is_in_type_set(declared):
    for raw in ("null", "Null", "NULL"):
        value, used_fallback = _coerce_arg_value(raw, {"type": declared})
        assert value is None
        assert used_fallback is False


def test_string_typed_null_returns_verbatim():
    for raw in ("null", "Null", "NULL"):
        value, used_fallback = _coerce_arg_value(raw, {"type": "string"})
        assert value == raw
        assert used_fallback is False


@pytest.mark.parametrize(
    "declared,raw,expected",
    [
        ("integer", "42", 42),
        ("int", "-7", -7),
        ("uint", "0", 0),
        ("long", "9999999999", 9999999999),
        ("short", "12", 12),
        ("unsigned", "5", 5),
    ],
)
def test_int_family_coerces(declared, raw, expected):
    value, used_fallback = _coerce_arg_value(raw, {"type": declared})
    assert value == expected
    assert isinstance(value, int)
    assert used_fallback is False


def test_int_failure_keeps_raw_and_flags_fallback():
    value, used_fallback = _coerce_arg_value("abc", {"type": "integer"})
    assert value == "abc"
    assert used_fallback is True


@pytest.mark.parametrize(
    "raw,expected,exact_type",
    [
        ("3.14", 3.14, float),
        ("-2.5", -2.5, float),
        ("1e3", 1000, int),
        ("1.0", 1, int),
        ("7", 7, int),
    ],
)
def test_float_family_coerces(raw, expected, exact_type):
    value, used_fallback = _coerce_arg_value(raw, {"type": "number"})
    assert value == expected
    assert type(value) is exact_type
    assert used_fallback is False


def test_large_integer_declared_as_number_keeps_its_digits():
    value, _ = _coerce_arg_value("12345678901234567890", {"type": "number"})
    assert value == 12345678901234567890


def test_hy3_keeps_a_whole_float():
    value, _ = _coerce_arg_value("1.0", {"type": "number"}, keep_floats=True)
    assert type(value) is float


def test_float_failure_keeps_raw_and_flags_fallback():
    value, used_fallback = _coerce_arg_value("not-a-number", {"type": "float"})
    assert value == "not-a-number"
    assert used_fallback is True


def test_object_via_json_loads():
    value, used_fallback = _coerce_arg_value('{"k": 1}', {"type": "object"})
    assert value == {"k": 1}
    assert used_fallback is False


def test_object_python_literal_does_not_parse():
    value, used_fallback = _coerce_arg_value("{'k': 1}", {"type": "object"})
    assert value == "{'k': 1}"
    assert used_fallback is True


def test_array_via_json_loads():
    value, used_fallback = _coerce_arg_value("[1, 2, 3]", {"type": "array"})
    assert value == [1, 2, 3]
    assert used_fallback is False


def test_object_total_failure_flags_invalid():
    value, used_fallback = _coerce_arg_value(
        "this is not a json object", {"type": "object"}
    )
    assert value == "this is not a json object"
    assert used_fallback is True


def test_anyof_recursively_flattens_types():
    schema = {"anyOf": [{"type": "integer"}, {"type": "string"}]}

    value, used_fallback = _coerce_arg_value("42", schema)
    assert value == 42
    assert used_fallback is False

    value, used_fallback = _coerce_arg_value("LIS", schema)
    assert value == "LIS"
    assert used_fallback is False


def test_oneof_with_string_branch_recovers_bare_strings():
    schema = {"oneOf": [{"type": "integer"}, {"type": "string"}]}
    value, used_fallback = _coerce_arg_value("hello", schema)
    assert value == "hello"
    assert used_fallback is False


@pytest.mark.parametrize(
    "declared", ["string", "str", "text", "varchar", "char", "enum"]
)
def test_string_family_returns_verbatim(declared):
    value, used_fallback = _coerce_arg_value("True", {"type": declared})
    assert value == "True"
    assert used_fallback is False


def test_string_with_list_form_type():
    value, used_fallback = _coerce_arg_value("True", {"type": ["string"]})
    assert value == "True"
    assert used_fallback is False


def test_no_schema_returns_verbatim_string():
    value, used_fallback = _coerce_arg_value("42", None)
    assert value == "42"
    assert used_fallback is False

    value, used_fallback = _coerce_arg_value("True", None)
    assert value == "True"
    assert used_fallback is False

    value, used_fallback = _coerce_arg_value("hello", None)
    assert value == "hello"
    assert used_fallback is False

    value, used_fallback = _coerce_arg_value("null", None)
    assert value == "null"
    assert used_fallback is False


def test_unknown_type_falls_through_to_terminal_json_loads():
    value, used_fallback = _coerce_arg_value("2024-01-01", {"type": "date"})
    assert value == "2024-01-01"
    assert used_fallback is True

    value, used_fallback = _coerce_arg_value("[1, 2]", {"type": "date"})
    assert value == [1, 2]
    assert used_fallback is False
