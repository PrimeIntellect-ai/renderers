"""Unusual tool schemas are declared exactly as the official reference does."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from renderers import create_renderer
from tests.model_assets import load_test_tokenizer
from tests.models import MODELS
from tests.reference import render_reference

pytestmark = pytest.mark.model

_STRING = {"type": "string"}


def _object(properties: dict[str, Any], **keys: Any) -> dict[str, Any]:
    return {"type": "object", "properties": properties, **keys}


_PROPERTIES: dict[str, Any] = {
    "described": {"type": "string", "description": "  A <b>&\"'é\n second line \n"},
    "empty_description": {"type": "string", "description": ""},
    "default_false": {"type": "boolean", "default": False},
    "default_none": {"type": "string", "default": None},
    "default_zero": {"type": "integer", "default": 0},
    "default_text": {"type": "string", "default": "日本 <b>"},
    "default_list": {"type": "array", "items": _STRING, "default": []},
    "default_object": {"type": "object", "default": {"z": 1, "b": True}},
    "enum_text": {"type": "string", "enum": ["é", "日本", "<b>"]},
    "enum_integer": {"type": "integer", "enum": [1, 2]},
    "enum_untyped": {"enum": ["x", 1, None, True]},
    "enum_wrong_type": {"type": "string", "enum": ["x", 1]},
    "const": {"const": "x"},
    "any_of": {"anyOf": [_STRING, {"type": "null"}], "description": "d"},
    "one_of": {"oneOf": [_STRING, {"type": "integer"}]},
    "all_of": {"allOf": [_STRING]},
    "types": {"type": ["string", "null"]},
    "all_types": {
        "type": ["string", "number", "integer", "boolean", "object", "array", "null"]
    },
    "enum_types": {"type": ["string", "null"], "enum": ["x", None]},
    "enum_boolean": {"type": "boolean", "enum": [True]},
    "nullable": {"type": "string", "nullable": True},
    "untyped": {"description": "anything"},
    "empty": {},
    "nested": _object({"b": _object({"c": _STRING}, required=["c"])}, required=["b"]),
    "map": {"type": "object", "additionalProperties": _STRING},
    "any_map": {"type": "object", "additionalProperties": True},
    "objects": {"type": "array", "items": _object({"b": _STRING}, required=["b"])},
    "arrays": {"type": "array", "items": {"type": "array", "items": _STRING}},
    "items_missing": {"type": "array"},
    "text_limits": {"type": "string", "minLength": 1, "pattern": "^a$"},
    "number_limits": {"type": "number", "minimum": 0, "maximum": 1.5},
    "extra_keys": {"type": "string", "examples": ["é", "<&>'"], "x": {"k": "é"}},
}
_PARAMETERS: dict[str, dict[str, Any]] = {
    **{name: _object({"a": schema}) for name, schema in _PROPERTIES.items()},
    "required": _object({"é": _STRING, "b": _STRING}, required=["é"]),
    "required_none": _object({"a": _STRING}, required=[]),
    "no_properties": {"type": "object"},
    "empty_properties": _object({}),
    "closed": _object({"a": _STRING}, additionalProperties=False, title="T"),
    "recursive": _object({"a": {"$ref": "#"}}),
    "defs": _object(
        {"b": {"$ref": "#/$defs/Z"}, "a": {"$ref": "#/$defs/A"}},
        **{"$defs": {"Z": _object({"z": {"$ref": "#/$defs/Z"}}), "A": _STRING}},
    ),
    "definitions": _object(
        {"a": {"$ref": "#/definitions/T"}}, definitions={"T": _STRING}
    ),
}
_FUNCTIONS: dict[str, dict[str, Any]] = {
    "no_description": {"parameters": _object({"a": _STRING})},
    "null_description": {"description": None, "parameters": _object({"a": _STRING})},
    "empty_description": {"description": "", "parameters": _object({"a": _STRING})},
    "null_property_description": {
        "description": "d",
        "parameters": _object({"a": {"type": "string", "description": None}}),
    },
    "bare_property": {"description": "d", "parameters": _object({"a": True})},
    "untyped_parameters": {"description": "d", "parameters": {"required": ["a"]}},
    "no_parameters": {"description": "d"},
    "null_parameters": {"description": "d", "parameters": None},
    "strict": {"description": "d", "parameters": _object({}), "strict": True},
    "response": {"description": "d", "response": {"type": "object"}},
    "untyped_response": {"description": "d", "response": {"description": "r"}},
    "null_response": {"description": "d", "response": None},
}


def _tool(name: str, function: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, **function}}


# One prompt each: Kimi K2.5 declares all tools differently if one is unusual.
_TOOLS = [
    *(
        _tool(name, {"description": f"Does {name}.", "parameters": parameters})
        for name, parameters in _PARAMETERS.items()
    ),
    *(_tool(name, function) for name, function in _FUNCTIONS.items()),
]


@pytest.mark.parametrize("model", MODELS, ids=lambda model: model.name)
def test_tool_declarations_match_reference(model):
    tokenizer = load_test_tokenizer(model.name)
    renderer = create_renderer(tokenizer, model.config_class())
    messages = [{"role": "user", "content": "q"}]
    compared = 0
    for tool in _TOOLS:
        try:
            expected = render_reference(
                tokenizer,
                copy.deepcopy(messages),
                tools=[copy.deepcopy(tool)],
                add_generation_prompt=True,
                **model.reference_options,
            )
        except Exception:
            continue  # The reference rejects this shape, so nothing defines it.
        got = renderer.render_ids(messages, tools=[tool], add_generation_prompt=True)
        name = tool["function"]["name"]
        assert tokenizer.decode(got) == tokenizer.decode(expected), name
        assert got == expected, name
        compared += 1
    assert compared >= len(_PARAMETERS)
