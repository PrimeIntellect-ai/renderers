"""Laguna: arguments are decoded by the schema of the tool, as in vLLM."""

import pytest

from renderers.base import ToolCallParseStatus as Status
from tests.model_assets import parse_text

pytestmark = pytest.mark.model


@pytest.mark.parametrize(
    ("schema", "text", "value"),
    [
        ({"$ref": "#/$defs/Name"}, "5", "5"),
        ({"enum": ["5", "6"]}, "5", "5"),
        ({"const": 5}, "5", 5),
        ({"allOf": [{"type": ["string", "integer"]}, {"type": "string"}]}, "5", "5"),
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, " a ", " a "),
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "null", None),
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "5", "5"),
        ({"type": "boolean"}, "True", True),
        ({"type": "array"}, "('a', 1)", ["a", 1]),
        ({}, "5", 5),
    ],
)
def test_arguments_are_decoded_by_schema(schema, text, value):
    parameters = {
        "type": "object",
        "properties": {"a": schema},
        "$defs": {"Name": {"type": "string"}},
    }
    call = f"<tool_call>f\n<arg_key>a</arg_key>\n<arg_value>{text}</arg_value>\n</tool_call>"
    tools = [{"name": "f", "description": "d", "parameters": parameters}]
    [parsed] = parse_text("poolside/Laguna-XS.2", call, tools).tool_calls
    assert (parsed.arguments, parsed.status) == ({"a": value}, Status.OK)
