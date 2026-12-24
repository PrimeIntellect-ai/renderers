"""Llama 3: one tool call per message, written as bare JSON."""

import pytest

from renderers import create_renderer
from renderers.base import ToolCallParseStatus as Status
from tests.model_assets import load_test_tokenizer, parse_text
from tests.reference import render_reference

pytestmark = pytest.mark.model

MODEL = "meta-llama/Llama-3.2-1B-Instruct"
TOOLS = [{"name": "f", "description": "d", "parameters": {"type": "object"}}]


def _parse(text):
    parsed = parse_text(MODEL, text, TOOLS)
    return parsed.content, [(c.name, c.arguments, c.status) for c in parsed.tool_calls]


def _call(name):
    return {"function": {"name": name, "arguments": {}}}


def test_a_tool_result_can_be_an_object():
    tokenizer = load_test_tokenizer(MODEL)
    messages = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": None, "tool_calls": [_call("f")]},
        {"role": "tool", "content": {"k": "v", "n": 42}},
        {"role": "assistant", "content": "ok"},
    ]
    expected = render_reference(tokenizer, messages, date_string="26 Jul 2024")
    assert create_renderer(tokenizer).render_ids(messages) == expected


def test_several_calls_are_refused():
    calls = {"role": "assistant", "content": None, "tool_calls": [_call("f")] * 2}
    renderer = create_renderer(load_test_tokenizer(MODEL))
    with pytest.raises(ValueError, match="single tool call"):
        renderer.render_ids([{"role": "user", "content": "x"}, calls])


@pytest.mark.parametrize(
    "answer",
    [
        '{"name": "Ada", "age": 36}',
        '{"name": 5, "parameters": {}}',
        '{"name": "f", broken',
        '{"name": "f", "parameters": {}} is how to call it.',
        '{"name": "f", "parameters": {}}; {"a": 1}',
    ],
)
def test_what_is_not_only_calls_is_an_answer(answer):
    assert _parse(answer) == (answer, [])


def test_calls_separated_by_semicolons():
    call = '{{"name": "f", "parameters": {{"a": "{}"}}}}'
    both = f"{call.format('x')}; {call.format('y;')}"
    expected = [("f", {"a": "x"}, Status.OK), ("f", {"a": "y;"}, Status.OK)]
    assert _parse(both) == ("", expected)
    assert _parse(f"<|python_tag|>{both};") == ("", expected)
