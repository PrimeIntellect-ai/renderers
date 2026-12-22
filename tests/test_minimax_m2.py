"""MiniMax M2: structured tool results, the persona, and calls in XML."""

import pytest

from renderers import MiniMaxM2RendererConfig, create_renderer
from renderers.base import ToolCallParseStatus as Status
from tests.model_assets import load_test_tokenizer, parse_text
from tests.reference import render_reference

pytestmark = pytest.mark.model

MODEL = "MiniMaxAI/MiniMax-M2.5"
USER = {"role": "user", "content": "Hi"}
STRINGS = {"type": "object", "properties": {k: {"type": "string"} for k in "ab"}}
TOOLS = [{"name": "f", "description": "d", "parameters": STRINGS}]


def _parse(body: str):
    text = f"</think>\n\n<minimax:tool_call>\n{body}\n</minimax:tool_call>"
    calls = parse_text(MODEL, text, TOOLS).tool_calls
    return [(c.name, c.arguments, c.status) for c in calls]


def test_outputs_of_a_tool_result():
    tokenizer = load_test_tokenizer(MODEL)
    call = {"type": "function", "function": {"name": "f", "arguments": {"a": "x"}}}
    messages = [
        USER,
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": [{"output": "A"}, {"output": "B"}]},
    ]
    expected = render_reference(tokenizer, messages)
    assert create_renderer(tokenizer).render_ids(messages) == expected


def test_model_identity_replaces_the_persona_of_the_template():
    tokenizer = load_test_tokenizer("MiniMaxAI/MiniMax-M2")
    config = MiniMaxM2RendererConfig(model_identity="You are Max.")
    text = tokenizer.decode(create_renderer(tokenizer, config).render_ids([USER]))
    assert "You are Max." in text
    assert "Knowledge cutoff" not in text


def test_unclosed_parameter_keeps_the_next_one():
    assert _parse(
        '<invoke name="f">\n<parameter name="a">x\n<parameter name="b">y</parameter>\n'
        "</invoke>"
    ) == [("f", {"a": "x", "b": "y"}, Status.OK)]


def test_unclosed_last_parameter_is_kept():
    assert _parse(
        '<invoke name="f">\n<parameter name="a">x</parameter>\n'
        '<parameter name="b">y</invoke>'
    ) == [("f", {"a": "x", "b": "y"}, Status.OK)]


def test_unclosed_invoke_is_reported():
    call = '<invoke name="f">\n<parameter name="a">x</parameter>\n'
    assert _parse(f"{call}</invoke>\n{call}") == [
        ("f", {"a": "x"}, Status.OK),
        ("f", {"a": "x"}, Status.UNCLOSED_BLOCK),
    ]
    assert _parse(f"{call}{call}</invoke>\n") == [
        ("f", {"a": "x"}, Status.UNCLOSED_BLOCK),
        ("f", {"a": "x"}, Status.OK),
    ]


@pytest.mark.parametrize("quote", ["'", ""])
def test_names_in_other_quotes(quote):
    call = '<invoke name="f">\n<parameter name="a">say "x"</parameter>\n</invoke>'
    call = call.replace('"f"', f"{quote}f{quote}").replace('"a"', f"{quote}a{quote}")
    assert _parse(call) == [("f", {"a": 'say "x"'}, Status.OK)]


@pytest.mark.parametrize("name", ['"f" x="1"', "f x=1", "\"f'", '"f', 'f"'])
def test_rejects_a_broken_name(name):
    [(found, _, status)] = _parse(f"<invoke name={name}>\n</invoke>")
    assert (found, status) == (None, Status.MALFORMED_STRUCTURE)


@pytest.mark.parametrize("name", ['"f" ', "f ", "'f' "])
def test_allows_a_space_after_the_name(name):
    assert _parse(f"<invoke name={name}>\n</invoke>") == [("f", {}, Status.OK)]


def test_checks_the_name():
    assert _parse('<invoke name="g">\n</invoke>') == [("g", {}, Status.UNKNOWN_TOOL)]
