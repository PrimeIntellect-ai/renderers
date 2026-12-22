"""Calls that a parser must not report as ``OK``, or must not report at all."""

from __future__ import annotations

import pytest

from renderers import create_renderer
from renderers.base import ToolCallParseStatus as Status
from tests.model_assets import load_test_tokenizer

pytestmark = pytest.mark.model

_TOOLS = [
    {
        "name": "f",
        "description": "d",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
        },
    }
]

# Families whose format writes the arguments as one JSON value.
_JSON_CALLS = {
    "Qwen/Qwen3-8B": '<tool_call>\n{{"name": "f", "arguments": {args}}}\n</tool_call>',
    "deepseek-ai/DeepSeek-R1": (
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>f\n"
        "```json\n{args}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
    ),
    "moonshotai/Kimi-K2-Instruct": (
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0"
        "<|tool_call_argument_begin|>{args}<|tool_call_end|>"
        "<|tool_calls_section_end|>"
    ),
    "openai/gpt-oss-20b": (
        "<|start|>assistant<|channel|>commentary to=functions.f "
        "<|constrain|>json<|message|>{args}<|call|>"
    ),
    "meta-llama/Llama-3.2-1B-Instruct": '{{"name": "f", "parameters": {args}}}',
}


def _parse(model: str, text: str):
    tokenizer = load_test_tokenizer(model)
    ids = tokenizer.encode(text, add_special_tokens=False)
    return create_renderer(tokenizer).parse_response(ids, tools=_TOOLS)


@pytest.mark.parametrize("model", _JSON_CALLS)
def test_json_arguments_must_be_an_object(model):
    good = _parse(model, _JSON_CALLS[model].format(args='{"a": "x"}'))
    assert [(c.name, c.arguments, c.status) for c in good.tool_calls] == [
        ("f", {"a": "x"}, Status.OK)
    ]

    for args in ("[1]", '"x"', "5", "null"):
        calls = _parse(model, _JSON_CALLS[model].format(args=args)).tool_calls
        assert [(c.name, c.status) for c in calls] == [
            ("f", Status.MALFORMED_STRUCTURE)
        ], args


def test_qwen3_name_must_be_a_string():
    text = '<tool_call>\n{"name": ["f"], "arguments": {}}\n</tool_call>'
    [call] = _parse("Qwen/Qwen3-8B", text).tool_calls
    assert (call.name, call.status) == (None, Status.MALFORMED_STRUCTURE)


@pytest.mark.parametrize(
    "answer", ['{"name": "Ada", "age": 36}', '{"name": 5, "parameters": {}}']
)
def test_llama_json_answer_is_not_a_tool_call(answer):
    parsed = _parse("meta-llama/Llama-3.2-1B-Instruct", answer)
    assert (parsed.content, parsed.tool_calls) == (answer, [])


def _minimax(body: str):
    text = f"</think>\n\n<minimax:tool_call>\n{body}\n</minimax:tool_call>"
    calls = _parse("MiniMaxAI/MiniMax-M2.5", text).tool_calls
    return [(c.name, c.arguments, c.status) for c in calls]


def test_minimax_unclosed_parameter_keeps_the_next_one():
    assert _minimax(
        '<invoke name="f">\n<parameter name="a">x\n<parameter name="b">y</parameter>\n'
        "</invoke>"
    ) == [("f", {"a": "x", "b": "y"}, Status.OK)]


def test_minimax_unclosed_last_parameter_is_kept():
    assert _minimax(
        '<invoke name="f">\n<parameter name="a">x</parameter>\n'
        '<parameter name="b">y</invoke>'
    ) == [("f", {"a": "x", "b": "y"}, Status.OK)]


def test_minimax_unclosed_invoke_is_reported():
    call = '<invoke name="f">\n<parameter name="a">x</parameter>\n'
    assert _minimax(f"{call}</invoke>\n{call}") == [
        ("f", {"a": "x"}, Status.OK),
        ("f", {"a": "x"}, Status.UNCLOSED_BLOCK),
    ]
    assert _minimax(f"{call}{call}</invoke>\n") == [
        ("f", {"a": "x"}, Status.UNCLOSED_BLOCK),
        ("f", {"a": "x"}, Status.OK),
    ]


@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-9B", "PrimeIntellect/Qwen3-0.6B"])
def test_several_functions_in_one_block_are_several_calls(model):
    call = "<function=f>\n<parameter=a>\n{}\n</parameter>\n</function>\n"
    text = f"<tool_call>\n{call.format('x')}{call.format('y')}</tool_call>"
    calls = _parse(model, text).tool_calls
    assert [(c.name, c.arguments, c.status) for c in calls] == [
        ("f", {"a": "x"}, Status.OK),
        ("f", {"a": "y"}, Status.OK),
    ]


@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-9B", "PrimeIntellect/Qwen3-0.6B"])
def test_unclosed_function_does_not_take_the_next_one(model):
    call = "<function=f>\n<parameter=a>\n{}\n</parameter>\n"
    text = f"<tool_call>\n{call.format('x')}{call.format('y')}</function>\n</tool_call>"
    calls = _parse(model, text).tool_calls
    assert [(c.name, c.arguments, c.status) for c in calls] == [
        ("f", {"a": "x"}, Status.UNCLOSED_BLOCK),
        ("f", {"a": "y"}, Status.OK),
    ]


_TAGS = {
    "PrimeIntellect/Qwen3-0.6B": ("function", "<parameter=%s>"),
    "Qwen/Qwen3.5-9B": ("function", "<parameter=%s>"),
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16": ("function", "<parameter=%s>"),
    "MiniMaxAI/MiniMax-M2.5": ("invoke", '<parameter name="%s">'),
}


@pytest.mark.parametrize("model", _TAGS)
@pytest.mark.parametrize(
    "value",
    [
        "{close}",
        "a {close} b",
        "a\n{other}\nb",
        "a {known} b",
        "a {close} or {known} b",
    ],
)
def test_tags_inside_an_argument_are_text(model, value):
    tag, parameter = _TAGS[model]
    value = value.format(
        close=f"</{tag}>", other=parameter % "other", known=parameter % "b"
    )
    arguments = {"a": value, "b": "x"}
    schema = {"type": "object", "properties": {n: {"type": "string"} for n in "ab"}}
    tools = [{"type": "function", "function": {"name": "f", "parameters": schema}}]
    call = {"type": "function", "function": {"name": "f", "arguments": arguments}}
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call, call]},
    ]

    tokenizer = load_test_tokenizer(model)
    renderer = create_renderer(tokenizer)
    prompt = renderer.render_ids(messages[:1], tools=tools)
    full = renderer.render_ids(messages, tools=tools)
    calls = renderer.parse_response(full[len(prompt) :], tools=tools).tool_calls

    assert [(c.name, c.arguments, c.status) for c in calls] == [
        ("f", arguments, Status.OK)
    ] * 2
