"""Calls that a parser must not report as ``OK``, or must not report at all."""

from __future__ import annotations

import re

import pytest

from renderers import create_renderer
from renderers.base import ToolCallParseStatus as Status
from tests.model_assets import load_test_tokenizer, parse_text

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


def _calls(model: str, text: str, tools=_TOOLS):
    parsed = parse_text(model, text, tools)
    return parsed.content, [(c.name, c.arguments, c.status) for c in parsed.tool_calls]


@pytest.mark.parametrize("model", _JSON_CALLS)
def test_json_arguments_must_be_an_object(model):
    good = _JSON_CALLS[model].format(args='{"a": "x"}')
    assert _calls(model, good) == ("", [("f", {"a": "x"}, Status.OK)])

    for args in ("[1]", '"x"', "5", "null"):
        [(name, _, status)] = _calls(model, _JSON_CALLS[model].format(args=args))[1]
        assert (name, status) == ("f", Status.MALFORMED_STRUCTURE), args


@pytest.mark.parametrize("model", ["Qwen/Qwen3-8B"])
def test_name_must_be_a_string(model):
    text = '<tool_call>\n{"name": ["f"], "arguments": {}}\n</tool_call>'
    [(name, _, status)] = _calls(model, text)[1]
    assert (name, status) == (None, Status.MALFORMED_STRUCTURE)


@pytest.mark.parametrize("model", ["THUDM/GLM-4.5-Air", "zai-org/GLM-5"])
@pytest.mark.parametrize(
    ("body", "name", "arguments", "status"),
    [
        ("f\n", "f", {}, Status.OK),
        ("g\n", "g", {}, Status.UNKNOWN_TOOL),
        # An unknown tool has no schema, so its arguments stay strings.
        (
            "g\n<arg_key>a</arg_key>\n<arg_value>1</arg_value>\n",
            "g",
            {"a": "1"},
            Status.UNKNOWN_TOOL,
        ),
        # Without a key, everything is the name.
        ("f\n<arg_value>x</arg_value>\n", ..., {}, Status.UNKNOWN_TOOL),
    ],
)
def test_name_must_be_a_known_tool(model, body, name, arguments, status):
    """vLLM's parser for GLM drops such a call. We report it."""
    call = f"</think><tool_call>{body}</tool_call>"
    [found] = _calls(model, call)[1]
    assert found == (found[0] if name is ... else name, arguments, status)
    [(_, _, unchecked)] = _calls(model, call, None)[1]
    assert unchecked == Status.OK


@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-9B", "PrimeIntellect/Qwen3-0.6B"])
def test_several_functions_in_one_block_are_several_calls(model):
    call = "<function=f>\n<parameter=a>\n{}\n</parameter>\n</function>\n"
    text = f"<tool_call>\n{call.format('x')}{call.format('y')}</tool_call>"
    assert _calls(model, text)[1] == [
        ("f", {"a": "x"}, Status.OK),
        ("f", {"a": "y"}, Status.OK),
    ]


@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-9B", "PrimeIntellect/Qwen3-0.6B"])
def test_unclosed_function_does_not_take_the_next_one(model):
    call = "<function=f>\n<parameter=a>\n{}\n</parameter>\n"
    text = f"<tool_call>\n{call.format('x')}{call.format('y')}</function>\n</tool_call>"
    assert _calls(model, text)[1] == [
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


# ``name<arg_key>k</arg_key><arg_value>v</arg_value>...``
_ARG_KEY_CALLS = {
    "THUDM/GLM-4.5-Air": "</think><tool_call>f\n{}</tool_call>",
    "zai-org/GLM-5": "</think><tool_call>f{}</tool_call>",
    "poolside/Laguna-XS.2": "<tool_call>f\n{}</tool_call>",
    "tencent/Hy3": "<tool_calls><tool_call>f<tool_sep>{}</tool_call></tool_calls>",
}


@pytest.mark.parametrize("model", _ARG_KEY_CALLS)
@pytest.mark.parametrize(
    ("body", "arguments", "status"),
    [
        ("{a}\n{b}", {"a": "x", "b": "y"}, Status.OK),
        # A key ends where its value starts.
        ("<arg_key>a</arg_key>\n</arg_key><arg_value>x</arg_value>", ..., Status.OK),
        ("{a} and {b}", {"a": "x", "b": "y"}, Status.MALFORMED_STRUCTURE),
        ("{a}<arg_key>b</arg_key>", {"a": "x"}, Status.MALFORMED_STRUCTURE),
        ("{a}<arg_key>b</arg_key><arg_value>y", {"a": "x"}, Status.MALFORMED_STRUCTURE),
    ],
)
def test_argument_pairs(model, body, arguments, status):
    if arguments is ...:
        arguments = {"a</arg_key>": "x"}
    body = body.format(
        a="<arg_key>a</arg_key><arg_value>x</arg_value>",
        b="<arg_key>b</arg_key><arg_value>y</arg_value>",
    )
    text = _ARG_KEY_CALLS[model].format(body)
    if model == "tencent/Hy3":
        text = re.sub(r"(</?(?:tool|arg)_\w+)>", r"\1:opensource>", text)
        arguments = {
            k.replace("key>", "key:opensource>"): v for k, v in arguments.items()
        }
    assert _calls(model, text) == ("", [("f", arguments, status)])


# One model for each parser.
_PARSERS = [
    "MiniMaxAI/MiniMax-M2.5",
    "PrimeIntellect/Qwen3-0.6B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen4-35B-A3B",
    "THUDM/GLM-4.5-Air",
    "deepseek-ai/DeepSeek-V3",
    "deepseek-ai/DeepSeek-V4-Flash-0731",
    "google/gemma-4-E2B-it",
    "meta-models/Muse-Glimmer-30B",
    "moonshotai/Kimi-K2-Instruct",
    "moonshotai/Kimi-K2.5",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    "openai/gpt-oss-20b",
    "poolside/Laguna-XS.2",
    "tencent/Hy3",
    "thinkingmachines/Inkling",
    "thinkingmachines/Inkling-2-Small",
    "meta-llama/Llama-3.2-1B-Instruct",
]


@pytest.mark.parametrize("model", _PARSERS)
def test_repetition_inside_an_argument_does_not_raise(model):
    """Python refuses to decode long integers and deep nesting."""
    tokenizer = load_test_tokenizer(model)
    renderer = create_renderer(tokenizer)
    schema = {"type": "object", "properties": {"a": {"type": "array"}}}
    tools = [{"type": "function", "function": {"name": "f", "parameters": schema}}]
    function = {"name": "f", "arguments": {"a": [12345]}}
    call = {"id": "functions.f:0", "type": "function", "function": function}
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
    ]
    prompt = renderer.render_ids(messages[:1], tools=tools)
    completion = renderer.render_ids(messages, tools=tools)[len(prompt) :]
    before, value, after = tokenizer.decode(completion).partition("[12345]")
    assert value

    for loop in ("7" * 5000, "[" * 20_000, "[" * 20_000 + "]" * 20_000):
        for text in (before + loop + after, before + loop):
            ids = tokenizer.encode(text, add_special_tokens=False)
            parsed = renderer.parse_response(ids, tools=tools)
            assert all(
                call.status != Status.OK or call.arguments == {"a": loop}
                for call in parsed.tool_calls
            )
