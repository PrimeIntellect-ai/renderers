"""Calls that a parser must not report as ``OK``, or must not report at all."""

from __future__ import annotations

import re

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


@pytest.mark.parametrize("quote", ["'", ""])
def test_minimax_names_in_other_quotes(quote):
    call = '<invoke name="f">\n<parameter name="a">say "x"</parameter>\n</invoke>'
    call = call.replace('"f"', f"{quote}f{quote}").replace('"a"', f"{quote}a{quote}")
    assert _minimax(call) == [("f", {"a": 'say "x"'}, Status.OK)]


@pytest.mark.parametrize("name", ['"f" x="1"', "f x=1", "\"f'", '"f', 'f"'])
def test_minimax_rejects_a_broken_name(name):
    [(found, _, status)] = _minimax(f"<invoke name={name}>\n</invoke>")
    assert (found, status) == (None, Status.MALFORMED_STRUCTURE)


@pytest.mark.parametrize("name", ['"f" ', "f ", "'f' "])
def test_minimax_allows_a_space_after_the_name(name):
    assert _minimax(f"<invoke name={name}>\n</invoke>") == [("f", {}, Status.OK)]


def test_minimax_checks_the_name():
    assert _minimax('<invoke name="g">\n</invoke>') == [("g", {}, Status.UNKNOWN_TOOL)]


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


def _calls(model: str, text: str, tools=_TOOLS):
    tokenizer = load_test_tokenizer(model)
    ids = tokenizer.encode(text, add_special_tokens=False)
    parsed = create_renderer(tokenizer).parse_response(ids, tools=tools)
    return parsed.content, [(c.name, c.arguments, c.status) for c in parsed.tool_calls]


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
def test_laguna_decodes_by_schema(schema, text, value):
    parameters = {
        "type": "object",
        "properties": {"a": schema},
        "$defs": {"Name": {"type": "string"}},
    }
    call = f"<tool_call>f\n<arg_key>a</arg_key>\n<arg_value>{text}</arg_value>\n</tool_call>"
    tools = [{"name": "f", "description": "d", "parameters": parameters}]
    assert _calls("poolside/Laguna-XS.2", call, tools) == (
        "",
        [("f", {"a": value}, Status.OK)],
    )


def test_deepseek_v3_keeps_text_after_the_calls():
    call = (
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>f\n"
        '```json\n{{\n  "a": "{}"\n}}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
    )
    text = f"Before.{call.format('x')}{call.format('y')} After."
    for model in ("deepseek-ai/DeepSeek-V3", "deepseek-ai/DeepSeek-R1"):
        assert _calls(model, text) == (
            "Before. After.",
            [("f", {"a": "x"}, Status.OK), ("f", {"a": "y"}, Status.OK)],
        )


_V4 = "deepseek-ai/DeepSeek-V4-Flash-0731"
_V4_PARAMETER = '<｜DSML｜parameter name="{}"{}>{}'
_V4_END = "</｜DSML｜parameter>\n"


@pytest.mark.parametrize(
    ("body", "arguments", "status"),
    [
        (_V4_PARAMETER.format("a", "", "x") + _V4_END, {"a": "x"}, Status.OK),
        (_V4_PARAMETER.format("a", "", "[1]") + _V4_END, {"a": [1]}, Status.OK),
        (
            _V4_PARAMETER.format("a", ' string="true"', "x")
            + _V4_PARAMETER.format("b", ' string="true"', "y")
            + _V4_END,
            {"a": "x", "b": "y"},
            Status.OK,
        ),
        (
            _V4_PARAMETER.format("a", ' string="false"', "x") + _V4_END,
            {"a": "x"},
            Status.INVALID_JSON,
        ),
        (
            _V4_PARAMETER.format("a", ' string="true"', "x"),
            {},
            Status.MALFORMED_STRUCTURE,
        ),
        (
            _V4_PARAMETER.format("arguments", ' string="false"', '{"a": "x"}')
            + _V4_END,
            {"a": "x"},
            Status.OK,
        ),
        (
            _V4_PARAMETER.format("arguments", ' string="false"', '{"c": "x"}')
            + _V4_END,
            {"arguments": {"c": "x"}},
            Status.OK,
        ),
    ],
)
@pytest.mark.parametrize("newline", ["\n", ""])
def test_deepseek_v4_parameters(body, arguments, status, newline):
    text = (
        "</think><｜DSML｜tool_calls>\n"
        f'<｜DSML｜invoke name="f">{newline}{body}</｜DSML｜invoke>\n'
        "</｜DSML｜tool_calls>"
    )
    assert _calls(_V4, text) == ("", [("f", arguments, status)])


_LLAMA = "meta-llama/Llama-3.2-1B-Instruct"


def test_llama_calls_separated_by_semicolons():
    call = '{{"name": "f", "parameters": {{"a": "{}"}}}}'
    both = f"{call.format('x')}; {call.format('y;')}"
    expected = [("f", {"a": "x"}, Status.OK), ("f", {"a": "y;"}, Status.OK)]
    assert _calls(_LLAMA, both) == ("", expected)
    assert _calls(_LLAMA, f"<|python_tag|>{both};") == ("", expected)


def test_llama_text_around_a_call_makes_it_an_answer():
    for text in (
        '{"name": "f", "parameters": {}} is how to call it.',
        '{"name": "f", "parameters": {}}; {"a": 1}',
    ):
        assert _calls(_LLAMA, text) == (text, [])


# One model for each parser.
_PARSERS = [
    "MiniMaxAI/MiniMax-M2.5",
    "PrimeIntellect/Qwen3-0.6B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen4-35B-A3B",
    "THUDM/GLM-4.5-Air",
    "deepseek-ai/DeepSeek-V3",
    _V4,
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
    _LLAMA,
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


def test_deepseek_v4_span_starts_after_the_text():
    """An emoji is several tokens, which all belong to the text."""
    tokenizer = load_test_tokenizer(_V4)
    call = '<｜DSML｜invoke name="f">\n</｜DSML｜invoke>'
    ids = tokenizer.encode(f"</think>🤷🏽‍♀️{call}", add_special_tokens=False)
    [parsed] = create_renderer(tokenizer).parse_response(ids).tool_calls
    assert parsed.token_span is not None
    assert tokenizer.decode(ids[slice(*parsed.token_span)]) == call
