"""DeepSeek V4 Flash 0731 reference-encoder and DSML coverage."""

from __future__ import annotations

from functools import lru_cache

import pytest
from pydantic import TypeAdapter, ValidationError

from renderers import (
    DeepSeekV4Renderer,
    DeepSeekV4RendererConfig,
    RendererConfig,
    ToolCallParseStatus,
    create_renderer,
)
from renderers.base import MODEL_RENDERER_MAP
from tests.model_assets import load_test_tokenizer as load_tokenizer
from tests.reference_rendering import render_reference

pytestmark = pytest.mark.model

MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731"
BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
USER = "<｜User｜>"
ASSISTANT = "<｜Assistant｜>"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                },
                "required": ["city"],
            },
        },
    }
]


@lru_cache(maxsize=1)
def _tokenizer():
    return load_tokenizer(MODEL)


def _renderer(**config_kwargs):
    return DeepSeekV4Renderer(
        _tokenizer(),
        DeepSeekV4RendererConfig(**config_kwargs),
    )


def _decode(renderer, messages, **kwargs):
    return _tokenizer().decode(
        renderer.render_ids(messages, **kwargs),
        skip_special_tokens=False,
    )


def test_registration_and_native_defaults():
    tokenizer = _tokenizer()
    renderer = create_renderer(tokenizer)

    assert tokenizer.chat_template is None
    assert MODEL_RENDERER_MAP[MODEL] == "deepseek-v4"
    assert isinstance(renderer, DeepSeekV4Renderer)
    assert renderer.config.enable_thinking is False
    assert renderer.config.drop_thinking is True
    assert renderer.config.reasoning_effort == "low"
    assert renderer.effective_thinking_retention == "all"


def test_config_discriminator_and_template_kwarg_contract():
    parsed = TypeAdapter(RendererConfig).validate_python(
        {
            "name": "deepseek-v4",
            "enable_thinking": True,
            "drop_thinking": False,
            "reasoning_effort": "max",
        }
    )
    assert isinstance(parsed, DeepSeekV4RendererConfig)
    assert parsed.reasoning_effort == "max"

    with pytest.raises(ValidationError):
        DeepSeekV4RendererConfig(
            drop_thinking=False,
            thinking_retention="tool_cycle",
        )


def test_chat_mode_generation_prompt_matches_reference_encoder():
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hello"},
    ]

    assert _decode(_renderer(), messages, add_generation_prompt=True) == (
        f"{BOS}Be concise.{USER}Hello{ASSISTANT}</think>"
    )
    assert _decode(_renderer(), messages) == f"{BOS}Be concise.{USER}Hello"


def test_thinking_mode_drops_only_historical_reasoning_without_tools():
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "First"},
        {
            "role": "assistant",
            "reasoning_content": "old secret",
            "content": "First answer",
        },
        {"role": "user", "content": "Second"},
        {
            "role": "assistant",
            "reasoning_content": "current thought",
            "content": "Second answer",
        },
    ]

    assert _decode(_renderer(enable_thinking=True), messages) == (
        f"{BOS}Be concise."
        f"{USER}First{ASSISTANT}</think>First answer{EOS}"
        f"{USER}Second{ASSISTANT}<think>current thought</think>Second answer{EOS}"
    )


@pytest.mark.parametrize("thinking", [False, True])
def test_the_answer_to_a_system_message_opens_like_any_other(thinking):
    """As in vLLM. The encoder of the checkpoint writes no opening at all."""
    renderer = _renderer(enable_thinking=thinking)
    think = "<think>" if thinking else "</think>"
    system = {"role": "system", "content": "Be concise."}
    messages = [{"role": "user", "content": "Hi"}, system]
    prompt = _decode(renderer, messages, add_generation_prompt=True)
    assert prompt == f"{BOS}{USER}HiBe concise.{ASSISTANT}{think}"
    assert _decode(renderer, messages) == f"{BOS}{USER}HiBe concise."

    answer = {"role": "assistant", "reasoning_content": "", "content": "Hello"}
    assert _decode(renderer, [*messages, answer]) == (
        prompt + ("</think>" if thinking else "") + f"Hello{EOS}"
    )
    completion = _tokenizer().encode("</think>Hello", add_special_tokens=False)
    prompt_ids = renderer.render_ids(messages, add_generation_prompt=True)
    bridged = renderer.bridge_to_next_turn(
        prompt_ids, completion + renderer.get_stop_token_ids()[:1], [system]
    )
    assert bridged is not None
    text = _tokenizer().decode(bridged.token_ids)
    assert text.endswith(f"{EOS}Be concise.{ASSISTANT}{think}")


def test_tools_go_to_the_first_system_message():
    """As in vLLM, also if there is a developer message."""
    messages = [
        {"role": "developer", "content": "Search."},
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hi"},
    ]
    text = _decode(_renderer(), messages, tools=TOOLS)
    assert text.startswith(f"{BOS}{USER}Search.Be concise.\n\n## Tools")
    text = _decode(_renderer(), [messages[0], messages[2]], tools=TOOLS)
    assert text.startswith(f"{BOS}\n\n## Tools")


def test_tools_preserve_reasoning_and_use_dsml_wire_format():
    messages = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Weather?"},
        {
            "role": "assistant",
            "reasoning_content": "I should call the tool.",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "arguments": {"city": "Berlin", "days": 2},
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": '{"sun":true}'},
    ]

    text = _decode(
        _renderer(enable_thinking=True),
        messages,
        tools=TOOLS,
        add_generation_prompt=True,
    )

    assert text.startswith(f"{BOS}Be helpful.\n\n## Tools\n")
    assert f"{USER}Weather?{ASSISTANT}<think>I should call the tool.</think>" in text
    assert '<｜DSML｜invoke name="weather">' in text
    assert (
        '<｜DSML｜parameter name="city" string="true">Berlin</｜DSML｜parameter>'
    ) in text
    assert (
        '<｜DSML｜parameter name="days" string="false">2</｜DSML｜parameter>'
    ) in text
    assert (
        f'{EOS}{USER}<tool_result>{{"sun":true}}</tool_result>{ASSISTANT}<think>'
    ) in text


def test_parallel_tool_results_are_sorted_by_call_order():
    messages = [
        {"role": "user", "content": "Run both"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "a", "function": {"name": "first", "arguments": {}}},
                {"id": "b", "function": {"name": "second", "arguments": {}}},
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": "second result"},
        {"role": "tool", "tool_call_id": "a", "content": "first result"},
    ]

    text = _decode(_renderer(), messages)
    assert text.index("first result") < text.index("second result")


@pytest.mark.parametrize("prefilled", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_dsml_roundtrip_preserves_string_and_json_argument_types(prefilled, enabled):
    renderer = _renderer(enable_thinking=True)
    messages = [
        {"role": "user", "content": "Weather?"},
        {
            "role": "assistant",
            "reasoning_content": "Use weather.",
            "content": "checking",
            "tool_calls": [
                {
                    "function": {
                        "name": "weather",
                        "arguments": {
                            "city": "true",
                            "days": 2,
                            "flags": [True, False],
                        },
                    }
                }
            ],
        },
    ]
    rendered = renderer.render_ids(messages)
    assistant_id = _tokenizer().encode(ASSISTANT, add_special_tokens=False)[0]
    completion_start = rendered.index(assistant_id) + 1 + int(prefilled)
    completion = rendered[completion_start:]
    parsed = _renderer(enable_thinking=enabled).parse_response(
        completion, prompt_ids=rendered[:completion_start]
    )

    assert parsed.reasoning_content == "Use weather."
    assert parsed.content == "checking"
    assert len(parsed.tool_calls) == 1
    call = parsed.tool_calls[0]
    assert call.status == ToolCallParseStatus.OK
    assert call.name == "weather"
    assert call.arguments == {
        "city": "true",
        "days": 2,
        "flags": [True, False],
    }
    assert call.token_span is not None
    start, end = call.token_span
    assert (
        _tokenizer()
        .decode(completion[start:end], skip_special_tokens=False)
        .rstrip("\n")
        == call.raw
    )


@pytest.mark.parametrize(
    "arguments, decoded_type",
    [
        ("[]", "list"),
        ('"value"', "str"),
        ("1", "int"),
        ("null", "NoneType"),
    ],
)
def test_json_nonobject_tool_arguments_raise_like_reference_encoder(
    arguments,
    decoded_type,
):
    messages = [
        {"role": "user", "content": "Call it"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "function": {
                        "name": "weather",
                        "arguments": arguments,
                    }
                }
            ],
        },
    ]

    with pytest.raises(AttributeError) as reference_error:
        render_reference(_tokenizer(), messages)
    with pytest.raises(AttributeError) as renderer_error:
        _renderer().render_ids(messages)

    expected = f"'{decoded_type}' object has no attribute 'items'"
    assert str(reference_error.value) == expected
    assert str(renderer_error.value) == expected


def test_reasoning_effort_prefix_is_after_bos_and_thinking_only():
    messages = [{"role": "user", "content": "Think"}]
    high = _decode(
        _renderer(enable_thinking=True, reasoning_effort="high"),
        messages,
        add_generation_prompt=True,
    )
    chat = _decode(
        _renderer(enable_thinking=False, reasoning_effort="high"),
        messages,
        add_generation_prompt=True,
    )

    assert high.startswith(f"{BOS}Reasoning Effort: Absolute maximum")
    assert chat == f"{BOS}{USER}Think{ASSISTANT}</think>"


def test_reference_encoder_drops_stale_developer_messages_without_tools():
    messages = [
        {"role": "developer", "content": "stale internal query"},
        {"role": "assistant", "reasoning_content": "old", "content": "old answer"},
        {"role": "user", "content": "current public query"},
    ]

    text = _decode(
        _renderer(enable_thinking=True),
        messages,
        add_generation_prompt=True,
    )

    assert "stale internal query" not in text
    assert text == (f"{BOS}old answer{EOS}{USER}current public query{ASSISTANT}<think>")


def test_quick_task_token_renders_without_normal_generation_prompt():
    messages = [{"role": "user", "content": "Search?", "task": "action"}]

    renderer = _renderer()
    assert renderer.render_ids(messages) == render_reference(
        _tokenizer(),
        messages,
    )
    assert _decode(renderer, messages) == (
        f"{BOS}{USER}Search?{ASSISTANT}</think><｜action｜>"
    )


def test_action_task_assistant_suppresses_thinking_like_reference_encoder():
    messages = [
        {"role": "user", "content": "Classify", "task": "action"},
        {
            "role": "assistant",
            "reasoning_content": "must not render",
            "content": "result",
        },
    ]
    renderer = _renderer(enable_thinking=True)

    rendered = renderer.render_ids(messages)

    assert rendered == render_reference(
        _tokenizer(),
        messages,
        enable_thinking=True,
    )
    assert _tokenizer().decode(rendered, skip_special_tokens=False) == (
        f"{BOS}{USER}Classify{ASSISTANT}<think><｜action｜>result{EOS}"
    )


def test_historical_action_task_keeps_reference_encoders_unclosed_think():
    messages = [
        {"role": "user", "content": "Classify", "task": "action"},
        {"role": "assistant", "content": "result"},
        {"role": "user", "content": "Continue"},
    ]
    renderer = _renderer(enable_thinking=True)

    rendered = renderer.render_ids(messages, add_generation_prompt=True)

    assert rendered == render_reference(
        _tokenizer(),
        messages,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    assert _tokenizer().decode(rendered, skip_special_tokens=False) == (
        f"{BOS}{USER}Classify{ASSISTANT}<think><｜action｜>result{EOS}"
        f"{USER}Continue{ASSISTANT}<think>"
    )


def test_task_before_nonassistant_does_not_emit_task_token():
    messages = [
        {"role": "user", "content": "First", "task": "query"},
        {"role": "user", "content": "Second"},
    ]
    renderer = _renderer(enable_thinking=True)

    rendered = renderer.render_ids(messages, add_generation_prompt=True)

    assert rendered == render_reference(
        _tokenizer(),
        messages,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    assert "<｜query｜>" not in _tokenizer().decode(
        rendered,
        skip_special_tokens=False,
    )


def test_tool_result_merges_into_tasked_user_like_reference_encoder():
    messages = [
        {"role": "user", "content": "Classify", "task": "action"},
        {"role": "tool", "tool_call_id": "call-1", "content": "done"},
        {
            "role": "assistant",
            "reasoning_content": "must not render",
            "content": "result",
        },
    ]
    renderer = _renderer(enable_thinking=True)

    rendered = renderer.render_ids(messages)

    assert rendered == render_reference(
        _tokenizer(),
        messages,
        enable_thinking=True,
    )
    assert _tokenizer().decode(rendered, skip_special_tokens=False) == (
        f"{BOS}{USER}Classify\n\n<tool_result>done</tool_result>"
        f"{ASSISTANT}<think><｜action｜>result{EOS}"
    )


def test_merged_followup_task_is_dropped_like_reference_encoder():
    messages = [
        {"role": "tool", "tool_call_id": "call-1", "content": "done"},
        {"role": "user", "content": "Classify", "task": "action"},
    ]
    renderer = _renderer(enable_thinking=True)

    rendered = renderer.render_ids(messages, add_generation_prompt=True)

    assert rendered == render_reference(
        _tokenizer(),
        messages,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    text = _tokenizer().decode(rendered, skip_special_tokens=False)
    assert "<｜action｜>" not in text
    assert text.endswith(f"{ASSISTANT}<think>")


def test_text_and_tool_calls_rerender_to_the_sampled_tokens():
    renderer = _renderer(enable_thinking=True)
    messages = [
        {"role": "user", "content": "Weather?"},
        {
            "role": "assistant",
            "reasoning_content": "Use weather.",
            "content": "Checking the forecast.",
            "tool_calls": [
                {"function": {"name": "weather", "arguments": {"city": "Paris"}}}
            ],
        },
    ]
    rendered = renderer.render_ids(messages)
    assistant_id = _tokenizer().encode(ASSISTANT, add_special_tokens=False)[0]
    start = rendered.index(assistant_id) + 1
    parsed = renderer.parse_response(rendered[start:], prompt_ids=rendered[:start])

    assert parsed.content == "Checking the forecast."
    rerendered = renderer.render_ids(
        [
            messages[0],
            {
                "role": "assistant",
                "reasoning_content": parsed.reasoning_content,
                "content": parsed.content,
                "tool_calls": [
                    {"function": {"name": call.name, "arguments": call.arguments}}
                    for call in parsed.tool_calls
                ],
            },
        ]
    )
    assert rerendered == rendered


@pytest.mark.parametrize("prefix", ["", "\n", "\n\n"])
def test_dsml_parser_accepts_vllm_tool_opener_without_template_newlines(prefix):
    text = (
        f"{prefix}<｜DSML｜tool_calls>\n"
        '<｜DSML｜invoke name="weather">\n\n</｜DSML｜invoke>\n'
        "</｜DSML｜tool_calls>"
    )

    parsed = _renderer().parse_response(
        _tokenizer().encode(text, add_special_tokens=False)
    )

    assert parsed.content == ""
    assert [(call.name, call.arguments, call.status) for call in parsed.tool_calls] == [
        ("weather", {}, ToolCallParseStatus.OK)
    ]


def test_rendered_masks_keep_dsml_sampled_and_tool_wrappers_scaffolded():
    renderer = _renderer(enable_thinking=True)
    messages = [
        {"role": "user", "content": "Call it"},
        {
            "role": "assistant",
            "reasoning_content": "calling",
            "tool_calls": [
                {"id": "x", "function": {"name": "weather", "arguments": {}}}
            ],
        },
        {"role": "tool", "tool_call_id": "x", "content": "sunny"},
    ]
    rendered = renderer.render(messages, tools=TOOLS)

    assert len(rendered.token_ids) == len(rendered.message_indices)
    assert len(rendered.token_ids) == len(rendered.sampled_mask)
    assert len(rendered.token_ids) == len(rendered.is_content)
    assert rendered.tokens_by_role(sampled_only=True)["assistant"] > 0
    assert rendered.tokens_by_role(sampled_only=True)["tool"] == 0
    tool_content = rendered.content_mask_for_roles({"tool"})
    assert (
        _tokenizer().decode(
            [token for token, keep in zip(rendered.token_ids, tool_content) if keep],
            skip_special_tokens=False,
        )
        == "sunny"
    )


def test_bridge_extends_a_single_tool_result_exactly():
    renderer = _renderer(enable_thinking=True)
    first_messages = [
        {"role": "user", "content": "Call it"},
        {
            "role": "assistant",
            "reasoning_content": "calling",
            "tool_calls": [
                {
                    "id": "x",
                    "function": {"name": "weather", "arguments": {"city": "Rome"}},
                }
            ],
        },
    ]
    full_messages = first_messages + [
        {"role": "tool", "tool_call_id": "x", "content": "sunny"}
    ]
    prompt = renderer.render_ids(
        first_messages[:1],
        tools=TOOLS,
        add_generation_prompt=True,
    )
    full_first = renderer.render_ids(first_messages, tools=TOOLS)
    completion = full_first[len(prompt) :]

    bridged = renderer.bridge_to_next_turn(
        prompt,
        completion,
        full_messages[-1:],
        tools=TOOLS,
    )

    assert bridged is not None
    assert bridged.token_ids == renderer.render_ids(
        full_messages,
        tools=TOOLS,
        add_generation_prompt=True,
    )


def _parallel_call_turn():
    first_messages = [
        {"role": "user", "content": "Check both cities"},
        {
            "role": "assistant",
            "reasoning_content": "two calls",
            "tool_calls": [
                {
                    "id": "a",
                    "function": {"name": "weather", "arguments": {"city": "Rome"}},
                },
                {
                    "id": "b",
                    "function": {"name": "weather", "arguments": {"city": "Oslo"}},
                },
            ],
        },
    ]
    results = [
        {"role": "tool", "tool_call_id": "a", "content": "sunny"},
        {"role": "tool", "tool_call_id": "b", "content": "rainy"},
    ]
    return first_messages, results


@pytest.mark.parametrize("reverse", [False, True])
def test_bridge_extends_parallel_tool_results_given_call_ids(reverse):
    renderer = _renderer(enable_thinking=True)
    first_messages, results = _parallel_call_turn()
    tail = results[::-1] if reverse else results
    prompt = renderer.render_ids(
        first_messages[:1], tools=TOOLS, add_generation_prompt=True
    )
    completion = renderer.render_ids(first_messages, tools=TOOLS)[len(prompt) :]

    bridged = renderer.bridge_to_next_turn(
        prompt, completion, tail, tools=TOOLS, previous_tool_call_ids=["a", "b"]
    )

    full_messages = [*first_messages, *tail]
    full = renderer.render_ids(full_messages, tools=TOOLS, add_generation_prompt=True)
    assert bridged is not None
    assert bridged.token_ids == full
    for position, message in enumerate(tail):
        content = [
            token
            for token, index, keep in zip(
                bridged.token_ids, bridged.message_indices, bridged.is_content
            )
            if index == position and keep
        ]
        assert _tokenizer().decode(content) == message["content"]
    assert full == render_reference(
        _tokenizer(),
        full_messages,
        tools=TOOLS,
        enable_thinking=True,
        add_generation_prompt=True,
    )


@pytest.mark.parametrize("call_ids", [None, ["a"], ["a", "c"]])
def test_bridge_declines_parallel_tool_results_without_matching_call_ids(call_ids):
    renderer = _renderer(enable_thinking=True)
    first_messages, results = _parallel_call_turn()
    prompt = renderer.render_ids(
        first_messages[:1], tools=TOOLS, add_generation_prompt=True
    )
    completion = renderer.render_ids(first_messages, tools=TOOLS)[len(prompt) :]

    assert (
        renderer.bridge_to_next_turn(
            prompt, completion, results, tools=TOOLS, previous_tool_call_ids=call_ids
        )
        is None
    )


def test_bridge_declines_at_developer_query_boundary_when_dropping_thinking():
    renderer = _renderer(enable_thinking=True)
    prior_messages = [{"role": "user", "content": "Q1"}]
    answer = {
        "role": "assistant",
        "reasoning_content": "old reasoning",
        "content": "A1",
    }
    new_messages = [{"role": "developer", "content": "Q2"}]
    prompt = renderer.render_ids(prior_messages, add_generation_prompt=True)
    completed = renderer.render_ids([*prior_messages, answer])
    completion = completed[len(prompt) :]

    assert renderer.bridge_to_next_turn(prompt, completion, new_messages) is None

    full_messages = [*prior_messages, answer, *new_messages]
    assert renderer.render_ids(
        full_messages,
        add_generation_prompt=True,
    ) == render_reference(
        _tokenizer(),
        full_messages,
        enable_thinking=True,
        add_generation_prompt=True,
    )


def test_bridge_extends_developer_query_when_preserving_all_thinking():
    renderer = _renderer(enable_thinking=True, drop_thinking=False)
    prior_messages = [{"role": "user", "content": "Q1"}]
    answer = {
        "role": "assistant",
        "reasoning_content": "retained reasoning",
        "content": "A1",
    }
    new_messages = [{"role": "developer", "content": "Q2"}]
    prompt = renderer.render_ids(prior_messages, add_generation_prompt=True)
    completed = renderer.render_ids([*prior_messages, answer])
    completion = completed[len(prompt) :]

    bridged = renderer.bridge_to_next_turn(prompt, completion, new_messages)

    assert bridged is not None
    assert bridged.token_ids == renderer.render_ids(
        [*prior_messages, answer, *new_messages],
        add_generation_prompt=True,
    )


def test_dsml_reasoning_markers_in_arguments_remain_argument_text():
    text = (
        '\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name="weather">\n'
        '<｜DSML｜parameter name="city" string="true"><think>example</think></｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n</｜DSML｜tool_calls>"
    )
    parsed = _renderer().parse_response(
        _tokenizer().encode(text, add_special_tokens=False), prompt_ids=[]
    )
    assert parsed.reasoning_content is None
    assert parsed.content == ""
    assert parsed.reasoning_complete is True
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].status == ToolCallParseStatus.OK
    assert parsed.tool_calls[0].arguments == {"city": "<think>example</think>"}


def teardown_module():
    """Release model resources when this module finishes, not at process exit."""
    _tokenizer.cache_clear()
