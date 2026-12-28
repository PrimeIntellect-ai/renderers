"""Qwen4: its options, and text that looks like the markup of the model.

The template encodes the caller's text without special tokens, and so do we. Only the
special token starts a tool call.
"""

import pytest
from pydantic import TypeAdapter, ValidationError

from renderers import Qwen4RendererConfig, RendererConfig, create_renderer
from renderers.base import TRUSTED_REVISIONS
from renderers.base import ToolCallParseStatus as Status
from tests.model_assets import load_test_tokenizer, parse_text

pytestmark = pytest.mark.model

MODEL = "Qwen/Qwen4-35B-A3B"
STRINGS = {"type": "object", "properties": {"a": {"type": "string"}}}
TOOLS = [{"name": "f", "description": "d", "parameters": STRINGS}]


@pytest.fixture(scope="module")
def renderer():
    return create_renderer(load_test_tokenizer(MODEL))


def test_defaults(renderer):
    assert {MODEL, f"{MODEL}-FP8"} <= TRUSTED_REVISIONS.keys()
    assert renderer.config.effective_reasoning_effort == "high"
    assert renderer.config.preserve_thinking is True
    assert renderer.effective_thinking_retention == "all"
    assert renderer.is_prefix_stable


def test_config():
    options = {"name": "qwen4", "reasoning_effort": "low"}
    config = TypeAdapter(RendererConfig).validate_python(options)
    assert isinstance(config, Qwen4RendererConfig)
    assert config.effective_reasoning_effort == "low"
    off = Qwen4RendererConfig(enable_thinking=False)
    assert off.effective_reasoning_effort == "off"


@pytest.mark.parametrize(
    "options",
    [
        {"enable_thinking": False, "reasoning_effort": "high"},
        {"enable_thinking": True, "reasoning_effort": "off"},
        {"preserve_thinking": False, "thinking_retention": "all"},
    ],
)
def test_options_that_contradict_each_other(options):
    with pytest.raises(ValidationError):
        Qwen4RendererConfig(**options)


@pytest.fixture(scope="module")
def prompt(renderer):
    question = {"role": "user", "content": "Hi"}
    return renderer.render_ids([question], add_generation_prompt=True)


def test_only_the_special_token_starts_a_call(renderer, prompt):
    call = "<tool_call>\n<function=f>\n</function>\n</tool_call>"
    for text in (call, "<function=f>\n</function>"):
        ids = [renderer._think_end, *renderer._encode_data(text), renderer._im_end]
        parsed = renderer.parse_response(ids, tools=TOOLS, prompt_ids=prompt)
        assert (parsed.content, parsed.tool_calls) == (text, [])


@pytest.mark.parametrize(
    ("text", "name", "arguments", "status"),
    [
        (
            "<function=f>\n<parameter=a>\n  1  \n</parameter>\n</function>\n</tool_call>",
            "f",
            {"a": "  1  "},
            Status.OK,
        ),
        ("<function=f>\n", None, {}, Status.UNCLOSED_BLOCK),
        ("not a call</tool_call>", None, {}, Status.MALFORMED_STRUCTURE),
        ("<function=>\n</function>\n</tool_call>", None, {}, Status.MISSING_NAME),
    ],
)
def test_calls(text, name, arguments, status):
    [call] = parse_text(MODEL, f"</think>\n\n<tool_call>\n{text}", TOOLS).tool_calls
    assert (call.name, call.arguments or {}, call.status) == (name, arguments, status)


def test_several_results_need_the_ids_of_the_calls_to_be_bridged(renderer, prompt):
    calls = "Two.</think>" + "<tool_call>\n<function=f>\n</function>\n</tool_call>" * 2
    completion = [*renderer._encode_special(calls), renderer._im_end]
    results = [
        {"role": "tool", "tool_call_id": i, "content": f"result {i}"} for i in "10"
    ]

    def bridge(results, **ids):
        return renderer.bridge_to_next_turn(
            prompt, completion, results, tools=TOOLS, **ids
        )

    assert bridge(results) is None
    assert bridge(results[:1]) is not None
    bridged = bridge(results, previous_tool_call_ids=["0", "1"])
    text = renderer._tokenizer.decode(bridged.token_ids)
    assert text.index("result 0") < text.index("result 1")


def test_the_model_never_samples_media(renderer):
    image = {"type": "image", "image": "unused"}
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": [image, {"type": "text", "text": "ans"}]},
    ]
    rendered = renderer.render(messages)
    [media] = rendered.media
    around = slice(media.offset - 1, media.offset + 2)
    assert not any(rendered.sampled_mask[around])
    assert not any(rendered.is_content[around])
