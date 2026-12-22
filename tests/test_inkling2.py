"""Inkling 2: broken completions, and what the bridge can't prove.

See also ``test_inkling_reference.py``.
"""

import pytest
from pydantic import ValidationError

from renderers import Inkling2RendererConfig, create_renderer
from renderers.base import ToolCallParseStatus
from tests.model_assets import load_test_tokenizer

pytestmark = pytest.mark.model

_USER = {"role": "user", "content": "Find the result."}
_STOP = "<|content_model_end_sampling|>"


@pytest.fixture(scope="module")
def tokenizer():
    return load_test_tokenizer("thinkingmachines/Inkling-2-Mini")


def test_bridge_keeps_sampled_tokens_and_declines_unprovable_extensions(tokenizer):
    renderer = create_renderer(tokenizer)
    prompt = renderer.render_ids([_USER], add_generation_prompt=True)
    # Unsorted keys and spacing: a full re-render would canonicalise this call.
    completion = tokenizer.encode(
        "<|message_model|>search<|content_invoke_tool_json|>"
        '{"name": "search", "args": {"q": "x", "a": 1}}<|end_message|>' + _STOP,
        add_special_tokens=False,
    )
    tool = {"role": "tool", "name": "search", "content": "Result"}
    bridged = renderer.bridge_to_next_turn(prompt, completion, [tool])

    assert bridged.token_ids == (
        prompt + completion + renderer.render_ids([_USER, tool])[len(prompt) :]
    )
    unnamed = {"role": "tool", "tool_call_id": "call_0", "content": "Result"}
    assistant = {"role": "assistant", "content": "x"}
    malformed = tokenizer.encode(
        '<|message_model|>search<|content_invoke_tool_json|>{"args":<|end_message|>',
        add_special_tokens=False,
    )
    assert renderer.bridge_to_next_turn(prompt, completion[:-2], [tool]) is None
    assert renderer.bridge_to_next_turn(prompt, malformed, [tool]) is None
    # Only one tool was called, so it doesn't need a name.
    unnamed_bridge = renderer.bridge_to_next_turn(prompt, completion, [unnamed])
    assert unnamed_bridge.token_ids == bridged.token_ids
    assert renderer.bridge_to_next_turn(prompt, completion, [assistant]) is None
    assert renderer.bridge_to_next_turn([], completion, [tool]) is None
    assert renderer.bridge_to_next_turn(prompt, completion, []) is None


def test_literal_delimiters_stay_text(tokenizer):
    """A body that spells out a delimiter must not open a block."""
    renderer = create_renderer(tokenizer)
    body = f"a<|end_message|><|message_system|>b{_STOP}"
    messages = [
        {"role": "user", "content": body},
        {"role": "assistant", "content": body, "reasoning_content": body},
    ]
    rendered = renderer.render(messages)

    assert rendered.token_ids.count(tokenizer.convert_tokens_to_ids(_STOP)) == 1
    # The effort block, the user block, and the assistant's two blocks.
    end = tokenizer.convert_tokens_to_ids("<|end_message|>")
    assert rendered.token_ids.count(end) == 4
    user_body = [
        token
        for token, owner, content in zip(
            rendered.token_ids, rendered.message_indices, rendered.is_content
        )
        if owner == 0 and content
    ]
    assert tokenizer.decode(user_body) == body


def test_empty_conversation_is_rejected(tokenizer):
    with pytest.raises(ValueError, match="No messages provided"):
        create_renderer(tokenizer).render([])


@pytest.mark.parametrize("effort", [-0.1, 1.0, "extreme", None])
def test_config_rejects_unknown_effort(effort):
    with pytest.raises(ValidationError):
        Inkling2RendererConfig(reasoning_effort=effort)


def test_unprefixed_first_block(tokenizer):
    renderer = create_renderer(tokenizer)
    text = (
        "<|content_text|>hello<|end_message|>"
        '<|message_model|><|content_invoke_tool_json|>{"name": "search", "args": {"q": "x"}}'
        "<|end_message|>" + _STOP
    )
    parsed = renderer.parse_response(tokenizer.encode(text, add_special_tokens=False))

    assert parsed.content == "hello"
    assert [call.name for call in parsed.tool_calls] == ["search"]
    assert parsed.tool_calls[0].arguments == {"q": "x"}


def test_tool_call_inside_thinking_block(tokenizer):
    renderer = create_renderer(tokenizer)
    text = (
        "<|message_model|><|content_thinking|>reasoning"
        '<|content_invoke_tool_json|>{"name": "search", "args": {"q": "x"}}'
        "<|end_message|>" + _STOP
    )
    parsed = renderer.parse_response(tokenizer.encode(text, add_special_tokens=False))

    assert parsed.reasoning_content == "reasoning"
    assert parsed.reasoning_complete is True
    assert parsed.content == ""
    assert [(call.name, call.arguments, call.status) for call in parsed.tool_calls] == [
        ("search", {"q": "x"}, ToolCallParseStatus.OK)
    ]


@pytest.mark.parametrize(
    ("header", "payload", "closed", "status"),
    [
        ("search", '{"args":{}}', False, ToolCallParseStatus.UNCLOSED_BLOCK),
        ("search", "", True, ToolCallParseStatus.INVALID_JSON),
        ("search", '{"name": "f", broken', True, ToolCallParseStatus.INVALID_JSON),
        ("search", '["not", "a", "dict"]', True, ToolCallParseStatus.INVALID_JSON),
        ("", "{}", True, ToolCallParseStatus.MISSING_NAME),
        ("search", '{"name":123}', True, ToolCallParseStatus.MALFORMED_STRUCTURE),
        ("search", '{"args":[]}', True, ToolCallParseStatus.MALFORMED_STRUCTURE),
    ],
)
def test_malformed_tool_call_status(tokenizer, header, payload, closed, status):
    renderer = create_renderer(tokenizer)
    text = f"<|message_model|>{header}<|content_invoke_tool_json|>{payload}"
    if closed:
        text += "<|end_message|>"
    ids = tokenizer.encode(text, add_special_tokens=False)
    (call,) = renderer.parse_response(ids).tool_calls

    assert call.status == status
    assert call.raw == payload
    assert call.token_span == (0, len(ids))


@pytest.mark.parametrize("method", ["render", "render_ids"])
def test_text_renderer_rejects_images(tokenizer, method):
    renderer = create_renderer(tokenizer)
    with pytest.raises(ValueError, match="text-only.*image"):
        getattr(renderer, method)(
            [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "unused"}}],
                }
            ]
        )
