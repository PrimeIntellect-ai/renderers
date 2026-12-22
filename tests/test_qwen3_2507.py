"""Qwen3 Instruct-2507 and Thinking-2507, whose templates differ from Qwen3's."""

import pytest

from renderers import (
    Qwen3Instruct2507Renderer,
    Qwen3RendererConfig,
    Qwen3Thinking2507Renderer,
    create_renderer,
)
from renderers.base import ToolCallParseStatus, load_tokenizer

pytestmark = pytest.mark.model

INSTRUCT = "Qwen/Qwen3-4B-Instruct-2507"
THINKING = "Qwen/Qwen3-4B-Thinking-2507"
USER = {"role": "user", "content": "2+2?"}


def _encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def _sampled_text(tokenizer, rendered):
    return tokenizer.decode(
        [t for t, m in zip(rendered.token_ids, rendered.sampled_mask) if m]
    )


def test_thinking_prompt_opens_reasoning():
    tokenizer = load_tokenizer(THINKING)
    renderer = create_renderer(tokenizer)
    assert isinstance(renderer, Qwen3Thinking2507Renderer)

    prompt = renderer.render_ids([USER], add_generation_prompt=True)
    assert tokenizer.decode(prompt).endswith("<|im_start|>assistant\n<think>\n")

    # A call drafted while thinking is reasoning, not a tool call.
    draft = 'Maybe <tool_call>\n{"name": "f", "arguments": {}}\n</tool_call>? No.'
    parsed = renderer.parse_response(
        _encode(tokenizer, f"{draft}\n</think>\n\n4<|im_end|>"), prompt_ids=prompt
    )
    assert parsed.content == "4"
    assert "Maybe" in parsed.reasoning_content
    assert not [c for c in parsed.tool_calls if c.status == ToolCallParseStatus.OK]


@pytest.mark.parametrize(
    ("model", "config"),
    [
        (THINKING, None),
        ("Qwen/Qwen3-8B", Qwen3RendererConfig(enable_thinking=False)),
    ],
    ids=["thinking-2507", "qwen3-no-think"],
)
def test_sampled_tokens_start_after_the_generation_prompt(model, config):
    """Training on a turn covers exactly what the model samples for it."""
    tokenizer = load_tokenizer(model)
    renderer = create_renderer(tokenizer, config)
    answer = {"role": "assistant", "content": "4"}
    if config is None:
        answer["reasoning_content"] = "Easy."

    prompt = renderer.render_ids([USER], add_generation_prompt=True)
    rendered = renderer.render([USER, answer])
    assert rendered.token_ids[: len(prompt)] == prompt
    assert not any(rendered.sampled_mask[: len(prompt)])
    assert rendered.sampled_mask[len(prompt)]
    assert _sampled_text(tokenizer, rendered).endswith("4<|im_end|>")


def test_instruct_renders_content_as_given():
    tokenizer = load_tokenizer(INSTRUCT)
    renderer = create_renderer(tokenizer)
    assert isinstance(renderer, Qwen3Instruct2507Renderer)

    rendered = renderer.render(
        [USER, {"role": "assistant", "content": "4", "reasoning_content": "Easy."}]
    )
    assert _sampled_text(tokenizer, rendered) == "4<|im_end|>"


def test_instruct_bridges_a_new_user_turn():
    tokenizer = load_tokenizer(INSTRUCT)
    renderer = create_renderer(tokenizer)
    follow_up = {"role": "user", "content": "And 3+3?"}

    prompt = renderer.render_ids([USER], add_generation_prompt=True)
    bridged = renderer.bridge_to_next_turn(
        prompt, _encode(tokenizer, "4<|im_end|>"), [follow_up]
    )
    assert bridged is not None
    assert bridged.token_ids == renderer.render_ids(
        [USER, {"role": "assistant", "content": "4"}, follow_up],
        add_generation_prompt=True,
    )


@pytest.mark.parametrize("answer", ["<think>4", "<think>2+2</think>4"])
def test_instruct_think_tags_are_content(answer):
    tokenizer = load_tokenizer(INSTRUCT)
    renderer = create_renderer(tokenizer)
    follow_up = {"role": "user", "content": "And 3+3?"}
    prompt = renderer.render_ids([USER], add_generation_prompt=True)
    completion = _encode(tokenizer, f"{answer}<|im_end|>")

    parsed = renderer.parse_response(completion, prompt_ids=prompt)
    assert (parsed.content, parsed.reasoning_content) == (answer, None)
    bridged = renderer.bridge_to_next_turn(prompt, completion, [follow_up])
    assert bridged is not None
    assert bridged.token_ids == renderer.render_ids(
        [USER, {"role": "assistant", "content": answer}, follow_up],
        add_generation_prompt=True,
    )


def test_token_merged_with_the_prompt_is_not_sampled():
    tokenizer = load_tokenizer(THINKING)
    renderer = create_renderer(tokenizer)
    prompt = renderer.render_ids([USER], add_generation_prompt=True)
    turn = renderer.render([USER, {"role": "assistant", "content": "4"}])

    # The prompt ends in "\n". Without reasoning, the template has "\n\n" there,
    # which is one token that the model can never sample after the prompt.
    merged = len(prompt) - 1
    assert tokenizer.decode(prompt[merged:]) == "\n"
    assert tokenizer.decode(turn.token_ids[merged]) == "\n\n"
    assert not any(turn.sampled_mask[: merged + 1])
    assert tokenizer.decode(turn.token_ids[merged + 1]) == "</think>"
    assert turn.sampled_mask[merged + 1]
