"""Gemma 4: several thoughts in one turn, and tool results that belong to no call."""

import pytest

from renderers import create_renderer, render_order
from renderers.configs import Gemma4RendererConfig
from tests.model_assets import load_test_tokenizer

pytestmark = pytest.mark.model

LABEL = "<|channel>thought\n"
USER = {"role": "user", "content": "Weather?"}


@pytest.fixture(scope="module")
def tokenizer():
    return load_test_tokenizer("google/gemma-4-31B-it")


@pytest.fixture(scope="module")
def renderer(tokenizer):
    return create_renderer(tokenizer)


def _assistant(content="", **keys):
    return {"role": "assistant", "content": content, **keys}


def _parse(tokenizer, text, prompt="<|turn>model\n"):
    parsed = create_renderer(tokenizer).parse_response(
        tokenizer.encode(text, add_special_tokens=False),
        prompt_ids=tokenizer.encode(prompt, add_special_tokens=False),
    )
    calls = [call.name for call in parsed.tool_calls]
    return (
        parsed.reasoning_content,
        parsed.content,
        calls,
        parsed.reasoning_complete,
    )


@pytest.mark.parametrize("prompt", ["<|turn>model\n", LABEL])
def test_every_thought_is_reasoning(tokenizer, prompt):
    """A later thought used to be content, or to hide the content before it."""
    text = "One.<channel|>Yes.<|tool_call>call:f{}<tool_call|>" + LABEL + " Two."
    if prompt != LABEL:
        text = LABEL + text
    parsed = _parse(tokenizer, text, prompt)
    assert parsed == ("One. Two.", "Yes.", ["f"], False)
    parsed = _parse(tokenizer, text + "<channel|>No.", prompt)
    assert parsed == ("One. Two.", "Yes.No.", ["f"], True)


@pytest.mark.parametrize(
    ("text", "prompt", "reasoning", "content"),
    [
        # The newline after the label is one token with those that follow it.
        (LABEL + "\n  Hm.\n<channel|>Yes.", "", "Hm.", "Yes."),
        ("<|channel>", "", "", ""),
        ("<|channel>thought", "", "", ""),
        (LABEL + "Hm.", "", "Hm.", ""),
        # The label of a thought that the prompt has opened is in the prompt.
        ("thought", LABEL, "thought", ""),
        (LABEL + "Hm.", LABEL, "Hm.", ""),
        (f"thought\nHm.<channel|>{LABEL}So", LABEL, "thought\nHm.So", ""),
        ("Yes.<channel|>", "", None, "Yes."),
    ],
)
def test_the_label_of_a_thought_is_not_reasoning(
    tokenizer, text, prompt, reasoning, content
):
    assert _parse(tokenizer, text, prompt)[:2] == (reasoning, content)


@pytest.mark.parametrize(
    "answer",
    [
        [],
        [_assistant("No call.")],
        [_assistant(tool_responses=[{"name": "legacy", "response": "done"}])],
    ],
)
def test_results_without_a_call_are_refused(renderer, answer):
    with pytest.raises(ValueError, match="Unconsumed tool message"):
        renderer.render_ids([*answer, {"role": "tool", "content": "orphan"}])


def test_no_order_if_results_split_a_message(renderer):
    call = {"id": "a", "function": {"name": "weather", "arguments": {}}}
    message = _assistant(tool_calls=[call])
    result = {"role": "tool", "tool_call_id": "a", "content": "sunny"}
    assert render_order(renderer, [USER, message, result]) == [0, 1, 2]
    assert render_order(renderer, [USER, message, result, USER]) is None
    message = _assistant("Let me check.", tool_calls=[call])
    assert render_order(renderer, [USER, message, result]) is None


def test_text_parts_without_a_type(tokenizer, renderer):
    call = {"id": "a", "function": {"name": "weather", "arguments": {}}}
    result = {"role": "tool", "tool_call_id": "a", "content": [{"text": "all good"}]}
    ids = renderer.render_ids([USER, _assistant(tool_calls=[call]), result])
    assert "all good" in tokenizer.decode(ids)


def test_images_in_a_system_message_are_refused(renderer):
    """Also if the part has the keys of the other parts, set to ``None``."""
    image = {"type": "image", "image": object(), "text": None}
    with pytest.raises(ValueError, match="text parts only"):
        renderer.render_ids([{"role": "system", "content": [image]}, USER])


def test_masks_of_results_inside_an_assistant_message(renderer):
    responses = [{"name": "check", "response": {"ok": True}}]
    rendered = renderer.render([USER, _assistant("Done.", tool_responses=responses)])
    for owner, is_content, is_sampled in zip(
        rendered.message_indices, rendered.is_content, rendered.sampled_mask
    ):
        assert owner != 1 or is_content == is_sampled


def test_preserve_thinking_keeps_all_reasoning(tokenizer):
    config = Gemma4RendererConfig(enable_thinking=True, preserve_thinking=True)
    renderer = create_renderer(tokenizer, config)
    assert renderer.effective_thinking_retention == "all"
    with pytest.raises(ValueError, match="preserve_thinking=True implies"):
        Gemma4RendererConfig(preserve_thinking=True, thinking_retention="tool_cycle")
