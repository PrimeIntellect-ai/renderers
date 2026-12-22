"""MiniMax M2 template cases that the shared suites do not cover."""

import pytest

from renderers import MiniMaxM2RendererConfig, create_renderer
from renderers.base import load_tokenizer

pytestmark = pytest.mark.model

MODEL = "MiniMaxAI/MiniMax-M2.5"
USER = {"role": "user", "content": "Hi"}
CALL = {
    "role": "assistant",
    "content": "",
    "reasoning_content": "Look it up.",
    "tool_calls": [
        {
            "id": "call_0",
            "type": "function",
            "function": {"name": "search", "arguments": {"q": "x"}},
        }
    ],
}


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer(MODEL)


def _reference(tokenizer, messages, **kwargs):
    return tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=False, **kwargs
    )


@pytest.mark.parametrize(
    "messages",
    [
        [USER, {k: v for k, v in CALL.items() if k != "content"}],
        [{"role": "system", "content": None}, USER],
        [USER, {"role": "assistant", "content": "\nAnswer"}],
        [
            USER,
            {
                "role": "assistant",
                "content": "<think>a</think>b<think>c</think>d",
            },
        ],
        [USER, CALL, {"role": "tool", "content": [{"output": "A"}, {"output": "B"}]}],
        [
            USER,
            CALL,
            {"role": "tool", "content": [{"type": "text", "text": "A"}]},
            {"role": "tool", "content": "B"},
        ],
    ],
    ids=[
        "missing-content",
        "null-system",
        "leading-newline",
        "two-think-blocks",
        "tool-outputs",
        "tool-text-part",
    ],
)
def test_matches_template(tokenizer, messages):
    renderer = create_renderer(tokenizer)
    assert renderer.render_ids(messages) == _reference(tokenizer, messages)


def test_prefilled_think_is_not_sampled(tokenizer):
    renderer = create_renderer(tokenizer)
    prompt = renderer.render_ids([USER], add_generation_prompt=True)
    rendered = renderer.render([USER, CALL])
    assert rendered.token_ids[: len(prompt)] == prompt
    assert not any(rendered.sampled_mask[: len(prompt)])
    assert rendered.sampled_mask[len(prompt)]


def test_bridge_drops_a_late_system_message_like_the_template(tokenizer):
    renderer = create_renderer(tokenizer)
    new = [{"role": "tool", "content": "A"}, {"role": "system", "content": "late"}]
    prompt = renderer.render_ids([USER], add_generation_prompt=True)
    # The template's newline after the stop token is not part of the completion.
    completion = renderer.render_ids([USER, CALL])[len(prompt) : -1]
    bridged = renderer.bridge_to_next_turn(prompt, completion, new)
    assert bridged is not None
    assert bridged.token_ids == _reference(
        tokenizer, [USER, CALL, *new], add_generation_prompt=True
    )


def test_model_identity_overrides_the_checkpoint_persona():
    renderer = create_renderer(
        load_tokenizer("MiniMaxAI/MiniMax-M2"),
        MiniMaxM2RendererConfig(model_identity="You are Max."),
    )
    text = renderer._tokenizer.decode(renderer.render_ids([USER]))
    assert "You are Max." in text
    assert "Knowledge cutoff" not in text
