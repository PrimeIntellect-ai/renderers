"""``sampled_mask`` against the templates that mark what the model writes.

Newer templates wrap it in ``{% generation %}``. They include the ``<think>`` that
the generation prompt already contains. We don't: the model never samples it.
"""

import pytest

from renderers import create_renderer
from tests.model_assets import load_test_tokenizer


def _call(i):
    arguments = {"a": "x", "n": 1}
    return {
        "id": f"c{i}",
        "type": "function",
        "function": {"name": "f", "arguments": arguments},
    }


def _result(i):
    return {"role": "tool", "tool_call_id": f"c{i}", "name": "f", "content": f"r{i}"}


USER = {"role": "user", "content": "q"}
CONVERSATIONS = {
    "plain": [USER, {"role": "assistant", "content": "a"}],
    "empty": [USER, {"role": "assistant", "content": ""}, USER],
    "history": [
        USER,
        {"role": "assistant", "reasoning_content": "r1", "content": "a1"},
        USER,
        {"role": "assistant", "reasoning_content": "r2", "content": "a2"},
    ],
    "tools": [
        USER,
        {
            "role": "assistant",
            "reasoning_content": "r",
            "content": "Let me look.",
            "tool_calls": [_call(0), _call(1)],
        },
        _result(0),
        _result(1),
        {"role": "assistant", "reasoning_content": "z", "content": "done"},
    ],
}


@pytest.mark.model
@pytest.mark.parametrize("messages", CONVERSATIONS.values(), ids=CONVERSATIONS)
@pytest.mark.parametrize(
    "model",
    [
        "Qwen/Qwen3.6-35B-A3B",
        "Qwen/Qwen3.8-27B",
        "Qwen/Qwen3.8-Flash-Next",
        "thinkingmachines/Inkling-2-Small",
    ],
)
def test_sampled_mask_matches_the_template(model, messages):
    tokenizer = load_test_tokenizer(model)
    official = tokenizer.apply_chat_template(
        messages, return_dict=True, return_assistant_tokens_mask=True
    )
    rendered = create_renderer(tokenizer).render(messages)
    assert rendered.token_ids == list(official["input_ids"])

    expected = [bool(sampled) for sampled in official["assistant_masks"]]
    for k, token_id in enumerate(rendered.token_ids):
        if expected[k] and tokenizer.decode([token_id]) == "<think>":
            expected[k] = expected[k + 1] = False  # with the newline(s) after it
    assert any(expected)
    assert rendered.sampled_mask == expected
