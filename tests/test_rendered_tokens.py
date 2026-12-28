"""What ``base.py`` computes from a render, without any model."""

from types import SimpleNamespace

import pytest

from renderers import build_training_sample, render_order
from renderers.base import (
    ParsedResponse,
    RenderedConversation,
    RenderedTokens,
    extract_message_tool_names,
    trim_to_turn_close,
)

STOP = 99
MESSAGES = [
    {"role": "user", "content": "q"},
    {"role": "assistant", "content": "a"},
    {"role": "tool", "content": "r"},
    {"role": "user", "content": ""},
    {"role": "assistant", "content": "b"},
]
# Per message: a role tag and then the text. Message 3 has no tokens, and nothing
# closes the last turn. The first token belongs to no message.
RENDERED = RenderedTokens(
    token_ids=[1, 10, 11, 20, 21, STOP, 30, 31, 32, 30, 33, 20, 22],
    message_indices=[-1, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 4, 4],
    sampled_mask=[bool(int(c)) for c in "0000110000001"],
    is_content=[bool(int(c)) for c in "0010110110101"],
    message_roles=[message["role"] for message in MESSAGES],
)
RENDERER = SimpleNamespace(
    render=lambda messages, tools=None: RENDERED, get_stop_token_ids=lambda: [STOP]
)


def test_tokens_per_message():
    assert RENDERED.tokens_per_message() == [2, 3, 5, 0, 2]
    assert RENDERED.tokens_per_message(sampled_only=True) == [0, 2, 0, 0, 1]
    assert RENDERED.tokens_per_message(2) == [2, 3]
    assert RENDERED.tokens_per_message(9) == [2, 3, 5, 0, 2]
    assert RENDERED.tokens_by_role() == {"user": 2, "assistant": 5, "tool": 5}
    sampled = {"user": 0, "assistant": 3, "tool": 0}
    assert RENDERED.tokens_by_role(sampled_only=True) == sampled


def test_spans():
    spans = [(1, 3), (3, 6), (6, 11), None, (11, 13)]
    assert RENDERED.message_token_spans() == spans
    assert RENDERED.role_token_spans() == {
        "user": [(1, 3)],
        "assistant": [(3, 6), (11, 13)],
        "tool": [(6, 11)],
    }
    assert RENDERED.content_token_spans_by_role() == {
        "user": [(2, 3)],
        "assistant": [(4, 6), (12, 13)],
        "tool": [(7, 9), (10, 11)],
    }
    mask = RENDERED.content_mask_for_roles({"tool"})
    assert [i for i, is_tool in enumerate(mask) if is_tool] == [7, 8, 10]


def _trained(**options) -> list[int]:
    sample = build_training_sample(RENDERER, MESSAGES, **options)
    assert len(sample.token_ids) == len(sample.loss_mask)
    return [
        t for t, is_trained in zip(sample.token_ids, sample.loss_mask) if is_trained
    ]


def test_training_sample():
    assert _trained() == [21, STOP, 22]
    assert _trained(ensure_final_stop=True) == [21, STOP, 22, STOP]
    assert _trained(role_to_mask=lambda m: m["content"] == "a") == [21, STOP]
    assert _trained(content_sft_roles={"tool"}) == [21, STOP, 31, 32, 33, 22]


def test_training_sample_of_chosen_messages():
    """This only takes away: a message without a loss doesn't get one."""
    assert _trained(message_loss_mask=[1, 1, 1, 1, 0]) == [21, STOP]
    last = {"message_loss_mask": [0, 0, 0, 0, True], "ensure_final_stop": True}
    assert _trained(**last) == [22, STOP]
    assert _trained(message_loss_mask=[1, 0, 1, 1, 0], ensure_final_stop=True) == []


@pytest.mark.parametrize(
    "chosen", [[], [1], [1] * 6, [1, 0, 2, 1, 1], [1, "0", 0, 1, 1], [1, None, 0, 1, 1]]
)
def test_invalid_message_loss_mask(chosen):
    with pytest.raises(ValueError, match="message_loss_mask"):
        build_training_sample(RENDERER, MESSAGES, message_loss_mask=chosen)


def test_trim_to_turn_close():
    """Only a stop token of the completion ends the turn, and the last one counts."""
    assert trim_to_turn_close([1], [2, STOP, 3], {STOP}) == [1, 2, STOP]
    assert trim_to_turn_close([1], [50, 2, STOP, 3], {50, STOP}) == [1, 50, 2, STOP]
    assert trim_to_turn_close([STOP], [2, 3], {STOP}) is None
    cut_off = trim_to_turn_close([1], [2, 3], {STOP}, synthesize_close=STOP)
    assert cut_off == [1, 2, 3, STOP]


def test_order_of_a_renderer_that_does_not_sort():
    assert render_order(RENDERER, MESSAGES) == [0, 1, 2, 3, 4]


def test_conversation_with_completion():
    before = RenderedConversation(prompt_ids=[1, 2], messages=MESSAGES)
    parsed = ParsedResponse(content="done")
    after = before.with_completion(
        [3, STOP], completion_logprobs=[-0.1, -0.2], parsed_completion=parsed
    )
    assert after.token_ids == [1, 2, 3, STOP]
    assert after.completion_logprobs == [-0.1, -0.2]
    assert after.parsed_completion is parsed
    assert before.completion_ids == []


def _calls(*functions):
    calls = [{"id": "0", "function": function} for function in functions]
    return {"role": "assistant", "tool_calls": calls}


RESULT = {"role": "tool", "tool_call_id": "0", "content": "r"}
FLAT_CALL = {"id": "0", "name": "f"}


@pytest.mark.parametrize(
    ("messages", "names"),
    [
        ([RESULT], [None]),
        ([{**RESULT, "name": "given"}], ["given"]),
        ([_calls({"name": "f"}), {**RESULT, "name": "given"}], [None, "given"]),
        ([{"role": "assistant", "tool_calls": [FLAT_CALL]}, RESULT], [None, "f"]),
        ([_calls("not a function"), RESULT], [None, None]),
        # An id that is used again is that of the closest earlier call.
        (
            [_calls({"name": "f"}), RESULT, _calls({"name": "g"}), RESULT],
            [None, "f", None, "g"],
        ),
    ],
)
def test_names_of_tool_results(messages, names):
    assert extract_message_tool_names(messages) == names
