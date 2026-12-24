"""Hy3: which turns keep their reasoning, and the group around tool results.

``preserved_thinking`` is on by default if there are tools, so the bridge can add a new
question then. The other options of the template are in ``test_conversations.py``.
"""

import pytest

from renderers import Hy3RendererConfig, create_renderer
from renderers.base import ToolCallParseStatus as Status
from tests.model_assets import load_test_tokenizer, parse_text
from tests.reference import render_reference

pytestmark = pytest.mark.model

MODEL = "tencent/Hy3"
RETRY = {"fallback_strategy": "reasoning_toolcall_retry", "thinking_retention": "all"}
FUNCTION = {"name": "f", "description": "d", "parameters": {"type": "object"}}
TOOLS = [{"type": "function", "function": FUNCTION}]

USER = {"role": "user", "content": "Weather?"}
NEXT = {"role": "user", "content": "And tomorrow?"}
ANSWER = {"role": "assistant", "content": "Let me see."}
CALL = {
    "role": "assistant",
    "content": "",
    "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": {}}}],
}
RESULT = {"role": "tool", "content": "sunny"}


@pytest.fixture(scope="module")
def tokenizer():
    return load_test_tokenizer(MODEL)


def _bridge(tokenizer, answer, new, tools=None, **options):
    """The bridge after ``answer``, and the full render."""
    renderer = create_renderer(tokenizer, Hy3RendererConfig(**options))
    prompt = renderer.render_ids([USER], tools=tools, add_generation_prompt=True)
    turn = renderer.render_ids([USER, answer], tools=tools)
    full = renderer.render_ids(
        [USER, answer, *new], tools=tools, add_generation_prompt=True
    )
    bridged = renderer.bridge_to_next_turn(
        prompt, turn[len(prompt) :], new, tools=tools
    )
    return bridged and bridged.token_ids, full


def test_an_answer_does_not_end_the_group_of_results(tokenizer):
    messages = [USER, CALL, RESULT, ANSWER, RESULT, NEXT]
    ids = create_renderer(tokenizer).render_ids(messages, tools=TOOLS)
    assert ids == render_reference(tokenizer, messages, tools=TOOLS)


@pytest.mark.parametrize("new", [[RESULT, NEXT], [RESULT, NEXT, RESULT]])
def test_with_tools_the_bridge_adds_a_question(tokenizer, new):
    bridged, full = _bridge(tokenizer, CALL, new, TOOLS)
    assert bridged == full


def test_without_tools_a_question_needs_a_full_render(tokenizer):
    assert _bridge(tokenizer, ANSWER, [NEXT])[0] is None


def test_the_chosen_retention_wins(tokenizer):
    options = {"thinking_retention": "tool_cycle"}
    assert _bridge(tokenizer, CALL, [RESULT, NEXT], TOOLS, **options)[0] is None


def test_a_retry_has_no_generation_prompt(tokenizer):
    bridged, full = _bridge(tokenizer, CALL, [RESULT], TOOLS, **RETRY)
    assert bridged == full
    assert full[-1] == tokenizer.convert_tokens_to_ids("</tool_responses:opensource>")


def test_an_empty_completion_needs_a_full_render(tokenizer):
    """After a retry's prompt, there is no answer that the bridge could close."""
    renderer = create_renderer(tokenizer, Hy3RendererConfig(**RETRY))
    prompt = renderer.render_ids([USER, CALL, RESULT], add_generation_prompt=True)
    assert renderer.bridge_to_next_turn(prompt, [], [RESULT]) is None


@pytest.mark.parametrize(
    ("options", "retention"),
    [
        ({}, "tool_cycle"),
        ({"preserved_thinking": True}, "all"),
        ({"thinking_retention": "all"}, "all"),
    ],
)
def test_retention(tokenizer, options, retention):
    renderer = create_renderer(tokenizer, Hy3RendererConfig(**options))
    assert renderer.effective_thinking_retention == retention


@pytest.mark.parametrize(
    ("preserved", "retention"), [(True, "tool_cycle"), (False, "all")]
)
def test_options_that_contradict_each_other(preserved, retention):
    with pytest.raises(ValueError):
        Hy3RendererConfig(preserved_thinking=preserved, thinking_retention=retention)


def test_a_call_that_was_cut_off():
    text = (
        "<tool_calls:opensource>\n<tool_call:opensource>f<tool_sep:opensource>\n"
        "<arg_key:opensource>a</arg_key:opensource>\n"
        "<arg_value:opensource>x</arg_value:opensource>\n"
    )
    [call] = parse_text(MODEL, text).tool_calls
    assert call.status == Status.UNCLOSED_BLOCK
