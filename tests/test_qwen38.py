"""Qwen3.8: content parts that its template skips."""

from copy import deepcopy

import pytest

from renderers import create_renderer
from tests.model_assets import load_test_tokenizer

pytestmark = pytest.mark.model

QUESTION = {"role": "user", "content": "First question"}


def _text(text):
    return {"type": "text", "text": text}


@pytest.fixture(scope="module")
def tokenizer():
    return load_test_tokenizer("Qwen/Qwen3.8-27B")


@pytest.mark.parametrize(
    ("role", "image"),
    [
        *[(role, False) for role in ("system", "user", "assistant", "tool")],
        *[(role, True) for role in ("user", "tool")],
    ],
)
def test_parts_that_are_neither_text_nor_an_image(tokenizer, role, image):
    renderer = create_renderer(tokenizer)
    parts = ["Hello", _text(" world")]
    if image:
        parts += [{"type": "image", "image": "unused", "text": 123}, _text("After")]
    skipped = {"type": "unsupported"}, _text(None), _text(123), None
    message = {"role": role, "content": [skipped[0], *parts, *skipped[1:]]}
    original = deepcopy(message)
    clean = {"role": role, "content": parts}

    prior = [QUESTION, {"role": "assistant", "content": "First answer"}]
    if role == "system":
        assert renderer.render([message, *prior]) == renderer.render([clean, *prior])
    else:
        assert renderer.render([*prior, message]) == renderer.render([*prior, clean])
    if role in ("user", "tool"):
        prompt = renderer.render_ids(prior)
        bridged = renderer.bridge_to_next_turn(prompt, [], [message])
        assert bridged is not None
        assert bridged == renderer.bridge_to_next_turn(prompt, [], [clean])
    assert message == original


def test_a_tool_result_in_a_user_message_is_no_question(tokenizer):
    """So the reasoning before it is kept."""
    kwargs = {"preserve_thinking": False}
    renderer = create_renderer(tokenizer, chat_template_kwargs=kwargs)
    prior = [
        QUESTION,
        {"role": "assistant", "reasoning_content": "Keep me", "content": ""},
    ]
    parts = [_text("  <tool_response>"), None, "result", _text("</tool_response>  ")]
    result = {"role": "user", "content": parts}
    flat = {"role": "user", "content": "<tool_response>result</tool_response>"}
    rendered = renderer.render([*prior, result])
    assert rendered == renderer.render([*prior, flat])
    assert "Keep me" in tokenizer.decode(rendered.token_ids)
    with pytest.raises(ValueError, match="No user query found"):
        renderer.render([result])
