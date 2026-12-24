"""Qwen3.8: which user message is the last question."""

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


def test_a_tool_result_in_a_user_message_is_no_question(tokenizer):
    """So the reasoning before it is kept."""
    kwargs = {"preserve_thinking": False}
    renderer = create_renderer(tokenizer, chat_template_kwargs=kwargs)
    prior = [
        QUESTION,
        {"role": "assistant", "reasoning_content": "Keep me", "content": ""},
    ]
    parts = [_text("  <tool_response>"), "result", _text("</tool_response>  ")]
    result = {"role": "user", "content": parts}
    flat = {"role": "user", "content": "<tool_response>result</tool_response>"}
    rendered = renderer.render([*prior, result])
    assert rendered == renderer.render([*prior, flat])
    assert "Keep me" in tokenizer.decode(rendered.token_ids)
    with pytest.raises(ValueError, match="No user query found"):
        renderer.render([result])
