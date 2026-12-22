"""Every renderer accepts the message keys that ``apply_chat_template`` accepts."""

from __future__ import annotations

import pytest

from renderers import create_renderer
from renderers.gemma4 import Gemma4Renderer
from renderers.inkling import InklingRenderer
from renderers.inkling2 import Inkling2Renderer
from renderers.llama_3 import Llama3Renderer
from tests.model_assets import load_test_tokenizer
from tests.parity import MODEL_CATALOG

pytestmark = pytest.mark.model

_MODELS = {case.resolved_renderer: case.model for case in MODEL_CATALOG}
_CALL = {
    "id": "functions.f:0",
    "type": "function",
    "function": {"name": "f", "arguments": {"a": "x"}},
}


@pytest.fixture(params=sorted(_MODELS))
def renderer(request):
    return create_renderer(load_test_tokenizer(_MODELS[request.param]))


def _conversation(key: str) -> list[dict]:
    return [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", key: "one", "tool_calls": [_CALL]},
        {"role": "tool", "tool_call_id": _CALL["id"], "name": "f", "content": "r"},
        {"role": "assistant", "content": "answer", key: "two"},
    ]


@pytest.mark.parametrize("key", ["thinking", "reasoning"])
def test_reasoning_aliases_render_like_reasoning_content(renderer, key):
    expected = renderer.render(_conversation("reasoning_content"))
    actual = renderer.render(_conversation(key))
    assert actual.token_ids == expected.token_ids
    assert actual.sampled_mask == expected.sampled_mask


@pytest.mark.parametrize("role", ["assistant", "tool"])
def test_missing_content_key_renders_no_content(renderer, role):
    if isinstance(renderer, InklingRenderer):
        pytest.skip("Inkling's template writes an empty text block for empty content")
    if role == "tool" and isinstance(
        renderer, (Gemma4Renderer, Inkling2Renderer, Llama3Renderer)
    ):
        pytest.skip("the template tells a missing tool result from an empty one")
    messages = _conversation("reasoning_content")[:3]
    message = next(m for m in messages if m["role"] == role)
    message["content"] = ""
    expected = renderer.render_ids(messages)
    del message["content"]
    assert renderer.render_ids(messages) == expected
