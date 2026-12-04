"""Kimi Linear focused tests.

The shared matrices already assert byte parity with the checkpoint's chat
template; this file pins the one delta from Kimi K2: no default system
message is injected when the conversation has none.
"""

from __future__ import annotations

import pytest

from renderers import create_renderer
from renderers.base import MODEL_RENDERER_MAP
from renderers.configs import KimiK2RendererConfig, KimiLinearRendererConfig
from renderers.kimi_linear import KimiLinearRenderer
from tests.model_assets import load_test_tokenizer as load_tokenizer

pytestmark = pytest.mark.model

_MODEL = "moonshotai/Kimi-Linear-48B-A3B-Instruct"


def test_base_and_instruct_route_to_kimi_linear():
    assert MODEL_RENDERER_MAP[_MODEL] == "kimi-linear"
    assert MODEL_RENDERER_MAP["moonshotai/Kimi-Linear-48B-A3B-Base"] == "kimi-linear"
    assert isinstance(create_renderer(load_tokenizer(_MODEL)), KimiLinearRenderer)


@pytest.mark.parametrize("with_tools", [False, True])
def test_no_default_system_message(with_tools):
    tokenizer = load_tokenizer(_MODEL)
    renderer = create_renderer(tokenizer, KimiLinearRendererConfig())
    tools = (
        [{"type": "function", "function": {"name": "noop", "parameters": {}}}]
        if with_tools
        else None
    )
    rendered = renderer.render(
        [{"role": "user", "content": "Hi"}],
        tools=tools,
        add_generation_prompt=True,
    )
    text = tokenizer.decode(rendered.token_ids)

    assert "You are Kimi" not in text
    assert "<|im_system|>system" not in text
    assert text.endswith(
        "<|im_user|>user<|im_middle|>Hi<|im_end|><|im_assistant|>assistant<|im_middle|>"
    )
    assert rendered.message_indices[0] == (-1 if with_tools else 0)


def test_explicit_system_matches_kimi_k2():
    tokenizer = load_tokenizer(_MODEL)
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello."},
    ]
    linear = create_renderer(tokenizer, KimiLinearRendererConfig())
    k2 = create_renderer(tokenizer, KimiK2RendererConfig())

    assert linear.render_ids(messages) == k2.render_ids(messages)
