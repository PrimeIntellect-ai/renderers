"""``render_order``: rendering messages in this order gives the same tokens, and
each message's tokens follow the previous message's tokens."""

from __future__ import annotations

from functools import lru_cache

import pytest

from renderers import create_renderer, render_order
from tests.model_assets import load_test_tokenizer

pytestmark = pytest.mark.model

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find files.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
            },
        },
    }
]

SORTING_MODELS = [
    "zai-org/GLM-5.3",
    "zai-org/GLM-5.3-Flash-BF16",
    "deepseek-ai/DeepSeek-V4-Flash-0731",
    "Qwen/Qwen4-35B-A3B",
]


@lru_cache(maxsize=None)
def _renderer(model: str):
    return create_renderer(load_test_tokenizer(model))


def _conversation(result_ids: tuple[str, ...]) -> list[dict]:
    return [
        {"role": "user", "content": "Find the logs."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "glob", "arguments": {"pattern": call_id}},
                }
                for call_id in ("call_a", "call_b", "call_c")
            ],
        },
        *(
            {"role": "tool", "tool_call_id": call_id, "content": f"result {call_id}"}
            for call_id in result_ids
        ),
    ]


def _owners_in_token_order(messages: list[dict], renderer) -> list[int]:
    rendered = renderer.render(messages, tools=TOOLS, add_generation_prompt=True)
    owners = [i for i in rendered.message_indices if i >= 0]
    return [i for n, i in enumerate(owners) if n == 0 or owners[n - 1] != i]


@pytest.mark.parametrize("model", SORTING_MODELS)
def test_tool_results_render_in_call_order(model):
    renderer = _renderer(model)
    messages = _conversation(("call_b", "call_c", "call_a"))

    order = render_order(renderer, messages)

    assert order == [0, 1, 4, 2, 3]
    ordered = [messages[i] for i in order]
    assert renderer.render_ids(
        ordered, tools=TOOLS, add_generation_prompt=True
    ) == renderer.render_ids(messages, tools=TOOLS, add_generation_prompt=True)
    assert _owners_in_token_order(ordered, renderer) == list(range(len(messages)))
    assert render_order(renderer, ordered) == list(range(len(messages)))


@pytest.mark.parametrize("model", SORTING_MODELS)
def test_results_the_template_cannot_sort_keep_their_order(model):
    renderer = _renderer(model)
    messages = _conversation(("call_b", "call_x"))

    order = render_order(renderer, messages)

    assert order is not None
    assert _owners_in_token_order([messages[i] for i in order], renderer) == list(
        range(len(messages))
    )


@pytest.mark.parametrize("model", ["tencent/Hy3", "deepseek-ai/DeepSeek-V3"])
def test_system_messages_render_first(model):
    renderer = _renderer(model)
    messages = [
        {"role": "user", "content": "One."},
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Two."},
    ]
    order = render_order(renderer, messages)
    assert order == [1, 0, 2]
    ordered = [messages[i] for i in order]
    assert _owners_in_token_order(ordered, renderer) == [0, 1, 2]


def test_renderers_without_a_method_keep_the_given_order():
    renderer = _renderer("Qwen/Qwen3-0.6B")
    messages = _conversation(("call_b", "call_c", "call_a"))

    assert render_order(renderer, messages) == list(range(len(messages)))
    assert _owners_in_token_order(messages, renderer) == list(range(len(messages)))
