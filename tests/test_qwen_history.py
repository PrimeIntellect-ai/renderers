"""Qwen3 and Qwen3.5 conversations checked against the official template."""

from __future__ import annotations

import pytest

from renderers import create_renderer
from renderers.configs import Qwen35RendererConfig
from tests.model_assets import load_test_tokenizer

pytestmark = pytest.mark.model


@pytest.mark.parametrize("model", ["Qwen/Qwen3-8B", "Qwen/Qwen3.5-9B"])
@pytest.mark.parametrize(
    "messages",
    [
        pytest.param(
            [
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "content": "<think>a</think>b<think>c</think>d",
                },
            ],
            id="two-think-blocks",
        ),
        pytest.param(
            [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a", "reasoning_content": "r"},
                {
                    "role": "user",
                    "content": "<tool_response>\nx\n</tool_response>\n",
                },
            ],
            id="tool-response-text-with-newline",
        ),
    ],
)
def test_history_matches_template(model, messages):
    tokenizer = load_test_tokenizer(model)
    expected = tokenizer.apply_chat_template(messages, tokenize=False)
    actual = tokenizer.decode(create_renderer(tokenizer).render_ids(messages))
    assert actual == expected


@pytest.mark.parametrize(
    ("model", "thinks"), [("Qwen/Qwen3.5-0.8B", False), ("Qwen/Qwen3.5-9B", True)]
)
def test_renamed_checkpoint_keeps_its_thinking_default(model, thinks, monkeypatch):
    tokenizer = load_test_tokenizer(model)
    monkeypatch.setattr(tokenizer, "name_or_path", "/checkpoints/my-finetune")
    renderer = create_renderer(tokenizer, Qwen35RendererConfig())
    messages = [{"role": "user", "content": "q"}]
    prompt = renderer.render_ids(messages, add_generation_prompt=True)
    assert tokenizer.decode(prompt).endswith("</think>\n\n") is not thinks
    assert tokenizer.decode(prompt) == tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


@pytest.mark.parametrize("add_vision_id", [False, True])
def test_content_with_images_is_trimmed_as_a_whole(add_vision_id):
    tokenizer = load_test_tokenizer("Qwen/Qwen3.5-9B")
    image = {"type": "image", "image": "x.png"}
    content = [
        {"type": "text", "text": "\n "},
        {"type": "text", "text": "\nsee "},
        image,
        {"type": "text", "text": " and"},
        image,
        {"type": "text", "text": " now.\n"},
    ]
    call = {"type": "function", "function": {"name": "f", "arguments": {}}}
    messages = [
        {"role": "user", "content": content},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": content},
    ]
    config = Qwen35RendererConfig(add_vision_id=add_vision_id)
    renderer = create_renderer(tokenizer, config)
    rendered = renderer.render(messages, process_multimodal=False)
    expected = tokenizer.apply_chat_template(
        messages, tokenize=False, add_vision_id=add_vision_id
    )
    assert tokenizer.decode(rendered.token_ids) == expected
    assert rendered.token_ids == tokenizer.encode(expected, add_special_tokens=False)


@pytest.mark.parametrize("role", ["system", "assistant"])
def test_images_outside_user_and_tool_messages_are_rejected(role):
    renderer = create_renderer(load_test_tokenizer("Qwen/Qwen3.5-9B"))
    message = {"role": role, "content": [{"type": "image", "image": "x.png"}]}
    messages = [message, {"role": "user", "content": "q"}]
    with pytest.raises(ValueError, match=f"not supported in {role} messages"):
        renderer.render_ids(messages if role == "system" else messages[::-1])
