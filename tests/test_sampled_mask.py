"""Per-token ``RenderedTokens.sampled_mask`` invariants.

``sampled_mask[k]`` answers "would the model have produced
``token_ids[k]`` at inference?" — distinct from ``message_indices``,
which only attributes a token to a source message. SFT loss masks
should AND both signals so the trainer only sees tokens the model
would actually sample.

These tests parametrise across every renderer in ``conftest.RENDERER_MODELS``.
"""

from __future__ import annotations

import pytest

from renderers import create_renderer
from renderers.configs import GLM45RendererConfig, GptOssRendererConfig
from tests.model_assets import load_test_tokenizer


def test_sampled_mask_length_or_empty(model_name, renderer):
    """``sampled_mask`` is either empty (opt-out) or matches token_ids
    length exactly. No partial fills."""
    msgs = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    rendered = renderer.render(msgs)
    n_tokens = len(rendered.token_ids)
    n_mask = len(rendered.sampled_mask)
    assert n_mask == 0 or n_mask == n_tokens, (
        f"{model_name}: sampled_mask length {n_mask} must be 0 or match "
        f"token_ids length {n_tokens}"
    )


def test_sampled_mask_excludes_user_and_system(model_name, renderer):
    """Every token attributed to a user / system / tool message must be
    is_sampled=False — the model never samples conversation history.

    Skips renderers that don't populate sampled_mask."""
    msgs = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "Another question"},
        {"role": "assistant", "content": "Another answer"},
    ]
    rendered = renderer.render(msgs)
    if not rendered.sampled_mask:
        return  # renderer opted out

    bad = []
    for k, (msg_idx, is_sampled) in enumerate(
        zip(rendered.message_indices, rendered.sampled_mask)
    ):
        if msg_idx < 0:
            continue
        role = msgs[msg_idx].get("role")
        if role in ("user", "system", "tool") and is_sampled:
            bad.append((k, role, msg_idx))
    assert not bad, (
        f"{model_name}: non-assistant tokens marked is_sampled=True "
        f"(k, role, msg_idx): {bad[:8]}"
    )


def test_sampled_mask_excludes_generation_prompt(model_name, renderer):
    """All generation-prompt tokens (msg_idx=-1 when add_generation_prompt=True)
    must be is_sampled=False — they are template-injected scaffolding the
    model continues from, not samples."""
    msgs = [{"role": "user", "content": "Hi"}]
    rendered = renderer.render(msgs, add_generation_prompt=True)
    if not rendered.sampled_mask:
        return

    bad = [
        k
        for k, (msg_idx, is_sampled) in enumerate(
            zip(rendered.message_indices, rendered.sampled_mask)
        )
        if msg_idx == -1 and is_sampled
    ]
    assert not bad, (
        f"{model_name}: generation-prompt tokens marked is_sampled=True "
        f"at positions {bad[:8]}"
    )


def test_sampled_mask_assistant_role_tag_excluded(model_name, renderer):
    """The leading ``<|im_start|>{role}\\n`` (or equivalent role-tag run)
    on an assistant message must be is_sampled=False — the chat template
    emits it as part of the generation prompt at inference, so the model
    never samples it. Asserts that the *first* token attributed to an
    assistant message is is_sampled=False; the last token (turn-close
    signal) should be is_sampled=True. A template with no generation prompt
    leaves the role tag to the model, so there it must be is_sampled=True."""
    msgs = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello world!"},
    ]
    rendered = renderer.render(msgs)
    if not rendered.sampled_mask:
        return

    assistant_positions = [
        k for k, idx in enumerate(rendered.message_indices) if idx == 1
    ]
    assert assistant_positions, (
        f"{model_name}: no tokens attributed to assistant message"
    )
    first_k = assistant_positions[0]
    prefilled = first_k < len(renderer.render_ids(msgs[:1], add_generation_prompt=True))
    assert rendered.sampled_mask[first_k] is not prefilled, (
        f"{model_name}: first assistant-attributed token at k={first_k} should be "
        f"is_sampled={not prefilled} (part of the generation prompt: {prefilled})"
    )

    # At least one assistant-attributed token must be is_sampled=True
    # (the content + turn close — otherwise the loss mask is empty).
    any_sampled = any(rendered.sampled_mask[k] for k in assistant_positions)
    assert any_sampled, (
        f"{model_name}: no assistant tokens marked is_sampled=True — the "
        f"resulting SFT loss mask would be empty"
    )


_CALL = {
    "id": "functions.f:0",
    "type": "function",
    "function": {"name": "f", "arguments": {"a": "x"}},
}
_TURNS = {
    "answer": [{"role": "assistant", "content": "ans"}],
    "reasoning": [{"role": "assistant", "content": "ans", "reasoning_content": "why"}],
    "tool-cycle": [
        {"role": "assistant", "content": "", "tool_calls": [_CALL]},
        {
            "role": "tool",
            "tool_call_id": "functions.f:0",
            "name": "f",
            "content": "res",
        },
        {"role": "assistant", "content": "done", "reasoning_content": "why"},
    ],
}


@pytest.mark.parametrize("turns", _TURNS.values(), ids=_TURNS)
def test_tokens_in_the_generation_prompt_are_not_sampled(model_name, renderer, turns):
    """What the prompt already wrote, such as ``<think>\\n``, carries no loss.

    Neither does a token that merges its end with what follows, such as
    ``\\n\\n``: after the prompt, the model can't sample it.
    """
    messages = [{"role": "user", "content": "Hi"}, *turns]
    rendered = renderer.render(messages)
    for i, message in enumerate(messages):
        if message["role"] != "assistant" or not rendered.sampled_mask:
            continue
        prompt = renderer.render_ids(messages[:i], add_generation_prompt=True)
        for k, (a, b) in enumerate(zip(prompt, rendered.token_ids)):
            text = renderer._tokenizer.decode([b])
            if a != b and not text.startswith(renderer._tokenizer.decode([a])):
                break
            if rendered.message_indices[k] == i:
                assert not rendered.sampled_mask[k], (model_name, i, k)
            if a != b:
                break


def _sampled_text(model, messages, config=None):
    tokenizer = load_test_tokenizer(model)
    rendered = create_renderer(tokenizer, config).render(messages)
    return tokenizer.decode(
        [t for t, s in zip(rendered.token_ids, rendered.sampled_mask) if s]
    )


@pytest.mark.model
def test_gpt_oss_samples_the_headers_after_the_first():
    messages = [{"role": "user", "content": "Hi"}, *_TURNS["reasoning"]]
    config = GptOssRendererConfig(auto_drop_analysis=False)
    assert _sampled_text("openai/gpt-oss-20b", messages, config) == (
        "why<|end|><|start|>assistant<|channel|>final<|message|>ans<|return|>"
    )


@pytest.mark.model
@pytest.mark.parametrize(
    ("thinking", "expected"),
    [(True, "\n<think></think>\nans"), (False, "\nans")],
)
def test_glm45_samples_the_newline_only_when_thinking(thinking, expected):
    messages = [{"role": "user", "content": "Hi"}, *_TURNS["answer"]]
    config = GLM45RendererConfig(enable_thinking=thinking)
    assert _sampled_text("THUDM/GLM-4.5-Air", messages, config) == expected


@pytest.mark.model
def test_qwen4_never_samples_media():
    image = {"type": "image", "image": "unused"}
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": [image, {"type": "text", "text": "ans"}]},
    ]
    tokenizer = load_test_tokenizer("Qwen/Qwen4-35B-A3B")
    rendered = create_renderer(tokenizer).render(messages, process_multimodal=False)
    pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    k = rendered.token_ids.index(pad)
    assert not any(rendered.sampled_mask[k - 1 : k + 2])
    assert not any(rendered.is_content[k - 1 : k + 2])
