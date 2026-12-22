"""Rendering with ``process_multimodal=False``: one token per image or clip.

The inference engine gets the raw media next to the token ids and puts the
right number of tokens in place of each one.
"""

from __future__ import annotations

import numpy as np
import pytest

from renderers import create_renderer
from renderers.base import build_training_sample, is_multimodal
from tests.model_assets import load_test_processor, load_test_tokenizer

pytestmark = [pytest.mark.model, pytest.mark.multimodal]

PROCESSED = [
    "Qwen/Qwen3-VL-4B-Instruct",
    "Qwen/Qwen3.5-0.8B",
    "Qwen/Qwen3.6-35B-A3B",
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen3.8-Flash-Next",
    "Qwen/Qwen4-35B-A3B",
    "moonshotai/Kimi-K2.5",
    "google/gemma-4-26B-A4B-it",
    "thinkingmachines/Inkling",
]
RAW_ONLY = ["zai-org/GLM-5.3-Flash-BF16", "meta-models/Muse-Glimmer-30B"]
TOOL_IMAGES = [
    m
    for m in PROCESSED + RAW_ONLY
    if m not in ("moonshotai/Kimi-K2.5", "thinkingmachines/Inkling")
]
# Tokens that the engine adds before and after the placeholders of an image.
FRAME = {"google/gemma-4-26B-A4B-it": (1, 1), "thinkingmachines/Inkling": (1, 0)}


class _NoProcessor:
    def __getattr__(self, name):
        raise AssertionError("the image processor must not be used")


def _renderer(model, *, raw=True):
    renderer = create_renderer(load_test_tokenizer(model))
    if hasattr(renderer, "_processor"):
        renderer._processor = _NoProcessor() if raw else load_test_processor(model)
    return renderer


def _image(model, image):
    if model.startswith("moonshotai/"):  # its template reads only this key
        return {"type": "image_url", "image_url": image}
    return {"type": "image", "image": image}


def _chat(first, second):
    return [
        {"role": "system", "content": "Be brief."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare "},
                first,
                {"type": "text", "text": " with this:"},
                second,
            ],
        },
        {"role": "user", "content": [first, {"type": "text", "text": "And now?"}]},
    ]


def _tool_chat(image):
    call = {"name": "screenshot", "arguments": {"page": 1}}
    return [
        {"role": "user", "content": "Take a screenshot."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_1", "type": "function", "function": call}],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "screenshot",
            "content": [{"type": "text", "text": "Done."}, image],
        },
    ]


def _collapse(rendered, model):
    """Turn each expanded image back into the one token that stood for it."""
    before, after = FRAME.get(model, (0, 0))
    spans = sorted(
        (r.offset - before, r.offset + r.length + after)
        for ranges in rendered.multi_modal_data.mm_placeholders.values()
        for r in ranges
    )
    keep = np.ones(len(rendered.token_ids), dtype=bool)
    for start, end in spans:
        keep[start:end] = False
        # Gemma 4's own token is the placeholder, not the begin token before it.
        keep[start + before if after else start] = True
    return [
        np.asarray(column)[keep].tolist()
        for column in (
            rendered.token_ids,
            rendered.message_indices,
            rendered.sampled_mask,
            rendered.is_content,
        )
    ]


def _assert_media(renderer, rendered, parts):
    assert [m.part for m in rendered.media] == parts
    offsets = [m.offset for m in rendered.media]
    assert offsets == sorted(set(offsets))
    for media in rendered.media:
        if media.kind == "image":
            assert rendered.token_ids[media.offset] in renderer.mm_token_type_id_map
        if rendered.message_indices[media.offset] >= 0:
            assert rendered.is_content[media.offset]
    images = [t for t in rendered.token_ids if t in renderer.mm_token_type_id_map]
    assert len(images) == sum(m.kind == "image" for m in rendered.media)


@pytest.mark.parametrize("model", PROCESSED + RAW_ONLY)
def test_matches_the_official_template(model):
    first = _image(model, "https://example.invalid/a.png")
    second = _image(model, "https://example.invalid/b.png")
    messages = _chat(first, second)
    renderer = _renderer(model)
    rendered = renderer.render(
        messages, add_generation_prompt=True, process_multimodal=False
    )

    tokenizer = load_test_tokenizer(model)
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    expected = tokenizer.encode(text, add_special_tokens=False)
    if model == "thinkingmachines/Inkling":
        # vLLM adds all placeholders after the marker. The template has one.
        pad = tokenizer.convert_tokens_to_ids("<|unused_200054|>")
        expected = [t for t in expected if t != pad]
    assert rendered.token_ids == expected
    assert rendered.multi_modal_data is None
    _assert_media(renderer, rendered, [first, second, first])


@pytest.mark.parametrize("model", PROCESSED)
def test_expands_to_the_processed_render(model):
    Image = pytest.importorskip("PIL.Image")
    first = _image(model, Image.new("RGB", (224, 224), (128, 192, 255)))
    second = _image(model, Image.new("RGB", (448, 224), (10, 20, 30)))
    chats = [_chat(first, second)]
    if model in TOOL_IMAGES:
        chats.append(_tool_chat(first))
    for messages in chats:
        raw = _renderer(model).render(messages, process_multimodal=False)
        processed = _renderer(model, raw=False).render(messages)
        assert processed.media == []
        if model not in FRAME:
            [_, _, _, is_content] = _collapse(processed, model)
            assert is_content == raw.is_content
        assert _collapse(processed, model)[:3] == [
            raw.token_ids,
            raw.message_indices,
            raw.sampled_mask,
        ]


@pytest.mark.parametrize("model", PROCESSED + RAW_ONLY)
def test_bridge_continues_the_raw_prompt(model):
    config = type(_renderer(model).config)(thinking_retention="all")
    renderer = create_renderer(load_test_tokenizer(model), config)
    first = _image(model, "https://example.invalid/a.png")
    second = _image(model, "https://example.invalid/b.png")
    prompt = renderer.render(
        [{"role": "user", "content": [first]}],
        add_generation_prompt=True,
        process_multimodal=False,
    )
    # A short answer. Its content doesn't matter for the images.
    answer = load_test_tokenizer(model).encode("Yes.", add_special_tokens=False)
    completion = [*answer, renderer.get_stop_token_ids()[0]]
    bridged = renderer.bridge_to_next_turn(
        prompt.token_ids,
        completion,
        [{"role": "user", "content": [second, {"type": "text", "text": "And now?"}]}],
        process_multimodal=False,
    )
    if bridged is None:
        pytest.skip("this renderer renders such a turn again")
    previous = [*prompt.token_ids, *completion]
    assert bridged.token_ids[: len(previous)] == previous
    assert bridged.multi_modal_data is None
    [media] = bridged.media
    assert media.part == second
    assert media.offset >= len(previous)
    assert bridged.token_ids[media.offset] in renderer.mm_token_type_id_map


@pytest.mark.parametrize("model", TOOL_IMAGES)
def test_images_in_tool_results(model):
    image = _image(model, "https://example.invalid/a.png")
    renderer = _renderer(model)
    rendered = renderer.render(_tool_chat(image), process_multimodal=False)
    _assert_media(renderer, rendered, [image])


def test_inkling_audio():
    model = "thinkingmachines/Inkling"
    renderer = _renderer(model)
    clip = {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}
    rendered = renderer.render(
        [{"role": "user", "content": [clip]}], process_multimodal=False
    )
    [media] = rendered.media
    assert (media.kind, media.part) == ("audio", clip)
    tokens = load_test_tokenizer(model).convert_ids_to_tokens(
        rendered.token_ids[media.offset : media.offset + 3]
    )
    assert tokens == ["<|content_audio_input|>", "<|audio_end|>", "<|end_message|>"]


def test_training_sample_lists_unprocessed_images():
    model = "Qwen/Qwen3.5-0.8B"
    image = _image(model, "https://example.invalid/a.png")
    messages = _tool_chat(image) + [{"role": "assistant", "content": "A page."}]
    renderer = _renderer(model)
    sample = build_training_sample(renderer, messages, process_multimodal=False)
    rendered = renderer.render(messages, process_multimodal=False)
    assert sample.token_ids == rendered.token_ids
    assert sample.media == rendered.media
    assert sample.multi_modal_data is None and sample.mm_token_type_ids is None


@pytest.mark.parametrize("model", PROCESSED + RAW_ONLY)
@pytest.mark.parametrize("key", ["image_url", "input_image"])
def test_input_image_is_an_image(model, key):
    """The name in OpenAI's Responses API, which the client sends to vLLM too."""
    renderer = _renderer(model)
    url = "data:image/png;base64,AAAA"
    chats = [
        [{"role": "user", "content": [{"type": "text", "text": "a"}, part]}]
        for part in (
            {"type": "image_url", "image_url": url},
            {"type": "input_image", key: url},
        )
    ]
    expected, actual = (renderer.render(c, process_multimodal=False) for c in chats)
    assert actual.token_ids == expected.token_ids
    assert [m.part for m in actual.media] == [chats[1][0]["content"][1]]


def test_qwen4_lists_audio_and_video():
    renderer = _renderer("Qwen/Qwen4-35B-A3B")
    parts = [{"type": k, k: "x"} for k in ("audio_url", "image_url", "video_url")]
    rendered = renderer.render(
        [{"role": "user", "content": parts}], process_multimodal=False
    )
    assert [(m.kind, m.part) for m in rendered.media] == [
        ("audio", parts[0]),
        ("image", parts[1]),
        ("video", parts[2]),
    ]
    pads = [f"<|{k}_pad|>" for k in ("audio", "image", "video")]
    ids = [rendered.token_ids[m.offset] for m in rendered.media]
    assert renderer._tokenizer.convert_ids_to_tokens(ids) == pads


def test_training_sample_needs_a_renderer_with_raw_media(monkeypatch):
    renderer = _renderer("Qwen/Qwen3.5-0.8B")
    monkeypatch.setattr(type(renderer), "supports_process_multimodal", False)
    with pytest.raises(NotImplementedError, match="process_multimodal=False"):
        build_training_sample(
            renderer, [{"role": "user", "content": "Hi"}], process_multimodal=False
        )


def test_training_sample_of_a_text_renderer():
    renderer = _renderer("Qwen/Qwen3-8B")
    assert not is_multimodal(renderer)
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    raw = build_training_sample(renderer, messages, process_multimodal=False)
    assert raw == build_training_sample(renderer, messages)
    assert raw.media == []
