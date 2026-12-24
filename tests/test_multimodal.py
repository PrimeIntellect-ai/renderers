"""Images and audio in every model of ``MULTIMODAL_MODELS``.

A renderer writes one token per image or clip and lists it in ``media``. The
inference engine gets the raw media next to the token ids and puts the right
number of tokens there.
"""

from __future__ import annotations

import asyncio
import re

import httpx
import pytest
from jinja2 import TemplateError

from renderers import MULTIMODAL_MODELS, create_renderer
from renderers.base import (
    MODEL_RENDERER_MAP,
    build_training_sample,
    build_trajectory_step,
    is_multimodal,
)
from renderers.client import generate
from renderers.configs import _config_class_for
from renderers.media import media_kind
from tests.model_assets import load_test_tokenizer, official_tokenizer
from tests.models import MODELS

pytestmark = pytest.mark.model

INKLING = "thinkingmachines/Inkling"
AUDIO = {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}
VIDEO = {"type": "video_url", "video_url": {"url": "https://example.invalid/a.mp4"}}
IMAGE_MODELS = [m.name for m in MODELS if "image" in MULTIMODAL_MODELS.get(m.name, ())]
CASES = [(m, k) for m in IMAGE_MODELS for k in sorted(MULTIMODAL_MODELS[m])]


def _renderer(model, **config):
    config_class = _config_class_for(MODEL_RENDERER_MAP[model])
    return create_renderer(load_test_tokenizer(model), config_class(**config))


def _image(model, name="a"):
    url = f"https://example.invalid/{name}.png"
    if model.startswith("moonshotai/"):  # its template reads only this key
        return {"type": "image_url", "image_url": url}
    return {"type": "image", "image": url}


def _text(text):
    return {"type": "text", "text": text}


def _user(*content):
    return {"role": "user", "content": list(content)}


def _answer(*content):
    return {"role": "assistant", "content": list(content)}


def _calls(*names):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": f"functions.{name}:{i}",
                "type": "function",
                "function": {"name": name, "arguments": {}},
            }
            for i, name in enumerate(names)
        ],
    }


def _result(name, i, *content):
    return {
        "role": "tool",
        "tool_call_id": f"functions.{name}:{i}",
        "name": name,
        "content": list(content),
    }


def _chats(a, b):
    return {
        "one": [_user(_text("What's in this image?"), a)],
        "only": [_user(a)],
        "before text": [
            {"role": "system", "content": "Be brief."},
            _user(a, _text("Describe it.")),
        ],
        "two": [_user(_text("Compare "), a, _text(" with this:"), b)],
        "adjacent": [_user(_text("Compare these:"), a, b, a)],
        "whitespace": [_user(_text("  Look: "), a, _text(" What color?\n"))],
        "two messages": [_user(a, _text("First?")), _user(b, a, _text("And now?"))],
    }


def _tool_chats(a, b):
    ask = {"role": "user", "content": "Take a screenshot."}
    return {
        "result": [
            ask,
            _calls("shot"),
            _result("shot", 0, _text("  Captured: "), a, _text(" Done.\n")),
        ],
        "three results": [
            ask,
            _calls("ping", "shot", "ping"),
            _result("ping", 0, _text("pong")),
            _result("shot", 1, _text("Screenshot:"), a),
            _result("ping", 2, _text("pong"), b),
        ],
    }


def _parts(messages):
    return [
        part
        for message in messages
        if isinstance(message["content"], list)
        for part in message["content"]
        if part["type"] != "text"
    ]


def _assert_matches_template(model, renderer, messages, **template_kwargs):
    tokenizer = load_test_tokenizer(model)
    try:
        expected = official_tokenizer(model).apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            **template_kwargs,
        )
    except TemplateError:
        with pytest.raises(ValueError):
            renderer.render(messages)
        return
    rendered = renderer.render(messages, add_generation_prompt=True)
    if model == INKLING:
        # vLLM adds all placeholders after the marker. The template has one.
        pads = ["<|unused_200053|>", "<|unused_200054|>"]
        pads = tokenizer.convert_tokens_to_ids(pads)
        expected = [t for t in expected if t not in pads]
    assert rendered.token_ids == expected

    # Some templates leave out the images of a system message.
    parts = [m.part for m in rendered.media]
    assert parts in (_parts(messages), _parts(messages[1:]))
    offsets = [m.offset for m in rendered.media]
    assert offsets == sorted(set(offsets))
    for offset in offsets:
        # The model never writes media. In an answer, only what it wrote is content.
        role = messages[rendered.message_indices[offset]]["role"]
        assert rendered.is_content[offset] == (role != "assistant")
        assert not rendered.sampled_mask[offset]
    for i, message in enumerate(messages):
        if template_kwargs or message["role"] == "assistant":
            continue  # the number of an image can share a token with the text
        text = ""
        for at, owner in enumerate(rendered.message_indices):
            if owner == i and rendered.is_content[at]:
                token = tokenizer.decode([rendered.token_ids[at]])
                text += " " if at in offsets else token
        parts = message["content"]
        if isinstance(parts, list):
            parts = " ".join(part.get("text") or "" for part in parts)
        assert re.findall(r"\w+", text) == re.findall(r"\w+", parts)
    images = [
        i
        for i, token in enumerate(expected)
        if renderer.mm_token_type_id_map.get(token) == 1
    ]
    assert images == [m.offset for m in rendered.media if m.kind == "image"]


@pytest.mark.parametrize("model,kind", CASES)
@pytest.mark.parametrize("case", _chats(None, None))
def test_matches_the_template(model, kind, case):
    media = [AUDIO, AUDIO] if kind == "audio" else [_image(model), _image(model, "b")]
    _assert_matches_template(model, _renderer(model), _chats(*media)[case])


# Inkling's template leaves out such content. vLLM doesn't.
@pytest.mark.parametrize("model", [m for m in IMAGE_MODELS if m != INKLING])
@pytest.mark.parametrize("case", _tool_chats(None, None))
def test_tool_results_match_the_template(model, case):
    messages = _tool_chats(_image(model), _image(model, "b"))[case]
    # Without thinking, Gemma's renderer keeps the empty thought of the prompt.
    options = {"enable_thinking": True} if "gemma" in model else {}
    _assert_matches_template(model, _renderer(model, **options), messages, **options)


@pytest.mark.parametrize("model", IMAGE_MODELS)
def test_numbered_images_match_the_template(model):
    fields = _config_class_for(MODEL_RENDERER_MAP[model]).model_fields
    if "add_vision_id" not in fields:
        pytest.skip("the template has no add_vision_id")
    renderer = _renderer(model, add_vision_id=True)
    for messages in _chats(_image(model), _image(model, "b")).values():
        _assert_matches_template(model, renderer, messages, add_vision_id=True)


@pytest.mark.parametrize("model,kind", CASES)
def test_bridge_continues_the_prompt(model, kind):
    fields = _config_class_for(MODEL_RENDERER_MAP[model]).model_fields
    numbered = {"add_vision_id": True} if "add_vision_id" in fields else {}
    renderer = _renderer(model, thinking_retention="all", **numbered)
    media = [AUDIO, AUDIO] if kind == "audio" else [_image(model), _image(model, "b")]
    prompt = renderer.render([_user(media[0])], add_generation_prompt=True)
    # A short answer. Its content doesn't matter for the images.
    answer = load_test_tokenizer(model).encode("Yes.", add_special_tokens=False)
    completion = [*answer, renderer.get_stop_token_ids()[0]]
    if load_test_tokenizer(model).decode(prompt.token_ids).rstrip().endswith("<think>"):
        end = load_test_tokenizer(model).encode("</think>", add_special_tokens=False)
        completion = [*end, *completion]
    bridged = renderer.bridge_to_next_turn(
        prompt.token_ids, completion, [_user(media[1], _text("And now?"))]
    )
    assert bridged is not None
    previous = [*prompt.token_ids, *completion]
    assert bridged.token_ids[: len(previous)] == previous
    [new] = bridged.media
    assert (new.kind, new.part) == (kind, media[1])
    assert new.offset >= len(previous)
    if numbered:
        assert "Picture 2: " in load_test_tokenizer(model).decode(bridged.token_ids)


@pytest.mark.parametrize("model", IMAGE_MODELS)
@pytest.mark.parametrize("key", ["image_url", "input_image"])
def test_input_image_is_an_image(model, key):
    """The name in OpenAI's Responses API, which the client sends to vLLM too."""
    renderer = _renderer(model)
    url = "data:image/png;base64,AAAA"
    part = {"type": "input_image", key: url}
    expected = renderer.render([_user(_text("a"), _image(model))])
    actual = renderer.render([_user(_text("a"), part)])
    assert actual.token_ids == expected.token_ids
    assert [m.part for m in actual.media] == [part]


@pytest.mark.parametrize("model", [INKLING])
def test_inkling_audio(model):
    rendered = _renderer(model).render([_user(AUDIO)])
    [media] = rendered.media
    tokens = rendered.token_ids[media.offset : media.offset + 3]
    expected = ["<|content_audio_input|>", "<|audio_end|>", "<|end_message|>"]
    assert tokens == load_test_tokenizer(model).convert_tokens_to_ids(expected)


@pytest.mark.parametrize("model", ["Qwen/Qwen4-35B-A3B"])
def test_qwen4_lists_audio_and_video(model):
    parts = [{"type": k, k: "x"} for k in ("audio_url", "image_url", "video_url")]
    rendered = _renderer(model).render([_user(*parts)], add_generation_prompt=True)
    assert [(m.kind, m.part) for m in rendered.media] == [
        ("audio", parts[0]),
        ("image", parts[1]),
        ("video", parts[2]),
    ]
    ids = [rendered.token_ids[m.offset] for m in rendered.media]
    tokenizer = load_test_tokenizer(model)
    pads = [f"<|{k}_pad|>" for k in ("audio", "image", "video")]
    assert ids == tokenizer.convert_tokens_to_ids(pads)
    parts = [{"type": k, k: "x"} for k in ("audio", "image", "video")]
    template = official_tokenizer(model).apply_chat_template(
        [_user(*parts)], tokenize=False, add_generation_prompt=True
    )
    assert tokenizer.decode(rendered.token_ids) == template


class _FakeEngine:
    """Keeps the request and answers without any tokens."""

    base_url = "http://localhost/v1/"

    async def post(self, path, *, cast_to, body, options=None):
        self.body = body
        response = {
            "prompt_token_ids": body["token_ids"],
            "mm_placeholders": {"image": []},
            "choices": [{"token_ids": [], "logprobs": {"content": []}}],
        }
        return httpx.Response(200, json=response)


@pytest.mark.parametrize("prebuilt", [False, True])
@pytest.mark.parametrize("model", IMAGE_MODELS)
def test_generate_sends_images_in_prompt_order(model, prebuilt):
    """Some templates put tool results in the order of the calls."""
    results = [
        _result("f", i, _text(f"result {i}"), _image(model, f"image-{i}"))
        for i in (1, 0)
    ]
    messages = [{"role": "user", "content": "Look."}, _calls("f", "f"), *results]
    renderer = _renderer(model)
    rendered = renderer.render(messages, add_generation_prompt=True)
    text = load_test_tokenizer(model).decode(rendered.token_ids)
    order = sorted((0, 1), key=lambda i: text.index(f"result {i}"))

    engine = _FakeEngine()
    request = generate(
        client=engine,
        renderer=renderer,
        messages=messages,
        model=model,
        prompt_ids=rendered.token_ids if prebuilt else None,
        max_prompt_len=10_000,
    )
    asyncio.run(request)
    assert engine.body["token_ids"] == rendered.token_ids
    assert engine.body["content_parts"] == [
        {"type": "image_url", "url": f"https://example.invalid/image-{i}.png"}
        for i in order
    ]


@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-0.8B"])
def test_trajectory_step_lists_images(model):
    messages = [_user(_image(model)), {"role": "assistant", "content": "A page."}]
    renderer = _renderer(model)
    step = build_trajectory_step(renderer, messages[:1], messages[1:])
    assert step["media"] == renderer.render(messages).media != []


@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-0.8B"])
def test_training_sample_lists_images(model):
    messages = _tool_chats(_image(model), _image(model, "b"))["result"]
    messages = [*messages, {"role": "assistant", "content": "A page."}]
    renderer = _renderer(model)
    sample = build_training_sample(renderer, messages)
    rendered = renderer.render(messages)
    assert sample.token_ids == rendered.token_ids
    assert sample.media == rendered.media != []


@pytest.mark.parametrize("model", IMAGE_MODELS)
def test_is_multimodal(model):
    assert is_multimodal(_renderer(model))


@pytest.mark.parametrize("role", ["system", "assistant"])
@pytest.mark.parametrize("model", IMAGE_MODELS)
def test_images_in_other_messages(model, role):
    """The template reads them, or we refuse them: Qwen3-VL's would drop them."""
    renderer, image = _renderer(model), _image(model)
    message = {"role": role, "content": [_text("Reference: "), image]}
    question = _user(_image(model, "b"), _text("Same?"))
    messages = [message, question] if role == "system" else [question, message]
    if role in renderer.media_roles:
        if role == "assistant" and "31B" in model:
            pytest.skip("We keep the empty thought of the prompt")
        _assert_matches_template(model, renderer, messages)
        return
    with pytest.raises(NotImplementedError, match=f"image parts in {role} messages"):
        renderer.render(messages)


@pytest.mark.parametrize("model", IMAGE_MODELS)
def test_unset_keys_mean_nothing(model):
    """``Dataset.from_list`` gives every part the keys of all others, as ``None``."""
    renderer, image = _renderer(model), _image(model)
    parts = [image, _text("What is this?")]
    noisy = [{**image, "text": None}, {**parts[1], "image": None, "image_url": None}]
    for messages in (
        lambda parts: [_user(*parts)],
        lambda parts: [_user(_text("Hi")), _calls("f"), _result("f", 0, *parts)],
    ):
        rendered, expected = (renderer.render(messages(p)) for p in (noisy, parts))
        assert rendered.token_ids == expected.token_ids
        assert [m.offset for m in rendered.media] == [m.offset for m in expected.media]


@pytest.mark.parametrize(
    "model", ["zai-org/GLM-5.3-Flash", "meta-models/Muse-Glimmer-30B"]
)
@pytest.mark.parametrize("prebuilt", [False, True])
def test_other_media_are_refused(model, prebuilt):
    """Also if the prompt exists already, and before anything is sent."""
    renderer = _renderer(model)
    messages = (
        [_user(VIDEO)],
        [_user(AUDIO)],
        [_user(_text("Hi")), _answer(_image(model))],
    )
    for chat in messages:
        request = generate(
            client=None,
            renderer=renderer,
            messages=chat,
            model=model,
            prompt_ids=[1, 2] if prebuilt else None,
        )
        with pytest.raises(NotImplementedError, match="does not support"):
            asyncio.run(request)
    for part in (VIDEO, AUDIO):
        with pytest.raises(NotImplementedError, match="does not support"):
            renderer.bridge_to_next_turn([1], [2], [_user(part)])
    assert renderer.bridge_to_next_turn([1], [2], [_answer(_image(model))]) is None


def test_the_type_of_a_part_decides():
    """``Dataset.from_list`` adds the keys of the other parts, set to ``None``."""
    assert media_kind({"type": "image", "image": "a.png"}) == "image"
    assert media_kind({"type": "image_url", "image_url": {"url": "a"}}) == "image"
    assert media_kind({"image": "a.png"}) == "image"
    assert media_kind({"type": "video_url", "video_url": {"url": "a"}}) == "video"
    for part in (
        {"type": "text", "text": "hi", "image_url": None, "video_url": None},
        {"image": None, "image_url": None, "video_url": None},
    ):
        assert media_kind(part) is None
