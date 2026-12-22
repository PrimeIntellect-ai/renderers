"""Images and audio in every model of ``MULTIMODAL_MODELS``.

A renderer writes one token per image or clip and lists it in ``media``. The
inference engine gets the raw media next to the token ids and puts the right
number of tokens there.
"""

from __future__ import annotations

import asyncio
from functools import cache

import httpx
import pytest

from renderers import MULTIMODAL_MODELS, create_renderer
from renderers.base import (
    MODEL_RENDERER_MAP,
    build_training_sample,
    build_trajectory_step,
    is_multimodal,
)
from renderers.client import generate
from renderers.configs import _config_class_for
from renderers.qwen3_vl import _is_image_part, _is_video_part
from tests.model_assets import load_test_tokenizer, model_revision

pytestmark = [pytest.mark.model, pytest.mark.multimodal]

INKLING = ("thinkingmachines/Inkling", "thinkingmachines/Inkling-Small")
AUDIO = {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}
CASES = [(m, k) for m, kinds in MULTIMODAL_MODELS.items() for k in sorted(kinds)]
IMAGE_MODELS = [m for m, kinds in MULTIMODAL_MODELS.items() if "image" in kinds]


@cache
def _tokenizer(model):
    try:
        model_revision(model)
    except KeyError:
        if model != "nvidia/NVIDIA-Nemotron-3.5-Super-EA-09112026":
            raise
        pytest.skip("this private model is not in the local cache")
    return load_test_tokenizer(model)


def _renderer(model, **config):
    config_class = _config_class_for(MODEL_RENDERER_MAP[model])
    return create_renderer(_tokenizer(model), config_class(**config))


def _image(model, name="a"):
    url = f"https://example.invalid/{name}.png"
    if model.startswith("moonshotai/"):  # its template reads only this key
        return {"type": "image_url", "image_url": url}
    return {"type": "image", "image": url}


def _text(text):
    return {"type": "text", "text": text}


def _user(*content):
    return {"role": "user", "content": list(content)}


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
    rendered = renderer.render(messages, add_generation_prompt=True)
    tokenizer = _tokenizer(model)
    expected = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
        **template_kwargs,
    )
    if model in INKLING:
        # vLLM adds all placeholders after the marker. The template has one.
        pads = ["<|unused_200053|>", "<|unused_200054|>"]
        pads = tokenizer.convert_tokens_to_ids(pads)
        expected = [t for t in expected if t not in pads]
    assert rendered.token_ids == expected

    assert [m.part for m in rendered.media] == _parts(messages)
    offsets = [m.offset for m in rendered.media]
    assert offsets == sorted(set(offsets))
    assert all(rendered.is_content[i] for i in offsets)
    images = [i for i, t in enumerate(expected) if t in renderer.mm_token_type_id_map]
    assert images == [m.offset for m in rendered.media if m.kind == "image"]


@pytest.mark.parametrize("model,kind", CASES)
@pytest.mark.parametrize("case", _chats(None, None))
def test_matches_the_template(model, kind, case):
    media = [AUDIO, AUDIO] if kind == "audio" else [_image(model), _image(model, "b")]
    _assert_matches_template(model, _renderer(model), _chats(*media)[case])


# Inkling's template leaves out such content. vLLM doesn't.
@pytest.mark.parametrize("model", [m for m in IMAGE_MODELS if m not in INKLING])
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
    answer = _tokenizer(model).encode("Yes.", add_special_tokens=False)
    completion = [*answer, renderer.get_stop_token_ids()[0]]
    if _tokenizer(model).decode(prompt.token_ids).rstrip().endswith("<think>"):
        end = _tokenizer(model).encode("</think>", add_special_tokens=False)
        completion = [*end, *completion]
    bridged = renderer.bridge_to_next_turn(
        prompt.token_ids, completion, [_user(media[1], _text("And now?"))]
    )
    if bridged is None:
        assert MODEL_RENDERER_MAP[model] == "nemotron-3.5"
        return
    previous = [*prompt.token_ids, *completion]
    assert bridged.token_ids[: len(previous)] == previous
    [new] = bridged.media
    assert (new.kind, new.part) == (kind, media[1])
    assert new.offset >= len(previous)
    if numbered:
        assert "Picture 2: " in _tokenizer(model).decode(bridged.token_ids)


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


def test_inkling_audio():
    rendered = _renderer(INKLING[0]).render([_user(AUDIO)])
    [media] = rendered.media
    tokens = _tokenizer(INKLING[0]).convert_ids_to_tokens(
        rendered.token_ids[media.offset : media.offset + 3]
    )
    assert tokens == ["<|content_audio_input|>", "<|audio_end|>", "<|end_message|>"]


def test_qwen4_lists_audio_and_video():
    model = "Qwen/Qwen4-35B-A3B"
    parts = [{"type": k, k: "x"} for k in ("audio_url", "image_url", "video_url")]
    rendered = _renderer(model).render([_user(*parts)])
    assert [(m.kind, m.part) for m in rendered.media] == [
        ("audio", parts[0]),
        ("image", parts[1]),
        ("video", parts[2]),
    ]
    ids = [rendered.token_ids[m.offset] for m in rendered.media]
    pads = [f"<|{k}_pad|>" for k in ("audio", "image", "video")]
    assert _tokenizer(model).convert_ids_to_tokens(ids) == pads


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
    text = _tokenizer(model).decode(rendered.token_ids)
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


def test_trajectory_step_lists_images():
    model = "Qwen/Qwen3.5-0.8B"
    messages = [_user(_image(model)), {"role": "assistant", "content": "A page."}]
    renderer = _renderer(model)
    step = build_trajectory_step(renderer, messages[:1], messages[1:])
    assert step["media"] == renderer.render(messages).media != []


def test_training_sample_lists_images():
    model = "Qwen/Qwen3.5-0.8B"
    messages = _tool_chats(_image(model), _image(model, "b"))["result"]
    messages = [*messages, {"role": "assistant", "content": "A page."}]
    renderer = _renderer(model)
    sample = build_training_sample(renderer, messages)
    rendered = renderer.render(messages)
    assert sample.token_ids == rendered.token_ids
    assert sample.media == rendered.media != []


@pytest.mark.parametrize("model", MULTIMODAL_MODELS)
def test_is_multimodal(model):
    assert is_multimodal(_renderer(model))


def test_the_type_of_a_part_decides():
    """``Dataset.from_list`` adds the keys of the other parts, set to ``None``."""
    assert _is_image_part({"type": "image", "image": "a.png"})
    assert _is_image_part({"type": "image_url", "image_url": {"url": "a.png"}})
    assert _is_image_part({"image": "a.png"})
    assert _is_video_part({"type": "video_url", "video_url": {"url": "a.mp4"}})
    for part in (
        {"type": "text", "text": "hi", "image_url": None, "video_url": None},
        {"image": None, "image_url": None, "video_url": None},
    ):
        assert not _is_image_part(part)
        assert not _is_video_part(part)
