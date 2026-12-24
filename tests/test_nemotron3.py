"""Nemotron 3 and 3.5: the options of each variant, and images.

No public checkpoint of Nemotron 3.5 takes images, so a small tokenizer stands in.
"""

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from renderers.base import MODEL_RENDERER_MAP, MULTIMODAL_MODELS
from renderers.configs import (
    Nemotron3RendererConfig,
    Nemotron3UltraRendererConfig,
    Nemotron35RendererConfig,
)
from renderers.nemotron3 import Nemotron35Renderer, _is_super

VISION_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Super-EA-09112026"


@pytest.mark.parametrize(
    ("config", "option"),
    [
        (Nemotron3RendererConfig, "medium_effort"),
        (Nemotron3UltraRendererConfig, "low_effort"),
        (Nemotron35RendererConfig, "low_effort"),
        (Nemotron35RendererConfig, "medium_effort"),
    ],
)
def test_options_of_another_variant_are_refused(config, option):
    with pytest.raises(ValidationError):
        config(**{option: True})


@pytest.mark.parametrize(
    ("name", "template", "expected"),
    [
        ("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16", None, True),
        ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", None, False),
        ("/home/superuser/nano", None, False),
        ("/checkpoints/run-1", "{{ messages }}", False),
        ("/checkpoints/run-1", "{% if low_effort %}", True),
    ],
)
def test_super_is_known_by_its_template_or_name(name, template, expected):
    tokenizer = SimpleNamespace(name_or_path=name, chat_template=template)
    assert _is_super(tokenizer) is expected


class _Tokenizer:
    name_or_path = VISION_MODEL
    unk_token_id = -1
    eos_token_id = 2

    _specials = {
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<|endoftext|>": 3,
        "<think>": 4,
        "</think>": 5,
        "<tool_call>": 6,
        "</tool_call>": 7,
        "<tool_response>": 8,
        "</tool_response>": 9,
        "<img>": 10,
        "</img>": 11,
        "<image>": 18,
    }

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._specials.get(token, self.unk_token_id)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        token_ids: list[int] = []
        index = 0
        specials = sorted(self._specials, key=len, reverse=True)
        while index < len(text):
            special = next(
                (value for value in specials if text.startswith(value, index)), None
            )
            if special is not None:
                token_ids.append(self._specials[special])
                index += len(special)
            else:
                token_ids.append(1000 + ord(text[index]))
                index += 1
        return token_ids

    def decode(self, token_ids: list[int], **_: Any) -> str:
        reverse_specials = {value: key for key, value in self._specials.items()}
        return "".join(
            reverse_specials[token_id]
            if token_id in reverse_specials
            else chr(token_id - 1000)
            for token_id in token_ids
        )


def test_private_super_is_registered_as_image_model():
    assert MODEL_RENDERER_MAP[VISION_MODEL] == "nemotron-3.5"
    assert MULTIMODAL_MODELS[VISION_MODEL] == {"image"}


def _image(name):
    return {"type": "image_url", "image_url": {"url": f"https://example.test/{name}"}}


def test_an_image_is_one_token():
    renderer = Nemotron35Renderer(_Tokenizer())
    rendered = renderer.render([{"role": "user", "content": [_image("a.png")]}])
    assert renderer.mm_token_type_id_map == {18: 1}
    assert rendered.token_ids.count(18) == 1
    [media] = rendered.media
    assert rendered.token_ids[media.offset] == 18
    assert media.part == _image("a.png")


def test_two_images_are_numbered():
    content = [_image("a.png"), {"type": "text", "text": "compare"}, _image("b.png")]
    renderer = Nemotron35Renderer(_Tokenizer())
    rendered = renderer.render([{"role": "user", "content": content}])
    text = _Tokenizer().decode(rendered.token_ids)
    assert "<image 1><image>compare<image 2><image>" in text
    assert [m.part for m in rendered.media] == [content[0], content[2]]


def test_images_need_one_placeholder_each():
    part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    content = [{"type": "text", "text": "<image> and <image>"}, part]
    with pytest.raises(ValueError, match="one <image> placeholder per image"):
        Nemotron35Renderer(_Tokenizer()).render([{"role": "user", "content": content}])


def test_a_new_image_needs_a_full_render():
    renderer = Nemotron35Renderer(_Tokenizer())
    new = [{"role": "user", "content": [_image("a.png")]}]
    assert renderer.bridge_to_next_turn([1], [2], new) is None


def test_text_only_nemotron35_tokenizer_does_not_need_image_token():
    class _TextTokenizer(_Tokenizer):
        _specials = {
            key: value
            for key, value in _Tokenizer._specials.items()
            if key != "<image>"
        }

    renderer = Nemotron35Renderer(_TextTokenizer())

    assert renderer.mm_token_type_id_map == {}
    assert renderer.render_ids([{"role": "user", "content": "Hello"}])
