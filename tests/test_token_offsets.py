"""Token positions found by decoding, for tokenizers that don't report any."""

import random

import pytest

from renderers import base, create_renderer
from renderers.base import _infer_offsets_from_decode, encode_with_offsets
from tests.model_assets import load_test_tokenizer

PIECES = [
    *("hello ", "world", "\n\n", "  ", "\t", "\r\n", "x = 1;\n", "1234", "</think>"),
    *("é", "e\u0301", "ﬁ", "\u00a0", "世界", "कि", "ا", "\ufffd"),
    *("😀", " 😀", "🤷🏽‍♀️", "𓀀"),
]


def _texts(n: int = 300):
    rng = random.Random(0)
    for _ in range(n):
        yield "".join(rng.choices(PIECES, k=rng.randint(1, 25)))


@pytest.mark.model
@pytest.mark.parametrize(
    "model",
    [
        "deepseek-ai/DeepSeek-V3",
        "google/gemma-4-E2B-it",
        "meta-llama/Llama-3.2-1B-Instruct",
        "openai/gpt-oss-20b",
        "thinkingmachines/Inkling",
        "zai-org/GLM-5",
    ],
)
def test_decoding_finds_the_native_offsets(model):
    tokenizer = load_test_tokenizer(model)
    for text in _texts():
        ids, offsets = encode_with_offsets(tokenizer, text)
        assert _infer_offsets_from_decode(tokenizer, ids, text) == offsets, text


# None of these tokenizers reports offsets.
@pytest.mark.model
@pytest.mark.parametrize(
    "model",
    ["moonshotai/Kimi-K2-Instruct", "moonshotai/Kimi-K2.5", "Qwen/Qwen4-35B-A3B"],
)
@pytest.mark.parametrize(
    "body", ["20 degrees", '{"a": "😀 世界"}', "line\n" * 3 + "end"]
)
def test_only_the_body_of_a_tool_result_is_content(model, body):
    tokenizer = load_test_tokenizer(model)
    call = {
        "id": "functions.f:0",
        "type": "function",
        "function": {"name": "f", "arguments": "{}"},
    }
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "functions.f:0", "name": "f", "content": body},
    ]
    rendered = create_renderer(tokenizer).render(messages)
    content = [
        token_id
        for token_id, idx, is_content in zip(
            rendered.token_ids,
            rendered.message_indices,
            rendered.is_content,
            strict=True,
        )
        if idx == 2 and is_content
    ]
    assert tokenizer.decode(content) == body


def test_a_tokenizer_that_does_not_tell_where_a_token_starts():
    class Tokenizer:
        name_or_path = "org/model"

        def encode(self, text, *, add_special_tokens=False):
            assert add_special_tokens is False
            return [len(text)]

        def decode(self, token_ids, **kwargs):
            return "?" * len(token_ids)

        def __call__(self, *args, **kwargs):
            raise NotImplementedError

    assert base._get_offset_tokenizer(Tokenizer()) is None
    segments = [("user\n", False), ("hello", True)]
    attributed = base.attribute_text_segments(Tokenizer(), segments)
    assert attributed == [(10, False)]
    assert attributed.has_content_attribution is False
