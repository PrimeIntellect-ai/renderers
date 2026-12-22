"""``load_tokenizer``: only reviewed code runs, and only from the reviewed commit."""

import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from renderers import base
from renderers.base import TOKENIZER_SOURCE_OVERRIDES, TRUSTED_REVISIONS, load_tokenizer


@pytest.fixture
def from_pretrained():
    with patch("transformers.AutoTokenizer.from_pretrained") as mock:
        yield mock


def test_the_models_that_may_run_their_own_code():
    """A new entry lets that repository run its Python: review it first."""
    assert set(TRUSTED_REVISIONS) == {
        "moonshotai/Kimi-K2-Instruct",
        "moonshotai/Kimi-K2.5",
        "moonshotai/Kimi-K2.6",
        "Qwen/Qwen4-35B-A3B",
        "Qwen/Qwen4-35B-A3B-FP8",
    }
    # A branch or a tag can move to code that nobody has reviewed.
    for revision in TRUSTED_REVISIONS.values():
        assert re.fullmatch("[0-9a-f]{40}", revision)


@pytest.mark.parametrize("model", TRUSTED_REVISIONS)
def test_trusted_models_load_the_reviewed_commit(from_pretrained, model):
    reviewed = TRUSTED_REVISIONS[model]
    with pytest.raises(ValueError, match="reviewed remote-code revision"):
        load_tokenizer(model, revision="a" * 40)
    from_pretrained.assert_not_called()

    for revision in (None, reviewed):
        load_tokenizer(model, revision=revision)
        from_pretrained.assert_called_with(
            model, trust_remote_code=True, revision=reviewed
        )


@pytest.mark.parametrize(
    "model", ["Qwen/Qwen3-0.6B", "moonshotai/Kimi-K3", "org/fine-tune", "/local/path"]
)
def test_other_models_run_no_code(from_pretrained, model):
    load_tokenizer(model)
    from_pretrained.assert_called_with(model, trust_remote_code=False)
    load_tokenizer(model, revision="a" * 40)
    from_pretrained.assert_called_with(
        model, trust_remote_code=False, revision="a" * 40
    )


def test_llama_loads_from_a_mirror(from_pretrained):
    """Meta's repositories are gated. The mirrors have the same tokenizer files."""
    assert TOKENIZER_SOURCE_OVERRIDES == {
        "meta-llama/Llama-3.2-1B-Instruct": "unsloth/Llama-3.2-1B-Instruct",
        "meta-llama/Llama-3.2-3B-Instruct": "unsloth/Llama-3.2-3B-Instruct",
    }
    for model, mirror in TOKENIZER_SOURCE_OVERRIDES.items():
        from_pretrained.return_value = SimpleNamespace(name_or_path=mirror)
        # The renderer is chosen by the name.
        assert load_tokenizer(model).name_or_path == model
        from_pretrained.assert_called_with(mirror, trust_remote_code=False)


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
