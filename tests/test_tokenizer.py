"""Tokenizers load without Transformers, and give the same tokens."""

import random
import subprocess
import sys
from unittest.mock import patch

import huggingface_hub
import pytest
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from renderers import tokenizer as module
from renderers.base import MODEL_RENDERER_MAP, load_tokenizer
from renderers.tokenizer import FastTokenizer
from tests.model_assets import load_test_tokenizer, official_tokenizer
from tests.models import NOT_IN_MODELS

PIECES = [
    *("hello", " world", "'s", " 'LL", "  ", " \n ", "\n\n", "\r\n", "\t", "4567890"),
    *("é", "e\u0301", "中文字", "日本語かな", "한국어", "हिन्दी", "العربية", "ไทย"),
    *("🤷🏽‍♀️", "\u200b", "\u00a0", "\u3000", "\ufeff", "\x00", "ａｂｃ", "½", "Ǆ", "ʰ"),
    *("def f(x):\n    return x", '{"a": 1}', "</", "<|", "\\", "```", "…"),
]


def _texts(special: list[str]):
    rng = random.Random(0)
    pieces = [*PIECES, *rng.sample(special, min(8, len(special)))]
    for _ in range(300):
        yield "".join(rng.choices(pieces, k=rng.randint(1, 15)))
    yield from (f"a {token} b" for token in special)


@pytest.mark.model
@pytest.mark.parametrize("model", sorted(MODEL_RENDERER_MAP.keys() - NOT_IN_MODELS))
def test_same_as_transformers(model):
    ours, official = load_test_tokenizer(model), official_tokenizer(model)
    assert ours.name_or_path == model
    assert ours.chat_template == official.chat_template
    assert ours.eos_token_id == official.eos_token_id
    assert ours.unk_token_id == official.unk_token_id

    special = {token.content: i for i, token in official.added_tokens_decoder.items()}
    vocabulary = special
    if isinstance(ours, FastTokenizer):  # the others spell bytes in their own way
        vocabulary = official.get_vocab()
    assert ours.convert_tokens_to_ids(list(vocabulary)) == list(vocabulary.values())
    assert ours.convert_tokens_to_ids("no such token") == official.unk_token_id

    for text in _texts(list(special)):
        ids = ours.encode(text, add_special_tokens=False)
        assert ids == official.encode(text, add_special_tokens=False), text
        assert ours.decode(ids) == official.decode(ids), text
        plain = ours.encode(text, add_special_tokens=False, split_special_tokens=True)
        if not isinstance(ours, FastTokenizer):
            assert plain == official.encode(text, allow_special_tokens=False), text
            continue
        options = {"add_special_tokens": False, "split_special_tokens": True}
        assert plain == official.encode(text, **options), text
        assert ours.encode(text) == official.encode(text), text
        bare = ours.decode(ids, skip_special_tokens=True)
        assert bare == official.decode(ids, skip_special_tokens=True), text
        options = {"add_special_tokens": False, "return_offsets_mapping": True}
        assert ours(text, **options) == {
            key: official(text, **options)[key]
            for key in ("input_ids", "offset_mapping")
        }


@pytest.mark.model
@pytest.mark.parametrize("model", ["moonshotai/Kimi-K2-Instruct"])
@pytest.mark.parametrize(
    "text",
    [
        "one two " * 60_000,
        "x" * 60_001 + " " + "y" * 24_999 + " " * 51_000 + "z",
        "q" * 24_000 + "<|im_end|>" + "ab1" * 9_000 + "<|im_user|>" + "w\n" * 210_000,
    ],
    ids=["words", "runs", "special tokens"],
)
def test_kimi_cuts_long_texts(model, text):
    ours, official = load_test_tokenizer(model), official_tokenizer(model)
    ids = ours.encode(text, add_special_tokens=False)
    assert ids == official.encode(text, add_special_tokens=False)
    assert ours.decode(ids) == text


@pytest.mark.model
@pytest.mark.parametrize("model", ["Qwen/Qwen3-0.6B", "moonshotai/Kimi-K2.5"])
def test_transformers_is_not_needed(model):
    code = f"""
import sys
sys.modules["transformers"] = None  # an import fails
from tests.model_assets import load_test_tokenizer
from renderers import create_renderer
renderer = create_renderer(load_test_tokenizer({model!r}))
assert renderer.render_ids([{{"role": "user", "content": "Hi"}}])
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_configs_import_no_tokenizer_library():
    code = """
import sys
import renderers.base, renderers.configs
heavy = {"huggingface_hub", "openai", "tiktoken", "tokenizers", "transformers"}
assert not heavy & sys.modules.keys(), heavy & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.fixture
def folder(tmp_path):
    backend = Tokenizer(WordLevel({"a": 0, "[UNK]": 1}, unk_token="[UNK]"))
    backend.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text('{"unk_token": "[UNK]"}')
    return tmp_path


def test_a_local_folder(folder):
    tokenizer = load_tokenizer(str(folder))
    assert tokenizer.name_or_path == str(folder)
    assert (tokenizer.eos_token_id, tokenizer.unk_token_id) == (None, 1)
    assert tokenizer.convert_tokens_to_ids(["a", "b"]) == [0, 1]
    assert tokenizer.chat_template is None
    (folder / "chat_template.jinja").write_text("{{ messages }}")
    assert load_tokenizer(str(folder)).chat_template == "{{ messages }}"


def test_saved_truncation_and_padding_are_off(folder):
    path = str(folder / "tokenizer.json")
    backend = Tokenizer.from_file(path)
    backend.pre_tokenizer = Whitespace()
    backend.enable_truncation(2)
    backend.enable_padding(length=8)
    backend.save(path)
    assert load_tokenizer(str(folder)).encode("a a a a") == [0] * 4


@pytest.mark.parametrize("token_id", [2, 5])
def test_a_token_that_only_the_config_lists(folder, token_id):
    (folder / "tokenizer_config.json").write_text(
        f'{{"added_tokens_decoder": {{"{token_id}": {{"content": "<x>", "special": true}}}}}}'
    )
    if token_id == 2:
        assert load_tokenizer(str(folder)).encode("a<x>") == [0, 2]
    else:
        with pytest.raises(ValueError, match="'<x>' should be token 5"):
            load_tokenizer(str(folder))


def test_an_unknown_kind_of_tokenizer(folder):
    (folder / "tokenizer.json").rename(folder / "tiktoken.model")
    (folder / "tokenizer_config.json").write_text('{"tokenizer_class": "Other"}')
    with pytest.raises(ValueError, match="Other is not one of the known") as error:
        load_tokenizer(str(folder))
    assert error.value.__notes__ == [f"While loading tokenizer {str(folder)!r}."]


def test_llama_loads_from_a_mirror(folder):
    """Meta's repositories are gated."""
    with patch.object(module, "_download", return_value=folder) as download:
        tokenizer = load_tokenizer("meta-llama/Llama-3.2-1B-Instruct", revision="abc")
    download.assert_called_with("unsloth/Llama-3.2-1B-Instruct", "abc")
    # The renderer is chosen by the name.
    assert tokenizer.name_or_path == "meta-llama/Llama-3.2-1B-Instruct"


@pytest.fixture
def hub(folder, monkeypatch):
    """A repository on the Hub. An exception in place of a file is raised."""
    files = dict.fromkeys(["tokenizer_config.json", "tokenizer.json"])

    def download(repo, file, *, revision):
        if error := files.get(file, EntryNotFoundError("404")):
            raise error
        return str(folder / file)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", False)
    return files


def test_a_repository_need_not_have_every_file(hub):
    assert load_tokenizer("org/model").chat_template is None


@pytest.mark.parametrize("file", ["tokenizer.json", "chat_template.jinja"])
def test_a_failed_download_is_not_a_missing_file(hub, folder, file):
    hub[file] = LocalEntryNotFoundError("no connection")
    (folder / file).unlink(missing_ok=True)
    with pytest.raises(LocalEntryNotFoundError, match="no connection"):
        load_tokenizer("org/model")


def test_offline_with_only_some_files_in_the_cache(hub, folder, monkeypatch):
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    hub["chat_template.jinja"] = LocalEntryNotFoundError("offline")
    assert load_tokenizer("org/model").chat_template is None
    hub["tokenizer.json"] = LocalEntryNotFoundError("offline")
    (folder / "tokenizer.json").unlink()
    with pytest.raises(LocalEntryNotFoundError, match="offline"):
        load_tokenizer("org/model")
