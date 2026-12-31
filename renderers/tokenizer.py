"""The tokenizers of the supported models, loaded without Transformers.

Most checkpoints have a ``tokenizer.json``, which ``tokenizers`` reads. Kimi and Qwen4
have a ``tiktoken`` vocabulary, and Python code that says how to split a text before
the merges. The patterns of that code are copied here, so no downloaded code runs.

The libraries are imported when a tokenizer loads, because configs don't need them.
"""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Iterator, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any


# Meta's repositories are gated. The mirrors have the same tokenizer files.
TOKENIZER_SOURCE_OVERRIDES: dict[str, str] = {
    "meta-llama/Llama-3.2-1B-Instruct": "unsloth/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct": "unsloth/Llama-3.2-3B-Instruct",
}


class LoadedTokenizer:
    """What the two kinds of tokenizers have in common."""

    def __init__(self, name_or_path: str, folder: Path, config: dict[str, Any]):
        self.name_or_path = name_or_path
        template = folder / "chat_template.jinja"
        self.chat_template: Any = (
            template.read_text(encoding="utf-8")
            if template.exists()
            else config.get("chat_template")
        )
        self._load(folder, config)
        self.eos_token_id = self._id_of(config.get("eos_token"))
        self.unk_token_id = self._id_of(config.get("unk_token"))

    def _load(self, folder: Path, config: dict[str, Any]) -> None:
        raise NotImplementedError

    def _token_id(self, token: str) -> int | None:
        raise NotImplementedError

    def _id_of(self, token: str | dict[str, Any] | None) -> int | None:
        if isinstance(token, dict):
            token = token["content"]
        return None if token is None else self._token_id(token)

    def convert_tokens_to_ids(self, tokens: str | Sequence[str]) -> Any:
        """The id of a token, or a list of ids. Unknown tokens get ``unk_token_id``."""
        if not isinstance(tokens, str):
            return [self.convert_tokens_to_ids(token) for token in tokens]
        token_id = self._token_id(tokens)
        return self.unk_token_id if token_id is None else token_id


class FastTokenizer(LoadedTokenizer):
    """A ``tokenizer.json``."""

    def _load(self, folder: Path, config: dict[str, Any]) -> None:
        from tokenizers import AddedToken, Tokenizer

        self._backend = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._backend.no_truncation()
        self._backend.no_padding()
        # Qwen3.5 lists its audio tokens only in the config.
        added = config.get("added_tokens_decoder", {})
        for token_id, token in sorted((int(i), token) for i, token in added.items()):
            if self._token_id(token["content"]) is None:
                self._backend.add_tokens([AddedToken(**token)])
                if self._token_id(token["content"]) != token_id:
                    raise ValueError(
                        f"{token['content']!r} should be token {token_id}, but"
                        " tokenizer.json has no room for it there"
                    )

    def _token_id(self, token: str) -> int | None:
        return self._backend.token_to_id(token)

    def _encode(self, text: str, add_special_tokens: bool, split: bool) -> Any:
        if self._backend.encode_special_tokens != split:
            self._backend.encode_special_tokens = split
        return self._backend.encode(text, add_special_tokens=add_special_tokens)

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        split_special_tokens: bool = False,
    ) -> list[int]:
        """The tokens of a text. With ``split_special_tokens``, a special token in it
        is ordinary text."""
        return self._encode(text, add_special_tokens, split_special_tokens).ids

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        encoding = self._encode(text, add_special_tokens, False)
        result = {"input_ids": encoding.ids}
        if return_offsets_mapping:
            result["offset_mapping"] = encoding.offsets
        return result

    def decode(
        self, token_ids: int | Sequence[int], *, skip_special_tokens: bool = False
    ) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        return self._backend.decode(ids, skip_special_tokens=skip_special_tokens)


class TiktokenTokenizer(LoadedTokenizer):
    """A ``tiktoken.model``, of a model whose pattern we know."""

    vocabulary: int
    """How many tokens the file has. The special tokens come after them."""
    special: int
    pattern: str

    def _load(self, folder: Path, config: dict[str, Any]) -> None:
        import tiktoken

        # Not with tiktoken's own function, which keeps a copy in /tmp.
        lines = (folder / "tiktoken.model").read_bytes().splitlines()
        ranks = {
            base64.b64decode(token): int(rank)
            for token, rank in (line.split() for line in lines if line)
        }
        if len(ranks) != self.vocabulary:
            raise ValueError(
                f"tiktoken.model has {len(ranks)} tokens instead of {self.vocabulary}"
            )
        added = {int(i): token for i, token in config["added_tokens_decoder"].items()}
        self._skipped = frozenset(i for i, token in added.items() if token["special"])
        self._special = {
            added[i]["content"] if i in added else f"<|reserved_token_{i}|>": i
            for i in range(self.vocabulary, self.vocabulary + self.special)
        }
        self._backend = tiktoken.Encoding(
            self.name_or_path,
            pat_str=self.pattern,
            mergeable_ranks=ranks,
            special_tokens=self._special,
        )

    def _token_id(self, token: str) -> int | None:
        try:
            return self._backend.encode_single_token(token)
        except KeyError:
            return None

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,  # these models add none
        split_special_tokens: bool = False,
    ) -> list[int]:
        """The tokens of a text. With ``split_special_tokens``, a special token in it
        is ordinary text."""
        if split_special_tokens:
            return self._backend.encode(text, disallowed_special=())
        return self._backend.encode(text, allowed_special="all")

    def decode(
        self, token_ids: int | Sequence[int], *, skip_special_tokens: bool = False
    ) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        if skip_special_tokens:
            ids = [i for i in ids if i not in self._skipped]
        return self._backend.decode(ids)


class Qwen4Tokenizer(TiktokenTokenizer):
    vocabulary = 248_044
    special = 276
    pattern = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )


class KimiTokenizer(TiktokenTokenizer):
    vocabulary = 163_584
    special = 256
    pattern = "|".join(
        [
            r"[\p{Han}]+",
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*"
            r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+"
            r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
            r"\p{N}{1,3}",
            r" ?[^\s\p{L}\p{N}]+[\r\n]*",
            r"\s*[\r\n]+",
            r"\s+(?!\S)",
            r"\s+",
        ]
    )
    longest_text = 400_000
    longest_run = 25_000

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        split_special_tokens: bool = False,
    ) -> list[int]:
        encode = super().encode
        if len(text) <= self.longest_run:
            return encode(text, split_special_tokens=split_special_tokens)
        pieces = [text]
        if not split_special_tokens:
            special = "|".join(map(re.escape, self._special))
            pieces = re.split(f"({special})", text)
        return [
            token
            for piece in pieces
            for part in self._parts(piece)
            for token in encode(part, split_special_tokens=split_special_tokens)
        ]

    def _parts(self, text: str) -> Iterator[str]:
        """Kimi's code cuts a long text, and long runs with or without whitespace."""
        for start in range(0, len(text), self.longest_text):
            part = text[start : start + self.longest_text]
            cuts = [
                at
                for run in re.finditer(r"\s+|\S+", part)
                for at in range(
                    run.start() + self.longest_run, run.end(), self.longest_run
                )
            ]
            for begin, end in pairwise([0, *cuts, len(part)]):
                yield part[begin:end]


# The names of the classes in the code of the checkpoints.
_TIKTOKEN = {"TikTokenTokenizer": KimiTokenizer, "Qwen4Tokenizer": Qwen4Tokenizer}


def _download(repo: str, revision: str | None) -> Path:
    """The folder with the files of a repository, which stay in the cache."""
    from huggingface_hub import (
        _CACHED_NO_EXIST,
        constants,
        hf_hub_download,
        try_to_load_from_cache,
    )
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    path = Path(hf_hub_download(repo, "tokenizer_config.json", revision=revision))
    folder, commit = path.parent, path.parent.name
    unknown = None
    for file in ("tokenizer.json", "tiktoken.model", "chat_template.jinja"):
        if try_to_load_from_cache(repo, file, revision=commit) is _CACHED_NO_EXIST:
            continue
        try:
            hf_hub_download(repo, file, revision=commit)
        except LocalEntryNotFoundError as error:
            unknown = error  # the Hub didn't answer
        except EntryNotFoundError:
            pass  # no repository has them all
    # Offline, a file that isn't in the cache counts as missing, unless we need it.
    loads = (folder / "tokenizer.json").exists() or (folder / "tiktoken.model").exists()
    if unknown is not None and not (constants.HF_HUB_OFFLINE and loads):
        raise unknown
    return folder


def load_tokenizer(
    model_name_or_path: str, *, revision: str | None = None
) -> FastTokenizer | TiktokenTokenizer:
    """The tokenizer of a model on the Hugging Face Hub or in a local folder.

    ``revision`` is a commit, branch or tag. No code of the checkpoint runs. A model
    with another kind of tokenizer needs a tokenizer object of your own, see
    :class:`renderers.base.Tokenizer`.
    """
    try:
        folder = Path(model_name_or_path)
        if not folder.is_dir():
            repo = TOKENIZER_SOURCE_OVERRIDES.get(
                model_name_or_path, model_name_or_path
            )
            folder = _download(repo, revision)
        path = folder / "tokenizer_config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        if (folder / "tokenizer.json").exists():
            return FastTokenizer(model_name_or_path, folder, config)
        kind = config.get("tokenizer_class")
        if (folder / "tiktoken.model").exists() and kind in _TIKTOKEN:
            return _TIKTOKEN[kind](model_name_or_path, folder, config)
        raise ValueError(
            f"No tokenizer.json, and {kind} is not one of the known tiktoken"
            f" tokenizers ({', '.join(_TIKTOKEN)}). Pass a tokenizer object of your own"
            " to create_renderer instead."
        )
    except Exception as exc:
        exc.add_note(f"While loading tokenizer {model_name_or_path!r}.")
        raise
