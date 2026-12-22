"""What the hand-written renderers share: a token stream and a base class."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

from renderers.base import (
    Message,
    MultiModalData,
    PlaceholderRange,
    RenderedTokens,
    Tokenizer,
    ToolSpec,
    _content_mask_or_empty,
    attribute_message_segments,
    attribute_text_segments,
    extract_message_tool_names,
)


class _Tokens:
    def __init__(self, tokenizer: Tokenizer, previous_ids: Sequence[int] = ()) -> None:
        n = len(previous_ids)
        self._tokenizer = tokenizer
        self.token_ids: list[int] = list(previous_ids)
        self.message_indices: list[int] = [-1] * n
        self.sampled_mask: list[bool] = [False] * n
        self.is_content: list[bool] = [False] * n

    def rendered(
        self,
        messages: list[Message],
        *,
        multi_modal_data: MultiModalData | None = None,
    ) -> RenderedTokens:
        return RenderedTokens(
            token_ids=self.token_ids,
            message_indices=self.message_indices,
            sampled_mask=self.sampled_mask,
            is_content=_content_mask_or_empty(self._tokenizer, self.is_content),
            message_roles=[m.get("role") or "" for m in messages],
            message_tool_names=extract_message_tool_names(messages),
            multi_modal_data=multi_modal_data,
        )


class TokenStream(_Tokens):
    """The tokens of a render, with what is known about each one.

    Every method appends. A token belongs to ``msg_idx`` (-1: to no message)
    and is template scaffolding unless marked otherwise: see
    :class:`RenderedTokens` for ``is_sampled`` and ``is_content``.
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        previous_ids: Sequence[int] = (),
        *,
        encode: Callable[[str], list[int]] | None = None,
        overlap_is_content: bool = False,
    ) -> None:
        """Start after ``previous_ids``, the tokens a bridge continues.

        Nothing is known about those: they belong to no message, and count
        neither as sampled nor as content.

        ``encode`` replaces plain encoding without special tokens.
        ``overlap_is_content`` is the default for :meth:`segments`.
        """
        super().__init__(tokenizer, previous_ids)
        self._encode = encode or partial(tokenizer.encode, add_special_tokens=False)
        self._overlap_is_content = overlap_is_content

    def ids(
        self,
        ids: list[int],
        msg_idx: int = -1,
        *,
        is_sampled: bool = False,
        is_content: bool = False,
    ) -> None:
        self.token_ids.extend(ids)
        self.message_indices.extend([msg_idx] * len(ids))
        self.sampled_mask.extend([is_sampled] * len(ids))
        self.is_content.extend([is_content] * len(ids))

    def special(
        self,
        token_id: int,
        msg_idx: int = -1,
        *,
        is_sampled: bool = False,
        is_content: bool = False,
    ) -> None:
        self.token_ids.append(token_id)
        self.message_indices.append(msg_idx)
        self.sampled_mask.append(is_sampled)
        self.is_content.append(is_content)

    def text(
        self,
        text: str,
        msg_idx: int = -1,
        *,
        is_sampled: bool = False,
        is_content: bool = False,
    ) -> None:
        if text:
            ids = self._encode(text)
            self.ids(ids, msg_idx, is_sampled=is_sampled, is_content=is_content)

    def segments(
        self,
        segments: list[tuple[str, bool]],
        msg_idx: int = -1,
        *,
        is_sampled: bool = False,
        overlap_is_content: bool | None = None,
    ) -> None:
        """Add ``(text, is_content)`` pieces, tokenized in one pass.

        A template joins its own text with the message before tokenizing, so
        tokens can span the two. Encoding the pieces one by one would differ.
        ``overlap_is_content`` makes such a token content.
        """
        if overlap_is_content is None:
            overlap_is_content = self._overlap_is_content
        for token_id, is_content in attribute_text_segments(
            self._tokenizer, segments, overlap_is_content=overlap_is_content
        ):
            self.special(
                token_id, msg_idx, is_sampled=is_sampled, is_content=is_content
            )

    def message_segments(
        self,
        segments: list[tuple[str, bool, int]],
        *,
        overlap_is_content: bool = False,
    ) -> None:
        """Like :meth:`segments`, for ``(text, is_content, msg_idx)`` pieces."""
        for token_id, is_content, msg_idx in attribute_message_segments(
            self._tokenizer, segments, overlap_is_content=overlap_is_content
        ):
            self.special(token_id, msg_idx, is_content=is_content)


class BufferedTokenStream(_Tokens):
    """A token stream that joins consecutive text before tokenizing it.

    Templates concatenate text and tokenize at the end, so tokens can span two
    pieces. Text is therefore held back until a special token, another message
    or another ``is_sampled`` value follows. A change of ``is_content`` alone
    doesn't split it.
    """

    def __init__(self, tokenizer: Tokenizer) -> None:
        super().__init__(tokenizer)
        self._segments: list[tuple[str, bool]] = []
        self._segments_sampled = False
        self._msg_idx = -1

    def set_msg_idx(self, msg_idx: int) -> None:
        self.finalize()
        self._msg_idx = msg_idx

    def text(
        self, text: str, *, is_sampled: bool = False, is_content: bool = False
    ) -> None:
        if not text:
            return
        if self._segments_sampled != is_sampled:
            self.finalize()
            self._segments_sampled = is_sampled
        self._segments.append((text, is_content))

    def special(
        self, token_id: int, *, is_sampled: bool = False, is_content: bool = False
    ) -> None:
        self.finalize()
        self._append(token_id, is_sampled, is_content)

    def cursor(self) -> int:
        """The position of the next token, for example of a placeholder."""
        self.finalize()
        return len(self.token_ids)

    def finalize(self) -> None:
        """Tokenize the text held back so far."""
        segments, self._segments = self._segments, []
        for token_id, is_content in attribute_text_segments(self._tokenizer, segments):
            self._append(token_id, self._segments_sampled, is_content)

    def _append(self, token_id: int, is_sampled: bool, is_content: bool) -> None:
        self.token_ids.append(token_id)
        self.message_indices.append(self._msg_idx)
        self.sampled_mask.append(is_sampled)
        self.is_content.append(is_content)


def merge_mm_data(
    previous: MultiModalData | None,
    hashes: dict[str, list[str]],
    placeholders: dict[str, list[PlaceholderRange]],
    items: dict[str, list[dict[str, Any]]],
) -> MultiModalData | None:
    """Media of earlier turns plus the new turn's, or ``None`` without any.

    Copies the lists, so ``previous`` stays as it is.
    """
    merged_hashes = (
        {key: list(value) for key, value in previous.mm_hashes.items()}
        if previous
        else {}
    )
    merged_placeholders = (
        {key: list(value) for key, value in previous.mm_placeholders.items()}
        if previous
        else {}
    )
    merged_items = (
        {key: list(value) for key, value in previous.mm_items.items()}
        if previous
        else {}
    )
    for key, value in hashes.items():
        merged_hashes.setdefault(key, []).extend(value)
    for key, value in placeholders.items():
        merged_placeholders.setdefault(key, []).extend(value)
    for key, value in items.items():
        merged_items.setdefault(key, []).extend(value)
    if not (merged_hashes or merged_placeholders or merged_items):
        return None
    return MultiModalData(
        mm_hashes=merged_hashes,
        mm_placeholders=merged_placeholders,
        mm_items=merged_items,
    )


class TokenRenderer:
    """Base class of the hand-written renderers."""

    _tokenizer: Tokenizer

    def render(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> RenderedTokens:
        raise NotImplementedError

    def render_ids(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> list[int]:
        return self.render(
            messages, tools=tools, add_generation_prompt=add_generation_prompt
        ).token_ids

    def _token_id(self, token: str) -> int:
        token_id = self._try_token_id(token)
        assert token_id is not None, (
            f"Special token {token!r} not found in tokenizer vocabulary"
        )
        return token_id

    def _try_token_id(self, token: str) -> int | None:
        token_id = self._tokenizer.convert_tokens_to_ids(token)
        if not isinstance(token_id, int) or token_id == self._tokenizer.unk_token_id:
            return None
        return token_id

    def _encode(self, text: str) -> list[int]:
        if not text:
            return []
        return self._tokenizer.encode(text, add_special_tokens=False)
