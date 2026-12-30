"""What the hand-written renderers share: a token stream and a base class."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any, Literal

from renderers.base import (
    MediaPlaceholder,
    Message,
    RenderedTokens,
    Tokenizer,
    ToolSpec,
    attribute_message_segments,
    attribute_text_segments,
    extract_message_tool_names,
    message_reasoning,
    reject_assistant_in_extension,
)
from renderers.media import media_kind


class _Tokens:
    def __init__(self, tokenizer: Tokenizer, previous_ids: Sequence[int] = ()) -> None:
        """Start after ``previous_ids``, the tokens a bridge continues.

        Nothing is known about those: they belong to no message, and count
        neither as sampled nor as content.
        """
        n = len(previous_ids)
        self._tokenizer = tokenizer
        self.token_ids: list[int] = list(previous_ids)
        self.message_indices: list[int] = [-1] * n
        self.sampled_mask: list[bool] = [False] * n
        self.is_content: list[bool] = [False] * n
        self._content_known = True
        self._media: list[MediaPlaceholder] = []

    def add_media(self, kind: str, part: Mapping[str, Any]) -> None:
        """Record an image, audio clip or video. The last token stands for it."""
        self._media.append(MediaPlaceholder(kind, len(self.token_ids) - 1, part))

    def rendered(self, messages: list[Message]) -> RenderedTokens:
        return RenderedTokens(
            token_ids=self.token_ids,
            message_indices=self.message_indices,
            sampled_mask=self.sampled_mask,
            is_content=self.is_content if self._content_known else [],
            message_roles=[m.get("role") or "" for m in messages],
            message_tool_names=extract_message_tool_names(messages),
            media=self._media,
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
        """``encode`` replaces plain encoding without special tokens.
        ``overlap_is_content`` is the default for :meth:`segments`.
        """
        super().__init__(tokenizer, previous_ids)
        self._encode = encode or partial(tokenizer.encode, add_special_tokens=False)
        self._overlap_is_content = overlap_is_content
        self._short_texts: dict[str, list[int]] = {}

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
            ids = self._short_texts.get(text)
            if ids is None:
                ids = self._encode(text)
                if len(text) <= 32:  # role headers and such repeat for every message
                    self._short_texts[text] = ids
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
        tokens = attribute_text_segments(
            self._tokenizer, segments, overlap_is_content=overlap_is_content
        )
        self._content_known &= tokens.has_content_attribution
        for token_id, is_content in tokens:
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
        tokens, known = attribute_message_segments(
            self._tokenizer, segments, overlap_is_content=overlap_is_content
        )
        self._content_known &= known
        for token_id, is_content, msg_idx in tokens:
            self.special(token_id, msg_idx, is_content=is_content)


class BufferedTokenStream(_Tokens):
    """A token stream that joins consecutive text before tokenizing it.

    Templates concatenate text and tokenize at the end, so tokens can span two
    pieces. Text is therefore held back until a special token, another message
    or another ``is_sampled`` value follows. A change of ``is_content`` alone
    doesn't split it.
    """

    def __init__(self, tokenizer: Tokenizer, previous_ids: Sequence[int] = ()) -> None:
        super().__init__(tokenizer, previous_ids)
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
        """The number of tokens so far."""
        self.finalize()
        return len(self.token_ids)

    def finalize(self) -> None:
        """Tokenize the text held back so far."""
        segments, self._segments = self._segments, []
        tokens = attribute_text_segments(self._tokenizer, segments)
        self._content_known &= tokens.has_content_attribution
        for token_id, is_content in tokens:
            self._append(token_id, self._segments_sampled, is_content)

    def _append(self, token_id: int, is_sampled: bool, is_content: bool) -> None:
        self.token_ids.append(token_id)
        self.message_indices.append(self._msg_idx)
        self.sampled_mask.append(is_sampled)
        self.is_content.append(is_content)


# The parts that vLLM reads as text, and the key of their text.
_TEXT_KEYS = {
    "text": "text",
    "input_text": "text",
    "output_text": "text",
    "refusal": "refusal",
}


def _with_tool_names(
    results: list[Message], names: list[str | None], ids: Sequence[str] | None
) -> list[Message] | None:
    """Add the name of the tool to each result, or decline with ``None``.

    ``names`` and ``ids`` are those of the calls. Without ids, the name is only
    known if all calls are to the same tool.
    """
    by_id = dict(zip(ids, names)) if ids and len(ids) == len(names) else {}
    only = names[0] if len(set(names)) == 1 else None
    named = []
    for message in results:
        if message.get("role") == "tool" and not message.get("name"):
            id_ = message.get("tool_call_id")
            name = by_id.get(id_) if id_ and ids is not None else only
            # Formats differ on whether an empty name counts as one.
            if not name or message.get("name") is not None:
                return None
            message = {**message, "name": name}
        named.append(message)
    return named


class TokenRenderer:
    """Base class of the hand-written renderers.

    A renderer implements ``_render_messages`` and ``_bridge``. Both get at least
    one message, and ``_bridge`` gets none of the assistant's.
    """

    # vLLM's name for what the model's chat template reads: ``"string"``, or
    # ``"openai"`` for lists of parts, too. ``None`` if the model has no template
    # and its own encoder reads the messages as they are.
    content_format: Literal["string", "openai"] | None = "openai"

    # The media that messages can have (``"image"``, ``"video"`` and ``"audio"``), and
    # whose messages.
    media_kinds: tuple[str, ...] = ()
    media_roles: tuple[str, ...] = ("user", "tool")

    # Whether a ``thinking`` part goes into the text, in think tags, because the
    # template doesn't read ``reasoning_content``.
    writes_thinking_as_text = False

    # Whether the bridge needs the ids of the previous calls, because the template
    # sorts the results like the calls, or because it writes the name of the tool.
    supports_previous_tool_call_ids = False

    # Whether a tool result has the name of the tool. Clients often leave it out.
    names_tool_results = False

    _tokenizer: Tokenizer
    # ``bridge_to_next_turn`` without ``previous_tool_call_ids`` if unsupported.
    _bridge: Callable[..., RenderedTokens | None]

    def render(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> RenderedTokens:
        if not messages:
            raise ValueError("No messages provided.")
        return self._render_messages(
            self._as_vllm_does(messages),
            tools=tools,
            add_generation_prompt=add_generation_prompt,
        )

    def _as_vllm_does(self, messages: list[Message]) -> list[Message]:
        """The messages as vLLM passes them to a chat template.

        Null content is empty. Several text parts are joined with newlines in a tool
        result, and in every message if the template doesn't know parts
        (``"string"``). In that case vLLM drops empty parts first.

        So content is a string, or a list of ``{"type": "text", "text": ...}`` and
        media that the model can read. Everything else is an error.
        """
        if self.content_format is None:
            return messages
        changed = []
        for message in messages:
            content = message.get("content")
            message = message.copy()
            if content is None:
                message["content"] = ""
            elif isinstance(content, list):
                self._set_parts(message, content)
            elif not isinstance(content, str) and message.get("role") != "tool":
                raise ValueError(f"Unexpected content: {content!r}")
            changed.append(message)
        return changed

    def _set_parts(self, message: Message, content: list[Any]) -> None:
        role = message.get("role")
        parts, thinking = self._read_parts(role, content)
        if thinking and message_reasoning(message) is None:
            message["reasoning_content"] = thinking
        texts = [part["text"] for part in parts if part.get("type") == "text"]
        if self.content_format == "string":
            texts = [text for text in texts if text]
        elif role != "tool" or len(texts) < len(parts):
            message["content"] = parts
            return
        message["content"] = "\n".join(texts)

    def _read_parts(
        self, role: str | None, content: list[Any]
    ) -> tuple[list[Any], str]:
        """The text parts and media of a message, and its reasoning."""
        parts: list[Any] = []
        thinking = ""
        before = ""  # think tags that go before the next text
        for part in content:
            if isinstance(part, str):
                part = {"type": "text", "text": part}
            if not isinstance(part, Mapping):
                raise ValueError(f"Unexpected content part: {part!r}")
            kind = part.get("type") or "text"
            if (media := media_kind(part)) is not None:
                if media not in self.media_kinds or role not in self.media_roles:
                    raise NotImplementedError(
                        f"{type(self).__name__} does not support {media} parts"
                        f" in {role} messages"
                    )
                parts.append(part)
            elif kind == "thinking" and role == "assistant":
                if self.writes_thinking_as_text:
                    before += f"<think>{part.get('thinking') or ''}</think>"
                else:
                    thinking += part.get("thinking") or ""
            elif (key := _TEXT_KEYS.get(kind)) in part:
                if part[key] is not None:
                    parts.append({"type": "text", "text": before + part[key]})
                    before = ""
            else:
                raise ValueError(f"Unexpected content part: {part!r}")
        if before:
            parts.append({"type": "text", "text": before})
        return parts, thinking

    def _render_messages(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> RenderedTokens:
        raise NotImplementedError

    def bridge_to_next_turn(
        self,
        previous_prompt_ids: list[int],
        previous_completion_ids: list[int],
        new_messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        previous_tool_call_ids: Sequence[str] | None = None,
    ) -> RenderedTokens | None:
        """Add messages to the tokens of the previous turn, or decline with ``None``."""
        if (
            not previous_prompt_ids
            or not new_messages
            or reject_assistant_in_extension(new_messages)
        ):
            return None
        kwargs: dict[str, Any] = {"tools": tools}
        if self.names_tool_results:
            if any(m.get("role") == "tool" and not m.get("name") for m in new_messages):
                previous = self.parse_response(
                    previous_completion_ids, tools=tools, prompt_ids=previous_prompt_ids
                )
                names = [call.name for call in previous.tool_calls]
                named = _with_tool_names(new_messages, names, previous_tool_call_ids)
                if named is None:
                    return None
                new_messages = named
        elif self.supports_previous_tool_call_ids:
            kwargs["previous_tool_call_ids"] = previous_tool_call_ids
        return self._bridge(
            previous_prompt_ids,
            previous_completion_ids,
            self._as_vllm_does(new_messages),
            **kwargs,
        )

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

    def get_stop_token_ids(self) -> list[int]:
        """Token ids that close a turn for this checkpoint."""
        raise NotImplementedError

    def _close_open_reasoning_turn(
        self,
        is_open: bool,
        completion_ids: list[int],
        close_ids: Sequence[int] = (),
    ) -> tuple[list[int], bool]:
        """Resolve a prior turn whose reasoning region is still open.

        Returns ``(completion_ids, stopped_in_reasoning)``. A region left open
        by a sampled stop token is not damage: the sampler already closed the
        turn, so the sampled tokens *are* the turn and come back verbatim. The
        caller must then not decline: the documented fallback re-renders the
        parsed assistant message, which renders empty content and drops the
        reasoning that was still inside the region, so every later turn stops
        being an extension of what was sampled. A turn truncated mid-reasoning
        (no stop token) gets ``close_ids`` appended, as before.
        """
        if not is_open:
            return completion_ids, False
        if any(token in self.get_stop_token_ids() for token in completion_ids):
            return completion_ids, True
        return [*completion_ids, *close_ids], False

    def _encode(self, text: str) -> list[int]:
        if not text:
            return []
        return self._tokenizer.encode(text, add_special_tokens=False)
