"""How both Inkling generations turn messages into tokens.

A conversation is a flat run of blocks::

    <|message_{role}|>[name]<|content_{kind}|>body<|end_message|>

A message has a block for its reasoning, one per content part, and one per tool
call; an assistant turn then ends with ``<|content_model_end_sampling|>``. A
tool declaration comes first. A ``Thinking effort level: N`` system block
precedes the first message that is not a system message.

Every structural piece is a special token, so each body is encoded on its own,
and delimiters spelled out in a body stay ordinary text.

The reference is Thinking Machines' ``tml-renderers``, not the Jinja templates:
those drop messages without content, and disagree about empty text and names.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from renderers.base import (
    Message,
    Tokenizer,
    ToolSpec,
    extract_message_tool_names,
    load_json,
    message_reasoning,
)
from renderers.stream import TokenRenderer, TokenStream

# A part without a type is text, as in the Jinja templates.
_PART_KINDS = {
    None: "text",
    "text": "text",
    "input_text": "text",
    "thinking": "thinking",
    "image": "image",
    "input_image": "image",
    "image_url": "image",
    "audio": "audio",
    "input_audio": "audio",
    "audio_url": "audio",
    "video": "video",
    "input_video": "video",
    "video_url": "video",
}


class InklingMessageRenderer(TokenRenderer):
    """Renders messages; subclasses add media, bridging and parsing."""

    content_format = None
    supports_previous_tool_call_ids = True
    names_tool_results = True

    is_prefix_stable = True

    # Whether the generation prompt holds the first token of the assistant's turn.
    _prompt_opens_turn: bool

    def __init__(self, tokenizer: Tokenizer, effort: float):
        self._tokenizer = tokenizer
        self._effort = "0" if effort == 0.0 else str(effort)
        self._roles = {
            "user": self._token_id("<|message_user|>"),
            "assistant": self._token_id("<|message_model|>"),
            "system": self._token_id("<|message_system|>"),
            "tool": self._token_id("<|message_tool|>"),
        }
        self._text = self._token_id("<|content_text|>")
        self._thinking = self._token_id("<|content_thinking|>")
        self._xml = self._token_id("<|content_xml|>")
        self._tool_json = self._token_id("<|content_invoke_tool_json|>")
        self._tool_text = self._token_id("<|content_invoke_tool_text|>")
        self._end_message = self._token_id("<|end_message|>")
        self._end_sampling = self._token_id("<|content_model_end_sampling|>")
        self._text_kinds = {
            "text": self._text,
            "thinking": self._thinking,
            "tool_json": self._tool_json,
            "tool_declaration": self._xml,
        }

    def _encode(self, text: str) -> list[int]:
        if not text:
            return []
        return self._tokenizer.encode(
            text, add_special_tokens=False, split_special_tokens=True
        )

    def _add_conversation(
        self, out: TokenStream, messages: list[Message], tools: list[ToolSpec] | None
    ) -> None:
        if not messages:
            raise ValueError("No messages provided.")
        if tools:
            declaration = _tool_declaration(tools)
            self._add_block(
                out, "system", "tool_declare", "tool_declaration", declaration
            )
        preamble = next(
            (i for i, m in enumerate(messages) if m["role"] != "system"), len(messages)
        )
        names = extract_message_tool_names(messages)
        for index, message in enumerate([*messages, None]):
            if index == preamble:
                effort = f"Thinking effort level: {self._effort}"
                self._add_block(out, "system", "", "text", effort)
            if message is not None:
                self._add_message(out, message, index, names[index])

    def _add_message(
        self, out: TokenStream, message: Message, index: int, tool_name: str | None
    ) -> None:
        role = message["role"]
        if role not in self._roles:
            raise ValueError(f"Unknown message role: {role!r}")
        sampled = role == "assistant"
        start = len(out.token_ids)
        for name, kind, body in _message_blocks(message, tool_name):
            self._add_block(out, role, name, kind, body, index, sampled=sampled)
        if sampled:
            out.special(self._end_sampling, index, is_sampled=True, is_content=True)
            if self._prompt_opens_turn:
                out.sampled_mask[start] = out.is_content[start] = False

    def _add_block(
        self,
        out: TokenStream,
        role: str,
        name: str,
        kind: str,
        body: Any,
        index: int = -1,
        *,
        sampled: bool = False,
    ) -> None:
        # The model samples its turn whole, so there the markers are content, too.
        out.special(self._roles[role], index, is_sampled=sampled, is_content=sampled)
        out.text(name, index, is_sampled=sampled, is_content=sampled)
        if kind in self._text_kinds:
            out.special(
                self._text_kinds[kind], index, is_sampled=sampled, is_content=sampled
            )
            out.text(body, index, is_sampled=sampled, is_content=index >= 0)
        else:
            self._add_media(out, kind, body, index, sampled=sampled)
        out.special(self._end_message, index, is_sampled=sampled, is_content=sampled)

    def _add_media(
        self, out: TokenStream, kind: str, part: Any, index: int, *, sampled: bool
    ) -> None:
        raise ValueError(
            f"{type(self).__name__} is text-only and does not support {kind} content"
        )


def _message_blocks(
    message: Message, tool_name: str | None
) -> list[tuple[str, str, Any]]:
    """The blocks of a message, as (author name, kind, body)."""
    assistant = message["role"] == "assistant"
    name = message.get("name") if message["role"] in ("assistant", "tool") else ""
    if name is None:
        name = tool_name or ""
    calls = (
        [_tool_call(c) for c in message.get("tool_calls") or []] if assistant else []
    )
    reasoning = message_reasoning(message) if assistant else None

    blocks: list[tuple[str, str, Any]] = []
    if reasoning:
        blocks.append((name, "thinking", reasoning))
    content = message.get("content")
    if isinstance(content, str):
        content = [content]
    for part in content or []:
        kind, body = _classify_part(part)
        if kind == "thinking" and not assistant:
            raise ValueError("only an assistant message can have a thinking part")
        if (kind, body) != ("text", "") or not (reasoning or calls):
            blocks.append((name, kind, body))
    for call_name, arguments in calls:
        if name and name != call_name:
            raise ValueError(
                f"assistant name {name!r} does not match its tool call {call_name!r}"
            )
        body = _dumps({"name": call_name, "args": dict(sorted(arguments.items()))})
        blocks.append((call_name, "tool_json", body))
    return blocks or [(name, "text", "")]


def _classify_part(part: Any) -> tuple[str, Any]:
    """A content part's kind, and its text or, for media, the part itself."""
    if isinstance(part, str):
        return "text", part
    if not isinstance(part, Mapping):
        raise ValueError(f"Unexpected Inkling content part: {part!r}")
    kind = _PART_KINDS.get(part.get("type"))
    if kind is None:
        raise ValueError(f"Unsupported Inkling content part type: {part['type']!r}")
    if kind in ("text", "thinking"):
        return kind, part.get(kind) or ""
    return kind, dict(part)


def _tool_call(call: Any) -> tuple[str, dict[str, Any]]:
    function = call.get("function") or call
    name = function.get("name")
    if not isinstance(name, str):
        raise ValueError("tool call function name must be a string")
    arguments = function.get("arguments") or {}
    if isinstance(arguments, str):
        try:
            arguments = load_json(arguments)
        except ValueError as exc:
            raise ValueError("tool call arguments must be a JSON object") from exc
    if not isinstance(arguments, dict):
        raise ValueError("tool call arguments must be a JSON object")
    return name, arguments


def _tool_declaration(tools: list[ToolSpec]) -> str:
    specs = []
    for tool in tools:
        function = tool.get("function", tool)
        specs.append(
            {
                "description": function.get("description") or "",
                "name": function["name"],
                "parameters": function.get("parameters") or {},
                "type": tool.get("type") or "function",
            }
        )
    return _dumps(specs, sort_keys=True, exponent_sign="+")


def _dumps(value: Any, *, sort_keys: bool = False, exponent_sign: str = "") -> str:
    """Compact JSON with numbers spelled as the reference, written in Rust, does.

    It writes the exponent of a large float with a plus sign in tool
    declarations, but without one in tool calls.
    """

    def dump(value: Any) -> str:
        if isinstance(value, dict):
            items = sorted(value.items()) if sort_keys else value.items()
            return "{" + ",".join(f"{_key(k)}:{dump(v)}" for k, v in items) + "}"
        if isinstance(value, (list, tuple)):
            return "[" + ",".join(map(dump, value)) + "]"
        if type(value) is int and not -(2**63) <= value < 2**64:
            value = float(value)
        text = json.dumps(value, ensure_ascii=False)
        if isinstance(value, float) and "e" in text:
            mantissa, _, exponent = text.partition("e")
            if exponent == "-05":
                return f"{Decimal(text):f}"
            sign = exponent_sign if exponent[0] == "+" else "-"
            return f"{mantissa}e{sign}{exponent[1:].lstrip('0')}"
        return text

    return dump(value)


def _key(key: Any) -> str:
    text = json.dumps(key, ensure_ascii=False)
    return text if isinstance(key, str) else f'"{text}"'
