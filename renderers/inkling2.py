"""Inkling 2 renderer — ``thinkingmachines/Inkling-2-Small`` and ``-Mini``.

The template is token-delimited. A message is a run of blocks, each closed by
``<|end_message|>``; an assistant turn then ends with
``<|content_model_end_sampling|>``:

    <|message_{role}|>[name] <|content_{kind}|> body <|end_message|>

An optional tool declaration comes first. A ``Thinking effort level: N`` system
block precedes the first non-system message, or ends an all-system
conversation. There is no generation prompt: the model samples its whole turn,
starting with ``<|message_model|>``.

Every structural piece is a special token, so each body is encoded on its own,
and delimiters that appear literally in a body stay ordinary text.

Images are not supported; the renderer rejects them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from renderers.base import (
    Message,
    ParsedResponse,
    ParsedToolCall,
    RenderedTokens,
    Tokenizer,
    ToolCallParseStatus,
    ToolSpec,
    _content_mask_or_empty,
    extract_message_tool_names,
    message_reasoning,
    resolve_thinking_retention,
    should_rerender_for_thinking_retention,
)
from renderers.configs import INKLING2_EFFORT_MAP, Inkling2RendererConfig
from renderers.inkling import _classify_part, _format_effort_number
from renderers.parsing import _strip_stop_tokens


@dataclass
class _Stream:
    """Token ids and their attribution, as :class:`RenderedTokens` stores them."""

    ids: list[int] = field(default_factory=list)
    message_indices: list[int] = field(default_factory=list)
    sampled: list[bool] = field(default_factory=list)
    is_content: list[bool] = field(default_factory=list)

    def add(
        self,
        ids: list[int],
        message_index: int = -1,
        *,
        sampled: bool = False,
        is_content: bool = False,
    ) -> None:
        self.ids.extend(ids)
        self.message_indices.extend([message_index] * len(ids))
        self.sampled.extend([sampled] * len(ids))
        self.is_content.extend([is_content] * len(ids))

    def rendered(self, tokenizer: Tokenizer, messages: list[Message]) -> RenderedTokens:
        return RenderedTokens(
            token_ids=self.ids,
            message_indices=self.message_indices,
            message_roles=[message["role"] for message in messages],
            message_tool_names=extract_message_tool_names(messages),
            sampled_mask=self.sampled,
            is_content=_content_mask_or_empty(tokenizer, self.is_content),
        )


class Inkling2Renderer:
    """Deterministic message → token renderer for Inkling 2 (text only)."""

    @property
    def is_prefix_stable(self) -> bool:
        """Whether full renders preserve completed conversation prefixes."""
        # Reused tool-call IDs can change names resolved for earlier tool responses.
        return False

    def __init__(
        self, tokenizer: Tokenizer, config: Inkling2RendererConfig | None = None
    ):
        self._tokenizer = tokenizer
        self.config = config or Inkling2RendererConfig()
        # The template keeps every historical reasoning block.
        self.effective_thinking_retention = resolve_thinking_retention(
            self.config, "all"
        )
        effort = self.config.reasoning_effort
        self._effort = _format_effort_number(
            INKLING2_EFFORT_MAP[effort] if isinstance(effort, str) else float(effort)
        )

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
        self._content_kinds = {
            self._text,
            self._thinking,
            self._tool_json,
            self._token_id("<|content_invoke_tool_text|>"),
            self._token_id("<|content_tool_error|>"),
        }
        self._end_message = self._token_id("<|end_message|>")
        self._end_sampling = self._token_id("<|content_model_end_sampling|>")

    def _token_id(self, token: str) -> int:
        tid = self._tokenizer.convert_tokens_to_ids(token)
        if not isinstance(tid, int) or tid == self._tokenizer.unk_token_id:
            raise ValueError(
                f"Inkling 2 tokenizer is missing the special token {token!r}"
            )
        return tid

    def _encode(self, text: str) -> list[int]:
        """Encode body text; delimiters spelled out in it are not special."""
        if not text:
            return []
        return self._tokenizer.encode(
            text, add_special_tokens=False, split_special_tokens=True
        )

    def _decode(self, ids: list[int]) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=False) if ids else ""

    # ── Render ───────────────────────────────────────────────────────

    def render(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,  # noqa: ARG002 — the template has none
    ) -> RenderedTokens:
        if not messages:
            raise ValueError("No messages provided.")

        stream = _Stream()
        if tools:
            self._add_block(
                stream,
                self._header("system", "tool_declare"),
                self._xml,
                _tool_declaration(tools),
            )
        tool_names = _tool_names_by_call_id(messages)
        effort_pending = True
        for index, message in enumerate(messages):
            if effort_pending and message["role"] != "system":
                self._add_effort(stream)
                effort_pending = False
            self._add_message(stream, message, index, tool_names)
        if effort_pending:
            self._add_effort(stream)
        return stream.rendered(self._tokenizer, messages)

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

    def _header(self, role: str, name: str = "") -> list[int]:
        if role not in self._roles:
            raise ValueError(f"Unknown message role: {role}")
        return [self._roles[role], *self._encode(name)]

    def _add_block(
        self,
        stream: _Stream,
        header: list[int],
        kind: int,
        body: str,
        index: int = -1,
        *,
        sampled: bool = False,
        body_is_content: bool = False,
    ) -> None:
        # The model samples its turn whole, so there the markers count as content.
        stream.add([*header, kind], index, sampled=sampled, is_content=sampled)
        stream.add(
            self._encode(body),
            index,
            sampled=sampled,
            is_content=sampled or body_is_content,
        )
        stream.add([self._end_message], index, sampled=sampled, is_content=sampled)

    def _add_effort(self, stream: _Stream) -> None:
        self._add_block(
            stream,
            self._header("system"),
            self._text,
            f"Thinking effort level: {self._effort}",
        )

    def _add_message(
        self,
        stream: _Stream,
        message: Message,
        index: int,
        tool_names: dict[str, str],
    ) -> None:
        role = message["role"]
        name = message.get("name") or ""
        if role == "tool":
            name = name or tool_names.get(message.get("tool_call_id") or "", "")
        elif role != "assistant":
            name = ""
        header = self._header(role, name)
        sampled = role == "assistant"
        reasoning = message_reasoning(message) if sampled else None
        tool_calls = (message.get("tool_calls") or []) if sampled else []

        if reasoning:
            self._add_block(
                stream, header, self._thinking, reasoning, index, sampled=True
            )

        content = message.get("content")
        if content == "" and (reasoning or tool_calls):
            content = None
        for part in [content] if isinstance(content, str) else content or []:
            kind, body = _classify_part(part)
            if kind != "text":
                raise ValueError(
                    f"Inkling2Renderer is text-only and does not support {kind} content"
                )
            self._add_block(
                stream,
                header,
                self._text,
                body,
                index,
                sampled=sampled,
                body_is_content=True,
            )

        for call in tool_calls:
            call_name, payload = _tool_invocation(call)
            if name and name != call_name:
                raise ValueError(
                    f"assistant name {name} does not match its tool call {call_name}"
                )
            self._add_block(
                stream,
                self._header("assistant", call_name),
                self._tool_json,
                payload,
                index,
                sampled=True,
            )

        if sampled:
            stream.add([self._end_sampling], index, sampled=True, is_content=True)

    # ── Bridge ───────────────────────────────────────────────────────

    def bridge_to_next_turn(
        self,
        previous_prompt_ids: list[int],
        previous_completion_ids: list[int],
        new_messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,  # noqa: ARG002 — declared in the previous prompt
    ) -> RenderedTokens | None:
        """Append user and tool messages after a sampling stop or closed tool call.

        A truncated turn needs a close the template would add, and an unnamed
        tool result takes its name from the issuing assistant, which
        ``new_messages`` omits; both decline so the caller re-renders.
        """
        if (
            not previous_prompt_ids
            or not new_messages
            or not self._can_bridge_completion(previous_completion_ids)
            or should_rerender_for_thinking_retention(
                self.effective_thinking_retention, new_messages
            )
        ):
            return None
        for message in new_messages:
            role = message.get("role")
            if role not in ("user", "tool"):
                return None
            if (
                role == "tool"
                and not message.get("name")
                and message.get("tool_call_id")
            ):
                return None

        stream = _Stream()
        stream.add([*previous_prompt_ids, *previous_completion_ids])
        for index, message in enumerate(new_messages):
            self._add_message(stream, message, index, {})
        return stream.rendered(self._tokenizer, new_messages)

    def _can_bridge_completion(self, ids: list[int]) -> bool:
        if not ids:
            return False
        if ids[-1] == self._end_sampling:
            return ids.count(self._end_sampling) == 1
        if ids[-1] != self._end_message or self._end_sampling in ids:
            return False

        # The reference bridge can append to a complete tool call even when
        # sampling ended before emitting the stop token.
        calls = self._parse(ids).tool_calls
        return (
            bool(calls)
            and all(call.status == ToolCallParseStatus.OK for call in calls)
            and calls[-1].token_span is not None
            and calls[-1].token_span[1] == len(ids)
        )

    # ── Parse ────────────────────────────────────────────────────────

    def get_stop_token_ids(self) -> list[int]:
        return [self._end_sampling]

    def parse_response(
        self,
        token_ids: list[int],
        *,
        tools: list[ToolSpec] | None = None,  # noqa: ARG002 — native JSON needs no schema
        prompt_ids: list[int] | None = None,
    ) -> ParsedResponse:
        ids = _strip_stop_tokens(token_ids, {self._end_sampling})
        if not self._ends_in_reasoning(prompt_ids or []):
            return self._parse(ids)
        # A partial assistant prefix opened the reasoning block; reopen it here.
        parsed = self._parse([self._thinking, *ids])
        for call in parsed.tool_calls:
            if call.token_span is not None:
                start, end = call.token_span
                call.token_span = (start - 1, end - 1)
        return parsed

    def _ends_in_reasoning(self, ids: list[int]) -> bool:
        boundaries = {self._end_message, self._end_sampling, *self._content_kinds}
        last = next((token for token in reversed(ids) if token in boundaries), None)
        return last == self._thinking

    def _parse(self, ids: list[int]) -> ParsedResponse:
        model = self._roles["assistant"]
        content: list[int] = []
        reasoning: list[int] | None = None
        reasoning_complete = True
        tool_calls: list[ParsedToolCall] = []

        starts = [i for i, token in enumerate(ids) if i == 0 or token == model]
        for start, end in zip(starts, [*starts[1:], len(ids)]):
            header_start = start + (ids[start] == model)
            segment_end = next(
                (i for i in range(header_start, end) if ids[i] == self._end_message),
                end,
            )
            terminated = segment_end < end
            markers = [
                i
                for i in range(header_start, segment_end)
                if ids[i] in self._content_kinds
            ]
            if not markers:
                content.extend(ids[header_start:segment_end])
                continue

            for position, marker in enumerate(markers):
                first = position == 0
                last = position + 1 == len(markers)
                block_end = segment_end if last else markers[position + 1]
                # A new content marker also ends the block it follows.
                closed = terminated or not last
                body = ids[marker + 1 : block_end]
                if ids[marker] == self._thinking:
                    reasoning = [*(reasoning or []), *body]
                    reasoning_complete = closed
                elif ids[marker] == self._tool_json:
                    header = ids[header_start:marker] if first else []
                    tool_calls.append(
                        _parse_tool_call(
                            self._decode(header).strip(),
                            self._decode(body),
                            (
                                start if first else marker,
                                block_end + (last and terminated),
                            ),
                            closed,
                        )
                    )
                else:
                    content.extend(body)

        return ParsedResponse(
            content=self._decode(content),
            reasoning_content=None if reasoning is None else self._decode(reasoning),
            reasoning_complete=reasoning_complete,
            tool_calls=tool_calls,
        )


def _dumps(value: Any, *, sort_keys: bool = False) -> str:
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys
    )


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
    return _dumps(specs, sort_keys=True)


def _tool_names_by_call_id(messages: list[Message]) -> dict[str, str]:
    """Function name per call ID, for tool results that carry no name.

    The template concatenates the names of every call that shares the ID,
    including calls made later in the conversation.
    """
    names: dict[str, str] = {}
    for message in messages:
        if message["role"] != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            if call_id := call.get("id"):
                names[call_id] = names.get(call_id, "") + call["function"]["name"]
    return names


def _tool_invocation(call: Any) -> tuple[str, str]:
    """Return a tool call's function name and its ``<|content_invoke_tool_json|>`` body."""
    function = call.get("function") or {}
    name = function.get("name")
    if not isinstance(name, str):
        raise ValueError("tool call function name must be a string")
    arguments = function.get("arguments") or {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) or {}
        except ValueError as exc:
            raise ValueError("tool call arguments must be a JSON object") from exc
    if not isinstance(arguments, dict):
        raise ValueError("tool call arguments must be a JSON object")
    # The template sorts only the top-level keys.
    ordered = {key: arguments[key] for key in sorted(arguments)}
    return name, _dumps({"name": name, "args": ordered})


def _parse_tool_call(
    header: str, payload: str, span: tuple[int, int], closed: bool
) -> ParsedToolCall:
    call = ParsedToolCall(
        raw=payload, name=header or None, arguments=payload, token_span=span
    )
    if not closed:
        call.status = ToolCallParseStatus.UNCLOSED_BLOCK
        return call

    try:
        parsed = json.loads(payload)
    except ValueError:
        parsed = None
    if not isinstance(parsed, dict):
        call.status = ToolCallParseStatus.INVALID_JSON
        return call

    name = parsed.get("name", header)
    arguments = parsed.get("args", parsed.get("arguments", {}))
    if not isinstance(name, str) or not isinstance(arguments, dict):
        call.status = ToolCallParseStatus.MALFORMED_STRUCTURE
        return call
    call.name = name.strip() or header or None
    call.arguments = arguments
    if call.name is None:
        call.status = ToolCallParseStatus.MISSING_NAME
    return call


__all__ = ["Inkling2Renderer"]
