"""Inkling 2 renderer — ``thinkingmachines/Inkling-2-Small`` and ``-Mini``.

The messages are rendered by :mod:`renderers.inkling_messages`. Unlike the first
Inkling, there is no generation prompt: the model samples its whole turn,
starting with ``<|message_model|>``, and ends it with
``<|content_model_end_sampling|>``.

Images are not supported; the renderer rejects them.
"""

from __future__ import annotations


from renderers.base import (
    Message,
    ParsedResponse,
    ParsedToolCall,
    RenderedTokens,
    Tokenizer,
    ToolCallParseStatus,
    ToolSpec,
    load_json,
    resolve_thinking_retention,
    should_rerender_for_thinking_retention,
)
from renderers.configs import INKLING2_EFFORT_MAP, Inkling2RendererConfig
from renderers.inkling_messages import InklingMessageRenderer
from renderers.parsing import _strip_stop_tokens
from renderers.stream import TokenStream


class Inkling2Renderer(InklingMessageRenderer):
    """Deterministic message → token renderer for Inkling 2 (text only)."""

    _prompt_opens_turn = False

    def __init__(
        self, tokenizer: Tokenizer, config: Inkling2RendererConfig | None = None
    ):
        self.config = config or Inkling2RendererConfig()
        effort = self.config.reasoning_effort
        super().__init__(
            tokenizer,
            INKLING2_EFFORT_MAP[effort] if isinstance(effort, str) else float(effort),
        )
        # The template keeps every historical reasoning block.
        self.effective_thinking_retention = resolve_thinking_retention(
            self.config, "all"
        )
        self._content_kinds = {
            self._text,
            self._thinking,
            self._tool_json,
            self._tool_text,
            self._token_id("<|content_tool_error|>"),
        }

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
        out = TokenStream(self._tokenizer, encode=self._encode)
        self._add_conversation(out, messages, tools)
        return out.rendered(messages)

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

        out = TokenStream(
            self._tokenizer,
            [*previous_prompt_ids, *previous_completion_ids],
            encode=self._encode,
        )
        for index, message in enumerate(new_messages):
            self._add_message(out, message, index, None)
        return out.rendered(new_messages)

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
        parsed = load_json(payload)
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
