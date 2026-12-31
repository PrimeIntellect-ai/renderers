"""Amazon Ergo renderer mirroring Ergo's official chat format and vLLM encoder.

Each turn is ``<Label><ctrl0><body><ctrl100>`` and turns are joined by ``\\n``:

- Roles map to ``System`` (``system`` / ``developer``), ``User`` (``user``),
  ``Assistant`` (``assistant``), and ``CodeExecutor`` (``tool`` / ``function``).
- When no system/developer message is supplied, a default Ergo system turn is
  prepended. Tool definitions are appended to the first ``System`` turn as one
  contiguous text segment so BPE merges across a trailing ``\\n`` match training.
- Every assistant turn carries an explicit reasoning block
  ``<ctrl1>{reasoning}<ctrl2>{content}`` followed by zero or more JSON tool calls
  ``<ctrl3>{"name":...,"arguments":...}<ctrl4>``. Historical reasoning is never
  dropped, so full renders are always prefix-stable.
- Consecutive tool results after an assistant turn are ordered to match the
  assistant's ``tool_calls`` IDs, with unmatched results placed last.
- The generation prompt is ``\\nAssistant<ctrl0><ctrl1>`` (plus ``<ctrl2>`` when
  ``enable_thinking=False``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from renderers.base import (
    Message,
    ParsedResponse,
    ParsedToolCall,
    RenderedTokens,
    Tokenizer,
    ToolCallParseStatus,
    ToolSpec,
    load_json,
    message_reasoning,
    name_and_arguments,
    resolve_thinking_retention,
    trim_to_turn_close,
)
from renderers.configs import ErgoRendererConfig
from renderers.media import text_of
from renderers.reasoning import scan_reasoning
from renderers.stream import TokenRenderer, TokenStream
from renderers.tagged import TaggedGrammar, scan_tagged_response

DEFAULT_SYSTEM_PROMPT = (
    "You are Ergo, a model built by Amazon. You are a helpful agent that is good "
    "at everything. Do not present yourself as a real human being; act as a "
    "helpful assistant."
)

_CTRL_INTERACTION_START = "<ctrl0>"
_CTRL_REASONING_START = "<ctrl1>"
_CTRL_REASONING_END = "<ctrl2>"
_CTRL_FUNCTION_START = "<ctrl3>"
_CTRL_FUNCTION_END = "<ctrl4>"
_CTRL_INTERACTION_END = "<ctrl100>"
_EOS_TOKEN = "<eos>"

_LABELS: dict[str, str] = {
    "system": "System",
    "developer": "System",
    "user": "User",
    "assistant": "Assistant",
    "tool": "CodeExecutor",
    "function": "CodeExecutor",
}

_TOOL_ROLES = frozenset(("tool", "function"))

# Mirrors vLLM's ``vllm/parser/ergo.py`` state machine: stray control tokens are
# dropped, and ``<ctrl1>`` in content reopens reasoning.
_ERGO_GRAMMAR = TaggedGrammar(
    transitions={
        ("reasoning", "think_end"): "content",
        ("reasoning", "think_start"): "reasoning",
        ("reasoning", "tool_start"): "reasoning",
        ("reasoning", "tool_end"): "reasoning",
        ("content", "think_start"): "reasoning",
        ("content", "think_end"): "content",
        ("content", "tool_start"): "tool",
        ("content", "tool_end"): "content",
        ("tool", "tool_end"): "content",
    }
)


def _label_for(role: Any) -> str:
    if not isinstance(role, str) or role not in _LABELS:
        raise ValueError(f"Unsupported Ergo chat role: {role!r}")
    return _LABELS[role]


def _tool_definition(tool: Mapping[str, Any]) -> dict[str, Any]:
    """Preserve complete tool schemas in client key order, adding missing root defaults."""
    function = tool.get("function", tool)
    if not isinstance(function, Mapping):
        raise ValueError("Tool definition must be a mapping")
    name = function.get("name")
    parameters = function.get("parameters")
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, Mapping):
        raise ValueError(f"Tool {name!r}: parameters must be a JSON object")

    schema: dict[str, Any] = {}
    if "type" not in parameters:
        schema["type"] = "object"
        if "properties" not in parameters:
            schema["properties"] = {}
    for key, value in parameters.items():
        schema[key] = value
        if key == "type" and "properties" not in parameters:
            schema["properties"] = {}

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": function.get("description") or "",
            "parameters": schema,
        },
    }


def _tool_definitions_block(tools: Sequence[ToolSpec]) -> str:
    payload = json.dumps(
        [_tool_definition(tool) for tool in tools],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"\nThe tool definition is:\n\n```json\n{payload}\n```"


def _message_render_order(messages: Sequence[Message]) -> list[int]:
    """Return message indices in Ergo's protocol order.

    Consecutive ``tool`` / ``function`` messages right after an ``assistant``
    turn with ``tool_calls`` are sorted by the position of their
    ``tool_call_id`` in the assistant's call list; unmatched results go last in
    their original order.
    """
    order: list[int] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        order.append(i)
        i += 1
        if msg.get("role") != "assistant" or not msg.get("tool_calls"):
            continue

        call_ids: list[Any] = []
        seen: set[Any] = set()
        for call in msg.get("tool_calls") or ():
            if isinstance(call, Mapping) and "id" in call:
                call_id = call["id"]
                if call_id not in seen:
                    seen.add(call_id)
                    call_ids.append(call_id)

        end = i
        while end < n and messages[end].get("role") in _TOOL_ROLES:
            end += 1

        if end > i:
            run = list(range(i, end))
            pos = {call_id: idx for idx, call_id in enumerate(call_ids)}
            run.sort(
                key=lambda idx: (
                    pos[messages[idx]["tool_call_id"]]
                    if "tool_call_id" in messages[idx]
                    and messages[idx]["tool_call_id"] in pos
                    else len(call_ids)
                )
            )
            order.extend(run)
            i = end
    return order


def _has_multi_tool_run(messages: Sequence[Message]) -> bool:
    run = 0
    for msg in messages:
        if msg.get("role") in _TOOL_ROLES:
            run += 1
            if run > 1:
                return True
        else:
            run = 0
    return False


def _strip_stop_tokens(token_ids: list[int], stop_ids: set[int]) -> list[int]:
    end = len(token_ids)
    while end > 0 and token_ids[end - 1] in stop_ids:
        end -= 1
    return token_ids[:end]


class ErgoRenderer(TokenRenderer):
    """Deterministic message-to-token renderer for Amazon Ergo models."""

    supports_previous_tool_call_ids = True
    _config_cls: type = ErgoRendererConfig

    @property
    def is_prefix_stable(self) -> bool:
        """Ergo never drops historical reasoning, so full renders are always prefix-stable."""
        return True

    def render_order(self, messages: list[Message]) -> list[int] | None:
        return _message_render_order(messages)

    def __init__(
        self,
        tokenizer: Tokenizer,
        config: ErgoRendererConfig | None = None,
    ):
        self._tokenizer = tokenizer
        self.config = config or ErgoRendererConfig()
        self.effective_thinking_retention = resolve_thinking_retention(
            self.config, "all"
        )

        self._ctrl0 = self._token_id(_CTRL_INTERACTION_START)
        self._ctrl1 = self._token_id(_CTRL_REASONING_START)
        self._ctrl2 = self._token_id(_CTRL_REASONING_END)
        self._ctrl3 = self._token_id(_CTRL_FUNCTION_START)
        self._ctrl4 = self._token_id(_CTRL_FUNCTION_END)
        self._ctrl100 = self._token_id(_CTRL_INTERACTION_END)
        self._eos = self._try_token_id(_EOS_TOKEN)

        self._atomic_markers = {
            self._ctrl1: "think_start",
            self._ctrl2: "think_end",
            self._ctrl3: "tool_start",
            self._ctrl4: "tool_end",
        }

    def get_stop_token_ids(self) -> list[int]:
        if self._eos is not None and self._eos != self._ctrl100:
            return [self._ctrl100, self._eos]
        return [self._ctrl100]

    def _emit_turn_header(
        self, out: TokenStream, label: str, msg_idx: int, *, started: bool
    ) -> None:
        prefix = f"\n{label}" if started else label
        out.text(prefix, msg_idx)
        out.special(self._ctrl0, msg_idx)

    def _emit_generation_prompt(self, out: TokenStream, *, started: bool) -> None:
        self._emit_turn_header(out, "Assistant", -1, started=started)
        out.special(self._ctrl1)
        if not self.config.enable_thinking:
            out.special(self._ctrl2)

    def _emit_message(
        self,
        out: TokenStream,
        msg: Message,
        msg_idx: int,
        *,
        started: bool,
        tool_block: str | None = None,
    ) -> str | None:
        role = msg.get("role")
        label = _label_for(role)
        self._emit_turn_header(out, label, msg_idx, started=started)

        if role == "assistant":
            reasoning = message_reasoning(msg) or ""
            content = text_of(msg.get("content"))

            # <ctrl1> is prefilled by the generation prompt (never model-sampled).
            out.special(self._ctrl1, msg_idx)
            if reasoning:
                out.text(reasoning, msg_idx, is_sampled=True, is_content=True)

            # When thinking is disabled and reasoning is empty, <ctrl2> is prefilled too.
            close_sampled = self.config.enable_thinking or bool(reasoning)
            out.special(
                self._ctrl2,
                msg_idx,
                is_sampled=close_sampled,
                is_content=close_sampled,
            )
            if content:
                out.text(content, msg_idx, is_sampled=True, is_content=True)

            for tc in msg.get("tool_calls") or ():
                name, arguments = name_and_arguments(tc)
                payload = json.dumps(
                    {"name": name, "arguments": arguments},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                out.special(self._ctrl3, msg_idx, is_sampled=True, is_content=True)
                out.text(payload, msg_idx, is_sampled=True, is_content=True)
                out.special(self._ctrl4, msg_idx, is_sampled=True, is_content=True)

            out.special(self._ctrl100, msg_idx, is_sampled=True, is_content=True)
            return tool_block

        body = text_of(msg.get("content"))
        has_owner = msg_idx >= 0
        if label == "System" and tool_block is not None:
            # Tokenize system prompt + tool block in one pass so a trailing "\n"
            # merges with the block's leading "\n" just like the Jinja template.
            out.segments([(body, has_owner), (tool_block, False)], msg_idx)
            tool_block = None
        elif body:
            out.text(body, msg_idx, is_content=has_owner)

        out.special(self._ctrl100, msg_idx)
        return tool_block

    def _render_messages(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> RenderedTokens:
        for msg in messages:
            _label_for(msg.get("role"))

        out = TokenStream(self._tokenizer)
        tool_block = _tool_definitions_block(tools) if tools else None
        started = False

        has_system = any(msg.get("role") in ("system", "developer") for msg in messages)
        if not has_system:
            default_sys: Message = {"role": "system", "content": DEFAULT_SYSTEM_PROMPT}
            tool_block = self._emit_message(
                out, default_sys, -1, started=False, tool_block=tool_block
            )
            started = True

        for orig_idx in _message_render_order(messages):
            tool_block = self._emit_message(
                out,
                messages[orig_idx],
                orig_idx,
                started=started,
                tool_block=tool_block,
            )
            started = True

        if add_generation_prompt:
            self._emit_generation_prompt(out, started=started)

        return out.rendered(messages)

    def _prompt_ends_in_reasoning(self, prompt_ids: list[int] | None) -> bool:
        if not prompt_ids:
            return self.config.enable_thinking
        stop_ids = set(self.get_stop_token_ids())
        start = next(
            (
                i + 1
                for i in range(len(prompt_ids) - 1, -1, -1)
                if prompt_ids[i] in stop_ids
            ),
            0,
        )
        turn = prompt_ids[start:]
        ctrl0_pos = next(
            (i for i in range(len(turn) - 1, -1, -1) if turn[i] == self._ctrl0),
            -1,
        )
        tail = turn[ctrl0_pos + 1 :] if ctrl0_pos >= 0 else turn
        return scan_reasoning(
            self._tokenizer,
            tail,
            open_id=self._ctrl1,
            close_id=self._ctrl2,
            open_marker=_CTRL_REASONING_START,
            close_marker=_CTRL_REASONING_END,
        ).is_open

    def parse_response(
        self,
        token_ids: list[int],
        *,
        tools: list[ToolSpec] | None = None,
        prompt_ids: list[int] | None = None,
    ) -> ParsedResponse:
        stop_ids = set(self.get_stop_token_ids())
        ids = _strip_stop_tokens(token_ids, stop_ids)
        thinking = self._prompt_ends_in_reasoning(prompt_ids)
        scanned = scan_tagged_response(
            self._tokenizer,
            ids,
            thinking=thinking,
            atomic_markers=self._atomic_markers,
            grammar=_ERGO_GRAMMAR,
        )

        tool_calls: list[ParsedToolCall] = []
        for block in scanned.tools:
            raw = block.text
            if raw.startswith(_CTRL_FUNCTION_START):
                raw = raw[len(_CTRL_FUNCTION_START) :]
            if block.closed and raw.endswith(_CTRL_FUNCTION_END):
                raw = raw[: -len(_CTRL_FUNCTION_END)]

            if not block.closed:
                tool_calls.append(
                    ParsedToolCall(
                        raw=raw,
                        token_span=block.token_span,
                        status=ToolCallParseStatus.UNCLOSED_BLOCK,
                    )
                )
                continue

            try:
                parsed = load_json(raw)
            except ValueError:
                tool_calls.append(
                    ParsedToolCall(
                        raw=raw,
                        token_span=block.token_span,
                        status=ToolCallParseStatus.INVALID_JSON,
                    )
                )
                continue

            if not isinstance(parsed, Mapping):
                tool_calls.append(
                    ParsedToolCall(
                        raw=raw,
                        token_span=block.token_span,
                        status=ToolCallParseStatus.MALFORMED_STRUCTURE,
                    )
                )
                continue

            name = parsed.get("name")
            if not isinstance(name, str) or not name:
                tool_calls.append(
                    ParsedToolCall(
                        raw=raw,
                        token_span=block.token_span,
                        status=ToolCallParseStatus.MISSING_NAME,
                    )
                )
                continue

            arguments = parsed.get("arguments", {})
            if not isinstance(arguments, Mapping):
                tool_calls.append(
                    ParsedToolCall(
                        raw=raw,
                        name=name,
                        token_span=block.token_span,
                        status=ToolCallParseStatus.MALFORMED_STRUCTURE,
                    )
                )
                continue

            tool_calls.append(
                ParsedToolCall(
                    raw=raw,
                    name=name,
                    arguments=dict(arguments),
                    token_span=block.token_span,
                    status=ToolCallParseStatus.OK,
                )
            )

        return ParsedResponse(
            content=scanned.content,
            reasoning_content=scanned.boundary.text,
            tool_calls=tool_calls,
            reasoning_complete=not scanned.boundary.is_open,
        )

    def _bridge(
        self,
        previous_prompt_ids: list[int],
        previous_completion_ids: list[int],
        new_messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,  # noqa: ARG002
        previous_tool_call_ids: Sequence[str] | None = None,
    ) -> RenderedTokens | None:
        if not previous_completion_ids:
            return None
        for msg in new_messages:
            role = msg.get("role")
            if role not in _LABELS or role in ("system", "developer", "assistant"):
                return None

        # A turn ended by <eos> cannot be extended with <ctrl100> without
        # mutating sampled tokens; decline so the caller performs a full render.
        if (
            self._eos is not None
            and self._eos != self._ctrl100
            and self._eos in previous_completion_ids
        ):
            return None

        stop_ids = set(self.get_stop_token_ids())
        scanned = scan_tagged_response(
            self._tokenizer,
            _strip_stop_tokens(previous_completion_ids, stop_ids),
            thinking=self._prompt_ends_in_reasoning(previous_prompt_ids),
            atomic_markers=self._atomic_markers,
            grammar=_ERGO_GRAMMAR,
        )
        if scanned.boundary.is_open:
            if any(t in stop_ids for t in previous_completion_ids):
                return None
            previous_completion_ids = [*previous_completion_ids, self._ctrl2]

        order = list(range(len(new_messages)))
        if _has_multi_tool_run(new_messages):
            if previous_tool_call_ids is None:
                return None
            synthetic_assistant: Message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": str(call_id)} for call_id in previous_tool_call_ids
                ],
            }
            full_order = _message_render_order([synthetic_assistant, *new_messages])
            order = [idx - 1 for idx in full_order[1:]]

        previous_ids = trim_to_turn_close(
            previous_prompt_ids,
            previous_completion_ids,
            {self._ctrl100},
            synthesize_close=self._ctrl100,
        )
        if previous_ids is None:
            return None

        out = TokenStream(self._tokenizer, previous_ids)
        for orig_idx in order:
            self._emit_message(out, new_messages[orig_idx], orig_idx, started=True)

        self._emit_generation_prompt(out, started=True)
        return out.rendered(new_messages)
