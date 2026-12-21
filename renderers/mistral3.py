"""Mistral-3 Renderer — hard-coded Python mirroring Mistral's v3 (Tekken) format.

Covers ``mistralai/Mistral-Nemo-Instruct-2407``. The "3" is the version of
Mistral's prompt format and tokenizer (``mistral-common`` v3), not a model
generation: Mistral-Small-3.x use the later v7 format
(``[SYSTEM_PROMPT]…[/SYSTEM_PROMPT]``) and need a renderer of their own.

A conversation renders as::

    <s>[AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS][INST]{system}\\n\\n{user}[/INST]{assistant}</s>

Notable differences from the Llama-3 / Qwen family renderers:

* No reasoning channel — ``reasoning_content`` is never rendered and the
  ``thinking_retention`` flag is a no-op.
* There is no system role in the format. The system text is written in front
  of the **last** user turn (``{system}\\n\\n{user}``), together with the
  ``[AVAILABLE_TOOLS]`` block, which also sits in front of the last user turn.
  Earlier user turns carry neither. An empty system message still contributes
  its ``\\n\\n``.
* There is no generation prompt: the prompt ends with ``[/INST]`` (or with
  ``[/TOOL_RESULTS]``) and the model continues from there.
* An assistant turn is the raw content followed by ``</s>``. With tool calls it
  is ``[TOOL_CALLS][{"name": ..., "arguments": {...}, "id": ...}]</s>``; text
  next to the calls is not rendered, like the chat template.
* A tool result is ``[TOOL_RESULTS]{"content": {content}, "call_id": {id}}[/TOOL_RESULTS]``;
  like the chat template, the content is inserted as written, not JSON-quoted
  (``mistral-common`` quotes plain strings).
* Tool-call ids are written when the message carries one and omitted
  otherwise. The checkpoint's chat template rejects ids that are not exactly
  nine characters; the renderer reproduces whatever id was sampled instead.
* Tool-call arguments given as a JSON string (the OpenAI wire format) are
  decoded and rendered as an object, which is what the model writes.

The one place the renderer departs from the checkpoint's chat template is the
system prompt. The template writes it only if the conversation *ends* on a user
turn, so it drops the system prompt from every later prompt of an agent loop
(after the first tool result, say). ``mistral-common`` and the renderer always
keep it on the last user turn, so a finished conversation still contains the
prompt its last turn was sampled from.

Because the system prompt and the tool list move to the newest user turn,
full renders are not prefix-stable across user turns (see ``is_prefix_stable``).
"""

from __future__ import annotations

import json
from typing import Any

from renderers.base import (
    Message,
    ParsedResponse,
    RenderedTokens,
    ToolSpec,
    Tokenizer,
    _content_mask_or_empty,
    attribute_text_segments,
    extract_message_tool_names,
    reject_assistant_in_extension,
    resolve_thinking_retention,
    should_rerender_for_thinking_retention,
    trim_to_turn_close,
)
from renderers.configs import Mistral3RendererConfig
from renderers.parsing import parse_mistral3

_TOOL_ROLES = ("tool", "tool_results")


class Mistral3Renderer:
    """Deterministic message → token renderer for Mistral's v3 (Tekken) format."""

    config_class = Mistral3RendererConfig

    @property
    def is_prefix_stable(self) -> bool:
        """Always ``False``: the system prompt and tools follow the last user turn.

        Appending a user message moves both onto that message, so the tokens of
        the earlier user turn change. Tool results and assistant messages do
        not move anything; ``bridge_to_next_turn`` relies on that.
        """
        return False

    def __init__(
        self,
        tokenizer: Tokenizer,
        config: Mistral3RendererConfig | None = None,
    ):
        self._tokenizer = tokenizer
        self.config = config or Mistral3RendererConfig()
        # Mistral ships no reasoning channel; thinking_retention is a no-op.
        self.effective_thinking_retention = resolve_thinking_retention(
            self.config,
            "all",
        )

        self._bos = self._token_id("<s>")
        self._eos = self._token_id("</s>")
        self._inst_open = self._token_id("[INST]")
        self._inst_close = self._token_id("[/INST]")
        self._tools_open = self._token_id("[AVAILABLE_TOOLS]")
        self._tools_close = self._token_id("[/AVAILABLE_TOOLS]")
        self._tool_calls = self._token_id("[TOOL_CALLS]")
        self._tool_results_open = self._token_id("[TOOL_RESULTS]")
        self._tool_results_close = self._token_id("[/TOOL_RESULTS]")

    def _token_id(self, token: str) -> int:
        tid = self._tokenizer.convert_tokens_to_ids(token)
        assert isinstance(tid, int) and tid != self._tokenizer.unk_token_id, (
            f"Special token {token!r} not found in tokenizer vocabulary"
        )
        return tid

    def _encode(self, text: str) -> list[int]:
        if not text:
            return []
        return self._tokenizer.encode(text, add_special_tokens=False)

    @staticmethod
    def _content_str(content: Any) -> str:
        """Plain text of a message body: ``str``, text parts, or ``None``."""
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and "text" in item:
                    parts.append(item["text"])
                else:
                    raise ValueError(f"Unexpected content item: {item}")
            return "".join(parts)
        if isinstance(content, dict):
            return json.dumps(content, ensure_ascii=False)
        raise TypeError(f"Unexpected content type: {type(content)}")

    @staticmethod
    def _tools_text(tools: list[ToolSpec]) -> str:
        """The JSON list inside ``[AVAILABLE_TOOLS]…[/AVAILABLE_TOOLS]``.

        Written like the chat template: each tool is
        ``{"type": "function", "function": {...}}``; string values are inserted
        verbatim (not escaped), every other value is JSON-encoded, and a
        ``return`` schema is not shown to the model.
        """
        items: list[str] = []
        for tool in tools:
            function = tool.get("function", tool)
            fields: list[str] = []
            for key, value in function.items():
                if key == "return":
                    continue
                if isinstance(value, str):
                    fields.append(f'"{key}": "{value}"')
                else:
                    fields.append(f'"{key}": {json.dumps(value, ensure_ascii=False)}')
            items.append(
                '{"type": "function", "function": {' + ", ".join(fields) + "}}"
            )
        return "[" + ", ".join(items) + "]"

    @staticmethod
    def _tool_calls_text(tool_calls: list[dict[str, Any]]) -> str:
        """The JSON list after ``[TOOL_CALLS]``: ``name``, ``arguments``, ``id``."""
        calls: list[str] = []
        for tc in tool_calls:
            function = tc.get("function") or tc
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    pass
            text = json.dumps(
                {"name": function.get("name", ""), "arguments": arguments},
                ensure_ascii=False,
            )
            call_id = tc.get("id")
            if call_id:
                text = text[:-1] + ', "id": ' + json.dumps(call_id, ensure_ascii=False)
                text += "}"
            calls.append(text)
        return "[" + ", ".join(calls) + "]"

    def _tool_result_segments(self, msg: Message) -> list[tuple[str, bool]]:
        """``{"content": …, "call_id": …}`` with only the content as body."""
        segments: list[tuple[str, bool]] = [('{"content": ', False)]
        content = self._content_str(msg.get("content"))
        if content:
            segments.append((content, True))
        call_id = msg.get("tool_call_id")
        tail = (
            ', "call_id": ' + json.dumps(call_id, ensure_ascii=False) if call_id else ""
        )
        segments.append((tail + "}", False))
        return segments

    # ------------------------------------------------------------------
    # render
    # ------------------------------------------------------------------

    def render(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> RenderedTokens:
        if not messages:
            raise ValueError("No messages provided.")

        tokens: list[int] = []
        indices: list[int] = []
        sampled: list[bool] = []
        content_mask: list[bool] = []

        def emit_special(
            token_id: int, msg_idx: int, *, is_sampled: bool, is_content: bool
        ) -> None:
            tokens.append(token_id)
            indices.append(msg_idx)
            sampled.append(is_sampled)
            content_mask.append(is_content)

        def emit_text(
            text: str, msg_idx: int, *, is_sampled: bool, is_content: bool
        ) -> None:
            ids = self._encode(text)
            tokens.extend(ids)
            indices.extend([msg_idx] * len(ids))
            sampled.extend([is_sampled] * len(ids))
            content_mask.extend([is_content] * len(ids))

        def emit_segments(
            segments: list[tuple[str, bool]],
            msg_idx: int,
            *,
            overlap_is_content: bool = False,
        ) -> None:
            """One BPE pass over scaffold + body, so merges across their
            boundary match the chat template's single-string encoding."""
            for tok_id, is_content in attribute_text_segments(
                self._tokenizer, segments, overlap_is_content=overlap_is_content
            ):
                tokens.append(tok_id)
                indices.append(msg_idx)
                sampled.append(False)
                content_mask.append(is_content)

        def emit_system_and_user(
            system_text: str, user_content: str, sys_idx: int, user_idx: int
        ) -> None:
            """``{system}\\n\\n{user}`` is one BPE pass (".\\n\\n" is a single
            token in Tekken). The system message owns the tokens its own text
            would occupy; the rest of the separator and the user text belong
            to the user. The split is by token count, not offsets, so it is
            the same for tokenizers without offset mappings."""
            segments: list[tuple[str, bool]] = [(system_text, True), ("\n\n", False)]
            if user_content:
                segments.append((user_content, True))
            pairs = attribute_text_segments(self._tokenizer, segments)
            n_system = min(len(self._encode(system_text)), len(pairs))
            for n, (tok_id, is_content) in enumerate(pairs):
                tokens.append(tok_id)
                indices.append(sys_idx if n < n_system else user_idx)
                sampled.append(False)
                content_mask.append(is_content)

        # ── 0. Leading system message ────────────────────────────────
        # The format has no system role: the text is written inside the last
        # user turn. With no user turn at all there is nowhere to put it.
        has_system = messages[0].get("role") == "system"
        system_text = (
            self._content_str(messages[0].get("content")) if has_system else ""
        )
        last_user = max(
            (i for i, m in enumerate(messages) if m.get("role") == "user"),
            default=-1,
        )

        # ── 1. BOS ───────────────────────────────────────────────────
        emit_special(self._bos, -1, is_sampled=False, is_content=False)

        # ── 2. Messages ──────────────────────────────────────────────
        for i, msg in enumerate(messages):
            role = msg.get("role")

            if role == "system":
                if i != 0:
                    raise ValueError(
                        "Only an initial system message is supported; found "
                        f"one at message index {i}."
                    )

            elif role == "user":
                # The turn's preamble (tools block, ``[INST]``, system text)
                # belongs to the system message when one is merged in, so
                # message spans stay in message order; otherwise to the user.
                merges_system = i == last_user and has_system
                preamble_idx = 0 if merges_system else i
                if i == last_user and tools:
                    emit_special(
                        self._tools_open,
                        preamble_idx,
                        is_sampled=False,
                        is_content=False,
                    )
                    emit_text(
                        self._tools_text(tools),
                        preamble_idx,
                        is_sampled=False,
                        is_content=False,
                    )
                    emit_special(
                        self._tools_close,
                        preamble_idx,
                        is_sampled=False,
                        is_content=False,
                    )
                emit_special(
                    self._inst_open, preamble_idx, is_sampled=False, is_content=False
                )
                content = self._content_str(msg.get("content"))
                if merges_system:
                    emit_system_and_user(system_text, content, 0, i)
                elif content:
                    emit_segments([(content, True)], i)
                # ``[/INST]`` is the assistant's opener: it belongs to the
                # assistant turn that follows (never sampled), or is the
                # generation prompt when the conversation ends here.
                if i + 1 == len(messages):
                    close_idx = -1
                elif messages[i + 1].get("role") == "assistant":
                    close_idx = i + 1
                else:
                    close_idx = i
                emit_special(
                    self._inst_close, close_idx, is_sampled=False, is_content=False
                )

            elif role == "assistant":
                tool_calls = msg.get("tool_calls")
                if tool_calls:
                    # Like the chat template, a turn with tool calls renders
                    # the calls only; any text next to them is not written.
                    emit_special(self._tool_calls, i, is_sampled=True, is_content=True)
                    emit_text(
                        self._tool_calls_text(tool_calls),
                        i,
                        is_sampled=True,
                        is_content=True,
                    )
                else:
                    content = self._content_str(msg.get("content"))
                    if content:
                        emit_text(content, i, is_sampled=True, is_content=True)
                emit_special(self._eos, i, is_sampled=True, is_content=True)

            elif role in _TOOL_ROLES:
                emit_special(
                    self._tool_results_open, i, is_sampled=False, is_content=False
                )
                # The body is glued to ``{"content": `` ("␠Sunny" is one
                # token), so a token that merges scaffold and body counts as
                # body to keep every body byte inside the content run.
                emit_segments(
                    self._tool_result_segments(msg), i, overlap_is_content=True
                )
                emit_special(
                    self._tool_results_close, i, is_sampled=False, is_content=False
                )

            else:
                raise ValueError(f"Unexpected role {role!r} at message index {i}.")

        # ── 3. Generation prompt ─────────────────────────────────────
        # The format has none: the model continues straight after ``[/INST]``
        # or ``[/TOOL_RESULTS]``, so ``add_generation_prompt`` adds nothing.

        return RenderedTokens(
            token_ids=tokens,
            message_indices=indices,
            sampled_mask=sampled,
            is_content=_content_mask_or_empty(self._tokenizer, content_mask),
            message_roles=[m.get("role") or "" for m in messages],
            message_tool_names=extract_message_tool_names(messages),
        )

    def render_ids(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> list[int]:
        return self.render(
            messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
        ).token_ids

    def parse_response(
        self,
        token_ids: list[int],
        *,
        tools: list[ToolSpec] | None = None,
        prompt_ids: list[int] | None = None,
    ) -> ParsedResponse:
        return parse_mistral3(
            self._tokenizer,
            token_ids,
            stop_ids={self._eos},
        )

    def get_stop_token_ids(self) -> list[int]:
        return [self._eos]

    # ------------------------------------------------------------------
    # bridge_to_next_turn
    # ------------------------------------------------------------------

    def bridge_to_next_turn(
        self,
        previous_prompt_ids: list[int],
        previous_completion_ids: list[int],
        new_messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
    ) -> RenderedTokens | None:
        if (
            not previous_prompt_ids
            or not new_messages
            or reject_assistant_in_extension(new_messages)
        ):
            return None
        # Only tool results extend a turn verbatim. A new user (or system)
        # message would move the system prompt and the tool list onto itself,
        # so the earlier tokens could no longer be kept as they are.
        if any(m.get("role") not in _TOOL_ROLES for m in new_messages):
            return None
        if should_rerender_for_thinking_retention(
            self.effective_thinking_retention,
            new_messages,
        ):
            return None

        previous_ids = trim_to_turn_close(
            previous_prompt_ids,
            previous_completion_ids,
            {self._eos},
            synthesize_close=self._eos,
        )
        if previous_ids is None:
            return None

        ext: list[int] = []
        ext_indices: list[int] = []
        ext_content: list[bool] = []

        # Every token the bridge emits is template scaffolding for the next
        # prompt — none of it is model-sampled — so ``sampled_mask`` is
        # uniformly ``False``. ``is_content`` follows :meth:`render`.
        for i, msg in enumerate(new_messages):
            ext.append(self._tool_results_open)
            ext_indices.append(i)
            ext_content.append(False)
            for tok_id, is_content in attribute_text_segments(
                self._tokenizer,
                self._tool_result_segments(msg),
                overlap_is_content=True,
            ):
                ext.append(tok_id)
                ext_indices.append(i)
                ext_content.append(is_content)
            ext.append(self._tool_results_close)
            ext_indices.append(i)
            ext_content.append(False)

        # No generation prompt: the model continues after ``[/TOOL_RESULTS]``.

        total_len = len(previous_ids) + len(ext)
        return RenderedTokens(
            token_ids=previous_ids + ext,
            message_indices=[-1] * len(previous_ids) + ext_indices,
            sampled_mask=[False] * total_len,
            is_content=_content_mask_or_empty(
                self._tokenizer, [False] * len(previous_ids) + ext_content
            ),
            message_roles=[m.get("role") or "" for m in new_messages],
            message_tool_names=extract_message_tool_names(new_messages),
        )
