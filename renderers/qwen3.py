"""Qwen3 renderers — hard-coded Python mirroring the Qwen3 Jinja chat templates.

Three templates share one wire format and differ only in how they treat
reasoning: the original hybrid Qwen3 (:class:`Qwen3Renderer`), Thinking-2507
(:class:`Qwen3Thinking2507Renderer`) and Instruct-2507
(:class:`Qwen3Instruct2507Renderer`).

Key differences from Qwen3.5:
- Content is always string (no list/multimodal support)
- Tool calls use JSON format: {"name": "...", "arguments": ...}
- Thinking blocks only inserted when loop.last OR reasoning_content present
- Generation prompt does NOT add <think> by default (Thinking-2507 does)

One documented deviation from the Jinja template: with
``enable_thinking=False`` the empty ``<think>\n\n</think>\n\n`` wrapper is
re-emitted on historical assistant turns without ``reasoning_content`` (the
template strips it from turns at or before the last user query). The
generation prompt prefills that wrapper, so every turn sampled with thinking
disabled contains it — stripping it on re-render would make the same
conversation produce different tokens depending on when it is rendered.
See ``tests/test_disabled_thinking_stability.py``.
"""

from __future__ import annotations

import json
from typing import Any

from renderers.reasoning import scan_reasoning, prompt_ends_in_reasoning

from renderers.base import (
    Message,
    ParsedResponse,
    RenderedTokens,
    ToolSpec,
    Tokenizer,
    _prefilled_len,
    message_reasoning,
    reject_assistant_in_extension,
    resolve_thinking_retention,
    should_rerender_for_thinking_retention,
    trim_to_turn_close,
)
from renderers.configs import (
    BaseRendererConfig,
    Qwen3Instruct2507RendererConfig,
    Qwen3RendererConfig,
    Qwen3Thinking2507RendererConfig,
    ResolvedThinkingRetention,
)
from renderers.parsing import parse_qwen3
from renderers.stream import TokenRenderer, TokenStream

_TOOLS_HEADER = (
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>"
)

_TOOLS_FOOTER = (
    "\n</tools>\n\n"
    "For each function call, return a json object with function name and arguments "
    "within <tool_call></tool_call> XML tags:\n"
    "<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-json-object>}\n'
    "</tool_call>"
)

_EMPTY_THINK = "<think>\n\n</think>\n\n"


class Qwen3Renderer(TokenRenderer):
    """Deterministic message → token renderer for Qwen3 models."""

    _config_cls: type[BaseRendererConfig] = Qwen3RendererConfig
    _has_reasoning = True

    @property
    def _prefill(self) -> str:
        """What the generation prompt adds after ``<|im_start|>assistant\n``."""
        return "" if self.config.enable_thinking else _EMPTY_THINK

    @property
    def _template_retention(self) -> ResolvedThinkingRetention:
        return "tool_cycle" if self.config.enable_thinking else "all"

    @property
    def is_prefix_stable(self) -> bool:
        """Whether full renders preserve completed conversation prefixes."""
        # Even with thinking disabled, supplied reasoning is stripped from history.
        return False

    def __init__(
        self,
        tokenizer: Tokenizer,
        config: BaseRendererConfig | None = None,
    ):
        self._tokenizer = tokenizer
        self.config: Any = config or self._config_cls()
        self.effective_thinking_retention = resolve_thinking_retention(
            self.config, self._template_retention
        )

        self._im_start = self._token_id("<|im_start|>")
        self._im_end = self._token_id("<|im_end|>")
        self._endoftext = self._token_id("<|endoftext|>")
        self._tool_call = self._token_id("<tool_call>")
        self._tool_call_end = self._token_id("</tool_call>")
        self._tool_response = self._token_id("<tool_response>")
        self._tool_response_end = self._token_id("</tool_response>")
        self._think_end = self._token_id("</think>")

    @staticmethod
    def _content_text(content) -> str:
        """Return the text parts of a message in a renderer-safe form.

        Qwen3's native template is text-only, but text-only messages can also
        use OpenAI-style content lists: ``[{"type": "text", "text": ...}]``.
        Treat both representations identically instead of silently dropping
        the message body.
        """
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "".join(parts)
        return ""

    @staticmethod
    def _is_user_query_message(msg: Message) -> bool:
        if msg.get("role") != "user":
            return False
        content = Qwen3Renderer._content_text(msg.get("content"))
        return not (
            content.startswith("<tool_response>")
            and content.endswith("</tool_response>")
        )

    @staticmethod
    def _last_query_index(messages: list[Message]) -> int:
        for i in range(len(messages) - 1, -1, -1):
            if Qwen3Renderer._is_user_query_message(messages[i]):
                return i
        return len(messages) - 1

    def render(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> RenderedTokens:
        if not messages:
            raise ValueError("No messages provided.")

        out = TokenStream(self._tokenizer)

        # ── 1. System + tools ───────────────────────────────────────
        first_is_system = messages[0].get("role") == "system"

        if tools:
            sys_idx = 0 if first_is_system else -1
            out.special(self._im_start, sys_idx)
            # Body = system content (if any). Everything else in this
            # block — role tag, tools header / footer, the JSON tool
            # specs — is scaffold. The tools dict is recoverable from
            # the ``tools`` argument; don't re-attribute its embedded
            # JSON as message body.
            segments: list[tuple[str, bool]] = [("system\n", False)]
            if first_is_system:
                sys_content = self._content_text(messages[0].get("content"))
                if sys_content:
                    segments.append((sys_content, True))
                segments.append(("\n\n", False))
            segments.append((_TOOLS_HEADER, False))
            for tool in tools:
                segments.append(("\n" + json.dumps(tool, ensure_ascii=False), False))
            segments.append((_TOOLS_FOOTER, False))
            out.segments(segments, sys_idx)
            out.special(self._im_end, sys_idx)
            out.text("\n", sys_idx)
        elif first_is_system:
            out.special(self._im_start, 0)
            sys_content = self._content_text(messages[0].get("content"))
            sys_segments: list[tuple[str, bool]] = [("system\n", False)]
            if sys_content:
                sys_segments.append((sys_content, True))
            out.segments(sys_segments, 0)
            out.special(self._im_end, 0)
            out.text("\n", 0)

        # ── 2. Compute last_query_index ─────────────────────────────
        last_qi = self._last_query_index(messages)

        # ── 3. Iterate messages ─────────────────────────────────────
        num_messages = len(messages)
        for i, msg in enumerate(messages):
            role = msg["role"]
            content = self._content_text(msg.get("content"))

            if role == "system":
                if i == 0:
                    continue
                out.special(self._im_start, i)
                msg_segments: list[tuple[str, bool]] = [(role + "\n", False)]
                if content:
                    msg_segments.append((content, True))
                out.segments(msg_segments, i)
                out.special(self._im_end, i)
                out.text("\n", i)

            elif role == "user":
                out.special(self._im_start, i)
                user_segments: list[tuple[str, bool]] = [("user\n", False)]
                if content:
                    user_segments.append((content, True))
                out.segments(user_segments, i)
                out.special(self._im_end, i)
                out.text("\n", i)

            elif role == "assistant":
                self._render_assistant(
                    out,
                    msg,
                    i,
                    content,
                    last_qi,
                    i == num_messages - 1,
                )

            elif role == "tool":
                self._render_tool(
                    out,
                    messages,
                    i,
                    content,
                )

        # ── 4. Generation prompt ────────────────────────────────────
        if add_generation_prompt:
            out.special(self._im_start)
            out.text("assistant\n")
            out.text(self._prefill)

        return out.rendered(messages)

    def parse_response(
        self,
        token_ids: list[int],
        *,
        tools: list[ToolSpec] | None = None,  # noqa: ARG002 — hermes wire format quotes strings, schema not needed
        prompt_ids: list[int] | None = None,
    ) -> ParsedResponse:
        return parse_qwen3(
            self._tokenizer,
            token_ids,
            stop_ids={self._im_end, self._endoftext},
            tool_call_id=self._tool_call,
            tool_call_end_id=self._tool_call_end,
            reasoning_end_id=self._think_end,
            prefilled_thinking=prompt_ends_in_reasoning(
                self._tokenizer,
                prompt_ids,
                stop_ids=set(self.get_stop_token_ids()),
            ),
            has_reasoning=self._has_reasoning,
        )

    def get_stop_token_ids(self) -> list[int]:
        return [self._im_end, self._endoftext]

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

        stopped_in_reasoning = False
        if self._has_reasoning:
            boundary = scan_reasoning(
                self._tokenizer,
                previous_completion_ids,
                prompt_ids=previous_prompt_ids,
                stop_ids=set(self.get_stop_token_ids()),
                tool_start_id=self._tool_call,
                tool_start_closes_reasoning=True,
            )
            previous_completion_ids, stopped_in_reasoning = (
                self._close_open_reasoning_turn(
                    boundary.is_open, previous_completion_ids, [self._think_end]
                )
            )

        if not stopped_in_reasoning and should_rerender_for_thinking_retention(
            self.effective_thinking_retention,
            new_messages,
            is_user_query=self._is_user_query_message,
        ):
            return None

        previous_ids = trim_to_turn_close(
            previous_prompt_ids,
            previous_completion_ids,
            {self._im_end, self._endoftext},
            synthesize_close=self._im_end,
        )
        if previous_ids is None:
            return None

        out = TokenStream(self._tokenizer, previous_ids)

        # Trailing ``\n`` after the turn-close token. ``render()`` emits this
        # as part of the prior turn, but vLLM stops on ``<|im_end|>`` so the
        # ``\n`` never lands in prev_completion.
        out.text("\n")

        for i, msg in enumerate(new_messages):
            role = msg.get("role")
            content = self._content_text(msg.get("content"))
            if role == "user":
                out.special(self._im_start, i)
                user_segments: list[tuple[str, bool]] = [("user\n", False)]
                if content:
                    user_segments.append((content, True))
                out.segments(user_segments, i)
                out.special(self._im_end, i)
                out.text("\n", i)
            elif role == "system":
                out.special(self._im_start, i)
                sys_segments: list[tuple[str, bool]] = [("system\n", False)]
                if content:
                    sys_segments.append((content, True))
                out.segments(sys_segments, i)
                out.special(self._im_end, i)
                out.text("\n", i)
            elif role == "tool":
                self._render_tool(
                    out,
                    new_messages,
                    i,
                    content,
                )
            else:
                return None

        out.special(self._im_start)
        out.text("assistant\n")
        out.text(self._prefill)

        return out.rendered(new_messages)

    def _assistant_body(
        self, msg: Message, content: str, *, is_current: bool, is_last: bool
    ) -> tuple[str, str]:
        """Return the text before any tool call, and the visible part of it.

        ``is_current`` marks a turn after the last user query, where the
        template keeps the think block.
        """
        reasoning = ""
        if isinstance(given := message_reasoning(msg), str):
            reasoning = given
        elif "</think>" in content:
            before, *_, after = content.split("</think>")
            reasoning = before.split("<think>")[-1].strip("\n")
            content = after.lstrip("\n")

        # With thinking disabled the generation prompt prefills the empty
        # wrapper, so every turn sampled that way has it. Keep it on historical
        # turns too (see the module docstring), except on those that carry
        # reasoning: they were not sampled under this config.
        keep_think = (is_current and (is_last or reasoning)) or (
            self._prefill == _EMPTY_THINK and not reasoning
        )
        if not keep_think:
            return content, content
        think = "<think>\n" + reasoning.strip("\n") + "\n</think>\n\n"
        return think + content.lstrip("\n"), content

    def _render_assistant(
        self,
        out: TokenStream,
        msg,
        msg_idx,
        content,
        last_query_index,
        is_last,
    ):
        # The role tag comes from the generation prompt, so the model never
        # samples it. On assistant messages ``is_content == is_sampled``.
        out.special(self._im_start, msg_idx)
        out.text("assistant\n", msg_idx)

        body, visible = self._assistant_body(
            msg, content, is_current=msg_idx > last_query_index, is_last=is_last
        )
        tool_calls = msg.get("tool_calls") or []
        if tool_calls and visible:
            body += "\n"

        # Encode the body in one pass to keep its BPE merges, then leave out of
        # the sampled span what the generation prompt already prefilled.
        body_ids = self._encode(body)
        n = _prefilled_len(self._tokenizer, body_ids, self._encode(self._prefill))
        out.ids(body_ids[:n], msg_idx)
        out.ids(body_ids[n:], msg_idx, is_sampled=True, is_content=True)

        for tc_idx, tc in enumerate(tool_calls):
            func = tc.get("function") or tc
            name = func.get("name", "")
            arguments = func.get("arguments", {})
            args_str = (
                json.dumps(arguments, ensure_ascii=False)
                if not isinstance(arguments, str)
                else arguments
            )
            if tc_idx > 0:
                out.text("\n", msg_idx, is_sampled=True, is_content=True)
            out.special(self._tool_call, msg_idx, is_sampled=True, is_content=True)
            out.text(
                '\n{"name": "' + name + '", "arguments": ' + args_str + "}\n",
                msg_idx,
                is_sampled=True,
                is_content=True,
            )
            out.special(self._tool_call_end, msg_idx, is_sampled=True, is_content=True)

        # The model samples ``<|im_end|>`` to stop; the template adds the
        # newline after it.
        out.special(self._im_end, msg_idx, is_sampled=True, is_content=True)
        out.text("\n", msg_idx)

    def _render_tool(
        self,
        out: TokenStream,
        messages: list[Message],
        msg_idx: int,
        content: str,
    ) -> None:
        # Tool messages are conversation history injected by the runtime
        # between assistant turns — the model never samples any of these
        # tokens, so every emission is is_sampled=False. The ``content``
        # field's body bytes get ``is_content=True``; everything else —
        # the ``<|im_start|>user`` wrap, the inter-section ``\n``s, the
        # ``<|tool_response>`` specials — is scaffold so the SFT mask
        # for tool body never trains the model to emit them.
        prev_is_tool = msg_idx > 0 and messages[msg_idx - 1]["role"] == "tool"
        next_is_tool = (
            msg_idx + 1 < len(messages) and messages[msg_idx + 1]["role"] == "tool"
        )

        if not prev_is_tool:
            out.special(self._im_start, msg_idx)
            out.text("user", msg_idx)

        out.text("\n", msg_idx)
        out.special(self._tool_response, msg_idx)
        # ``\n`` + content + ``\n`` — body is the middle segment only.
        # Single BPE pass over the joined text preserves boundary
        # merges (Qwen3 keeps ``\n`` as its own token, so this is
        # mostly a no-op, but we route through segments anyway so the
        # attribution doesn't depend on tokenizer-specific behaviour).
        out.segments([("\n", False), (content, True), ("\n", False)], msg_idx)
        out.special(self._tool_response_end, msg_idx)

        if not next_is_tool:
            out.special(self._im_end, msg_idx)
            out.text("\n", msg_idx)


class Qwen3Thinking2507Renderer(Qwen3Renderer):
    """Qwen3 Thinking-2507: the generation prompt opens the think block."""

    _config_cls = Qwen3Thinking2507RendererConfig
    _prefill = "<think>\n"
    _template_retention = "tool_cycle"


class Qwen3Instruct2507Renderer(Qwen3Renderer):
    """Qwen3 Instruct-2507: the template has no reasoning.

    Content is rendered as given on every turn, and ``reasoning_content`` is
    not part of the prompt. Think tags are ordinary content.
    """

    _config_cls = Qwen3Instruct2507RendererConfig
    _has_reasoning = False
    is_prefix_stable = True
    _prefill = ""
    _template_retention = "all"

    def _assistant_body(
        self, msg: Message, content: str, *, is_current: bool, is_last: bool
    ) -> tuple[str, str]:
        return content, content
