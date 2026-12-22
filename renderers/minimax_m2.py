"""MiniMax M2 / M2.1 / M2.5 renderer — hard-coded Python mirroring their Jinja chat template.

Unique characteristics:
- Token format: ]~!b[ (BOS), ]~b] (role prefix), [e~[ (EOS)
- Role "assistant" rendered as "ai"
- Default system message injected if none provided
- Tool calls use <minimax:tool_call>/<invoke>/<parameter> XML format
- Tool responses wrapped in <response> tags (regular text, not special tokens)
- Thinking only for assistant messages after last user turn
"""

from __future__ import annotations

import json
from typing import Any

from renderers.reasoning import scan_reasoning, prompt_ends_in_reasoning

from renderers.base import (
    Message,
    ParsedResponse,
    RenderedTokens,
    Tokenizer,
    ToolSpec,
    load_json,
    message_reasoning,
    reject_assistant_in_extension,
    resolve_thinking_retention,
    should_rerender_for_thinking_retention,
    trim_to_turn_close,
)
from renderers.configs import MiniMaxM2RendererConfig
from renderers.parsing import parse_minimax
from renderers.stream import TokenRenderer, TokenStream

_TOOLS_HEADER = (
    "\n\n# Tools\n"
    "You may call one or more tools to assist with the user query.\n"
    "Here are the tools available in JSONSchema format:\n"
    "\n<tools>\n"
)

_TOOLS_FOOTER_PREFIX = "</tools>\n\n"

_TOOLS_INSTRUCTIONS = (
    "When making tool calls, use XML format to invoke tools and pass parameters:\n"
    "\n<minimax:tool_call>\n"
    '<invoke name="tool-name-1">\n'
    '<parameter name="param-key-1">param-value-1</parameter>\n'
    '<parameter name="param-key-2">param-value-2</parameter>\n'
    "...\n"
    "</invoke>\n"
    "</minimax:tool_call>"
)

# The M2 checkpoints share one template, except for the default persona and how
# it renders null content.
_M25_IDENTITY = (
    "You are a helpful assistant. Your name is MiniMax-M2.5 and is built by MiniMax."
)
_IDENTITIES = {
    "MiniMaxAI/MiniMax-M2": (
        "You are MiniMax-M2, a helpful AI assistant built by MiniMax. "
        "Knowledge cutoff: 2025-06."
    ),
    "MiniMaxAI/MiniMax-M2.1": (
        "You are a helpful assistant. Your name is MiniMax-M2.1 and is built by "
        "MiniMax."
    ),
}


class MiniMaxM2Renderer(TokenRenderer):
    """Deterministic message → token renderer for MiniMax M2 / M2.1 / M2.5 models."""

    @property
    def is_prefix_stable(self) -> bool:
        """Whether full renders preserve completed conversation prefixes."""
        # Only assistants after the last user retain reasoning.
        return False

    def __init__(
        self,
        tokenizer: Tokenizer,
        config: MiniMaxM2RendererConfig | None = None,
    ):
        self._tokenizer = tokenizer
        self.config = config or MiniMaxM2RendererConfig()
        model = getattr(tokenizer, "name_or_path", "")
        self._identity = self.config.model_identity or _IDENTITIES.get(
            model, _M25_IDENTITY
        )
        # M2 and M2.1 render null content as nothing, M2.5 as the word "None".
        self._null_content = "" if model in _IDENTITIES else "None"
        self.effective_thinking_retention = resolve_thinking_retention(
            self.config,
            "tool_cycle",
        )

        self._bos = self._token_id("]~!b[")
        self._role = self._token_id("]~b]")
        self._eos = self._token_id("[e~[")
        self._think = self._token_id("<think>")
        self._think_end = self._token_id("</think>")
        self._tool_call_tok = self._token_id("<minimax:tool_call>")
        self._tool_call_end_tok = self._token_id("</minimax:tool_call>")

    def _visible_text(self, content: Any) -> str:
        if content is None:
            return self._null_content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item.get("text", ""))
            return "".join(parts)
        return str(content)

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

        # ── Extract system message ──────────────────────────────────
        first_is_system = messages[0].get("role") == "system"
        sys_idx = 0 if first_is_system else -1
        conversation: list[Message] = messages[1:] if first_is_system else messages

        # ── System block (always present) ───────────────────────────
        out.special(self._bos, sys_idx)
        out.special(self._role, sys_idx)

        sys_content = (
            self._visible_text(messages[0].get("content") or "")
            if first_is_system
            else ""
        )
        # Body = caller's system content (if any). Default system message
        # is template-injected scaffold; tools header / per-tool JSON /
        # footer / instructions are scaffold too (the tools dict is
        # recoverable from the ``tools`` arg).
        sys_segments: list[tuple[str, bool]] = [("system\n", False)]
        if sys_content:
            sys_segments.append((sys_content, True))
        else:
            sys_segments.append((self._identity, False))

        if tools:
            sys_segments.append((_TOOLS_HEADER, False))
            for tool in tools:
                func = tool.get("function", tool)
                sys_segments.append(
                    (
                        "<tool>" + json.dumps(func, ensure_ascii=False) + "</tool>\n",
                        False,
                    )
                )
            sys_segments.append((_TOOLS_FOOTER_PREFIX, False))
            sys_segments.append((_TOOLS_INSTRUCTIONS, False))

        out.segments(sys_segments, sys_idx)
        out.special(self._eos, sys_idx)
        out.text("\n", sys_idx)

        # ── Compute last_user_index (relative to conversation) ──────
        last_ui = -1
        for ci, msg in enumerate(conversation):
            if msg.get("role") == "user":
                last_ui = ci

        # ── Iterate conversation messages ───────────────────────────
        for ci, msg in enumerate(conversation):
            role = msg["role"]
            # Map back to original message index for attribution
            orig_idx = ci + (1 if first_is_system else 0)

            if role == "user":
                out.special(self._role, orig_idx)
                user_content = self._visible_text(msg.get("content", ""))
                user_segments: list[tuple[str, bool]] = [("user\n", False)]
                if user_content:
                    user_segments.append((user_content, True))
                out.segments(user_segments, orig_idx)
                out.special(self._eos, orig_idx)
                out.text("\n", orig_idx)

            elif role == "assistant":
                self._render_assistant(
                    out,
                    msg,
                    orig_idx,
                    ci,
                    last_ui,
                )

            elif role == "tool":
                self._render_tool(
                    out,
                    conversation,
                    ci,
                    orig_idx,
                    msg,
                )

        # ── Generation prompt ───────────────────────────────────────
        if add_generation_prompt:
            out.special(self._role)
            out.text("ai\n")
            out.special(self._think)
            out.text("\n")

        return out.rendered(messages)

    def parse_response(
        self,
        token_ids: list[int],
        *,
        tools: list[ToolSpec] | None = None,
        prompt_ids: list[int] | None = None,
    ) -> ParsedResponse:
        return parse_minimax(
            self._tokenizer,
            token_ids,
            stop_ids={self._eos},
            think_id=self._think,
            think_end_id=self._think_end,
            tool_call_id=self._tool_call_tok,
            tool_call_end_id=self._tool_call_end_tok,
            tools=tools,
            prefilled_thinking=prompt_ends_in_reasoning(
                self._tokenizer,
                prompt_ids,
                stop_ids=set(self.get_stop_token_ids()),
                assistant_prefix="]~b]ai\n",
            ),
        )

    def get_stop_token_ids(self) -> list[int]:
        return [self._eos]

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

        boundary = scan_reasoning(
            self._tokenizer,
            previous_completion_ids,
            prompt_ids=previous_prompt_ids,
            stop_ids=set(self.get_stop_token_ids()),
            tool_start_id=self._tool_call_tok,
            tool_start_closes_reasoning=True,
            assistant_prefix="]~b]ai\n",
        )
        if boundary.is_open:
            if any(t in self.get_stop_token_ids() for t in previous_completion_ids):
                return None
            previous_completion_ids = [*previous_completion_ids, self._think_end]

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

        out = TokenStream(self._tokenizer, previous_ids)

        # Trailing ``\n`` after the ``[e~[`` turn close — see ``render()``.
        out.text("\n")

        for i, msg in enumerate(new_messages):
            role = msg.get("role")
            if role == "user":
                content = self._visible_text(msg.get("content", ""))
                out.special(self._role, i)
                user_segments: list[tuple[str, bool]] = [("user\n", False)]
                if content:
                    user_segments.append((content, True))
                out.segments(user_segments, i)
                out.special(self._eos, i)
                out.text("\n", i)
            elif role == "system":
                # The template renders a system message only when it comes first.
                continue
            elif role == "tool":
                self._render_tool(
                    out,
                    new_messages,
                    i,
                    i,
                    msg,
                )
            else:
                return None

        # Generation prompt.
        out.special(self._role)
        out.text("ai\n")
        out.special(self._think)
        out.text("\n")

        return out.rendered(new_messages)

    def _render_assistant(
        self,
        out: TokenStream,
        msg,
        orig_idx,
        conv_idx,
        last_user_index,
    ):
        content = self._visible_text(msg.get("content", ""))

        reasoning_content = ""
        if isinstance(given := message_reasoning(msg), str):
            reasoning_content = given
        elif "</think>" in content:
            before, *_, after = content.split("</think>")
            reasoning_content = before.split("<think>")[-1].strip("\n")
            content = after.strip("\n")

        tool_calls = msg.get("tool_calls") or []
        # ``\n`` before <minimax:tool_call> merges with the text in front of it.
        body = content + "\n" if tool_calls else content

        # Tokens that come from the generation prompt are not sampled: the role
        # tag, and the ``<think>\n`` it opens. On assistant messages
        # ``is_content == is_sampled``.
        out.special(self._role, orig_idx)
        if reasoning_content and conv_idx > last_user_index:
            out.text("ai\n", orig_idx)
            out.special(self._think, orig_idx)
            scaffold, sampled = "\n", reasoning_content + "\n"
        else:
            scaffold, sampled = "ai\n", body
        # One pass keeps BPE merges. A token that spans both parts, such as
        # ``\n\n``, counts as scaffold.
        ids = self._encode(scaffold + sampled)
        n = len(self._encode(scaffold))
        out.ids(ids[:n], orig_idx)
        out.ids(ids[n:], orig_idx, is_sampled=True, is_content=True)
        if scaffold == "\n":
            out.special(self._think_end, orig_idx, is_sampled=True, is_content=True)
            out.text("\n\n" + body, orig_idx, is_sampled=True, is_content=True)

        if tool_calls:
            out.special(self._tool_call_tok, orig_idx, is_sampled=True, is_content=True)

            invoke_block = "\n"
            for tc in tool_calls:
                func = tc.get("function") or tc
                name = func.get("name", "")
                arguments = func.get("arguments", {})

                invoke_block += '<invoke name="' + name + '">\n'
                # OpenAI canonical form: arguments is a JSON string. Parse it so the
                # per-argument rendering below still works.
                if isinstance(arguments, str):
                    try:
                        arguments = load_json(arguments)
                    except ValueError:
                        arguments = {}
                if isinstance(arguments, dict):
                    for arg_name, arg_value in arguments.items():
                        val_str = (
                            arg_value
                            if isinstance(arg_value, str)
                            else json.dumps(arg_value, ensure_ascii=False)
                        )
                        invoke_block += (
                            '<parameter name="'
                            + arg_name
                            + '">'
                            + val_str
                            + "</parameter>\n"
                        )
                invoke_block += "</invoke>\n"

            out.text(invoke_block, orig_idx, is_sampled=True, is_content=True)
            out.special(
                self._tool_call_end_tok, orig_idx, is_sampled=True, is_content=True
            )

        # The model samples ``[e~[`` to stop; the template adds the newline.
        out.special(self._eos, orig_idx, is_sampled=True, is_content=True)
        out.text("\n", orig_idx)

    def _tool_results(self, content: Any) -> list[tuple[str, str]]:
        """Split tool content into ``(result, closing tag)`` pairs.

        A list renders as one ``<response>`` per part, closed on its own line.
        """
        if not isinstance(content, list):
            return [(self._visible_text(content), "</response>")]
        results = []
        for part in content:
            if isinstance(part, dict) and "output" in part:
                part = part["output"]
            elif isinstance(part, dict) and part.get("type") == "text":
                part = part.get("text", part)
            results.append((str(part), "\n</response>"))
        return results

    def _render_tool(
        self,
        out: TokenStream,
        conversation: list[Message],
        conv_idx: int,
        orig_idx: int,
        msg: Message,
    ) -> None:
        # The runtime injects tool results, so nothing here is sampled. Only
        # the result itself is content; its ``<response>`` wrap is scaffold.
        prev_is_tool = conv_idx > 0 and conversation[conv_idx - 1]["role"] == "tool"
        next_is_tool = (
            conv_idx + 1 < len(conversation)
            and conversation[conv_idx + 1]["role"] == "tool"
        )

        if not prev_is_tool:
            out.special(self._role, orig_idx)
            out.text("tool", orig_idx)

        # Results are separated by ``\n``. It goes with the message before it,
        # so that ``>\n`` stays one token.
        segments: list[tuple[str, bool]] = [("" if prev_is_tool else "\n", False)]
        for i, (result, close) in enumerate(self._tool_results(msg.get("content", ""))):
            opening = "\n<response>" if i else "<response>"
            segments += [(opening, False), (result, True), (close, False)]
        segments.append(("\n" if next_is_tool else "", False))
        # The tags are plain text glued to the result, so one token can hold
        # bytes of both (``>The``). Count those as content.
        out.segments(segments, orig_idx, overlap_is_content=True)

        if not next_is_tool:
            out.special(self._eos, orig_idx)
            out.text("\n", orig_idx)
