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
    ToolSpec,
    Tokenizer,
    _content_mask_or_empty,
    attribute_text_segments,
    extract_message_tool_names,
    message_reasoning,
    reject_assistant_in_extension,
    resolve_thinking_retention,
    should_rerender_for_thinking_retention,
    trim_to_turn_close,
)
from renderers.configs import MiniMaxM2RendererConfig
from renderers.parsing import parse_minimax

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


class MiniMaxM2Renderer:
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

        def emit_ids(
            ids: list[int], msg_idx: int, *, is_sampled: bool, is_content: bool
        ) -> None:
            tokens.extend(ids)
            indices.extend([msg_idx] * len(ids))
            sampled.extend([is_sampled] * len(ids))
            content_mask.extend([is_content] * len(ids))

        def emit_text(
            text: str, msg_idx: int, *, is_sampled: bool, is_content: bool
        ) -> None:
            emit_ids(
                self._encode(text),
                msg_idx,
                is_sampled=is_sampled,
                is_content=is_content,
            )

        def emit_text_segments(
            segments: list[tuple[str, bool]],
            msg_idx: int,
            *,
            is_sampled: bool,
            overlap_is_content: bool = False,
        ) -> None:
            for tok_id, is_content in attribute_text_segments(
                self._tokenizer, segments, overlap_is_content=overlap_is_content
            ):
                tokens.append(tok_id)
                indices.append(msg_idx)
                sampled.append(is_sampled)
                content_mask.append(is_content)

        # ── Extract system message ──────────────────────────────────
        first_is_system = messages[0].get("role") == "system"
        sys_idx = 0 if first_is_system else -1
        conversation: list[Message] = messages[1:] if first_is_system else messages

        # ── System block (always present) ───────────────────────────
        emit_special(self._bos, sys_idx, is_sampled=False, is_content=False)
        emit_special(self._role, sys_idx, is_sampled=False, is_content=False)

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

        emit_text_segments(sys_segments, sys_idx, is_sampled=False)
        emit_special(self._eos, sys_idx, is_sampled=False, is_content=False)
        emit_text("\n", sys_idx, is_sampled=False, is_content=False)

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
                emit_special(self._role, orig_idx, is_sampled=False, is_content=False)
                user_content = self._visible_text(msg.get("content", ""))
                user_segments: list[tuple[str, bool]] = [("user\n", False)]
                if user_content:
                    user_segments.append((user_content, True))
                emit_text_segments(user_segments, orig_idx, is_sampled=False)
                emit_special(self._eos, orig_idx, is_sampled=False, is_content=False)
                emit_text("\n", orig_idx, is_sampled=False, is_content=False)

            elif role == "assistant":
                self._render_assistant(
                    msg,
                    orig_idx,
                    ci,
                    last_ui,
                    emit_special=emit_special,
                    emit_ids=emit_ids,
                    emit_text=emit_text,
                )

            elif role == "tool":
                self._render_tool(
                    conversation,
                    ci,
                    orig_idx,
                    msg,
                    emit_special=emit_special,
                    emit_text=emit_text,
                    emit_text_segments=emit_text_segments,
                )

        # ── Generation prompt ───────────────────────────────────────
        if add_generation_prompt:
            emit_special(self._role, -1, is_sampled=False, is_content=False)
            emit_text("ai\n", -1, is_sampled=False, is_content=False)
            emit_special(self._think, -1, is_sampled=False, is_content=False)
            emit_text("\n", -1, is_sampled=False, is_content=False)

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

        ext: list[int] = []
        ext_indices: list[int] = []
        ext_sampled: list[bool] = []
        ext_content: list[bool] = []

        # Bridge populates ``message_indices`` (relative to ``new_messages``)
        # and ``sampled_mask`` (uniformly ``False`` — every token the
        # bridge emits is template scaffolding for the next prompt, not
        # something the model sampled). ``is_content`` follows the same
        # rules as in :meth:`render` so consumers can walk the trajectory
        # and read each step's own body mask.
        def emit_special(
            token_id: int,
            msg_idx: int = -1,
            *,
            is_sampled: bool = False,
            is_content: bool = False,
        ) -> None:
            ext.append(token_id)
            ext_indices.append(msg_idx)
            ext_sampled.append(is_sampled)
            ext_content.append(is_content)

        def emit_text(
            text: str,
            msg_idx: int = -1,
            *,
            is_sampled: bool = False,
            is_content: bool = False,
        ) -> None:
            ids = self._encode(text)
            ext.extend(ids)
            ext_indices.extend([msg_idx] * len(ids))
            ext_sampled.extend([is_sampled] * len(ids))
            ext_content.extend([is_content] * len(ids))

        def emit_text_segments(
            segments: list[tuple[str, bool]],
            msg_idx: int = -1,
            *,
            is_sampled: bool = False,
            overlap_is_content: bool = False,
        ) -> None:
            for tok_id, is_content in attribute_text_segments(
                self._tokenizer, segments, overlap_is_content=overlap_is_content
            ):
                ext.append(tok_id)
                ext_indices.append(msg_idx)
                ext_sampled.append(is_sampled)
                ext_content.append(is_content)

        # Trailing ``\n`` after the ``[e~[`` turn close — see ``render()``.
        emit_text("\n", -1)

        for i, msg in enumerate(new_messages):
            role = msg.get("role")
            if role == "user":
                content = self._visible_text(msg.get("content", ""))
                emit_special(self._role, i)
                user_segments: list[tuple[str, bool]] = [("user\n", False)]
                if content:
                    user_segments.append((content, True))
                emit_text_segments(user_segments, i)
                emit_special(self._eos, i)
                emit_text("\n", i)
            elif role == "system":
                # The template renders a system message only when it comes first.
                continue
            elif role == "tool":
                self._render_tool(
                    new_messages,
                    i,
                    i,
                    msg,
                    emit_special=emit_special,
                    emit_text=emit_text,
                    emit_text_segments=emit_text_segments,
                )
            else:
                return None

        # Generation prompt.
        emit_special(self._role, -1)
        emit_text("ai\n", -1)
        emit_special(self._think, -1)
        emit_text("\n", -1)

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

    def _render_assistant(
        self,
        msg,
        orig_idx,
        conv_idx,
        last_user_index,
        *,
        emit_special,
        emit_ids,
        emit_text,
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
        emit_special(self._role, orig_idx, is_sampled=False, is_content=False)
        if reasoning_content and conv_idx > last_user_index:
            emit_text("ai\n", orig_idx, is_sampled=False, is_content=False)
            emit_special(self._think, orig_idx, is_sampled=False, is_content=False)
            scaffold, sampled = "\n", reasoning_content + "\n"
        else:
            scaffold, sampled = "ai\n", body
        # One pass keeps BPE merges. A token that spans both parts, such as
        # ``\n\n``, counts as scaffold.
        ids = self._encode(scaffold + sampled)
        n = len(self._encode(scaffold))
        emit_ids(ids[:n], orig_idx, is_sampled=False, is_content=False)
        emit_ids(ids[n:], orig_idx, is_sampled=True, is_content=True)
        if scaffold == "\n":
            emit_special(self._think_end, orig_idx, is_sampled=True, is_content=True)
            emit_text("\n\n" + body, orig_idx, is_sampled=True, is_content=True)

        if tool_calls:
            emit_special(
                self._tool_call_tok, orig_idx, is_sampled=True, is_content=True
            )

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
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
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

            emit_text(invoke_block, orig_idx, is_sampled=True, is_content=True)
            emit_special(
                self._tool_call_end_tok, orig_idx, is_sampled=True, is_content=True
            )

        # The model samples ``[e~[`` to stop; the template adds the newline.
        emit_special(self._eos, orig_idx, is_sampled=True, is_content=True)
        emit_text("\n", orig_idx, is_sampled=False, is_content=False)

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
        conversation: list[Message],
        conv_idx: int,
        orig_idx: int,
        msg: Message,
        *,
        emit_special,
        emit_text,
        emit_text_segments,
    ) -> None:
        # The runtime injects tool results, so nothing here is sampled. Only
        # the result itself is content; its ``<response>`` wrap is scaffold.
        prev_is_tool = conv_idx > 0 and conversation[conv_idx - 1]["role"] == "tool"
        next_is_tool = (
            conv_idx + 1 < len(conversation)
            and conversation[conv_idx + 1]["role"] == "tool"
        )

        if not prev_is_tool:
            emit_special(self._role, orig_idx, is_sampled=False, is_content=False)
            emit_text("tool", orig_idx, is_sampled=False, is_content=False)

        # Results are separated by ``\n``. It goes with the message before it,
        # so that ``>\n`` stays one token.
        segments: list[tuple[str, bool]] = [("" if prev_is_tool else "\n", False)]
        for i, (result, close) in enumerate(self._tool_results(msg.get("content", ""))):
            opening = "\n<response>" if i else "<response>"
            segments += [(opening, False), (result, True), (close, False)]
        segments.append(("\n" if next_is_tool else "", False))
        # The tags are plain text glued to the result, so one token can hold
        # bytes of both (``>The``). Count those as content.
        emit_text_segments(
            segments, orig_idx, is_sampled=False, overlap_is_content=True
        )

        if not next_is_tool:
            emit_special(self._eos, orig_idx, is_sampled=False, is_content=False)
            emit_text("\n", orig_idx, is_sampled=False, is_content=False)
