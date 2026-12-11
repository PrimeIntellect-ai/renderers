"""GLM-5 Renderer — hard-coded Python mirroring the GLM-5 Jinja chat template.

Key differences from Qwen family:
- Prefix: [gMASK]<sop> before all content
- Role markers: <|system|>, <|user|>, <|assistant|>, <|observation|> (no im_start/im_end)
- No end-of-message token — messages separated by next role marker
- Assistant always emits </think> as separator (even without thinking content)
- Tool calls: <tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>
- Tool responses: <|observation|><tool_response>content</tool_response>
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import groupby
from typing import Any

from renderers.base import (
    Message,
    MultiModalData,
    ParsedResponse,
    PlaceholderRange,
    RenderedTokens,
    Tokenizer,
    ToolSpec,
    _content_mask_or_empty,
    attribute_text_segments,
    extract_message_tool_names,
    reject_assistant_in_extension,
    resolve_thinking_retention,
    should_rerender_for_thinking_retention,
)
from renderers.configs import (
    GLM5RendererConfig,
    GLM51RendererConfig,
    GLM53FlashRendererConfig,
    GLM53RendererConfig,
)
from renderers.parsing import parse_glm

_TOOLS_HEADER = (
    "\n# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
)

_TOOLS_FOOTER = (
    "</tools>\n\n"
    "For each function call, output the function name and arguments "
    "within the following XML format:\n"
    "<tool_call>{function-name}"
    "<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>"
    "<arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>"
    "...</tool_call>"
)


def _is_list_of_outputs(content: Any) -> bool:
    return (
        isinstance(content, list)
        and bool(content)
        and isinstance(content[0], dict)
        and "output" in content[0]
    )


def _tool_contents(content: Any) -> list[Any]:
    if _is_list_of_outputs(content):
        return [
            entry.get("output") if isinstance(entry, dict) else None
            for entry in content
        ]
    return [content]


class GLM5Renderer:
    """Deterministic message → token renderer for GLM-5 models."""

    @property
    def is_prefix_stable(self) -> bool:
        """Whether full renders preserve completed conversation prefixes."""
        # GLM-5.1 also changes empty thinking wrappers across user boundaries.
        return not self.config.clear_thinking and not (
            self.empty_think_on_last_assistant and self.config.enable_thinking
        )

    # GLM-5.1 flips this on: even when the most-recent assistant has no
    # reasoning content, the template wraps it with ``<think></think>``
    # instead of just emitting ``</think>`` as a separator. Subclassed in
    # GLM51Renderer; GLM-5 proper keeps this off.
    empty_think_on_last_assistant: bool = False

    # Special-token id -> modality for media placeholders. Renderers that place
    # media fill it; a placeholder is recorded only where ``emit_special``
    # places it, never for text that tokenizes to the same id.
    _media_tokens: dict[int, str] = {}

    # GLM-5.1 uses the same template surface and binds the same kwargs.
    # Subclassed in ``GLM51Renderer`` so the registry can dispatch on the
    # ``glm-5.1`` discriminator while sharing this implementation.
    _config_cls: type = GLM5RendererConfig

    def __init__(
        self,
        tokenizer: Tokenizer,
        config: GLM5RendererConfig | GLM51RendererConfig | None = None,
    ):
        self._tokenizer = tokenizer
        self.config = config or type(self)._config_cls()
        if not self.config.clear_thinking:
            implied_thinking_retention = "all"
        elif not getattr(self.config, "enable_thinking", True):
            implied_thinking_retention = "all"
        else:
            implied_thinking_retention = "tool_cycle"
        self.effective_thinking_retention = resolve_thinking_retention(
            self.config,
            implied_thinking_retention,
        )

        self._gmask = self._token_id("[gMASK]")
        self._sop = self._token_id("<sop>")
        self._system = self._token_id("<|system|>")
        self._user = self._token_id("<|user|>")
        self._assistant = self._token_id("<|assistant|>")
        self._observation = self._token_id("<|observation|>")
        self._endoftext = self._token_id("<|endoftext|>")
        self._think = self._token_id("<think>")
        self._think_end = self._token_id("</think>")
        self._tool_call_tok = self._token_id("<tool_call>")
        self._tool_call_end_tok = self._token_id("</tool_call>")
        self._tool_response_tok = self._token_id("<tool_response>")
        self._tool_response_end_tok = self._token_id("</tool_response>")
        self._arg_key = self._token_id("<arg_key>")
        self._arg_key_end = self._token_id("</arg_key>")
        self._arg_value = self._token_id("<arg_value>")
        self._arg_value_end = self._token_id("</arg_value>")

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
    def _visible_text(content: Any) -> str:
        if content is None:
            return "None"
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

    def _emit_body(
        self, content: Any, msg_idx: int, *, emit_special, emit_text
    ) -> None:
        """Emit a system, user or tool message body. Renderers for models that
        read images in the conversation override this to place the media."""
        emit_text(
            self._visible_text(content), msg_idx, is_sampled=False, is_content=True
        )

    def _emit_tool_body(
        self, content: Any, msg_idx: int, *, tools, emit_special, emit_text
    ) -> None:
        self._emit_body(
            content, msg_idx, emit_special=emit_special, emit_text=emit_text
        )

    @staticmethod
    def _prompt_tools(tools: list[ToolSpec]) -> list[ToolSpec]:
        return tools

    @staticmethod
    def _last_user_index(messages: list[Message]) -> int:
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                return i
        return -1

    @staticmethod
    def _format_tool_spec(tool: ToolSpec) -> str:
        """Serialise a single tool spec to the exact JSON the Jinja template
        emits. GLM-5 just ``tojson``s the dict as passed; GLM-5.1 overrides
        this to unwrap the OpenAI-style ``{"type":"function","function":…}``
        envelope and filter internal-only keys first.
        """
        return json.dumps(tool, ensure_ascii=False)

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
        mm_placeholders: dict[str, list[PlaceholderRange]] = {}

        def emit_special(
            token_id: int, msg_idx: int, *, is_sampled: bool, is_content: bool
        ) -> None:
            if modality := self._media_tokens.get(token_id):
                mm_placeholders.setdefault(modality, []).append(
                    PlaceholderRange(offset=len(tokens), length=1)
                )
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

        def emit_text_segments(
            segments: list[tuple[str, bool]], msg_idx: int, *, is_sampled: bool
        ) -> None:
            """Tokenize concatenated segments as one BPE pass; per-token
            ``is_content`` follows each token's source segment.

            Lets call sites express "this wrap + this body, joined the
            same way as the chat template, but attributed separately"
            without splitting the encode call (which could shift BPE
            merges at the boundary)."""
            for tok_id, is_content in attribute_text_segments(
                self._tokenizer, segments
            ):
                tokens.append(tok_id)
                indices.append(msg_idx)
                sampled.append(is_sampled)
                content_mask.append(is_content)

        # ── Prefix ──────────────────────────────────────────────────
        # ``[gMASK]<sop>`` is unconditional template scaffolding at the
        # very start of the stream — the model never samples these and
        # they are not part of any message body.
        emit_special(self._gmask, -1, is_sampled=False, is_content=False)
        emit_special(self._sop, -1, is_sampled=False, is_content=False)

        # ── Tools in system prompt ──────────────────────────────────
        # The tools-header block is all scaffold by design — the tools
        # dict is recoverable from the ``tools`` argument; don't
        # re-attribute the embedded JSON specs as message body.
        if tools:
            emit_special(self._system, -1, is_sampled=False, is_content=False)
            tool_text = _TOOLS_HEADER
            for tool in self._prompt_tools(tools):
                tool_text += self._format_tool_spec(tool) + "\n"
            tool_text += _TOOLS_FOOTER
            emit_text(tool_text, -1, is_sampled=False, is_content=False)

        # ── Compute last_user_index ─────────────────────────────────
        last_ui = self._last_user_index(messages)

        # ── Iterate messages ────────────────────────────────────────
        for i, msg in enumerate(messages):
            role = msg["role"]
            content = self._visible_text(msg.get("content"))

            # A user/tool role marker that closes generation belongs to
            # the preceding assistant's sampled output, not the next body.
            closes_assistant_turn = i > 0 and messages[i - 1]["role"] == "assistant"

            if role == "system":
                emit_special(self._system, i, is_sampled=False, is_content=False)
                self._emit_body(
                    msg.get("content"),
                    i,
                    emit_special=emit_special,
                    emit_text=emit_text,
                )

            elif role == "user":
                emit_special(
                    self._user,
                    i - 1 if closes_assistant_turn else i,
                    is_sampled=closes_assistant_turn,
                    is_content=closes_assistant_turn,
                )
                self._emit_body(
                    msg.get("content"),
                    i,
                    emit_special=emit_special,
                    emit_text=emit_text,
                )

            elif role == "assistant":
                self._render_assistant(
                    msg,
                    i,
                    content,
                    last_ui,
                    emit_special=emit_special,
                    emit_text=emit_text,
                    emit_text_segments=emit_text_segments,
                )

            elif role == "tool":
                if i == 0 or messages[i - 1]["role"] != "tool":
                    for position, (tool_idx, tool_content) in enumerate(
                        self._tool_results(messages, i)
                    ):
                        self._render_tool(
                            tool_idx,
                            tool_content,
                            tools=tools,
                            emit_special=emit_special,
                            emit_text=emit_text,
                            emit_text_segments=emit_text_segments,
                            starts_block=position == 0,
                            closing_assistant_index=(
                                i - 1
                                if position == 0 and closes_assistant_turn
                                else None
                            ),
                        )

        # ── Generation prompt ───────────────────────────────────────
        # Gen prompt tokens are what the chat template prepends before
        # sampling starts — the model continues from these, never emits
        # them. Always is_sampled=False / is_content=False.
        if add_generation_prompt:
            self._emit_generation_prompt(emit_special)

        return RenderedTokens(
            token_ids=tokens,
            message_indices=indices,
            sampled_mask=sampled,
            is_content=_content_mask_or_empty(self._tokenizer, content_mask),
            message_roles=[m.get("role") or "" for m in messages],
            message_tool_names=extract_message_tool_names(messages),
            multi_modal_data=MultiModalData(mm_placeholders=mm_placeholders)
            if mm_placeholders
            else None,
        )

    def _emit_generation_prompt(self, emit_special) -> None:
        """Generation prompt: ``<|assistant|><think>`` when thinking is on, or
        ``<|assistant|></think>`` when ``enable_thinking=False``. A subclass can
        override this to prefill a different prompt."""
        emit_special(self._assistant, -1, is_sampled=False, is_content=False)
        if getattr(self.config, "enable_thinking", True):
            emit_special(self._think, -1, is_sampled=False, is_content=False)
        else:
            emit_special(self._think_end, -1, is_sampled=False, is_content=False)

    @staticmethod
    def _ordered_tool_indices(messages: list[Message], block_start: int) -> list[int]:
        """Return one contiguous tool block in its source order."""
        block_end = block_start
        while (
            block_end + 1 < len(messages)
            and messages[block_end + 1].get("role") == "tool"
        ):
            block_end += 1
        return list(range(block_start, block_end + 1))

    def _tool_results(
        self, messages: list[Message], block_start: int
    ) -> list[tuple[int, Any]]:
        return [
            (i, messages[i].get("content"))
            for i in self._ordered_tool_indices(messages, block_start)
        ]

    def render_order(self, messages: list[Message]) -> list[int] | None:
        """See :func:`renderers.render_order`."""
        order: list[int] = []
        for i, message in enumerate(messages):
            if message.get("role") != "tool":
                order.append(i)
            elif i == 0 or messages[i - 1].get("role") != "tool":
                results = self._tool_results(messages, i)
                owners = [j for j, _ in groupby(j for j, _ in results)]
                # One message's outputs split around another's: no order reproduces it.
                if len(owners) != len(set(owners)):
                    return None
                order.extend(owners)
        return order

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
        return parse_glm(
            self._tokenizer,
            token_ids,
            stop_ids={self._endoftext, self._user, self._observation},
            think_id=self._think,
            think_end_id=self._think_end,
            tool_call_id=self._tool_call_tok,
            tool_call_end_id=self._tool_call_end_tok,
            arg_key_id=self._arg_key,
            arg_key_end_id=self._arg_key_end,
            arg_value_id=self._arg_value,
            arg_value_end_id=self._arg_value_end,
            tools=tools,
            thinking_enabled=getattr(self.config, "enable_thinking", True),
        )

    def get_stop_token_ids(self) -> list[int]:
        return [self._endoftext, self._user, self._observation]

    def bridge_to_next_turn(
        self,
        previous_prompt_ids: list[int],
        previous_completion_ids: list[int],
        new_messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        previous_multi_modal_data: MultiModalData | None = None,
    ) -> RenderedTokens | None:
        if (
            not previous_prompt_ids
            or not new_messages
            or reject_assistant_in_extension(new_messages)
        ):
            return None

        boundary = self.parse_response(
            previous_completion_ids, prompt_ids=previous_prompt_ids, tools=tools
        )
        if boundary.reasoning_complete is False:
            if any(t in self.get_stop_token_ids() for t in previous_completion_ids):
                return None
            previous_completion_ids = [*previous_completion_ids, self._think_end]

        if should_rerender_for_thinking_retention(
            self.effective_thinking_retention,
            new_messages,
        ):
            return None

        # GLM has no per-turn close token. An assistant turn ends when the
        # next turn's role marker appears, OR the model emits <|endoftext|>.
        # vLLM includes these in ``stop_token_ids`` so a clean stop leaves
        # one of {endoftext, user, observation} at the tail of
        # previous_completion_ids. Truncation means none is there yet.
        previous_ids = list(previous_prompt_ids) + list(previous_completion_ids)
        stop_ids = {self._endoftext, self._user, self._observation}
        if (
            not previous_ids[len(previous_prompt_ids) :]
            or previous_ids[-1] not in stop_ids
        ):
            # Truncation: synthesise <|endoftext|> as the canonical turn end.
            previous_ids.append(self._endoftext)

        last_prev = previous_ids[-1]

        ext: list[int] = []
        ext_indices: list[int] = []
        ext_sampled: list[bool] = []
        ext_content: list[bool] = []
        mm_placeholders = {
            modality: list(ranges)
            for modality, ranges in (
                previous_multi_modal_data.mm_placeholders
                if previous_multi_modal_data is not None
                else {}
            ).items()
        }

        # Bridge populates ``message_indices`` (relative to ``new_messages``)
        # and ``sampled_mask`` (uniformly ``False`` — every token the
        # bridge emits is template scaffolding for the next prompt, not
        # something the model sampled). ``is_content`` follows the same
        # rules as in :meth:`render` so consumers can walk the trajectory
        # and read each step's own body mask. Downstream consumers can
        # run :meth:`RenderedTokens.tokens_per_message` on the bridge
        # output to get per-new-message token counts without re-rendering.
        def emit_special(
            token_id: int,
            msg_idx: int = -1,
            *,
            is_sampled: bool = False,
            is_content: bool = False,
        ) -> None:
            if modality := self._media_tokens.get(token_id):
                mm_placeholders.setdefault(modality, []).append(
                    PlaceholderRange(offset=len(previous_ids) + len(ext), length=1)
                )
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
        ) -> None:
            for tok_id, is_content in attribute_text_segments(
                self._tokenizer, segments
            ):
                ext.append(tok_id)
                ext_indices.append(msg_idx)
                ext_sampled.append(is_sampled)
                ext_content.append(is_content)

        # The opener-token of the first new_message may also serve as
        # the close of the previous assistant turn (when the model
        # failed to sample the stop token itself and the bridge has to
        # synthesize the boundary above). Unlike :meth:`render`, the
        # bridge emits these with ``is_sampled=False, is_content=False``
        # — they are template scaffolding for the *next* step's prompt,
        # not tokens the model produced *in this* step. The RL loss
        # operates on ``previous_completion_ids`` (what the model
        # actually sampled this round); bridge tokens belong to the
        # subsequent prompt and must not be counted as "model output"
        # by downstream mask consumers. This deliberate disagreement
        # with ``render()`` reflects the SFT vs RL semantics: render's
        # masks describe what the model *should* produce given a
        # complete conversation; bridge's masks describe what it
        # *actually* produced this step.
        for i, msg in enumerate(new_messages):
            role = msg.get("role")
            if role == "user":
                # Dedup: model already emitted <|user|> as its stop token.
                if not (i == 0 and last_prev == self._user):
                    emit_special(self._user, i)
                self._emit_body(
                    msg.get("content"),
                    i,
                    emit_special=emit_special,
                    emit_text=emit_text,
                )
            elif role == "system":
                emit_special(self._system, i)
                self._emit_body(
                    msg.get("content"),
                    i,
                    emit_special=emit_special,
                    emit_text=emit_text,
                )
            elif role == "tool":
                prev_is_tool = i > 0 and new_messages[i - 1].get("role") == "tool"
                if i == 0 and last_prev == self._observation:
                    # Model already emitted <|observation|>; don't repeat.
                    pass
                elif not prev_is_tool:
                    emit_special(self._observation, i)
                emit_special(self._tool_response_tok, i)
                self._emit_tool_body(
                    msg.get("content"),
                    i,
                    tools=tools,
                    emit_special=emit_special,
                    emit_text=emit_text,
                )
                emit_special(self._tool_response_end_tok, i)
            else:
                return None

        # Generation prompt — match the gen-prompt branch of ``render()``.
        self._emit_generation_prompt(emit_special)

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
            multi_modal_data=MultiModalData(mm_placeholders=mm_placeholders)
            if mm_placeholders
            else None,
        )

    def _render_assistant(
        self,
        msg,
        msg_idx,
        content,
        last_user_index,
        *,
        emit_special,
        emit_text,
        emit_text_segments,
    ):
        reasoning_content = ""
        if isinstance(msg.get("reasoning_content"), str):
            reasoning_content = msg["reasoning_content"]
        elif "</think>" in content:
            before, after = content.split("</think>", 1)
            if "<think>" in before:
                reasoning_content = before.split("<think>")[-1].lstrip("\n")
            else:
                reasoning_content = before.lstrip("\n")
            reasoning_content = reasoning_content.rstrip("\n")
            content = after.lstrip("\n")

        # ``<|assistant|>`` is template-injected: the chat template emits
        # it as the generation prompt at inference, and the model never
        # samples it. Same for the ``<think>`` open / standalone
        # ``</think>`` separator that the template wraps around the
        # assistant body — see the per-branch comments below.
        #
        # Invariant on assistant tokens: ``is_content == sampled_mask``.
        # Every scaffold token here gets ``is_sampled=False/is_content=False``;
        # every model-sampled emit gets both True.
        emit_special(self._assistant, msg_idx, is_sampled=False, is_content=False)

        # Chat-template default: keep ``<think>`` only on the in-flight cycle
        # (post-last-user). Past-cycle assistants drop their reasoning.
        # ``clear_thinking=False`` mirrors
        # the template's per-call ``clear_thinking is defined and not
        # clear_thinking`` gate: a chat_template_kwarg surface for the
        # same behaviour, gated explicitly by the caller per render.
        include_thinking = (
            msg_idx > last_user_index or not self.config.clear_thinking
        ) and reasoning_content

        if include_thinking:
            # ``<think>`` matches the gen-prompt's trailing token at
            # inference (gen prompt = ``<|assistant|><think>``), so it's
            # template-injected scaffolding. The reasoning text and the
            # closing ``</think>`` are what the model actually samples.
            emit_special(self._think, msg_idx, is_sampled=False, is_content=False)
            emit_text(
                reasoning_content.strip(), msg_idx, is_sampled=True, is_content=True
            )
            emit_special(self._think_end, msg_idx, is_sampled=True, is_content=True)
        elif (
            self.empty_think_on_last_assistant
            and msg_idx > last_user_index
            and self.config.enable_thinking
        ):
            # GLM-5.1: wrap the last assistant with an empty <think></think>
            # even without reasoning, matching the Jinja template. With
            # ``enable_thinking=True`` the gen prompt already includes
            # ``<think>``; the model then samples ``</think>`` to close an
            # empty think block. So ``<think>`` is scaffolding,
            # ``</think>`` is sampled.
            #
            # When ``enable_thinking=False`` the GLM-5.1 template skips
            # the opening ``<think>`` for the most-recent assistant too
            # — it emits only the lone ``</think>`` separator (and the
            # gen prompt likewise switches to ``</think>``). Fall
            # through to the else branch below so we match.
            emit_special(self._think, msg_idx, is_sampled=False, is_content=False)
            emit_special(self._think_end, msg_idx, is_sampled=True, is_content=True)
        else:
            # Lone ``</think>`` separator the template injects when no
            # reasoning is rendered (historical assistants, GLM-5 default
            # with no thinking). Not sampled.
            emit_special(self._think_end, msg_idx, is_sampled=False, is_content=False)

        if content.strip():
            emit_text(content.strip(), msg_idx, is_sampled=True, is_content=True)

        # Tool calls (directly after content, no newlines). All of these
        # are the model's sampled output — both is_sampled and is_content
        # are True across the entire tool-call span.
        tool_calls = msg.get("tool_calls") or []
        for tc in tool_calls:
            func = tc.get("function") or tc
            name = func.get("name", "")
            arguments = func.get("arguments", {})

            emit_special(self._tool_call_tok, msg_idx, is_sampled=True, is_content=True)
            emit_text(name, msg_idx, is_sampled=True, is_content=True)
            # OpenAI canonical form: arguments is a JSON string. Parse it so the
            # per-argument rendering below still works.
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            if isinstance(arguments, dict):
                for arg_name, arg_value in arguments.items():
                    emit_special(
                        self._arg_key, msg_idx, is_sampled=True, is_content=True
                    )
                    emit_text(arg_name, msg_idx, is_sampled=True, is_content=True)
                    emit_special(
                        self._arg_key_end, msg_idx, is_sampled=True, is_content=True
                    )
                    emit_special(
                        self._arg_value, msg_idx, is_sampled=True, is_content=True
                    )
                    if isinstance(arg_value, str):
                        emit_text(arg_value, msg_idx, is_sampled=True, is_content=True)
                    else:
                        emit_text(
                            json.dumps(arg_value, ensure_ascii=False),
                            msg_idx,
                            is_sampled=True,
                            is_content=True,
                        )
                    emit_special(
                        self._arg_value_end, msg_idx, is_sampled=True, is_content=True
                    )
            emit_special(
                self._tool_call_end_tok, msg_idx, is_sampled=True, is_content=True
            )

    def _render_tool(
        self,
        msg_idx: int,
        content: Any,
        *,
        tools: list[ToolSpec] | None = None,
        emit_special,
        emit_text,
        emit_text_segments,
        starts_block: bool = False,
        closing_assistant_index: int | None = None,
    ) -> None:
        # Tool bodies keep their own attribution; a sampled observation
        # marker belongs to the assistant that generated it.
        # The caller supplies the block's assistant because results may
        # be reordered relative to their input-message indices.
        closes_assistant_turn = closing_assistant_index is not None

        if starts_block:
            emit_special(
                self._observation,
                closing_assistant_index
                if closing_assistant_index is not None
                else msg_idx,
                is_sampled=closes_assistant_turn,
                is_content=closes_assistant_turn,
            )

        emit_special(
            self._tool_response_tok, msg_idx, is_sampled=False, is_content=False
        )
        self._emit_tool_body(
            content,
            msg_idx,
            tools=tools,
            emit_special=emit_special,
            emit_text=emit_text,
        )
        emit_special(
            self._tool_response_end_tok, msg_idx, is_sampled=False, is_content=False
        )


class GLM51Renderer(GLM5Renderer):
    """Deterministic message → token renderer for GLM-5.1 models.

    Diverges from GLM-5 in two places:

    - The most-recent assistant turn is wrapped with an empty
      ``<think></think>`` block even when no ``reasoning_content`` is
      supplied. Historical assistants collapse to just ``</think>``.
    - Tool specs are unwrapped before serialisation: if the caller
      passes the OpenAI ``{"type":"function","function":{…}}`` envelope,
      only the inner ``function`` payload is rendered (minus
      ``defer_loading`` / ``strict`` internal keys).
    """

    empty_think_on_last_assistant = True
    _config_cls = GLM51RendererConfig

    @staticmethod
    def _format_tool_spec(tool: ToolSpec) -> str:
        spec = tool["function"] if "function" in tool else tool
        spec = {k: v for k, v in spec.items() if k not in ("defer_loading", "strict")}
        return json.dumps(spec, ensure_ascii=False)


class GLM53Renderer(GLM5Renderer):
    """Deterministic message → token renderer for GLM-5.3 models.

    GLM-5.3 adds a reasoning-effort system preamble and always starts an
    assistant generation with ``<think>``.  Its template also orders a tool
    result block by the preceding assistant's tool-call IDs.
    """

    _config_cls = GLM53RendererConfig

    @staticmethod
    def _visible_text(content: Any) -> str:
        # The GLM-5.3 template omits ``None`` content instead of rendering
        # Python's string representation (notably tool-call-only assistants).
        return "" if content is None else GLM5Renderer._visible_text(content)

    def __init__(
        self,
        tokenizer: Tokenizer,
        config: GLM53RendererConfig | None = None,
    ):
        super().__init__(tokenizer, config)
        self.effective_thinking_retention = resolve_thinking_retention(
            self.config,
            "tool_cycle" if self.config.clear_thinking else "all",
        )

    @staticmethod
    def _format_tool_spec(tool: ToolSpec) -> str:
        spec = tool["function"] if "function" in tool else tool
        spec = {k: v for k, v in spec.items() if k not in ("defer_loading", "strict")}
        return json.dumps(spec, ensure_ascii=False)

    @staticmethod
    def _prompt_tools(tools: list[ToolSpec]) -> list[ToolSpec]:
        return [
            tool
            for tool in tools
            if not (tool.get("function") or tool).get("defer_loading")
        ]

    def _emit_tool_body(
        self, content: Any, msg_idx: int, *, tools, emit_special, emit_text
    ) -> None:
        if (
            isinstance(content, list)
            and content
            and isinstance(content[0], dict)
            and content[0].get("type") == "tool_reference"
        ):
            if not tools:
                raise ValueError("Tool references require tool specifications")
            text = "<tools>\n"
            for reference in content:
                for tool in tools:
                    spec = tool.get("function") or tool
                    if spec.get("name") == reference.get("name"):
                        text += self._format_tool_spec(tool) + "\n"
            emit_text(text + "</tools>", msg_idx, is_sampled=False, is_content=False)
        else:
            super()._emit_tool_body(
                content,
                msg_idx,
                tools=tools,
                emit_special=emit_special,
                emit_text=emit_text,
            )

    def _tool_results(
        self, messages: list[Message], block_start: int
    ) -> list[tuple[int, Any]]:
        """Unpack and order tool results, retaining each input message's owner."""
        block_end = block_start
        while (
            block_end + 1 < len(messages)
            and messages[block_end + 1].get("role") == "tool"
        ):
            block_end += 1

        def identifier(obj: Mapping[str, Any]) -> str:
            return str(obj.get("tool_call_id") or obj.get("id") or "")

        results: list[tuple[int, str, Any]] = []
        for i in range(block_start, block_end + 1):
            content = messages[i].get("content")
            if _is_list_of_outputs(content):
                for entry in content:
                    entry = entry if isinstance(entry, dict) else {}
                    results.append((i, identifier(entry), entry.get("output")))
            else:
                results.append((i, identifier(messages[i]), content))

        previous = messages[block_start - 1] if block_start else {}
        calls = (
            previous.get("tool_calls") if previous.get("role") == "assistant" else None
        )
        if calls:
            call_ids = [identifier(call) for call in calls]
            result_ids = [result_id for _, result_id, _ in results]
            if (
                all(call_ids)
                and all(result_ids)
                and len(set(call_ids)) == len(call_ids)
                and len(set(result_ids)) == len(result_ids)
                and set(result_ids) <= set(call_ids)
            ):
                by_id = {result_id: (i, content) for i, result_id, content in results}
                return [by_id[call_id] for call_id in call_ids if call_id in by_id]
        return [(i, content) for i, _, content in results]

    # ``bridge_to_next_turn`` takes ``previous_tool_call_ids``; callers that hold
    # the previous assistant message should pass its tool-call IDs.
    supports_previous_tool_call_ids = True

    def bridge_to_next_turn(
        self,
        previous_prompt_ids: list[int],
        previous_completion_ids: list[int],
        new_messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        previous_multi_modal_data: MultiModalData | None = None,
        previous_tool_call_ids: Sequence[str] | None = None,
    ) -> RenderedTokens | None:
        """``previous_tool_call_ids`` are the IDs of the previous assistant
        message's tool calls, in order. The template puts the tool results that
        follow an assistant turn in that order, and the IDs cannot be recovered
        from the sampled tokens, so without them several results in a row are
        declined."""
        tool_messages = [m for m in new_messages if m.get("role") == "tool"]
        if any(_is_list_of_outputs(m.get("content")) for m in tool_messages):
            return None
        # Only the results directly after the assistant turn are ordered by its
        # calls; a later block has no assistant before it and keeps its order.
        leading = 0
        while (
            leading < len(new_messages) and new_messages[leading].get("role") == "tool"
        ):
            leading += 1
        order = list(range(len(new_messages)))
        if leading > 1:
            if previous_tool_call_ids is None:
                return None
            assistant: Message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": call_id} for call_id in previous_tool_call_ids],
            }
            results = self._tool_results([assistant, *new_messages[:leading]], 1)
            order[:leading] = [i - 1 for i, _ in results]
        reordered = order != sorted(order)
        if reordered and any(
            isinstance(new_messages[i].get("content"), list) for i in order[:leading]
        ):
            # Media of reordered results would have to be reordered with them.
            return None
        bridged = super().bridge_to_next_turn(
            previous_prompt_ids,
            previous_completion_ids,
            [new_messages[i] for i in order],
            tools=tools,
            previous_multi_modal_data=previous_multi_modal_data,
        )
        if bridged is None or not reordered:
            return bridged
        # Attribute tokens to the caller's message positions, not the rendered ones.
        return replace(
            bridged,
            message_indices=[
                order[i] if i >= 0 else i for i in bridged.message_indices
            ],
            message_tool_names=extract_message_tool_names(new_messages),
        )

    def render(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> RenderedTokens:
        rendered = super().render(
            messages, tools=tools, add_generation_prompt=add_generation_prompt
        )
        # GLM-5.3's preamble belongs immediately after ``[gMASK]<sop>``.
        prefix = [self._gmask, self._sop]
        preamble = [self._system] + self._encode(
            f"Reasoning Effort: {self.config.reasoning_effort.capitalize()}"
        )
        assert rendered.token_ids[:2] == prefix
        insertion = len(prefix)
        rendered.token_ids[insertion:insertion] = preamble
        rendered.message_indices[insertion:insertion] = [-1] * len(preamble)
        rendered.sampled_mask[insertion:insertion] = [False] * len(preamble)
        if rendered.is_content:
            rendered.is_content[insertion:insertion] = [False] * len(preamble)
        if rendered.multi_modal_data is not None:
            for ranges in rendered.multi_modal_data.mm_placeholders.values():
                for placeholder in ranges:
                    placeholder.offset += len(preamble)
        return rendered

    def _render_assistant(
        self,
        msg,
        msg_idx,
        content,
        last_user_index,
        *,
        emit_special,
        emit_text,
        emit_text_segments,
    ):
        reasoning_content = ""
        has_reasoning = False
        if isinstance(msg.get("reasoning_content"), str):
            reasoning_content = msg["reasoning_content"]
            has_reasoning = True
        elif "</think>" in content:
            before, after = content.split("</think>", 1)
            reasoning_content = before.split("<think>")[-1].strip()
            content = after.strip()
            has_reasoning = True

        emit_special(self._assistant, msg_idx, is_sampled=False, is_content=False)
        include_thinking = has_reasoning and (
            not self.config.clear_thinking or msg_idx > last_user_index
        )
        emit_special(self._think, msg_idx, is_sampled=False, is_content=False)
        if include_thinking:
            emit_text(reasoning_content, msg_idx, is_sampled=True, is_content=True)
        emit_special(self._think_end, msg_idx, is_sampled=True, is_content=True)
        if content.strip():
            emit_text(content.strip(), msg_idx, is_sampled=True, is_content=True)

        self._render_tool_calls(
            msg, msg_idx, emit_special=emit_special, emit_text=emit_text
        )

    def _render_tool_calls(self, msg, msg_idx, *, emit_special, emit_text) -> None:
        for tc in msg.get("tool_calls") or []:
            func = tc.get("function") or tc
            arguments = func.get("arguments", {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            emit_special(self._tool_call_tok, msg_idx, is_sampled=True, is_content=True)
            emit_text(func.get("name", ""), msg_idx, is_sampled=True, is_content=True)
            for arg_name, arg_value in arguments.items():
                emit_special(self._arg_key, msg_idx, is_sampled=True, is_content=True)
                emit_text(arg_name, msg_idx, is_sampled=True, is_content=True)
                emit_special(
                    self._arg_key_end, msg_idx, is_sampled=True, is_content=True
                )
                emit_special(self._arg_value, msg_idx, is_sampled=True, is_content=True)
                emit_text(
                    arg_value
                    if isinstance(arg_value, str)
                    else json.dumps(arg_value, ensure_ascii=False),
                    msg_idx,
                    is_sampled=True,
                    is_content=True,
                )
                emit_special(
                    self._arg_value_end, msg_idx, is_sampled=True, is_content=True
                )
            emit_special(
                self._tool_call_end_tok, msg_idx, is_sampled=True, is_content=True
            )


_IMAGE_TYPES = ("image", "image_url")
_UNSUPPORTED_MEDIA_TYPES = ("video", "video_url", "audio", "audio_url", "input_audio")


class GLM53FlashRenderer(GLM53Renderer):
    """Deterministic message → token renderer for GLM-5.3 Flash.

    GLM-5.3 Flash shares GLM-5.3's text template and adds images: the template
    renders each image part of a system, user or tool message as
    ``<|begin_of_image|><|image|><|end_of_image|>``.

    Renders the logical prompt (``process_multimodal=False``): one ``<|image|>``
    per image, which the inference engine expands to the image's token count
    from the raw image. Rendering with expanded placeholders and processed
    pixels (``process_multimodal=True``) is not implemented yet. Video and
    audio are not supported.
    """

    _config_cls = GLM53FlashRendererConfig
    supports_process_multimodal = True

    is_multimodal = True

    def __init__(
        self,
        tokenizer: Tokenizer,
        config: GLM53FlashRendererConfig | None = None,
    ):
        super().__init__(tokenizer, config)
        self._begin_of_image = self._token_id("<|begin_of_image|>")
        self._image = self._token_id("<|image|>")
        self._end_of_image = self._token_id("<|end_of_image|>")
        self._media_tokens = {self._image: "image"}

    @staticmethod
    def _validate_media(messages: list[Message], *, process_multimodal: bool) -> None:
        for message in messages:
            contents = (
                _tool_contents(message.get("content"))
                if message.get("role") == "tool"
                else [message.get("content")]
            )
            for content in contents:
                if not isinstance(content, list):
                    continue
                for item in content:
                    GLM53FlashRenderer._validate_media_part(
                        item,
                        role=message.get("role"),
                        process_multimodal=process_multimodal,
                    )

    @staticmethod
    def _validate_media_part(
        item: Any, *, role: str | None, process_multimodal: bool
    ) -> None:
        if not isinstance(item, dict):
            return
        kind = item.get("type")
        if kind in _UNSUPPORTED_MEDIA_TYPES:
            raise NotImplementedError(
                f"GLM53FlashRenderer does not support {kind!r} content"
            )
        if kind in _IMAGE_TYPES:
            if role not in ("system", "user", "tool"):
                raise NotImplementedError(
                    f"GLM53FlashRenderer does not support images in {role!r} messages"
                )
            if process_multimodal:
                raise NotImplementedError(
                    "GLM53FlashRenderer renders images only with "
                    "process_multimodal=False (one placeholder per image)"
                )

    def messages_in_prompt_order(self, messages: list[Message]) -> list[Message]:
        """Order raw-media inputs like the full render's tool-result blocks."""
        self._validate_media(messages, process_multimodal=False)
        ordered: list[Message] = []
        for i, message in enumerate(messages):
            if message.get("role") != "tool":
                ordered.append(message)
            elif i == 0 or messages[i - 1].get("role") != "tool":
                for j, content in self._tool_results(messages, i):
                    result = messages[j].copy()
                    result["content"] = content
                    ordered.append(result)
        return ordered

    def _emit_body(
        self, content: Any, msg_idx: int, *, emit_special, emit_text
    ) -> None:
        if not isinstance(content, list):
            super()._emit_body(
                content, msg_idx, emit_special=emit_special, emit_text=emit_text
            )
            return
        # Consecutive text parts are joined before encoding, as the template does.
        text = ""
        for item in content:
            if isinstance(item, str):
                text += item
            elif not isinstance(item, dict):
                continue
            elif item.get("type") == "text":
                text += item.get("text", "")
            elif item.get("type") in _IMAGE_TYPES:
                emit_text(text, msg_idx, is_sampled=False, is_content=True)
                text = ""
                # The placeholder stands for caller-provided image data (body
                # content); the markers around it are template scaffolding.
                emit_special(
                    self._begin_of_image, msg_idx, is_sampled=False, is_content=False
                )
                emit_special(self._image, msg_idx, is_sampled=False, is_content=True)
                emit_special(
                    self._end_of_image, msg_idx, is_sampled=False, is_content=False
                )
        emit_text(text, msg_idx, is_sampled=False, is_content=True)

    def render(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
        process_multimodal: bool = True,
    ) -> RenderedTokens:
        self._validate_media(messages, process_multimodal=process_multimodal)
        return super().render(
            messages, tools=tools, add_generation_prompt=add_generation_prompt
        )

    def bridge_to_next_turn(
        self,
        previous_prompt_ids: list[int],
        previous_completion_ids: list[int],
        new_messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        previous_tool_call_ids: Sequence[str] | None = None,
        previous_multi_modal_data: MultiModalData | None = None,
        process_multimodal: bool = True,
    ) -> RenderedTokens | None:
        self._validate_media(new_messages, process_multimodal=process_multimodal)
        return super().bridge_to_next_turn(
            previous_prompt_ids,
            previous_completion_ids,
            new_messages,
            tools=tools,
            previous_tool_call_ids=previous_tool_call_ids,
            previous_multi_modal_data=previous_multi_modal_data,
        )
