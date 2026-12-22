"""GLM-4.5 Air Renderer — hard-coded Python mirroring the GLM-4.5 Jinja chat template.

Key differences from GLM-5:
- \\n after every role marker (<|user|>\\n, <|assistant|>\\n)
- <think></think>\\n separator (vs bare </think> in GLM-5)
- Tool calls have \\n between arg tags
- Thinking disabled via /nothink appended to user content
- Gen prompt (thinking=True): just <|assistant|> (no <think>)
"""

from __future__ import annotations

import json
from typing import Any

from renderers.base import (
    Message,
    ParsedResponse,
    RenderedTokens,
    Tokenizer,
    ToolSpec,
    message_reasoning,
    reject_assistant_in_extension,
    resolve_thinking_retention,
    should_rerender_for_thinking_retention,
    unmark_prefill,
)
from renderers.configs import GLM45RendererConfig
from renderers.parsing import parse_glm
from renderers.stream import TokenRenderer, TokenStream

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
    "<tool_call>{function-name}\n"
    "<arg_key>{arg-key-1}</arg_key>\n"
    "<arg_value>{arg-value-1}</arg_value>\n"
    "<arg_key>{arg-key-2}</arg_key>\n"
    "<arg_value>{arg-value-2}</arg_value>\n"
    "...\n"
    "</tool_call>"
)


class GLM45Renderer(TokenRenderer):
    """Deterministic message → token renderer for GLM-4.5 Air models."""

    @property
    def is_prefix_stable(self) -> bool:
        """Whether full renders preserve completed conversation prefixes."""
        # Historical reasoning is stripped regardless of bridge policy.
        return False

    def __init__(
        self,
        tokenizer: Tokenizer,
        config: GLM45RendererConfig | None = None,
    ):
        self._tokenizer = tokenizer
        self.config = config or GLM45RendererConfig()
        self.effective_thinking_retention = resolve_thinking_retention(
            self.config,
            "all" if not self.config.enable_thinking else "tool_cycle",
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
        self._arg_key = self._token_id("<arg_key>")
        self._arg_key_end = self._token_id("</arg_key>")
        self._arg_value = self._token_id("<arg_value>")
        self._arg_value_end = self._token_id("</arg_value>")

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

    @staticmethod
    def _last_user_index(messages: list[Message]) -> int:
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                return i
        return -1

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

        # ── Prefix ──────────────────────────────────────────────────
        out.special(self._gmask)
        out.special(self._sop)

        # ── Tools in system prompt ──────────────────────────────────
        # The tools-header block is all scaffold by design — the tools
        # dict is recoverable from the ``tools`` argument; don't
        # re-attribute the embedded JSON specs as message body.
        if tools:
            out.special(self._system)
            tool_text = _TOOLS_HEADER
            for tool in tools:
                tool_text += json.dumps(tool, ensure_ascii=False) + "\n"
            tool_text += _TOOLS_FOOTER
            out.text(tool_text)

        # ── Compute last_user_index ─────────────────────────────────
        last_ui = self._last_user_index(messages)

        # ── Iterate messages ────────────────────────────────────────
        for i, msg in enumerate(messages):
            role = msg["role"]
            content = self._visible_text(msg.get("content", ""))

            # A user/tool role marker that closes generation belongs to
            # the preceding assistant's sampled output, not the next body.
            closes_assistant_turn = i > 0 and messages[i - 1]["role"] == "assistant"

            if role == "system":
                out.special(self._system, i)
                # ``\n`` is the scaffold separator after the role tag;
                # the body proper is the caller-provided content.
                out.segments([("\n", False), (content, True)], i)

            elif role == "user":
                out.special(
                    self._user,
                    i - 1 if closes_assistant_turn else i,
                    is_sampled=closes_assistant_turn,
                    is_content=closes_assistant_turn,
                )
                # ``\n`` is scaffold; ``content`` is body; the optional
                # ``/nothink`` suffix is scaffold the renderer injects
                # when ``enable_thinking=False``.
                user_segments: list[tuple[str, bool]] = [("\n", False), (content, True)]
                if not self.config.enable_thinking and not content.endswith("/nothink"):
                    user_segments.append(("/nothink", False))
                out.segments(user_segments, i)

            elif role == "assistant":
                start = len(out.token_ids)
                self._render_assistant(
                    out,
                    msg,
                    i,
                    content,
                    last_ui,
                )
                unmark_prefill(
                    self._tokenizer,
                    self._generation_prompt_ids(),
                    out.token_ids,
                    start,
                    out.sampled_mask,
                    out.is_content,
                )

            elif role == "tool":
                self._render_tool(
                    out,
                    messages,
                    i,
                    content,
                )

        # ── Generation prompt ───────────────────────────────────────
        if add_generation_prompt:
            for token_id in self._generation_prompt_ids():
                out.special(token_id)

        return out.rendered(messages)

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
            thinking_enabled=self.config.enable_thinking,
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

        # Same next-turn-marker scheme as GLM-5, but role markers are
        # followed by a literal ``\n`` in the prompt text.
        previous_ids = list(previous_prompt_ids) + list(previous_completion_ids)
        stop_ids = {self._endoftext, self._user, self._observation}
        if (
            not previous_ids[len(previous_prompt_ids) :]
            or previous_ids[-1] not in stop_ids
        ):
            previous_ids.append(self._endoftext)

        last_prev = previous_ids[-1]

        out = TokenStream(self._tokenizer, previous_ids)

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
            content = self._visible_text(msg.get("content", ""))
            if role == "user":
                if not (i == 0 and last_prev == self._user):
                    out.special(self._user, i)
                user_segments: list[tuple[str, bool]] = [
                    ("\n", False),
                    (content, True),
                ]
                if not self.config.enable_thinking and not content.endswith("/nothink"):
                    user_segments.append(("/nothink", False))
                out.segments(user_segments, i)
            elif role == "system":
                out.special(self._system, i)
                out.segments([("\n", False), (content, True)], i)
            elif role == "tool":
                prev_is_tool = i > 0 and new_messages[i - 1].get("role") == "tool"
                if i == 0 and last_prev == self._observation:
                    pass
                elif not prev_is_tool:
                    out.special(self._observation, i)
                out.segments(
                    [
                        ("\n<tool_response>\n", False),
                        (content, True),
                        ("\n</tool_response>", False),
                    ],
                    i,
                )
            else:
                return None

        # Generation prompt.
        for token_id in self._generation_prompt_ids():
            out.special(token_id)

        return out.rendered(new_messages)

    def _generation_prompt_ids(self) -> list[int]:
        if self.config.enable_thinking:
            return [self._assistant]
        return [
            self._assistant,
            *self._encode("\n"),
            self._think,
            self._think_end,
        ]

    def _render_assistant(
        self,
        out: TokenStream,
        msg,
        msg_idx,
        content,
        last_user_index,
    ):
        reasoning_content = ""
        if isinstance(given := message_reasoning(msg), str):
            reasoning_content = given
        elif "</think>" in content:
            before, *_, after = content.split("</think>")
            reasoning_content = before.split("<think>")[-1].strip("\n")
            content = after.lstrip("\n")

        # The generation prompt is only ``<|assistant|>`` when thinking, so the
        # model samples the newline too. Without thinking the prompt goes up to
        # ``</think>``; ``render`` takes that part out of the masks.
        #
        # The next user/tool role marker closes this assistant turn and
        # is attributed here when that later message is rendered.

        # Invariant on assistant tokens: ``is_content == sampled_mask``.
        # Every scaffold token here gets ``is_sampled=False/is_content=False``;
        # every model-sampled emit gets both True.
        out.special(self._assistant, msg_idx)
        out.text("\n", msg_idx, is_sampled=True, is_content=True)

        if msg_idx > last_user_index and reasoning_content:
            out.special(self._think, msg_idx, is_sampled=True, is_content=True)
            out.text(
                reasoning_content.strip(), msg_idx, is_sampled=True, is_content=True
            )
            out.special(self._think_end, msg_idx, is_sampled=True, is_content=True)
        else:
            out.special(self._think, msg_idx, is_sampled=True, is_content=True)
            out.special(self._think_end, msg_idx, is_sampled=True, is_content=True)

        # Tool calls — keep content + \n contiguous to preserve BPE merges
        tool_calls = msg.get("tool_calls") or []
        if content.strip() and tool_calls:
            out.text(
                "\n" + content.strip() + "\n", msg_idx, is_sampled=True, is_content=True
            )
        elif content.strip():
            out.text("\n" + content.strip(), msg_idx, is_sampled=True, is_content=True)

        for tc_idx, tc in enumerate(tool_calls):
            func = tc.get("function") or tc
            name = func.get("name", "")
            arguments = func.get("arguments", {})

            # The template opens every call with "\n<tool_call>"; only the
            # first call's "\n" is already carried by the content text above.
            if tc_idx > 0 or not content.strip():
                out.text("\n", msg_idx, is_sampled=True, is_content=True)
            out.special(self._tool_call_tok, msg_idx, is_sampled=True, is_content=True)
            out.text(name + "\n", msg_idx, is_sampled=True, is_content=True)
            # OpenAI canonical form: arguments is a JSON string. Parse it so the
            # per-argument rendering below still works.
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            if isinstance(arguments, dict):
                for arg_name, arg_value in arguments.items():
                    out.special(
                        self._arg_key, msg_idx, is_sampled=True, is_content=True
                    )
                    out.text(arg_name, msg_idx, is_sampled=True, is_content=True)
                    out.special(
                        self._arg_key_end, msg_idx, is_sampled=True, is_content=True
                    )
                    out.text("\n", msg_idx, is_sampled=True, is_content=True)
                    out.special(
                        self._arg_value, msg_idx, is_sampled=True, is_content=True
                    )
                    if isinstance(arg_value, str):
                        out.text(arg_value, msg_idx, is_sampled=True, is_content=True)
                    else:
                        out.text(
                            json.dumps(arg_value, ensure_ascii=False),
                            msg_idx,
                            is_sampled=True,
                            is_content=True,
                        )
                    out.special(
                        self._arg_value_end, msg_idx, is_sampled=True, is_content=True
                    )
                    out.text("\n", msg_idx, is_sampled=True, is_content=True)
            out.special(
                self._tool_call_end_tok, msg_idx, is_sampled=True, is_content=True
            )

    def _render_tool(
        self,
        out: TokenStream,
        messages: list[Message],
        msg_idx: int,
        content: str,
    ) -> None:
        # Tool bodies keep their own attribution; a sampled observation
        # marker belongs to the assistant that generated it.
        prev_role = messages[msg_idx - 1]["role"] if msg_idx > 0 else None
        closes_assistant_turn = prev_role == "assistant"

        if prev_role != "tool":
            out.special(
                self._observation,
                msg_idx - 1 if closes_assistant_turn else msg_idx,
                is_sampled=closes_assistant_turn,
                is_content=closes_assistant_turn,
            )

        out.segments(
            [
                ("\n<tool_response>\n", False),
                (content, True),
                ("\n</tool_response>", False),
            ],
            msg_idx,
        )
