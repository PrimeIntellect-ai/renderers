"""Inkling renderer — ``thinkingmachines/Inkling`` and ``Inkling-Small``.

The messages are rendered by :mod:`renderers.inkling_messages`, which Inkling 2
shares. This module adds images and audio, bridging and parsing.

The generation prompt ends with ``<|message_model|>``, so the model doesn't
sample the first token of its turn. It ends its turn with
``<|content_model_end_sampling|>``, which is also the EOS token.

An image or audio clip is only the marker that starts it, such as
``<|content_image|>``. vLLM looks for that and adds the placeholders after it.
The model's own template has one placeholder there.
"""

from __future__ import annotations

from typing import Any

from renderers.reasoning import prompt_ends_in_reasoning

from renderers.base import (
    Message,
    ParsedResponse,
    RenderedTokens,
    ToolSpec,
    Tokenizer,
    resolve_thinking_retention,
    should_rerender_for_thinking_retention,
    trim_to_turn_close,
)
from renderers.configs import INKLING_EFFORT_MAP, InklingRendererConfig
from renderers.inkling_messages import InklingMessageRenderer
from renderers.parsing import parse_inkling
from renderers.stream import TokenStream


class InklingRenderer(InklingMessageRenderer):
    """Deterministic renderer for both Thinking Machines Inkling checkpoints.

    Matches ``tml-renderers``, and vLLM for images and audio.
    """

    _prompt_opens_turn = True

    def __init__(
        self,
        tokenizer: Tokenizer,
        config: InklingRendererConfig | None = None,
    ):
        self.config = config or InklingRendererConfig()
        effort = self.config.reasoning_effort
        super().__init__(
            tokenizer,
            INKLING_EFFORT_MAP[effort.strip()]
            if isinstance(effort, str)
            else float(effort),
        )
        # Inkling always renders historical reasoning (the template has no
        # history-dropping knob), so the effective bridge policy is "all".
        self.effective_thinking_retention = resolve_thinking_retention(
            self.config, "all"
        )

        self._content_image = self._token_id("<|content_image|>")
        self._content_audio_input = self._token_id("<|content_audio_input|>")
        self._audio_end = self._token_id("<|audio_end|>")
        self._image_pad = self._token_id("<|unused_200054|>")
        # eos: the model closes its turn with <|content_model_end_sampling|>.
        self._endoftext = self._try_token_id("<|endoftext|>")

    @property
    def mm_token_type_id_map(self) -> dict[int, int]:
        """The tokens of an image. Only the first one is in the prompt. vLLM
        adds the others, and counts the first one to the image as well.

        Audio is missing because the map knows only images and videos.
        """
        return {self._content_image: 1, self._image_pad: 1}

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def render(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> RenderedTokens:
        out = TokenStream(self._tokenizer, encode=self._encode)
        self._add_conversation(out, messages, tools)
        if add_generation_prompt:
            out.special(self._roles["assistant"])
        return out.rendered(messages)

    def parse_response(
        self,
        token_ids: list[int],
        *,
        tools: list[ToolSpec] | None = None,  # noqa: ARG002 — args are native JSON, no schema coercion
        prompt_ids: list[int] | None = None,
    ) -> ParsedResponse:
        return parse_inkling(
            self._tokenizer,
            token_ids,
            stop_ids=set(self.get_stop_token_ids()),
            message_model_id=self._roles["assistant"],
            content_text_id=self._text,
            content_thinking_id=self._thinking,
            invoke_json_id=self._tool_json,
            invoke_text_id=self._tool_text,
            end_message_id=self._end_message,
            prefilled_thinking=prompt_ends_in_reasoning(
                self._tokenizer,
                prompt_ids,
                open_marker="<|content_thinking|>",
                close_marker="<|end_message|>",
                stop_ids={
                    *self.get_stop_token_ids(),
                    self._end_message,
                    self._text,
                },
                initial_only=False,
            ),
        )

    def get_stop_token_ids(self) -> list[int]:
        stop = [self._end_sampling]
        if self._endoftext is not None:
            stop.append(self._endoftext)
        return stop

    def _add_media(
        self, out: TokenStream, kind: str, part: Any, index: int, *, sampled: bool
    ) -> None:
        if kind not in ("image", "audio"):
            raise NotImplementedError(f"InklingRenderer does not support {kind} parts.")
        image = kind == "image"
        marker = self._content_image if image else self._content_audio_input
        out.special(marker, index, is_sampled=sampled, is_content=True)
        out.add_media(kind, part)
        if not image:
            out.special(self._audio_end, index, is_sampled=sampled, is_content=sampled)

    def bridge_to_next_turn(
        self,
        previous_prompt_ids: list[int],
        previous_completion_ids: list[int],
        new_messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
    ) -> "RenderedTokens | None":
        if (
            not previous_prompt_ids
            or not new_messages
            or any(
                m.get("role") not in ("user", "system", "tool") for m in new_messages
            )
        ):
            return None

        completion_end = next(
            (
                i
                for i, t in enumerate(previous_completion_ids)
                if t in self.get_stop_token_ids()
            ),
            len(previous_completion_ids),
        )
        tail = [*previous_prompt_ids, *previous_completion_ids[:completion_end]]
        segment_start = next(
            (
                i + 1
                for i in range(len(tail) - 1, -1, -1)
                if tail[i] == self._end_message
            ),
            0,
        )
        segment = tail[segment_start:]
        if segment and segment[0] == self._roles["assistant"]:
            segment = segment[1:]
        # A tool-call opener ends an unclosed thinking segment (parse_inkling).
        if segment and segment[0] == self._thinking and self._tool_json not in segment:
            if completion_end != len(previous_completion_ids):
                return None
            previous_completion_ids = [*previous_completion_ids, self._end_message]

        if should_rerender_for_thinking_retention(
            self.effective_thinking_retention, new_messages
        ):
            return None

        # A tool message whose name would be recovered from a prior-turn
        # assistant tool-call id can't be resolved from ``new_messages`` alone
        # (assistants are excluded), so a bridge would diverge from a full
        # re-render — refuse and let the caller re-render.
        for msg in new_messages:
            if (
                msg.get("role") == "tool"
                and not msg.get("name")
                and msg.get("tool_call_id")
            ):
                return None

        # Prior assistant turn closes with <|content_model_end_sampling|>;
        # synthesise it on a truncated completion.
        close_ids: set[int] = {self._end_sampling}
        if self._endoftext is not None:
            close_ids.add(self._endoftext)
        previous_ids = trim_to_turn_close(
            previous_prompt_ids,
            previous_completion_ids,
            close_ids,
            synthesize_close=self._end_sampling,
        )
        if previous_ids is None:
            return None

        out = TokenStream(self._tokenizer, previous_ids, encode=self._encode)
        for i, msg in enumerate(new_messages):
            self._add_message(out, msg, i, None)
        out.special(self._roles["assistant"])

        return out.rendered(new_messages)
