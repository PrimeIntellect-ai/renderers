"""Qwen3-VL renderer.

Matches the model's chat template for text and images. An image is one
``<|image_pad|>`` between ``<|vision_start|>`` and ``<|vision_end|>``; the
inference engine processes it and adds as many as it needs.

BPE boundary discipline: text runs that the chat template emits
contiguously (e.g. ``"user\\n" + content_text``) must be encoded as a
single tokenizer call — otherwise BPE merges differ from the template's
output. The internal ``BufferedTokenStream`` buffers text and flushes on special
tokens (``<|im_start|>``, ``<|im_end|>``, ``<tool_response>``,
``<|vision_start|>``…), which act as atomic boundaries the template
also can't merge across.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from functools import partial
from itertools import count
from typing import Any

from renderers.reasoning import scan_reasoning, prompt_ends_in_reasoning

from renderers.base import (
    Message,
    ParsedResponse,
    RenderedTokens,
    ToolSpec,
    Tokenizer,
    reject_assistant_in_extension,
    resolve_thinking_retention,
    should_rerender_for_thinking_retention,
    trim_to_turn_close,
)
from renderers.configs import Qwen3VLRendererConfig
from renderers.parsing import parse_qwen3
from renderers.stream import BufferedTokenStream, TokenRenderer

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


# ``input_image`` is the name in OpenAI's Responses API.
IMAGE_TYPES = ("image", "image_url", "input_image")


def _is_image_part(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    t = item.get("type")
    if t in IMAGE_TYPES:
        return True
    if t is not None:
        return False
    # Untyped fallback for loosely-shaped image parts. Require a truthy
    # value: HF Arrow schema unification (Dataset.from_list over a list of
    # heterogeneous content dicts) fills missing keys with None, so any
    # text part round-tripped through a Dataset will have ``image_url: None``
    # as a key. Mere key presence isn't enough.
    return bool(item.get("image")) or bool(item.get("image_url"))


def _is_video_part(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    t = item.get("type")
    if t in ("video", "video_url"):
        return True
    if t is not None:
        return False
    return bool(item.get("video")) or bool(item.get("video_url"))


class Qwen3VLRenderer(TokenRenderer):
    """Deterministic message-to-token renderer for Qwen3-VL models.

    Constructor args:
        tokenizer: HF tokenizer for the model.
        config: Typed renderer config (see
            :class:`renderers.Qwen3VLRendererConfig`). Defaults to a
            blank config with template defaults.

    Qwen3-VL has no historical reasoning channel in this renderer. The
    default bridge policy therefore resolves to ``"all"``; explicit
    ``thinking_retention`` still controls whether the bridge is attempted.
    """

    @property
    def is_prefix_stable(self) -> bool:
        """Whether full renders preserve completed conversation prefixes."""
        return True

    def __init__(
        self,
        tokenizer: Tokenizer,
        config: Qwen3VLRendererConfig | None = None,
    ):
        self._tokenizer = tokenizer
        self.config = config or Qwen3VLRendererConfig()
        self.effective_thinking_retention = resolve_thinking_retention(
            self.config,
            "all",
        )

        self._im_start = self._token_id("<|im_start|>")
        self._im_end = self._token_id("<|im_end|>")
        self._endoftext = self._token_id("<|endoftext|>")
        self._tool_call = self._token_id("<tool_call>")
        self._tool_call_end = self._token_id("</tool_call>")
        self._tool_response = self._token_id("<tool_response>")
        self._tool_response_end = self._token_id("</tool_response>")
        self._think_end = self._token_id("</think>")
        self._vision_start = self._token_id("<|vision_start|>")
        self._vision_end = self._token_id("<|vision_end|>")
        self._image_pad = self._token_id("<|image_pad|>")
        self._video_pad = self._token_id("<|video_pad|>")

    @property
    def mm_token_type_id_map(self) -> dict[int, int]:
        """Token-id → modality marker used to build ``mm_token_type_ids``.

        The trainer's forward expects a per-token int tensor where 1 = image
        patch, 2 = video patch, 0 = anything else.
        """
        return {self._image_pad: 1, self._video_pad: 2}

    @staticmethod
    def _render_text_content(content: Any) -> str:
        """Flatten a content list to a single text string, dropping media parts.

        Used for paths where we only care about text (e.g. system role,
        assistant non-tool-call content).
        """
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    if _is_image_part(item) or _is_video_part(item):
                        continue
                    if "text" in item:
                        parts.append(item["text"])
                else:
                    raise ValueError(f"Unexpected content item: {item}")
            return "".join(parts)
        raise TypeError(f"Unexpected content type: {type(content)}")

    @staticmethod
    def _is_user_query_message(msg: Message) -> bool:
        if msg.get("role") != "user":
            return False
        content = Qwen3VLRenderer._render_text_content(msg.get("content")).strip()
        return not (
            content.startswith("<tool_response>")
            and content.endswith("</tool_response>")
        )

    def render(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> RenderedTokens:
        if not messages:
            raise ValueError("No messages provided.")

        em = BufferedTokenStream(self._tokenizer)
        # ``add_vision_id`` mirrors the Jinja's ``image_count`` /
        # ``video_count`` namespaces. Counters are 1-indexed and run
        # across the entire conversation; they increment unconditionally
        # on each image / video (the Qwen3-VL template increments first,
        # then emits ``Picture N: `` only when ``add_vision_id`` is set).
        render_media_content = partial(self._emit_media_content, em, count(1))

        # ── 1. System + tools ───────────────────────────────────────
        first_is_system = messages[0].get("role") == "system"

        if tools:
            sys_idx = 0 if first_is_system else -1
            em.set_msg_idx(sys_idx)
            em.special(self._im_start)
            # Body = system content (if any). Everything else in this
            # block — role tag, tools header / footer, JSON tool specs —
            # is scaffold. The tools dict is recoverable from the
            # ``tools`` argument; we don't re-attribute its embedded
            # JSON as message body.
            em.text("system\n")
            if first_is_system:
                sys_content = self._render_text_content(messages[0].get("content"))
                if sys_content:
                    em.text(sys_content, is_sampled=False, is_content=True)
                em.text("\n\n")
            em.text(_TOOLS_HEADER)
            for tool in tools:
                em.text("\n" + json.dumps(tool, ensure_ascii=False))
            em.text(_TOOLS_FOOTER)
            em.special(self._im_end)
            em.text("\n")
        elif first_is_system:
            em.set_msg_idx(0)
            em.special(self._im_start)
            em.text("system\n")
            sys_content = self._render_text_content(messages[0].get("content"))
            if sys_content:
                em.text(sys_content, is_sampled=False, is_content=True)
            em.special(self._im_end)
            em.text("\n")

        # ── 2. Iterate messages ─────────────────────────────────────
        for i, msg in enumerate(messages):
            role = msg["role"]

            if role == "system":
                continue

            em.set_msg_idx(i)

            if role == "user":
                em.special(self._im_start)
                em.text("user\n")
                render_media_content(msg.get("content"))
                em.special(self._im_end)
                em.text("\n")

            elif role == "assistant":
                self._render_assistant(msg, em)

            elif role == "tool":
                self._render_tool(messages, i, em, render_media_content)

            else:
                raise ValueError(f"Unexpected message role: {role}")

        # ── 3. Generation prompt ────────────────────────────────────
        if add_generation_prompt:
            em.set_msg_idx(-1)
            em.special(self._im_start)
            em.text("assistant\n")

        em.finalize()

        return em.rendered(messages)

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
    ) -> "RenderedTokens | None":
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
            tool_start_id=self._tool_call,
            tool_start_closes_reasoning=True,
        )
        if boundary.is_open:
            if any(t in self.get_stop_token_ids() for t in previous_completion_ids):
                return None
            previous_completion_ids = [*previous_completion_ids, self._think_end]

        if should_rerender_for_thinking_retention(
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

        em = BufferedTokenStream(self._tokenizer, previous_ids)

        # ``add_vision_id`` counts the images of the whole conversation.
        numbers = count(previous_ids.count(self._image_pad) + 1)
        render_media_content = partial(self._emit_media_content, em, numbers)

        em.set_msg_idx(-1)
        em.text("\n")

        for i, msg in enumerate(new_messages):
            role = msg.get("role")
            em.set_msg_idx(i)
            if role == "user":
                em.special(self._im_start)
                em.text("user\n")
                render_media_content(msg.get("content"))
                em.special(self._im_end)
                em.text("\n")
            elif role == "system":
                em.special(self._im_start)
                em.text("system\n")
                render_media_content(msg.get("content"))
                em.special(self._im_end)
                em.text("\n")
            elif role == "tool":
                self._render_tool(new_messages, i, em, render_media_content)
            else:
                return None

        em.set_msg_idx(-1)
        em.special(self._im_start)
        em.text("assistant\n")
        em.finalize()

        return em.rendered(new_messages)

    def _emit_image(
        self,
        em: BufferedTokenStream,
        numbers: Iterator[int],
        part: dict[str, Any],
    ) -> None:
        """The placeholder stands for data of the caller, so it is content."""
        number = next(numbers)
        if self.config.add_vision_id:
            em.text(f"Picture {number}: ")
        em.special(self._vision_start)
        em.special(self._image_pad, is_content=True)
        em.add_media("image", part)
        em.special(self._vision_end)

    def _emit_media_content(
        self,
        em: BufferedTokenStream,
        numbers: Iterator[int],
        content: Any,
    ) -> None:
        """Emit the content of a user, system or tool message, with its images."""
        if not isinstance(content, list):
            if not isinstance(content, str):
                content = self._render_text_content(content)
            em.text(content, is_content=True)
            return
        for item in content:
            if isinstance(item, str):
                em.text(item, is_content=True)
            elif isinstance(item, dict):
                if _is_image_part(item):
                    self._emit_image(em, numbers, item)
                elif _is_video_part(item):
                    raise NotImplementedError(
                        "Video parts are not yet supported by Qwen3VLRenderer."
                    )
                elif "text" in item:
                    em.text(item["text"], is_content=True)

    def _render_assistant(self, msg: Message, em: BufferedTokenStream) -> None:
        content = self._render_text_content(msg.get("content"))
        original_content = msg.get("content")
        tool_calls = msg.get("tool_calls") or []

        # ``<|im_start|>assistant\n`` is template-injected scaffolding —
        # at inference the chat template emits these as the generation
        # prompt and the model never samples them. Splitting the text
        # at the ``\n`` after the role tag is safe: Qwen3 BPE treats
        # ``\n`` as a token boundary. For the assistant role the
        # invariant ``is_content == sampled_mask`` holds — every sampled
        # token is body, every scaffold token isn't.
        em.special(self._im_start)
        em.text("assistant\n")

        # Body (content + tool calls) is the model-sampled portion.
        if not tool_calls:
            em.text(content, is_sampled=True, is_content=True)
        else:
            for tc_idx, tc in enumerate(tool_calls):
                if tc_idx == 0:
                    separator = "\n" if original_content else ""
                    em.text(content + separator, is_sampled=True, is_content=True)
                else:
                    em.text("\n", is_sampled=True, is_content=True)

                func = tc.get("function") or tc
                name = func.get("name", "")
                arguments = func.get("arguments", {})
                args_str = (
                    arguments
                    if isinstance(arguments, str)
                    else json.dumps(arguments, ensure_ascii=False)
                )

                em.special(self._tool_call, is_sampled=True, is_content=True)
                em.text(
                    '\n{"name": "' + name + '", "arguments": ' + args_str + "}\n",
                    is_sampled=True,
                    is_content=True,
                )
                em.special(self._tool_call_end, is_sampled=True, is_content=True)

        # ``<|im_end|>`` is the model's stop signal — it samples this to
        # end its turn (and counts as part of its body). The trailing
        # ``\n`` is template-appended between turns and never sampled.
        em.special(self._im_end, is_sampled=True, is_content=True)
        em.text("\n")

    def _render_tool(
        self,
        messages: list[Message],
        msg_idx: int,
        em: BufferedTokenStream,
        render_media_content,
    ) -> None:
        # Tool messages are conversation history injected by the runtime
        # between assistant turns — the model never samples any of these
        # tokens, so every emission is is_sampled=False. The
        # ``content`` body bytes get ``is_content=True`` (via
        # ``render_media_content``); everything else — the
        # ``<|im_start|>user`` wrap, inter-section ``\n``s, and the
        # ``<|tool_response>`` specials — is scaffold.
        prev_is_tool = msg_idx > 0 and messages[msg_idx - 1]["role"] == "tool"
        next_is_tool = (
            msg_idx + 1 < len(messages) and messages[msg_idx + 1]["role"] == "tool"
        )

        if not prev_is_tool:
            em.special(self._im_start)
            em.text("user")

        em.text("\n")
        em.special(self._tool_response)
        em.text("\n")
        render_media_content(messages[msg_idx].get("content"))
        em.text("\n")
        em.special(self._tool_response_end)

        if not next_is_tool:
            em.special(self._im_end)
            em.text("\n")
