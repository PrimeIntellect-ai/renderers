"""Qwen4 Renderer — hard-coded Python mirroring ``encoding_qwen4.Qwen4ChatEncoder``.

Produces token-for-token identical output to ``Qwen4Tokenizer.apply_chat_template()``
while also tracking per-token message attribution, sampled masks, and multimodal
placeholders.

Key protocol properties:
- Segment-level anti-injection encoding: protocol scaffolding is tokenized with
  ``allow_special=True`` while message/tool data is tokenized with
  ``allow_special=False`` via ``tokenizer.tokenize_segment(...)``.
- Dedicated leading system turn ``Reasoning effort is set to {effort}.``
  (with ``xhigh``, ``high`` [default], ``low``, ``off``; tools attach here).
  Caller ``system`` and ``developer`` messages render as separate ``system`` turns.
- Dedicated ``tool`` role turns (no ``<tool_response>`` wrappers), with
  consecutive tool results sorted to match the preceding assistant's
  ``tool_calls[].id`` order.
- Compact ``<think>{reasoning}</think>{content}`` with no extra padding
  newlines; generation prompt ends with ``<think>`` (or ``<think></think>``
  when thinking is off).
- XML-ish ``<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>``
  directly concatenated after content and between calls.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from renderers.base import (
    TRUSTED_REVISIONS,
    Message,
    MultiModalData,
    ParsedResponse,
    RenderedTokens,
    Tokenizer,
    ToolSpec,
    _require_transformers,
    load_json,
    message_reasoning,
    reject_assistant_in_extension,
    resolve_thinking_retention,
    should_rerender_for_thinking_retention,
    trim_to_turn_close,
)
from renderers.configs import Qwen4RendererConfig
from renderers.parsing import parse_qwen4
from renderers.qwen3_vl import (
    IMAGE_TYPES,
    _image_hash,
    _load_pil_image,
    _store_image,
)
from renderers.reasoning import prompt_ends_in_reasoning, scan_reasoning
from renderers.stream import TokenRenderer, TokenStream

_IM_START = "<|im_start|>"
_IM_END = "<|im_end|>"
_ENDOFTEXT = "<|endoftext|>"
_TOOL_CALL_O = "<tool_call>"
_TOOL_CALL_C = "</tool_call>"
_THINK_O = "<think>"
_THINK_C = "</think>"
_VISION_START = "<|vision_start|>"
_VISION_END = "<|vision_end|>"
_IMAGE_PAD = "<|image_pad|>"
_VIDEO_PAD = "<|video_pad|>"
_AUDIO_START = "<|audio_start|>"
_AUDIO_END = "<|audio_end|>"
_AUDIO_PAD = "<|audio_pad|>"

_SUPPORTED_ROLES = ("system", "user", "assistant", "tool")

_TOOLS_PROSE_1 = (
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
)
_TOOLS_PROSE_2 = (
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
)
_TOOLS_EXAMPLE_BODY = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"


@dataclass
class _ContentItem:
    kind: str  # "text" | "image" | "video" | "audio"
    text: str = ""
    part: dict[str, Any] | None = None
    allow_special: bool = False


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _normalize_role(role: Any) -> str:
    if role == "developer":
        return "system"
    if role not in _SUPPORTED_ROLES:
        raise ValueError(
            f"unsupported message role: {role!r}, expected {_SUPPORTED_ROLES}"
        )
    return str(role)


def _normalize_tools(tools: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    if not tools:
        return []
    out: list[dict[str, Any]] = []
    for tool in tools:
        if isinstance(tool, Mapping):
            t = dict(tool)
            if t.get("type") == "function" and "function" in t:
                out.append(t)
            elif "function" in t:
                out.append({"type": "function", "function": t["function"]})
            else:
                out.append({"type": "function", "function": t})
        else:
            raise ValueError(f"unsupported tool spec: {tool!r}")
    return out


def _tool_call_id_index(tool_calls: Any) -> dict[str, int]:
    """Map call IDs to 1-based positions, keeping first occurrence on duplicates."""
    index: dict[str, int] = {}
    if not isinstance(tool_calls, list):
        return index
    for position, tool_call in enumerate(tool_calls, start=1):
        if not isinstance(tool_call, Mapping):
            continue
        call_id = tool_call.get("id")
        if call_id is None:
            continue
        key = str(call_id)
        if key not in index:
            index[key] = position
    return index


def _message_render_order(messages: Sequence[Message]) -> list[int]:
    """Return message indices in the order ``Qwen4ChatEncoder`` emits them.

    Consecutive ``tool`` runs are stably sorted to match the preceding
    assistant's ``tool_calls[].id`` order; any run with an unresolved call ID
    stays in its original order.
    """
    order: list[int] = []
    id_index: dict[str, int] = {}
    i, n = 0, len(messages)
    while i < n:
        msg = messages[i]
        role = msg.get("role")
        if role == "assistant":
            id_index = _tool_call_id_index(msg.get("tool_calls"))
            order.append(i)
            i += 1
            continue
        if role != "tool":
            order.append(i)
            i += 1
            continue
        run: list[tuple[int | None, int, int]] = []
        off = 0
        unresolved = False
        while i < n and messages[i].get("role") == "tool":
            tm = messages[i]
            cid = tm.get("tool_call_id", tm.get("id"))
            pos = id_index.get(str(cid)) if cid is not None else None
            if pos is None:
                unresolved = True
            run.append((pos, off, i))
            off += 1
            i += 1
        if unresolved:
            order.extend(orig_idx for _, _, orig_idx in run)
        else:
            run.sort(key=lambda item: (item[0] or 0, item[1]))
            order.extend(orig_idx for _, _, orig_idx in run)
    return order


def _has_multi_tool_run(messages: Sequence[Message]) -> bool:
    run_len = 0
    for msg in messages:
        if msg.get("role") == "tool":
            run_len += 1
            if run_len > 1:
                return True
        else:
            run_len = 0
    return False


def _tc_fields(tool_call: Mapping[str, Any]) -> tuple[str, Any]:
    fn = tool_call.get("function")
    if isinstance(fn, Mapping):
        return str(fn.get("name", "")), fn.get("arguments")
    return str(tool_call.get("name", "")), tool_call.get("arguments")


def _normalize_arguments(arguments: Any) -> list[tuple[str, Any]]:
    if arguments is None:
        return []
    if isinstance(arguments, str):
        stripped = arguments.strip()
        if not stripped:
            return []
        try:
            arguments = load_json(stripped)
        except ValueError as exc:
            raise ValueError(f"tool arguments not valid JSON: {arguments!r}") from exc
    if isinstance(arguments, Mapping):
        return list(arguments.items())
    if isinstance(arguments, list):
        pairs: list[tuple[str, Any]] = []
        for item in arguments:
            if isinstance(item, Mapping):
                pairs.extend(item.items())
            else:
                raise ValueError(f"list argument element must be dict, got {item!r}")
        return pairs
    raise ValueError(f"unsupported arguments type: {type(arguments)}")


def _reasoning_to_text(reasoning: Any) -> str:
    if reasoning is None:
        return ""
    if isinstance(reasoning, str):
        return reasoning
    if isinstance(reasoning, list):
        out: list[str] = []
        for part in reasoning:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, Mapping) and part.get("type") in (None, "text"):
                out.append(str(part.get("text", "")))
            else:
                out.append(_as_text(part))
        return "".join(out)
    return _as_text(reasoning)


def _extract_content_items(content: Any) -> list[_ContentItem]:
    if content is None:
        return []
    if isinstance(content, str):
        return [_ContentItem("text", text=content)] if content else []
    if isinstance(content, list):
        items: list[_ContentItem] = []
        for part in content:
            if isinstance(part, str):
                if part:
                    items.append(_ContentItem("text", text=part))
                continue
            if not isinstance(part, Mapping):
                raise ValueError(f"unsupported content part: {part!r}")
            ptype = part.get("type")
            if ptype == "text":
                text = part.get("text", "")
                if text:
                    items.append(_ContentItem("text", text=text))
            elif ptype in IMAGE_TYPES:
                items.append(_ContentItem("image", part=dict(part), allow_special=True))
            elif ptype in ("video", "video_url"):
                items.append(_ContentItem("video", part=dict(part), allow_special=True))
            elif ptype in ("audio", "audio_url"):
                items.append(_ContentItem("audio", part=dict(part), allow_special=True))
            else:
                raise ValueError(f"unsupported content part type: {ptype!r}")
        return items
    text = _as_text(content)
    return [_ContentItem("text", text=text)] if text else []


def _trim_assistant_content_items(items: list[_ContentItem]) -> None:
    """Trim outer whitespace on leading/trailing text items, stopping at media."""
    for item in items:
        if item.allow_special:
            break
        if not item.text:
            continue
        item.text = item.text.lstrip()
        if item.text:
            break
    for item in reversed(items):
        if item.allow_special:
            break
        if not item.text:
            continue
        item.text = item.text.rstrip()
        if item.text:
            break


def _is_user_query(msg: Message) -> bool:
    return msg.get("role") == "user"


class _Qwen4Stream(TokenStream):
    """In ``text``, special tokens stay text. ``control`` writes the real ones."""

    def __init__(
        self,
        renderer: Qwen4Renderer,
        previous_ids: Sequence[int] = (),
        previous_media: MultiModalData | None = None,
    ) -> None:
        super().__init__(
            renderer._tokenizer,
            previous_ids,
            previous_media,
            encode=renderer._encode_data,
        )
        self._encode_control = renderer._encode_special

    def control(
        self,
        text: str,
        msg_idx: int = -1,
        *,
        is_sampled: bool = False,
        is_content: bool = False,
    ) -> None:
        ids = self._encode_control(text)
        self.ids(ids, msg_idx, is_sampled=is_sampled, is_content=is_content)


class Qwen4Renderer(TokenRenderer):
    """Deterministic message-to-token renderer for Qwen4 models."""

    supports_process_multimodal = True
    supports_previous_tool_call_ids = True
    _config_cls: type = Qwen4RendererConfig

    @property
    def is_prefix_stable(self) -> bool:
        """Whether full renders preserve completed conversation prefixes."""
        return bool(self.config.preserve_thinking)

    def render_order(self, messages: list[Message]) -> list[int] | None:
        """See :func:`renderers.render_order`."""
        return _message_render_order(messages)

    def __init__(
        self,
        tokenizer: Tokenizer,
        config: Qwen4RendererConfig | None = None,
        *,
        processor: Any = None,
    ):
        self._tokenizer = tokenizer
        self._processor = processor
        self._image_processor: Any = None
        self.config = config or Qwen4RendererConfig()
        self._reasoning_effort = self.config.effective_reasoning_effort

        implied_retention = (
            "all"
            if (self.config.preserve_thinking or self._reasoning_effort == "off")
            else "tool_cycle"
        )
        self.effective_thinking_retention = resolve_thinking_retention(
            self.config,
            implied_retention,
        )

        self._im_start = self._token_id(_IM_START)
        self._im_end = self._token_id(_IM_END)
        self._endoftext = self._token_id(_ENDOFTEXT)
        self._think = self._token_id(_THINK_O)
        self._think_end = self._token_id(_THINK_C)
        self._tool_call = self._token_id(_TOOL_CALL_O)
        self._tool_call_end = self._token_id(_TOOL_CALL_C)
        self._vision_start = self._token_id(_VISION_START)
        self._vision_end = self._token_id(_VISION_END)
        self._image_pad = self._token_id(_IMAGE_PAD)
        self._video_pad = self._token_id(_VIDEO_PAD)
        self._audio_start = self._token_id(_AUDIO_START)
        self._audio_end = self._token_id(_AUDIO_END)
        self._audio_pad = self._token_id(_AUDIO_PAD)

        self._image_cache: dict[str, tuple[Any, int]] = {}

    @property
    def mm_token_type_id_map(self) -> dict[int, int]:
        """Token-id to modality marker (1 = image, 2 = video)."""
        return {self._image_pad: 1, self._video_pad: 2}

    def _encode_special(self, text: str) -> list[int]:
        """Encode protocol scaffolding with special tokens recognized."""
        if not text:
            return []
        tokenize_segment = getattr(self._tokenizer, "tokenize_segment", None)
        if callable(tokenize_segment):
            return list(tokenize_segment(text, allow_special=True))
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def _encode_data(self, text: str) -> list[int]:
        """Encode message/tool data with special tokens disallowed (anti-injection)."""
        if not text:
            return []
        tokenize_segment = getattr(self._tokenizer, "tokenize_segment", None)
        if callable(tokenize_segment):
            return list(tokenize_segment(text, allow_special=False))
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def _get_image_processor(self):
        if self._image_processor is not None:
            return self._image_processor
        if self._processor is not None:
            self._image_processor = getattr(
                self._processor, "image_processor", self._processor
            )
            return self._image_processor
        name = getattr(self._tokenizer, "name_or_path", None)
        if not name:
            raise RuntimeError(
                "Qwen4Renderer needs an image processor to render image parts. "
                "Pass `processor=...` to the constructor, or load the tokenizer "
                "with a known name_or_path."
            )
        transformers = _require_transformers("Auto-loading a Qwen4 image processor")
        kwargs: dict[str, Any] = {}
        revision = TRUSTED_REVISIONS.get(name)
        if revision is not None:
            kwargs["revision"] = revision
        self._image_processor = transformers.AutoImageProcessor.from_pretrained(
            name, **kwargs
        )
        return self._image_processor

    def _process_image(self, part: dict[str, Any]):
        pil = _load_pil_image(part)
        image_hash = _image_hash(pil)
        cached = self._image_cache.get(image_hash)
        if cached is not None:
            out, num_image_tokens = cached
            return pil, out, num_image_tokens, image_hash
        image_processor = self._get_image_processor()
        out = image_processor(images=[pil], return_tensors="np")
        grid_thw = out["image_grid_thw"][0]
        merge_size = image_processor.merge_size
        num_image_tokens = int(grid_thw.prod()) // (merge_size * merge_size)
        _store_image(
            self._image_cache,
            image_hash,
            (out, num_image_tokens),
            self.config.image_cache_max,
        )
        return pil, out, num_image_tokens, image_hash

    def _emit_image(
        self,
        out: _Qwen4Stream,
        process_multimodal: bool,
        part: dict[str, Any],
        msg_idx: int,
        *,
        is_content: bool,
    ) -> None:
        n = 1
        features = image_hash = None
        if process_multimodal:
            _, features, n, image_hash = self._process_image(part)
        out.special(self._vision_start, msg_idx)
        out.ids([self._image_pad] * n, msg_idx, is_content=is_content)
        if features is not None and image_hash is not None:
            item = {k: features[k] for k in ("pixel_values", "image_grid_thw")}
            out.add_media("image", image_hash, item, tokens=n)
        else:
            out.add_placeholder("image", part)
        out.special(self._vision_end, msg_idx)

    def _emit_content_items(
        self,
        out: _Qwen4Stream,
        process_multimodal: bool,
        items: list[_ContentItem],
        msg_idx: int,
        *,
        is_sampled: bool = False,
    ) -> None:
        for item in items:
            if item.kind == "text":
                out.text(item.text, msg_idx, is_sampled=is_sampled, is_content=True)
                continue
            assert item.part is not None
            if item.kind == "image":
                # The model never samples media, in any role.
                self._emit_image(
                    out,
                    process_multimodal,
                    item.part,
                    msg_idx,
                    is_content=not is_sampled,
                )
            elif item.kind == "video":
                if process_multimodal:
                    raise NotImplementedError(
                        "Video parts are not yet supported by Qwen4Renderer."
                    )
                out.special(self._vision_start, msg_idx)
                out.special(self._video_pad, msg_idx)
                out.add_placeholder("video", item.part)
                out.special(self._vision_end, msg_idx)
            elif item.kind == "audio":
                out.special(self._audio_start, msg_idx)
                out.special(self._audio_pad, msg_idx)
                if not process_multimodal:
                    out.add_placeholder("audio", item.part)
                out.special(self._audio_end, msg_idx)

    def _emit_generation_prompt(self, out: _Qwen4Stream) -> None:
        out.control(f"{_IM_START}assistant\n")
        out.control(_THINK_O)
        if self._reasoning_effort == "off":
            out.control(_THINK_C)

    def render(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
        process_multimodal: bool = True,
    ) -> RenderedTokens:
        out = _Qwen4Stream(self)

        # Validate all roles upfront (matching Qwen4ChatEncoder.normalize_messages).
        roles = [_normalize_role(m.get("role")) for m in messages]
        tools_norm = _normalize_tools(tools)

        # ── 1. Synthetic leading system turn (reasoning effort + optional tools) ──
        out.control(f"{_IM_START}system\n")
        out.text(f"Reasoning effort is set to {self._reasoning_effort}.")
        if tools_norm:
            out.control("\n\n")
            out.control(_TOOLS_PROSE_1)
            for tool in tools_norm:
                out.text(json.dumps(tool, ensure_ascii=False))
                out.control("\n")
            out.control(_TOOLS_PROSE_2)
            out.control(f"{_TOOL_CALL_O}\n")
            out.text(_TOOLS_EXAMPLE_BODY)
            out.control(_TOOL_CALL_C)
        out.control(f"{_IM_END}\n")

        # ── 2. Reasoning history boundary and tool-result render order ────
        last_user = next(
            (idx for idx in range(len(roles) - 1, -1, -1) if roles[idx] == "user"),
            -1,
        )
        order = _message_render_order(messages)
        thinking_off = self._reasoning_effort == "off"

        # ── 3. Render messages in protocol order with caller-relative indices ─
        for orig_idx in order:
            msg = messages[orig_idx]
            role = roles[orig_idx]

            if role == "system":
                out.control(f"{_IM_START}system\n", orig_idx)
                self._emit_content_items(
                    out,
                    process_multimodal,
                    _extract_content_items(msg.get("content")),
                    orig_idx,
                )
                out.control(f"{_IM_END}\n", orig_idx)

            elif role == "user":
                out.control(f"{_IM_START}user\n", orig_idx)
                self._emit_content_items(
                    out,
                    process_multimodal,
                    _extract_content_items(msg.get("content")),
                    orig_idx,
                )
                out.control(f"{_IM_END}\n", orig_idx)

            elif role == "tool":
                out.control(f"{_IM_START}tool\n", orig_idx)
                self._emit_content_items(
                    out,
                    process_multimodal,
                    _extract_content_items(msg.get("content")),
                    orig_idx,
                )
                out.control(f"\n{_IM_END}\n", orig_idx)

            elif role == "assistant":
                out.control(f"{_IM_START}assistant\n", orig_idx)
                content_items = _extract_content_items(msg.get("content"))
                _trim_assistant_content_items(content_items)

                if not self.config.preserve_thinking and orig_idx < last_user:
                    reasoning_text = ""
                else:
                    reasoning_text = _reasoning_to_text(message_reasoning(msg)).strip()

                # Prefilled <think> (and </think> when thinking is off with empty
                # reasoning) carry no training loss and are not model-sampled.
                out.control(_THINK_O, orig_idx)
                if reasoning_text:
                    out.text(reasoning_text, orig_idx, is_sampled=True, is_content=True)
                think_close_sampled = not (thinking_off and not reasoning_text)
                out.control(
                    _THINK_C,
                    orig_idx,
                    is_sampled=think_close_sampled,
                    is_content=think_close_sampled,
                )

                if content_items:
                    self._emit_content_items(
                        out,
                        process_multimodal,
                        content_items,
                        orig_idx,
                        is_sampled=True,
                    )

                for tc in msg.get("tool_calls") or []:
                    name, arguments = _tc_fields(tc)
                    pairs = _normalize_arguments(arguments)
                    body_parts = ["<function=", name, ">\n"]
                    for key, value in pairs:
                        body_parts.extend(
                            (
                                "<parameter=",
                                _as_text(key),
                                ">\n",
                                _as_text(value),
                                "\n</parameter>\n",
                            )
                        )
                    body_parts.append("</function>\n")
                    out.control(
                        f"{_TOOL_CALL_O}\n",
                        orig_idx,
                        is_sampled=True,
                        is_content=True,
                    )
                    out.text(
                        "".join(body_parts),
                        orig_idx,
                        is_sampled=True,
                        is_content=True,
                    )
                    out.control(
                        _TOOL_CALL_C,
                        orig_idx,
                        is_sampled=True,
                        is_content=True,
                    )

                out.control(_IM_END, orig_idx, is_sampled=True, is_content=True)
                out.control("\n", orig_idx)

        # ── 4. Generation prompt ──────────────────────────────────────────
        if add_generation_prompt:
            self._emit_generation_prompt(out)

        return out.rendered(messages)

    def parse_response(
        self,
        token_ids: list[int],
        *,
        tools: list[ToolSpec] | None = None,
        prompt_ids: list[int] | None = None,
    ) -> ParsedResponse:
        return parse_qwen4(
            self._tokenizer,
            token_ids,
            stop_ids={self._im_end, self._endoftext},
            think_id=self._think,
            think_end_id=self._think_end,
            tool_call_id=self._tool_call,
            tool_call_end_id=self._tool_call_end,
            tools=tools,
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
        tools: list[ToolSpec] | None = None,  # noqa: ARG002
        previous_multi_modal_data: MultiModalData | None = None,
        previous_tool_call_ids: Sequence[str] | None = None,
        process_multimodal: bool = True,
    ) -> RenderedTokens | None:
        """Extend ``previous_prompt_ids + previous_completion_ids`` with ``new_messages``.

        ``previous_tool_call_ids`` are the IDs of the previous assistant message's
        tool calls, in order. Because Qwen4 sorts consecutive tool results to
        match those IDs (and they cannot be recovered from sampled tokens alone),
        a multi-tool extension without ``previous_tool_call_ids`` returns ``None``.
        """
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
            open_id=self._think,
            close_id=self._think_end,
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
            is_user_query=_is_user_query,
        ):
            return None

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
            {self._im_end, self._endoftext},
            synthesize_close=self._im_end,
        )
        if previous_ids is None:
            return None

        out = _Qwen4Stream(
            self,
            previous_ids,
            previous_multi_modal_data if process_multimodal else None,
        )

        # Trailing newline after the previous assistant's <|im_end|>.
        out.control("\n")

        for orig_idx in order:
            msg = new_messages[orig_idx]
            try:
                role = _normalize_role(msg.get("role"))
            except ValueError:
                return None

            if role == "user":
                out.control(f"{_IM_START}user\n", orig_idx)
                self._emit_content_items(
                    out,
                    process_multimodal,
                    _extract_content_items(msg.get("content")),
                    orig_idx,
                )
                out.control(f"{_IM_END}\n", orig_idx)
            elif role == "system":
                out.control(f"{_IM_START}system\n", orig_idx)
                self._emit_content_items(
                    out,
                    process_multimodal,
                    _extract_content_items(msg.get("content")),
                    orig_idx,
                )
                out.control(f"{_IM_END}\n", orig_idx)
            elif role == "tool":
                out.control(f"{_IM_START}tool\n", orig_idx)
                self._emit_content_items(
                    out,
                    process_multimodal,
                    _extract_content_items(msg.get("content")),
                    orig_idx,
                )
                out.control(f"\n{_IM_END}\n", orig_idx)
            else:
                return None

        self._emit_generation_prompt(out)

        return out.rendered(new_messages)


__all__ = ["Qwen4Renderer"]
