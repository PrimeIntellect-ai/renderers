"""Inkling renderer — ``thinkingmachines/Inkling`` and ``Inkling-Small``.

The messages are rendered by :mod:`renderers.inkling_messages`, which Inkling 2
shares. This module adds images and audio, bridging and parsing.

The generation prompt ends with ``<|message_model|>``, so the model doesn't
sample the first token of its turn. It ends its turn with
``<|content_model_end_sampling|>``, which is also the EOS token.

Multimodal parity matches the native ``InklingProcessor`` (transformers
≥ 5.14): the template emits a single placeholder per media item, and the
processor **expands** it — image → ``num_patches`` copies of ``<|unused_200054|>``,
audio → one ``<|unused_200053|>`` per mel frame. This renderer expands the same
way (counts taken straight from the processor) and ships ``pixel_values`` /
``audio_input_ids`` in :class:`~renderers.base.MultiModalData`. The processor is
a native transformers class, so it loads with **no** ``trust_remote_code``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import numpy as np
from renderers.reasoning import prompt_ends_in_reasoning

from renderers.base import (
    Message,
    MultiModalData,
    ParsedResponse,
    RenderedTokens,
    ToolSpec,
    Tokenizer,
    _require_transformers,
    resolve_thinking_retention,
    should_rerender_for_thinking_retention,
    trim_to_turn_close,
)
from renderers.configs import INKLING_EFFORT_MAP, InklingRendererConfig
from renderers.inkling_messages import InklingMessageRenderer
from renderers.parsing import parse_inkling
from renderers.qwen3_vl import _image_hash, _load_pil_image, _store_image
from renderers.stream import TokenStream


def _load_inkling_image(part: Any):
    """Resolve Inkling's ``input_image`` alias before shared image loading."""
    if isinstance(part, Mapping) and part.get("type") == "input_image":
        normalized = dict(part)
        raw = normalized.get("input_image")
        if isinstance(raw, Mapping):
            for key in ("image", "image_url", "url", "path"):
                if key in raw:
                    normalized[key] = raw[key]
                    break
            else:
                normalized["image"] = raw
        else:
            normalized["image"] = raw
        part = normalized
    return _load_pil_image(part)


def _load_audio(part: Any) -> tuple[np.ndarray, int]:
    """Resolve an audio content part to ``(waveform, sampling_rate)``.

    Accepts a raw mono waveform (``np.ndarray`` / list of floats) or a
    HuggingFace-``datasets``-style ``{"array", "sampling_rate"}`` dict, under
    ``part["audio"]`` / ``["input_audio"]`` / ``["audio_url"]`` or the part
    itself. Decoding bytes / paths / URLs is out of scope (the processor's
    ``apply_chat_template`` does that upstream) — those raise so the caller
    passes a decoded waveform.
    """
    data: Any = part
    if isinstance(part, dict):
        for key in ("audio", "input_audio", "audio_url"):
            if key in part:
                data = part[key]
                break
    sampling_rate = 16000
    if isinstance(data, dict):
        sampling_rate = int(data.get("sampling_rate", sampling_rate))
        data = data.get("array")
    if isinstance(data, str) or data is None:
        raise NotImplementedError(
            "InklingRenderer needs a decoded audio waveform (np.ndarray or a "
            "{'array', 'sampling_rate'} dict); byte/path/URL decoding is not "
            "supported here."
        )
    return np.asarray(data, dtype=np.float32), sampling_rate


def _audio_hash(wav: np.ndarray, sampling_rate: int) -> str:
    # Sampling rate is part of the identity: identical samples at different
    # rates yield different mel frames / sidecar tensors, so they must not
    # share an ``mm_hashes`` entry (media IDs must be unique).
    h = hashlib.sha256(str(sampling_rate).encode())
    h.update(np.ascontiguousarray(wav).tobytes())
    return h.hexdigest()


class InklingRenderer(InklingMessageRenderer):
    """Deterministic renderer for both Thinking Machines Inkling checkpoints.

    Text, tools and reasoning match ``tml-renderers``; images and audio match
    the native ``InklingProcessor`` (placeholder expansion included). Satisfies
    the :class:`~renderers.base.MultimodalRenderer` protocol.
    """

    _prompt_opens_turn = True
    supports_process_multimodal = True

    def __init__(
        self,
        tokenizer: Tokenizer,
        config: InklingRendererConfig | None = None,
        *,
        processor: Any = None,
    ):
        self.config = config or InklingRendererConfig()
        effort = self.config.reasoning_effort
        super().__init__(
            tokenizer,
            INKLING_EFFORT_MAP[effort.strip()]
            if isinstance(effort, str)
            else float(effort),
        )
        self._processor = processor
        # Inkling always renders historical reasoning (the template has no
        # history-dropping knob), so the effective bridge policy is "all".
        self.effective_thinking_retention = resolve_thinking_retention(
            self.config, "all"
        )

        self._content_image = self._token_id("<|content_image|>")
        self._content_audio_input = self._token_id("<|content_audio_input|>")
        self._audio_end = self._token_id("<|audio_end|>")
        # Media soft-token placeholders (expanded per patch / mel frame).
        self._image_pad = self._token_id("<|unused_200054|>")
        self._audio_pad = self._token_id("<|unused_200053|>")
        # eos: the model closes its turn with <|content_model_end_sampling|>.
        self._endoftext = self._try_token_id("<|endoftext|>")

        # Per-instance FIFO media caches (keyed by content hash).
        self._image_cache: dict[str, tuple[Any, int]] = {}
        self._audio_cache: dict[str, dict[str, Any]] = {}

    @property
    def mm_token_type_id_map(self) -> dict[int, int]:
        """The tokens of an image. With ``process_multimodal=False`` only the
        first one is in the prompt, and vLLM counts it to the image as well.

        Audio is missing because the map knows only images and videos.
        """
        return {self._content_image: 1, self._image_pad: 1}

    # ------------------------------------------------------------------
    # Token / processor helpers
    # ------------------------------------------------------------------

    def _get_processor(self):
        if self._processor is not None:
            return self._processor
        name = getattr(self._tokenizer, "name_or_path", None)
        if not name:
            raise RuntimeError(
                "InklingRenderer needs a processor to render image/audio "
                "content. Pass processor=AutoProcessor.from_pretrained(name), "
                "or load the tokenizer with a known name_or_path so the "
                "processor can be auto-loaded."
            )
        # InklingProcessor is native in transformers >=5.14, so no
        # trust_remote_code is required. Keep text-only rendering installable
        # with older downstream pins and fail only when multimodal processing
        # is actually requested.
        transformers = _require_transformers("Auto-loading an Inkling processor")
        try:
            self._processor = transformers.AutoProcessor.from_pretrained(name)
        except (ImportError, KeyError, ValueError) as exc:
            raise RuntimeError(
                "Inkling image/audio rendering requires Transformers >=5.14 "
                "with native InklingProcessor support. Upgrade Transformers "
                "and retry."
            ) from exc
        return self._processor

    def _process_image(self, pil, image_hash: str) -> tuple[Any, int]:
        """Return ``(processor_out, num_patches)`` for one image (cached).

        ``processor_out`` carries ``pixel_values`` (shape
        ``(num_patches, temporal, 40, 40, 3)``); ``num_patches`` is the count
        of ``<|unused_200054|>`` placeholders the processor expands this image
        into (``ceil(H/40) * (W//40 + 1)``)."""
        cached = self._image_cache.get(image_hash)
        if cached is not None:
            return cached
        out = self._get_processor().image_processor.preprocess(
            [pil], return_tensors="pt"
        )
        num_patches = int(out["num_patches"][0])
        _store_image(
            self._image_cache,
            image_hash,
            (out, num_patches),
            self.config.image_cache_max,
        )
        return out, num_patches

    def _process_audio(self, wav: np.ndarray, sampling_rate: int) -> dict[str, Any]:
        """Return the processor's ``{audio_input_ids, audio_input_ids_mask}``
        for one clip (cached). The number of ``<|unused_200053|>`` placeholders
        is ``audio_input_ids_mask[0].sum()`` (one per valid mel frame)."""
        key = _audio_hash(wav, sampling_rate)
        cached = self._audio_cache.get(key)
        if cached is not None:
            return cached
        processed = self._get_processor()(
            audio=[wav], sampling_rate=sampling_rate, return_tensors="pt"
        )
        if len(self._audio_cache) >= self.config.audio_cache_max:
            self._audio_cache.pop(next(iter(self._audio_cache)))
        self._audio_cache[key] = processed
        return processed

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def render(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
        process_multimodal: bool = True,
    ) -> RenderedTokens:
        out = TokenStream(self._tokenizer, encode=self._encode)
        out.raw_media = not process_multimodal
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
        if out.raw_media and kind in ("image", "audio"):
            # vLLM looks for the marker and adds the placeholders after it.
            image = kind == "image"
            marker = self._content_image if image else self._content_audio_input
            out.special(marker, index, is_sampled=sampled, is_content=True)
            out.add_placeholder(kind, part)
            if not image:
                out.special(
                    self._audio_end, index, is_sampled=sampled, is_content=sampled
                )
            return
        if kind == "image":
            image = _load_inkling_image(part)
            media_hash = _image_hash(image)
            features, n = self._process_image(image, media_hash)
            marker, pad, keys = self._content_image, self._image_pad, ["pixel_values"]
        elif kind == "audio":
            wav, rate = _load_audio(part)
            media_hash = _audio_hash(wav, rate)
            features = self._process_audio(wav, rate)
            n = int(features["audio_input_ids_mask"][0].sum())
            marker, pad = self._content_audio_input, self._audio_pad
            keys = ["audio_input_ids", "audio_input_ids_mask"]
        else:
            raise NotImplementedError(f"InklingRenderer does not support {kind} parts.")

        out.special(marker, index, is_sampled=sampled, is_content=sampled)
        out.ids([pad] * n, index, is_sampled=sampled, is_content=True)
        out.add_media(kind, media_hash, {k: features[k] for k in keys}, tokens=n)
        if kind == "audio":
            out.special(self._audio_end, index, is_sampled=sampled, is_content=sampled)

    def bridge_to_next_turn(
        self,
        previous_prompt_ids: list[int],
        previous_completion_ids: list[int],
        new_messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        previous_multi_modal_data: MultiModalData | None = None,
        process_multimodal: bool = True,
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

        out = TokenStream(
            self._tokenizer,
            previous_ids,
            previous_multi_modal_data if process_multimodal else None,
            encode=self._encode,
        )
        out.raw_media = not process_multimodal
        for i, msg in enumerate(new_messages):
            self._add_message(out, msg, i, None)
        out.special(self._roles["assistant"])

        return out.rendered(new_messages)
