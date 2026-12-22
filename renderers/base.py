import logging
import threading
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Literal,
    Protocol,
    Required,
    TypedDict,
    cast,
    runtime_checkable,
)

if TYPE_CHECKING:
    from renderers.configs import (
        AutoRendererConfig,
        RendererConfig,
        ResolvedThinkingRetention,
    )

logger = logging.getLogger("renderers.base")


# ---------------------------------------------------------------------------
# Message types — strong typing for the conversation data model
# ---------------------------------------------------------------------------


class TextPart(TypedDict):
    """A chunk of text content in a message."""

    type: Literal["text"]
    text: str


class ThinkingPart(TypedDict):
    """Model's internal reasoning (chain-of-thought) as a content part."""

    type: Literal["thinking"]
    thinking: str


class ImagePart(TypedDict, total=False):
    """An image attached to a message.

    Accepts several source shapes so callers can pass whatever they have
    on hand — a pre-loaded PIL Image, a filesystem path, a URL, or the
    OpenAI ``image_url`` content part verbatim. The renderer resolves
    these to a PIL Image at render time.
    """

    type: Literal["image", "image_url"]
    image: Any
    url: str
    path: str
    image_url: dict[str, Any]


class VideoPart(TypedDict, total=False):
    """A video attached to a message.

    Mirrors :class:`ImagePart`; the renderer turns frames into the
    model's video placeholder sequence at render time.
    """

    type: Literal["video", "video_url"]
    video: Any
    url: str
    path: str
    video_url: dict[str, Any]


ContentPart = TextPart | ThinkingPart | ImagePart | VideoPart

# Content is either a plain string or a list of structured parts.
Content = str | list[ContentPart]


class ToolCallFunction(TypedDict):
    """Function body within a tool call."""

    name: str
    arguments: dict[str, Any] | str


class ToolCall(TypedDict, total=False):
    """Structured tool invocation following OpenAI function-calling format."""

    type: str  # "function"
    id: str
    function: ToolCallFunction


class ToolSpec(TypedDict):
    """Tool specification (OpenAI function-calling format)."""

    name: str
    description: str
    parameters: dict[str, Any]


class Message(TypedDict, total=False):
    """A single turn in a multi-turn conversation.

    Required keys: role, content.
    Optional keys mirror the OpenAI chat format for tool calling.
    """

    role: Required[str]
    content: Required[Content]
    tool_calls: list[ToolCall]
    tool_call_id: str
    name: str
    reasoning: str
    reasoning_content: str


def extract_message_tool_names(messages: list[Message]) -> list[str | None]:
    """Per-message tool function names parallel to ``message_roles``.

    Returns one entry per message: the function name for ``role="tool"``
    messages, ``None`` for every other message. Length matches the
    input list.

    For tool messages the name is taken from ``msg["name"]`` when set
    (caller-provided), otherwise recovered by joining
    ``msg["tool_call_id"]`` against any prior assistant's
    ``tool_calls[i].function.name`` in the same list. Tool messages
    whose issuing assistant lives outside the provided list (e.g. on
    a :meth:`Renderer.bridge_to_next_turn` call where ``new_messages``
    covers only the new turn) resolve to ``None``.

    Pure metadata: this never mutates the caller's messages and has
    no effect on the rendered token stream. It runs independently of
    the render path so the renderer can populate the field on
    :class:`RenderedTokens` without breaking HF byte parity for tool
    messages that carry no ``name``. Callers who *also* want the
    function name to appear in the rendered scaffold (e.g. GPT-OSS
    Harmony's ``functions.{name}`` prefix) must attach ``name`` to
    their tool messages before calling :meth:`Renderer.render`
    themselves — renderers don't synthesize ``name`` into the input,
    only into this metadata field.

    Trainers join this list with :attr:`RenderedTokens.message_indices`
    to recover per-token tool attribution — the canonical use case is
    SFT on tool response bodies while RL acts only on assistant tokens
    (tool body tokens get a constant positive advantage so the model
    learns to anticipate tool outputs without learning to emit
    ``<|tool_response>`` itself).

    Per-message rather than per-token because the data is naturally
    per-message — storing it per-token would duplicate the same
    string across every body token of the same tool message.
    """
    lookup: dict[str, str] = {}
    for m in messages:
        if not isinstance(m, Mapping) or m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            if not isinstance(tc, Mapping):
                continue
            tc_id = tc.get("id")
            fn = tc.get("function")
            tc_name = fn.get("name") if isinstance(fn, Mapping) else None
            if isinstance(tc_id, str) and isinstance(tc_name, str):
                lookup[tc_id] = tc_name
    out: list[str | None] = []
    for m in messages:
        if not isinstance(m, Mapping) or m.get("role") != "tool":
            out.append(None)
            continue
        name = m.get("name")
        if not (isinstance(name, str) and name):
            tc_id = m.get("tool_call_id")
            name = lookup.get(tc_id) if isinstance(tc_id, str) else None
        out.append(name if isinstance(name, str) and name else None)
    return out


# ---------------------------------------------------------------------------
# Renderer data types
# ---------------------------------------------------------------------------


@dataclass
class PlaceholderRange:
    """Where a single multimodal item's placeholder tokens sit in the stream.

    ``offset`` is the 0-based index into ``RenderedTokens.token_ids`` of the
    first placeholder token; ``length`` is the count of consecutive
    placeholder tokens. Wraps the vLLM-style ``mm_placeholders`` shape
    without depending on vLLM types.
    """

    offset: int
    length: int


@dataclass
class MultiModalData:
    """Multimodal sidecar produced alongside the token stream.

    Renderer output is framework-agnostic: ``mm_items[modality][i]`` is a
    plain ``dict`` mirroring the per-item output of a HuggingFace processor
    (e.g. ``{"pixel_values": Tensor, "image_grid_thw": Tensor}`` for
    Qwen3-VL images). Translation to engine-specific wire formats — vLLM's
    ``MultiModalKwargsItem``, SGLang's payload, etc. — happens in the
    inference glue layer (see ``renderers.client``).
    """

    mm_hashes: dict[str, list[str]] = field(default_factory=dict)
    mm_placeholders: dict[str, list[PlaceholderRange]] = field(default_factory=dict)
    mm_items: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def is_empty(self) -> bool:
        return not (self.mm_hashes or self.mm_placeholders or self.mm_items)


@dataclass
class RenderedTokens:
    """Result of rendering messages to tokens.

    Each token carries its owning message's index into the original message
    list so callers can build per-token loss masks without re-rendering.
    Sampled closing tokens belong to the assistant that generated them, even
    when emitted while rendering the next message's role marker. User/tool
    bodies retain their own message indices. Tokens from structural
    scaffolding the renderer adds outside any single message (e.g. the
    trailing generation prompt) carry index ``-1``.

    ``sampled_mask`` is a separate per-token signal: ``True`` if the model
    would have produced this token at inference time (i.e. it appears in
    the sampled completion), ``False`` if it is template-injected
    scaffolding the model never emits (``<|im_start|>role\\n`` openers,
    inter-turn ``\\n`` separators, system / user / tool content from
    conversation history, etc.). This is distinct from
    ``message_indices``: a token can belong to an assistant message
    (``message_indices[k] >= 0``) and still be scaffolding the template
    adds around the model's actual completion. SFT loss masks should AND
    both: train on tokens whose role is trainable AND that the model
    would actually sample.

    Empty ``sampled_mask`` (``[]``) means the renderer doesn't provide
    this signal — consumers should fall back to attribution-only
    masking. ``DefaultRenderer`` leaves it empty because the Jinja
    template is opaque. Hand-coded renderers normally populate it; a
    renderer whose sampled/scaffold boundary depends on character
    attribution may leave it empty for an offsetless tokenizer.

    ``is_content`` is a per-token signal generalizing the "scaffold vs
    body" distinction across all roles: ``True`` iff the token was
    produced from message-body bytes (caller-provided ``content`` /
    ``tool_calls`` / ``reasoning_content``, or the model's sampled
    emission for the assistant role), ``False`` iff it is template
    scaffolding the renderer added around message bodies — role-tag
    openers, closers when not model-sampled, inter-turn separators,
    tool-response wraps, the tools-header block, the generation prompt.
    Generalises ``sampled_mask``: where ``sampled_mask`` answers "would
    the model emit this?" (useful for assistant tokens; uniformly
    ``False`` elsewhere), ``is_content`` answers "is this from caller
    or model data?" (meaningful on every role). By construction
    ``is_content[k] == sampled_mask[k]`` over every token attributed to
    an assistant message; on other roles ``is_content`` carries new
    information that ``sampled_mask`` does not.

    The use case: SFT on tool response bodies while applying RL only to
    assistant tokens. The trainer wants the model to anticipate tool
    outputs but never to emit ``<|tool_response>`` itself (that would
    interrupt the rollout), so the SFT loss mask is
    ``message_role == "tool" AND is_content``.

    Empty ``is_content`` (``[]``) — like ``sampled_mask`` — means the
    renderer doesn't provide the signal. ``DefaultRenderer`` leaves it
    empty because its Jinja template is opaque; all renderers leave it
    empty when the supplied tokenizer cannot return character offsets.

    ``message_tool_names`` is the per-message tool function name list,
    parallel to ``message_roles`` (same length). For tool-role
    messages it carries the function name — either taken from
    ``msg["name"]`` (caller-provided) or recovered by joining
    ``msg["tool_call_id"]`` against a prior assistant's
    ``tool_calls[i].function.name`` in the rendered slice. Every
    other message is ``None``, as are tool messages whose issuing
    assistant lives outside the rendered slice (e.g. on a
    :meth:`Renderer.bridge_to_next_turn` call where ``new_messages``
    covers only the new turn).

    This is pure metadata, computed by :func:`extract_message_tool_names`
    independently of the render path: populating it never touches the
    rendered token stream, so HF chat-template byte parity is
    preserved for tool messages carrying no ``name``. Callers who
    *also* want the function name to appear in the rendered scaffold
    (e.g. GPT-OSS Harmony's ``functions.{name}`` prefix) must attach
    ``name`` to their tool messages before calling
    :meth:`Renderer.render` themselves.

    Trainers join this with ``message_indices`` to build per-tool
    selective loss masks (SFT on tool response bodies of a specific
    tool while RL acts on assistant tokens). Empty
    ``message_tool_names`` (``[]``) means the renderer doesn't
    provide the signal.

    ``multi_modal_data`` is populated by multimodal renderers (e.g.
    ``Qwen3VLRenderer``) when image / video content parts are present;
    text-only renderers leave it as ``None``.
    """

    token_ids: list[int] = field(default_factory=list)
    message_indices: list[int] = field(default_factory=list)
    sampled_mask: list[bool] = field(default_factory=list)
    is_content: list[bool] = field(default_factory=list)
    message_roles: list[str] = field(default_factory=list)
    message_tool_names: list[str | None] = field(default_factory=list)
    multi_modal_data: "MultiModalData | None" = None

    def tokens_per_message(
        self, n_messages: int | None = None, *, sampled_only: bool = False
    ) -> list[int]:
        """Count rendered tokens attributed to each caller-relative message.

        ``out[i]`` is the number of tokens with ``message_indices[k] == i``,
        i.e. tokens the renderer attributed to ``messages[i]``. This
        includes template scaffolding the renderer wraps around the
        message — the ``<|im_start|>role\\n`` opener, the closing
        ``<|im_end|>\\n``, etc. — because those are the renderer's own
        attribution decision and are preserved verbatim here. Tokens with
        ``message_indices[k] == -1`` (scaffolding outside any single
        message, e.g. the trailing generation prompt) are not counted.

        With ``sampled_only=True``, counts only tokens the model would
        have emitted at inference (``sampled_mask[k] is True``). For
        example, length-penalty signals in RL: the template wraps each
        assistant turn in scaffolding tokens (e.g. ``<|im_start|>assistant\\n``,
        ``<|im_end|>\\n``) that are constant-size and not chosen by the
        model, so they shouldn't enter the penalty. For roles the model
        never samples (``user``, ``tool``, ``system``), the
        ``sampled_only`` count is zero by construction. Renderers that
        don't populate ``sampled_mask`` (``DefaultRenderer`` — the Jinja
        template is opaque) return all zeros under ``sampled_only=True``.

        ``n_messages`` defaults to ``len(self.message_roles)``, which
        every Renderer populates with the caller-relative message list
        (caller's ``messages`` for ``render()``; ``new_messages`` for
        ``bridge_to_next_turn()``). Pass it explicitly only to truncate
        — indices outside ``[0, n_messages)`` are ignored, so passing a
        smaller value won't raise; it just drops the tail. Values larger
        than ``len(self.message_roles)`` are clamped, so the returned
        list never claims more messages than the renderer attributed.

        Works on results from both :meth:`Renderer.render` and
        :meth:`Renderer.bridge_to_next_turn`. For a bridge result the
        indices are relative to the new messages the bridge added, not
        the full conversation history; the prior portion is uniformly
        ``-1`` (and ``sampled_mask`` uniformly ``False``), so it
        contributes nothing to either count.
        """
        if n_messages is None:
            n_messages = len(self.message_roles)
        else:
            n_messages = min(n_messages, len(self.message_roles))
        out = [0] * n_messages
        if sampled_only:
            if len(self.sampled_mask) != len(self.token_ids):
                return out
            for idx, sampled in zip(self.message_indices, self.sampled_mask):
                if sampled and 0 <= idx < n_messages:
                    out[idx] += 1
        else:
            for idx in self.message_indices:
                if 0 <= idx < n_messages:
                    out[idx] += 1
        return out

    def message_token_spans(self) -> list[tuple[int, int] | None]:
        """Per-message ``(start, end)`` slices into :attr:`token_ids`.

        ``out[i]`` is the half-open span ``[start, end)`` such that
        ``token_ids[start:end]`` are the tokens attributed to
        ``messages[i]`` (or ``new_messages[i]`` for a bridge result).
        Messages that contributed no tokens get ``None``. Renderer
        scaffolding outside any message (``message_indices[k] == -1``)
        is not represented.

        Hand-coded renderers emit each message's tokens contiguously,
        so the span is well-defined. Spans follow input-message indices,
        not necessarily token order: templates can reorder tool results.
        Empty messages whose role marker closes the preceding assistant
        may have no tokens of their own. The implementation tolerates
        non-contiguous attribution by returning the outer span
        ``(first_k, last_k + 1)``; if you suspect interleaving, slice
        ``message_indices`` yourself to verify.

        Returns ``len(self.message_roles)`` entries when ``message_roles``
        is populated. Otherwise infers the count from
        ``max(message_indices) + 1`` — useful for manually-constructed
        ``RenderedTokens`` in tests but only correct when the last
        message contributed at least one token.

        Cheap to call: single pass over ``message_indices``. Re-call
        rather than caching the result if you mutate the dataclass.
        """
        if self.message_roles:
            n_messages = len(self.message_roles)
        else:
            max_idx = -1
            for idx in self.message_indices:
                if idx > max_idx:
                    max_idx = idx
            n_messages = max_idx + 1

        firsts: list[int] = [-1] * n_messages
        lasts: list[int] = [-1] * n_messages
        for k, idx in enumerate(self.message_indices):
            if 0 <= idx < n_messages:
                if firsts[idx] == -1:
                    firsts[idx] = k
                lasts[idx] = k

        out: list[tuple[int, int] | None] = []
        for i in range(n_messages):
            if firsts[i] == -1:
                out.append(None)
            else:
                out.append((firsts[i], lasts[i] + 1))
        return out

    def role_token_spans(self) -> dict[str, list[tuple[int, int]]]:
        """:meth:`message_token_spans` regrouped by ``message_roles``.

        Maps each role appearing in :attr:`message_roles` to a list of
        ``(start, end)`` spans — one per occurrence of that role, in
        message order. Messages with no contributed tokens are skipped.
        Returns an empty dict if :attr:`message_roles` is empty.

        Intended for per-role statistics that operate on per-token
        signals — e.g. ``logprobs[start:end]`` for each assistant span
        to compute per-turn perplexity, or
        ``attention[start:end]`` for tool-response attention analysis.
        """
        spans = self.message_token_spans()
        out: dict[str, list[tuple[int, int]]] = {}
        for role, span in zip(self.message_roles, spans):
            if span is None:
                out.setdefault(role, [])
                continue
            out.setdefault(role, []).append(span)
        return out

    def tokens_by_role(self, *, sampled_only: bool = False) -> dict[str, int]:
        """Sum :meth:`tokens_per_message` grouped by ``message_roles``.

        Convenience for length-penalty bookkeeping in RL trainers:
        ``rendered.tokens_by_role(sampled_only=True)["assistant"]`` is
        the count of tokens the model actually emitted across all
        assistant turns — template scaffolding excluded.
        ``rendered.tokens_by_role()["tool"]`` is the raw count of
        tool-response tokens (``sampled_only`` is zero for ``tool`` by
        construction since the model never samples those).

        Roles present in :attr:`message_roles` always appear in the
        returned dict, even with post-filter count ``0``, so callers
        can index directly without ``KeyError`` on conversations that
        happen to lack a role. Returns an empty dict if
        :attr:`message_roles` is empty.
        """
        counts = self.tokens_per_message(sampled_only=sampled_only)
        out: dict[str, int] = {}
        for role, n in zip(self.message_roles, counts):
            out[role] = out.get(role, 0) + n
        return out

    def content_token_spans_by_role(self) -> dict[str, list[tuple[int, int]]]:
        """Per-role spans of contiguous body-only tokens (``is_content=True``).

        Maps each role appearing in :attr:`message_roles` to a list of
        half-open ``[start, end)`` slices into :attr:`token_ids` over
        which every token satisfies ``is_content=True`` AND belongs to
        a message of that role. Spans never cross message boundaries:
        a tool message contributes its own runs; an immediately
        adjacent assistant message contributes separate runs even when
        the bodies abut on the token axis.

        Returns an empty dict when :attr:`is_content` or
        :attr:`message_roles` is empty (renderer didn't populate the
        signal — e.g. ``DefaultRenderer`` or an offsetless tokenizer).

        Intended for selective loss masking: SFT on tool response
        bodies while RL acts only on assistant turns is the canonical
        case::

            spans = rendered.content_token_spans_by_role()
            tool_sft_mask = [False] * len(rendered.token_ids)
            for s, e in spans.get("tool", []):
                for k in range(s, e):
                    tool_sft_mask[k] = True

        See also :meth:`content_mask_for_roles` for the same
        computation returned as a per-token bool list.
        """
        out: dict[str, list[tuple[int, int]]] = {}
        if not self.is_content or not self.message_roles:
            return out
        n = len(self.token_ids)
        if len(self.is_content) != n or len(self.message_indices) != n:
            return out

        msg_spans = self.message_token_spans()
        for role, span in zip(self.message_roles, msg_spans):
            bucket = out.setdefault(role, [])
            if span is None:
                continue
            start, end = span
            run_start: int | None = None
            for k in range(start, end):
                if self.is_content[k]:
                    if run_start is None:
                        run_start = k
                else:
                    if run_start is not None:
                        bucket.append((run_start, k))
                        run_start = None
            if run_start is not None:
                bucket.append((run_start, end))
        return out

    def content_mask_for_roles(self, roles: "set[str] | frozenset[str]") -> list[bool]:
        """Per-token bool list: ``True`` iff the token is body of a
        message whose role is in ``roles``.

        Length matches :attr:`token_ids`. Returns an all-``False``
        list of that length when :attr:`is_content` or
        :attr:`message_roles` is empty — consumers can AND this with
        their own attribution masks without length checks.

        ``role_to_mask`` style helpers in :func:`build_training_sample`
        cover the trainable-role question; this one covers the
        complementary "body-only" question. The two compose: SFT mask
        on tool body is
        ``rendered.content_mask_for_roles({"tool"})``; RL mask on
        assistant tokens stays
        ``[s and (mi >= 0 and rendered.message_roles[mi] == "assistant")
        for s, mi in zip(rendered.sampled_mask, rendered.message_indices)]``.
        """
        n = len(self.token_ids)
        mask = [False] * n
        if not self.is_content or not self.message_roles:
            return mask
        if len(self.is_content) != n or len(self.message_indices) != n:
            return mask

        for k, msg_idx in enumerate(self.message_indices):
            if msg_idx < 0:
                continue
            if msg_idx >= len(self.message_roles):
                continue
            if self.message_roles[msg_idx] in roles and self.is_content[k]:
                mask[k] = True
        return mask


class ToolCallParseStatus(StrEnum):
    """Per-attempt outcome of parsing a single ``<tool_call>`` block.

    The renderer parser's job is JSON-syntax → ``dict`` (the parser-level
    contract). Schema validation — required fields, argument types — is
    the *tool*'s job and is intentionally not done here. Tool-*name*
    lookup is the one exception, and only where the reference inference
    parser does it: vLLM ≥ 0.24 aliases ``glm45``/``glm47`` to a parser
    with ``validate_tool_names=True`` that silently drops any call whose
    name isn't in the request's tool list. ``parse_glm`` mirrors that as
    ``UNKNOWN_TOOL`` (when ``tools`` is passed) so train-side parsing
    agrees with what an eval client sees from the engine — but keeps the
    attempt visible instead of swallowing it.
    See ``ParsedToolCall.status`` for what each value means.

    Diverges from vLLM/SGLang on purpose. Both engines collapse parse
    failures into either a single ``tools_called: bool`` (vLLM) or silent
    drops (SGLang), with no way to express "the model emitted three
    parallel tool calls and the second was malformed." Renderers expose
    that information because verifier / RL-loss code needs it for
    schema-adherence rubrics and selective token masking — use cases the
    inference engines don't serve.
    """

    OK = "ok"
    INVALID_JSON = "invalid_json"  # body wasn't valid JSON
    UNCLOSED_BLOCK = "unclosed_block"  # opening delim hit EOS / stop
    MISSING_NAME = "missing_name"  # parsed structurally, but no function name
    MALFORMED_STRUCTURE = "malformed_structure"  # format-specific shape error
    UNKNOWN_TOOL = "unknown_tool"  # name not in the provided tools list


@dataclass
class ParsedToolCall:
    """A single ``<tool_call>`` block as the renderer parsed it.

    One record per *attempt* — successful and malformed calls both land
    here, distinguished by ``status``. Ordering is preserved across the
    response, so ``[OK, INVALID_JSON, OK]`` is a faithful record of "the
    model emitted three parallel calls; the second was broken."

    ``token_span`` is a half-open ``[start, end)`` slice into the
    completion's stripped token id stream (i.e. ``token_ids`` after
    ``_strip_stop_tokens``); some text-based parsers can't cheaply
    recover token offsets and leave it ``None``. Useful for trainer-side
    selective loss masking: zero the mask over the spans of non-OK
    entries to avoid reinforcing malformed structures.

    ``raw`` is the decoded text of the block as the model emitted it
    (before any JSON normalization). Always populated — for failed
    attempts it's the only way to see what actually went wrong.
    """

    raw: str
    name: str | None = None
    arguments: dict[str, Any] | str | None = None
    token_span: tuple[int, int] | None = None
    status: ToolCallParseStatus = ToolCallParseStatus.OK
    id: str | None = None  # native tool-call id when the format carries one (Kimi K2)


@dataclass
class ParsedResponse:
    """Result of parsing completion tokens back into a structured message.

    ``tool_calls`` is a list of every parse attempt — successful and
    malformed alike. Filter with ``[tc for tc in r.tool_calls if
    tc.status == ToolCallParseStatus.OK]`` to get only the calls that
    came out clean. Empty list = the model didn't emit any tool calls
    (different from "tried and failed entirely", which produces a list
    with non-OK entries).
    """

    content: str
    reasoning_content: str | None = None
    tool_calls: list[ParsedToolCall] = field(default_factory=list)
    reasoning_complete: bool | None = True
    """Whether the reasoning channel is closed at the end of the completion.

    False means generation ended inside reasoning; this is unrelated to the
    engine finish reason, tool-call validity, or whether final text is useful.
    None means the parser cannot determine the state for its reasoning format.
    """


@dataclass
class RenderedConversation:
    """Exact token state for a rendered conversation."""

    prompt_ids: list[int]
    completion_ids: list[int] = field(default_factory=list)
    completion_logprobs: list[float] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    parsed_completion: ParsedResponse | None = None

    @property
    def token_ids(self) -> list[int]:
        return self.prompt_ids + self.completion_ids

    def with_completion(
        self,
        completion_ids: list[int],
        *,
        completion_logprobs: list[float] | None = None,
        parsed_completion: ParsedResponse | None = None,
    ) -> "RenderedConversation":
        return RenderedConversation(
            prompt_ids=list(self.prompt_ids),
            completion_ids=list(completion_ids),
            completion_logprobs=list(completion_logprobs or []),
            messages=list(self.messages),
            parsed_completion=parsed_completion,
        )


@runtime_checkable
class Tokenizer(Protocol):
    """Structural tokenizer surface used by hand-coded renderers.

    Hugging Face tokenizers satisfy this protocol, as can lightweight BYO
    adapters around ``tokenizers.Tokenizer`` or another tokenizer backend.
    Keeping the renderer-facing contract here makes ``transformers`` optional
    for text rendering. Character offsets are a separate optional capability;
    see :class:`OffsetTokenizer`.
    """

    name_or_path: str
    unk_token_id: int | None
    eos_token_id: int | None

    def encode(self, text: str, *args: Any, **kwargs: Any) -> list[int]: ...

    def decode(self, token_ids: Any, *args: Any, **kwargs: Any) -> str: ...

    def convert_tokens_to_ids(self, tokens: Any) -> Any: ...


@runtime_checkable
class OffsetTokenizer(Tokenizer, Protocol):
    """Tokenizer that can return character offsets alongside token IDs.

    Hand-coded renderers use this optional capability to distinguish caller
    content from adjacent template scaffold without changing the underlying
    BPE pass. A basic :class:`Tokenizer` remains sufficient for rendering token
    IDs; when offsets are unavailable, renderers leave ``is_content`` empty.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class ChatTemplateTokenizer(Tokenizer, Protocol):
    """Tokenizer surface required by :class:`DefaultRenderer`."""

    def apply_chat_template(self, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class Renderer(Protocol):
    """Owns message ↔ token conversion for a specific model family."""

    @property
    def is_prefix_stable(self) -> bool:
        """Whether extending a conversation preserves its rendered token prefix.

        For valid conversations ending in an assistant message, ``True`` means
        that appending user/tool/assistant messages leaves the existing token
        IDs unchanged when both renders use ``add_generation_prompt=False``.
        The system/developer preamble, tools, and renderer configuration must
        stay fixed. This describes full renders, not sampled completions or
        the ability to bridge them; keep using ``bridge_to_next_turn`` for that.

        The declaration is conservative over message contents (including
        supplied reasoning even when thinking generation is disabled) and
        tools. ``False`` means stability is not guaranteed, including opaque
        templates. It does not mean every conversation changes. Conversely,
        ``True`` does not promise to emit fields the template always ignores.
        Custom renderers should declare this property from their emit rules.
        """
        ...

    def render(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> RenderedTokens:
        """Render messages to token IDs with per-token message attribution.

        Behaviour around historical ``reasoning_content`` is owned by the
        renderer instance — the ``thinking_retention`` level is resolved at
        construction, not passed per call. To render with a different
        configuration, build a different renderer. When ``thinking_retention``
        is left unset, full renders follow the model's chat template and bridge
        policy is derived from that template's own history-retention knobs.
        """
        ...

    def render_ids(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> list[int]:
        """Render messages to token IDs (without attribution metadata)."""
        ...

    def parse_response(
        self,
        token_ids: list[int],
        *,
        tools: list[ToolSpec] | None = None,
        prompt_ids: list[int] | None = None,
    ) -> ParsedResponse:
        """Parse completion tokens back into a structured message.

        Pass the exact ``prompt_ids`` used for sampling whenever available.
        This identifies reasoning prefilled by the prompt, including Gemma's
        post-tool thought channel and partial assistant prefixes. Omitting it,
        passing None, and passing [] are equivalent: the format's completion
        grammar applies without prompt context. GLM and DeepSeek V4 also use
        the configured generation mode to determine the initial channel.

        ``tools`` is the same list passed to ``render`` for this turn.
        XML-style formats (Qwen3.5, GLM, MiniMax, Laguna) render argument
        values verbatim inside ``<arg_value>`` tags with no quoting, so
        a value like ``true`` is ambiguous between bool and the string
        ``"true"``. When ``tools`` is supplied, the parser consults each
        parameter's declared JSON-schema type to preserve string args
        verbatim. Without ``tools``, parsers fall back to the historical
        ``json.loads``-with-text-fallback behavior.
        """
        ...

    def get_stop_token_ids(self) -> list[int]:
        """Return token IDs that signal generation should stop."""
        ...

    def bridge_to_next_turn(
        self,
        previous_prompt_ids: list[int],
        previous_completion_ids: list[int],
        new_messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
    ) -> "RenderedTokens | None":
        """Extend ``prev_prompt_ids + prev_completion_ids`` with the tokens
        the next turn adds, without re-rendering the sampled tokens.

        Contract: if the return value's ``token_ids`` sequence ``B`` is
        not None, then
        ``B[: len(prev_prompt) + len(prev_completion)] == prev_prompt + prev_completion``
        and ``B`` ends at the position where the next assistant turn
        begins generating (i.e. equivalent to rendering the full message
        list so far with ``add_generation_prompt=True`` — except prev
        sampled tokens are kept verbatim rather than re-rendered).

        Attribution on the returned ``RenderedTokens``:

        - ``message_indices`` is ``-1`` over the entire prior portion
          (length ``len(previous_ids)`` after :func:`trim_to_turn_close`)
          because the bridge gets the prior as raw token lists with no
          attribution. Over the bridge-added portion, indices are
          relative to ``new_messages``: a token rendered as part of
          ``new_messages[i]`` carries ``i``, and inter-turn separators /
          the trailing generation prompt carry ``-1``. So
          ``bridge.tokens_per_message(len(new_messages))`` gives the
          per-new-message token count for length-penalty bookkeeping.
        - ``sampled_mask`` is uniformly ``False`` across the entire
          returned sequence. The bridge output is consumed as the next
          turn's prompt; nothing it emits was model-sampled, and the
          bridge has no way to recover which prior tokens were. If the
          caller needs that distinction for the prior portion, they
          have it directly: every token in ``prev_completion_ids`` was
          sampled; every token in ``prev_prompt_ids`` was not.
        - ``is_content`` mirrors ``sampled_mask``'s scheme for the
          prior portion (uniformly ``False`` — body-vs-wrap
          attribution can't be recovered from raw token ids), and on
          the bridge-added portion the renderer populates it the same
          way as in :meth:`render`: ``True`` over the body bytes of
          each new message, ``False`` over the surrounding scaffold.
          Consumers walk the trajectory and read each step's own
          ``is_content`` for full-conversation body masks; the bridge
          output covers only the *new* tokens this turn adds.

        Text-only renderers return :class:`RenderedTokens` with
        ``multi_modal_data=None``. Multimodal renderers (see
        :class:`MultimodalRenderer`) populate ``multi_modal_data`` so
        the caller can recover placeholder offsets + per-item processed
        tensors for the new full prompt; they also accept a
        ``previous_multi_modal_data`` kwarg via the
        :class:`MultimodalRenderer` Protocol override.

        Return ``None`` whenever the renderer can't prove that contract
        holds — the caller falls back to a full re-render. In particular,
        bridges refuse assistant messages in ``new_messages`` (those would
        re-tokenize model-sampled content). They also follow the renderer's
        resolved thinking-retention bridge policy: ``"template"`` always
        re-renders, ``"tool_cycle"`` re-renders at a new user-query boundary,
        and ``"all"`` allows extension when the rest of the structural bridge
        checks pass. Hand-coded renderers know their canonical close and
        synthesise it on truncated priors;
        DefaultRenderer always returns ``None`` because the template's
        close is unknown.
        """
        ...


@runtime_checkable
class MultimodalRenderer(Renderer, Protocol):
    """A :class:`Renderer` that supports multimodal inputs (images, video).

    Concrete classes (``Qwen3VLRenderer``, ``Qwen35Renderer``,
    ``Qwen36Renderer``, ``Qwen38Renderer``, ``KimiK25Renderer``) implement
    this Protocol structurally — no explicit inheritance required.
    Callers that need to drive vLLM's ``multi_modal_data`` features field or
    carry images forward across turns should dispatch on ``isinstance(r,
    MultimodalRenderer)`` and use the extended ``bridge_to_next_turn``
    signature below.
    """

    @property
    def mm_token_type_id_map(self) -> dict[int, int]:
        """Map from special-token IDs to per-token modality markers.

        Convention: ``1`` = image placeholder (e.g. ``<|image_pad|>``),
        ``2`` = video placeholder (e.g. ``<|video_pad|>``). The
        orchestrator stamps these onto each rendered token to drive
        the trainer's vision-encoder slicing logic.
        """
        ...

    def bridge_to_next_turn(
        self,
        previous_prompt_ids: list[int],
        previous_completion_ids: list[int],
        new_messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        previous_multi_modal_data: "MultiModalData | None" = None,
    ) -> "RenderedTokens | None":
        """Same contract as :meth:`Renderer.bridge_to_next_turn`, plus:

        - accepts ``previous_multi_modal_data`` so prior-turn images
          carry forward into the new prompt's ``mm_placeholders``;
          without this, vLLM sees placeholder counts that don't match
          the combined token sequence and silently falls back to
          hash-cache lookup (or errors)
        - returns :class:`RenderedTokens` (not ``list[int]``) so the
          caller can recover the placeholder offsets + per-item
          processed tensors for the new full prompt
        """
        ...


# Per-type cache for ``is_multimodal``. The ``runtime_checkable`` Protocol
# isinstance check walks every protocol member via ``hasattr`` on each
# call; per-type caching collapses that to a single dict lookup on the
# hot path (e.g. per-bridge dispatch).
def render_order(renderer: object, messages: list[Message]) -> list[int] | None:
    """Return the message indices in the order ``renderer`` emits their tokens.

    Some templates do not render messages in the order given. GLM-5.3 and
    DeepSeek-V4, for example, put the tool results after an assistant turn in
    the order of its tool calls. Rendering ``[messages[i] for i in order]``
    gives the same tokens as rendering ``messages``, and each message's tokens
    then follow the previous message's tokens. Callers that attribute token
    spans to messages in sequence need that order.

    Returns ``None`` when no message order reproduces the render, for example
    when the template splits one message's tokens around another's. A
    renderer declares its order with a ``render_order(messages)`` method;
    renderers without one render messages in the order given.
    """
    method = getattr(renderer, "render_order", None)
    if method is None:
        return list(range(len(messages)))
    return method(messages)


_IS_MULTIMODAL_BY_TYPE: dict[type, bool] = {}


def is_multimodal(r: object) -> bool:
    """True iff ``r`` satisfies the :class:`MultimodalRenderer` protocol.

    Equivalent to ``isinstance(r, MultimodalRenderer)`` but cached. Use
    this on hot paths (per-rollout, per-bridge dispatch) instead of
    re-running the runtime_checkable Protocol walk on every call.
    """
    direct = getattr(r, "is_multimodal", None)
    if isinstance(direct, bool):
        return direct
    cls = type(r)
    cached = _IS_MULTIMODAL_BY_TYPE.get(cls)
    if cached is None:
        cached = isinstance(r, MultimodalRenderer)
        _IS_MULTIMODAL_BY_TYPE[cls] = cached
    return cached


RENDERER_REGISTRY: dict[str, type] = {}

# Exact canonical HF model names → renderer. We do NOT use prefix
# matching because models with the same architecture may ship different
# chat templates (base vs instruct, tuned vs pretrained) — matching on
# prefix silently routes them to a renderer that doesn't produce
# template-parity output. Fine-tunes and renamed checkpoints MUST pass
# ``renderer=<name>`` explicitly; the auto path falls back to
# ``DefaultRenderer`` (which uses ``apply_chat_template`` verbatim) and
# logs a loud INFO line with the chosen fallback.
MODEL_RENDERER_MAP: dict[str, str] = {
    # Qwen3 — base and Instruct variants share the same chat template.
    "Qwen/Qwen3-0.6B": "qwen3",
    "Qwen/Qwen3-1.7B": "qwen3",
    "Qwen/Qwen3-4B": "qwen3",
    "Qwen/Qwen3-4B-Instruct-2507": "qwen3",
    "Qwen/Qwen3-4B-Thinking-2507": "qwen3",
    "Qwen/Qwen3-8B": "qwen3",
    "Qwen/Qwen3-14B": "qwen3",
    "Qwen/Qwen3-32B": "qwen3",
    "Qwen/Qwen3-30B-A3B": "qwen3",
    "Qwen/Qwen3-30B-A3B-Instruct-2507": "qwen3",
    "Qwen/Qwen3-30B-A3B-Thinking-2507": "qwen3",
    "Qwen/Qwen3-235B-A22B": "qwen3",
    # PrimeIntellect Qwen3 — both sizes share the same Qwen3-Coder-style
    # template with XML tool definitions and calls.
    "PrimeIntellect/Qwen3-0.6B": "prime-qwen3",
    "PrimeIntellect/Qwen3-1.7B": "prime-qwen3",
    # Qwen3.5. All seven sizes share the same renderer. The 4B / 9B /
    # 35B-A3B / 122B-A10B / 397B-A17B chat template defaults
    # ``enable_thinking=true`` (open ``<think>\n`` at the gen prompt);
    # the smaller 0.8B / 2B variants flip the polarity (default
    # ``enable_thinking=false``, empty ``<think>\n\n</think>\n\n``).
    # ``Qwen35Renderer`` hard-codes this polarity per model
    # (``_ENABLE_THINKING_DEFAULTS``), so all seven sizes are
    # token-for-token parity-tested against their own
    # ``apply_chat_template`` — including with
    # ``add_generation_prompt=True``.
    "Qwen/Qwen3.5-0.8B": "qwen3.5",
    "Qwen/Qwen3.5-2B": "qwen3.5",
    "Qwen/Qwen3.5-4B": "qwen3.5",
    "Qwen/Qwen3.5-9B": "qwen3.5",
    "Qwen/Qwen3.5-35B-A3B": "qwen3.5",
    "Qwen/Qwen3.5-122B-A10B": "qwen3.5",
    "Qwen/Qwen3.5-397B-A17B": "qwen3.5",
    # Qwen3.6.
    "Qwen/Qwen3.6-35B-A3B": "qwen3.6",
    # Qwen3.8.
    "Qwen/Qwen3.8-27B": "qwen3.8",
    "Qwen/Qwen3.8-Flash-Next": "qwen3.8",
    # Qwen4.
    "Qwen/Qwen4-35B-A3B": "qwen4",
    "Qwen/Qwen4-35B-A3B-FP8": "qwen4",
    # Qwen3-VL.
    "Qwen/Qwen3-VL-4B-Instruct": "qwen3-vl",
    "Qwen/Qwen3-VL-8B-Instruct": "qwen3-vl",
    "Qwen/Qwen3-VL-30B-A3B-Instruct": "qwen3-vl",
    # Gemma 4 instruction checkpoints share Google's canonical turn/tool
    # grammar and dynamic Gemma4Processor image expansion. E2B/E4B omit the
    # disabled-thinking empty-channel prefill used by the 26B/31B revision;
    # Gemma4Renderer detects that small template variant per tokenizer.
    "google/gemma-4-E2B-it": "gemma4",
    "google/gemma-4-E4B-it": "gemma4",
    "google/gemma-4-26B-A4B-it": "gemma4",
    "google/gemma-4-31B-it": "gemma4",
    # GLM-5 family (GLM-4.7 reuses the GLM-5 template).
    "zai-org/GLM-5": "glm-5",
    "zai-org/GLM-5-FP8": "glm-5",
    "zai-org/GLM-4.7-Flash": "glm-5",
    "zai-org/GLM-5.1": "glm-5.1",
    "zai-org/GLM-5.3": "glm-5.3",
    "zai-org/GLM-5.3-BF16": "glm-5.3",
    "zai-org/GLM-5.3-Flash": "glm-5.3-flash",
    "zai-org/GLM-5.3-Flash-BF16": "glm-5.3-flash",
    # GLM-4.5.
    "THUDM/GLM-4.5-Air": "glm-4.5",
    "zai-org/GLM-4.5-Air": "glm-4.5",
    # MiniMax.
    "MiniMaxAI/MiniMax-M2": "minimax-m2",
    "MiniMaxAI/MiniMax-M2.5": "minimax-m2",
    # DeepSeek V3 (non-reasoning).
    "deepseek-ai/DeepSeek-V3": "deepseek-v3",
    "deepseek-ai/DeepSeek-V3-Base": "deepseek-v3",
    # DeepSeek R1 (reasoning).
    "deepseek-ai/DeepSeek-R1": "deepseek-r1",
    "deepseek-ai/DeepSeek-R1-0528": "deepseek-r1",
    # DeepSeek V4 Flash 0731 uses the repository's Python DSML encoder (the
    # tokenizer intentionally ships no Jinja chat_template).
    "deepseek-ai/DeepSeek-V4-Flash-0731": "deepseek-v4",
    # INTELLECT-4 ships no chat template: its tokenizer only adds the format's
    # tags as special tokens.
    "PrimeIntellect/INTELLECT-4": "intellect-4",
    # Kimi K2 (K2.5 and K2.6 share the K2.5 template, distinct from K2).
    "moonshotai/Kimi-K2-Instruct": "kimi-k2",
    "moonshotai/Kimi-K2.5": "kimi-k2.5",
    "moonshotai/Kimi-K2.6": "kimi-k2.5",
    # Nemotron 3. Nano / Super share one chat-template variant (``nemotron-3``);
    # the Ultra checkpoints use the Ultra variant (``nemotron-3-ultra``, distinct
    # ``</think>`` glue). Both route to the same Nemotron3Renderer, which selects
    # the variant from the resolved config's ``name``. BF16 and FP8 share the
    # same tokenizer and template.
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16": "nemotron-3",
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16": "nemotron-3",
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": "nemotron-3-ultra",
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-FP8": "nemotron-3-ultra",
    # Nemotron 3.5 (Lightning). Its template is the Ultra variant's minus the
    # effort kwarg (``nemotron-3.5``).
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "nemotron-3.5",
    "nvidia/NVIDIA-Nemotron-3.5-Super-EA-09112026": "nemotron-3.5",
    # Llama 3.2 (Instruct). Tested against the gated meta-llama repos and
    # the unrestricted unsloth/... mirror, which ships a byte-identical
    # chat template. ``Llama3Renderer`` defaults ``date_string`` to
    # "26 Jul 2024" — matching the chat template's strftime fallback —
    # so the renderer is reproducible. Pass ``date_string=...`` at
    # construction to pin a different date.
    "meta-llama/Llama-3.2-1B-Instruct": "llama-3",
    "meta-llama/Llama-3.2-3B-Instruct": "llama-3",
    # Poolside Laguna. These checkpoints ship distinct chat templates, each
    # mirrored by its own renderer class/config discriminator.
    "poolside/Laguna-XS.2": "laguna-xs.2",
    "poolside/Laguna-M.1": "laguna-m.1",
    "poolside/Laguna-XS-2.1": "laguna-xs-2.1",
    "poolside/Laguna-S-2.1": "laguna-s-2.1",
    # GPT-OSS.
    "openai/gpt-oss-20b": "gpt-oss",
    "openai/gpt-oss-120b": "gpt-oss",
    # Muse Glimmer (ATEM channel format; images as one <|patch|> each).
    "meta-models/Muse-Glimmer-30B": "muse-glimmer",
    # Thinking Machines Inkling checkpoints share byte-identical tokenizer,
    # chat-template, and processor assets (vision + audio; transformers >= 5.14).
    "thinkingmachines/Inkling": "inkling",
    "thinkingmachines/Inkling-Small": "inkling",
    "thinkingmachines/Inkling-2-Small": "inkling-2",
    "thinkingmachines/Inkling-2-Small-MXFP8": "inkling-2",
    "thinkingmachines/Inkling-2-Small-bf16": "inkling-2",
    "thinkingmachines/Inkling-2-Mini": "inkling-2",
    # Tencent Hunyuan Hy3 (295B-A21B MoE). The FP8 checkpoint shares the same
    # tokenizer and chat template. Hy3-preview is deliberately unmapped: it
    # ships an older, incompatible template (un-suffixed special tokens,
    # ``interleaved_thinking`` instead of ``preserved_thinking``).
    "tencent/Hy3": "hy3",
    "tencent/Hy3-FP8": "hy3",
}


# Per-model declaration of supported non-text modalities. Drives the
# multimodal parity test matrix in ``tests/test_multimodal.py`` — each
# ``(model, modality)`` pair gets a parity test against
# ``processor.apply_chat_template`` + ``processor(...)``. Add a model
# here when its renderer supports a new modality; the test matrix
# picks it up automatically.
#
# Modality values: ``"image"``, ``"video"``, ``"audio"``. Text is implicit
# (every model supports it), so it doesn't appear in the set.
MULTIMODAL_MODELS: dict[str, set[str]] = {
    "nvidia/NVIDIA-Nemotron-3.5-Super-EA-09112026": {"image"},
    "Qwen/Qwen3-VL-4B-Instruct": {"image"},
    "Qwen/Qwen3-VL-8B-Instruct": {"image"},
    "Qwen/Qwen3-VL-30B-A3B-Instruct": {"image"},
    "google/gemma-4-E2B-it": {"image"},
    "google/gemma-4-E4B-it": {"image"},
    "google/gemma-4-26B-A4B-it": {"image"},
    "google/gemma-4-31B-it": {"image"},
    # Qwen3.5 is itself a VLM family (HF tag ``image-text-to-text``,
    # processor class ``Qwen3VLProcessor``) — same vision tokens and
    # image-processor as Qwen3-VL, with a different tool-call format.
    "Qwen/Qwen3.5-0.8B": {"image"},
    "Qwen/Qwen3.5-2B": {"image"},
    "Qwen/Qwen3.5-4B": {"image"},
    "Qwen/Qwen3.5-9B": {"image"},
    "Qwen/Qwen3.5-35B-A3B": {"image"},
    "Qwen/Qwen3.5-122B-A10B": {"image"},
    "Qwen/Qwen3.5-397B-A17B": {"image"},
    # Qwen3.6 extends Qwen3.5's chat template; same VL bits, only
    # tool-call argument serialization differs.
    "Qwen/Qwen3.6-35B-A3B": {"image"},
    # Qwen3.8 adds reasoning-effort control and preserves thinking by default.
    "Qwen/Qwen3.8-27B": {"image"},
    "Qwen/Qwen3.8-Flash-Next": {"image"},
    # Qwen4 ships Qwen4VLProcessor / Qwen2VLImageProcessorFast.
    "Qwen/Qwen4-35B-A3B": {"image"},
    "Qwen/Qwen4-35B-A3B-FP8": {"image"},
    # Kimi K2.5 / K2.6 are unified VLMs (HF tag ``image-text-to-text``)
    # with custom processor (``KimiK25Processor`` + ``KimiK25VisionProcessor``).
    # Vision wrap is different from Qwen-VL:
    # ``<|media_begin|>image<|media_content|><|media_pad|><|media_end|>`` —
    # only ONE ``<|media_pad|>`` per image in ``input_ids``; per-patch
    # expansion happens internally in the model from ``pixel_values`` /
    # ``grid_thws``.
    "moonshotai/Kimi-K2.5": {"image"},
    "moonshotai/Kimi-K2.6": {"image"},
    "thinkingmachines/Inkling": {"image", "audio"},
    "thinkingmachines/Inkling-Small": {"image", "audio"},
}


_TRANSFORMERS_INSTALL_HINT = (
    "Install the optional dependency with "
    "`pip install 'renderers[transformers]'` (or "
    "`uv add 'renderers[transformers]'`). Text-only renderers work without "
    "it when constructed with a compatible tokenizer object."
)


def _require_transformers(feature: str) -> Any:
    """Return ``transformers`` or raise an actionable optional-extra error."""
    try:
        import transformers
    except ImportError as exc:
        raise ImportError(
            f"{feature} requires Transformers. {_TRANSFORMERS_INSTALL_HINT}"
        ) from exc
    return transformers


def _model_has_vision_config(model_name: str) -> bool:
    """Return True if the HF config for ``model_name`` declares vision inputs.

    Used by ``create_renderer`` to fail loudly on VLMs that miss the
    ``MODEL_RENDERER_MAP`` exact-match lookup. DefaultRenderer silently
    drops images (it only knows ``apply_chat_template`` + text tokens),
    so a VLM falling back to it would produce token streams that don't
    match what the trainer reconstructs — a class of bug the renderer
    abstraction exists to prevent.

    Returns False on remote/config failures so a flaky HF probe never blocks a
    legitimate text-only fine-tune. When Transformers itself is unavailable,
    however, auto-resolution cannot safely distinguish an unknown text model
    from an unknown VLM; callers must install the extra or choose an explicit
    renderer config.
    """
    try:
        transformers = _require_transformers("Auto-resolving an unregistered model")
    except ImportError as exc:
        raise ImportError(
            f"Cannot auto-resolve unregistered model {model_name!r} without "
            "checking whether it is multimodal. Install "
            "`renderers[transformers]`, or pass an explicit typed renderer "
            "config such as `DefaultRendererConfig()` for a known text-only "
            "model."
        ) from exc
    try:
        cfg = transformers.AutoConfig.from_pretrained(
            model_name, trust_remote_code=False
        )
    except Exception:
        return False
    # Most VLM configs nest a vision tower as ``vision_config`` (Qwen-VL,
    # Llava, Gemma3, Idefics, MiniCPM-V, ...). A few use ``vision_tower``
    # or expose a top-level ``image_token_id``; check those too.
    if getattr(cfg, "vision_config", None) is not None:
        return True
    if getattr(cfg, "vision_tower", None) is not None:
        return True
    if getattr(cfg, "image_token_id", None) is not None:
        return True
    return False


# Models whose tokenizer requires ``trust_remote_code=True`` AND a pinned
# revision. Empirical audit (2026-05-07) confirms only the Moonshot
# Kimi-K2 family ships an ``auto_map.AutoTokenizer`` entry that runs
# repo-supplied Python on every ``AutoTokenizer.from_pretrained`` call —
# every other model in ``MODEL_RENDERER_MAP`` loads cleanly without it.
#
# Pinning the revision keeps the trust narrow: even with
# ``trust_remote_code=True``, transformers downloads / executes the
# tokenizer Python from this exact commit only. A future malicious push
# to the Moonshot HF repo doesn't auto-propagate to callers of
# ``load_tokenizer``. Bump these SHAs deliberately, with review.
TRUSTED_REVISIONS: dict[str, str] = {
    "moonshotai/Kimi-K2-Instruct": "fd1984e2b7a3350dbf7305fe73a4ede25c14de50",
    "moonshotai/Kimi-K2.5": "4d01dfe0332d63057c186e0b262165819efb6611",
    "moonshotai/Kimi-K2.6": "2755962d07cb42aa2d988a35bcb65cd4a9c2de82",
    "Qwen/Qwen4-35B-A3B": "849378c8db0d4537b7c6731738147378729d8920",
    "Qwen/Qwen4-35B-A3B-FP8": "4d35041fcd017a5608bd83bb65388757919d029c",
}


# Tokenizer repos to use when a canonical model repo is gated but an
# audited unrestricted mirror ships byte-identical tokenizer files and
# chat_template. The returned tokenizer keeps the caller's original
# ``name_or_path`` so exact-match renderer resolution still uses
# ``MODEL_RENDERER_MAP``.
TOKENIZER_SOURCE_OVERRIDES: dict[str, str] = {
    "meta-llama/Llama-3.2-1B-Instruct": "unsloth/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct": "unsloth/Llama-3.2-3B-Instruct",
}


def _tokenizer_source_for(model_name_or_path: str) -> str:
    return TOKENIZER_SOURCE_OVERRIDES.get(model_name_or_path, model_name_or_path)


def _tokenizer_load_kwargs(model_name_or_path: str) -> dict[str, Any]:
    revision = TRUSTED_REVISIONS.get(model_name_or_path)
    if revision is not None:
        return {"trust_remote_code": True, "revision": revision}
    return {"trust_remote_code": False}


def _preserve_requested_tokenizer_name(
    tokenizer,
    *,
    requested_name_or_path: str,
    loaded_name_or_path: str,
):
    if requested_name_or_path == loaded_name_or_path:
        return tokenizer

    try:
        tokenizer.name_or_path = requested_name_or_path
    except Exception:
        init_kwargs = getattr(tokenizer, "init_kwargs", None)
        if isinstance(init_kwargs, dict):
            init_kwargs["name_or_path"] = requested_name_or_path

    if getattr(tokenizer, "name_or_path", "") != requested_name_or_path:
        raise RuntimeError(
            f"Loaded tokenizer for {requested_name_or_path!r} from "
            f"{loaded_name_or_path!r}, but could not preserve the requested "
            "name_or_path for renderer auto-resolution."
        )
    return tokenizer


def _load_fast_tokenizer_directly(
    model_name_or_path: str, revision: str | None
) -> Any | None:
    """Load a self-contained fast tokenizer without building the model config.

    ``AutoTokenizer.from_pretrained`` eagerly constructs the *model* config to
    resolve the tokenizer class — even for a plain ``PreTrainedTokenizerFast``.
    That construction can raise on modeling-only concerns the tokenizer never
    needs (e.g. RoPE parameter validation for configs that carry nested
    ``rope_parameters``). When the repo ships a complete ``tokenizer.json`` and
    declares no custom tokenizer, the tokenizer is fully self-describing, so we
    load it directly and skip the config detour.

    Returns ``None`` when there's nothing safe to load this way — a custom
    ``auto_map`` tokenizer (which must run through ``AutoTokenizer`` with
    ``trust_remote_code``) or no fast tokenizer at all — so the caller can
    surface its original error instead.
    """
    from transformers import PreTrainedTokenizerFast
    from transformers.models.auto.tokenization_auto import get_tokenizer_config

    try:
        if "auto_map" in get_tokenizer_config(model_name_or_path, revision=revision):
            return None
        return PreTrainedTokenizerFast.from_pretrained(
            model_name_or_path, revision=revision
        )
    except Exception:
        return None


_DYNAMIC_IMPORT_LOCK = threading.Lock()
# Optional imports referenced only inside SGLang/runtime hooks (e.g.
# ``Qwen4Tokenizer.init_xgrammar``) that ``transformers.dynamic_module_utils``
# statically flags via AST inspection even though tokenization never calls them.
_OPTIONAL_REMOTE_TOKENIZER_IMPORTS = frozenset({"xgrammar"})


@contextmanager
def _filter_optional_remote_imports():
    """Filter optional runtime-only imports (e.g. ``xgrammar``) during HF dynamic module loading."""
    import transformers.dynamic_module_utils as dmu

    with _DYNAMIC_IMPORT_LOCK:
        orig_get_imports = dmu.get_imports

        def _filtered_get_imports(filename: Any) -> list[str]:
            return [
                mod
                for mod in orig_get_imports(filename)
                if mod not in _OPTIONAL_REMOTE_TOKENIZER_IMPORTS
            ]

        dmu.get_imports = _filtered_get_imports
        try:
            yield
        finally:
            dmu.get_imports = orig_get_imports


def _load_remote_tokenizer_fallback(
    model_name_or_path: str, kwargs: dict[str, Any]
) -> Any:
    """Retry a trusted remote-code tokenizer load without model AutoConfig
    resolution or optional runtime-only hook imports like ``xgrammar``."""
    from transformers import AutoTokenizer, PreTrainedConfig

    retry_kwargs = dict(kwargs)
    if "config" not in retry_kwargs:
        try:
            retry_kwargs["config"] = PreTrainedConfig.from_pretrained(
                model_name_or_path,
                revision=kwargs.get("revision"),
            )
        except Exception:
            pass

    with _filter_optional_remote_imports():
        return AutoTokenizer.from_pretrained(model_name_or_path, **retry_kwargs)


def _load_tokenizer_via_auto(model_name_or_path: str, **kwargs) -> Any:
    """``AutoTokenizer.from_pretrained`` with config-free and remote fallbacks.

    renderers needs the tokenizer, not the model. If ``AutoTokenizer`` fails
    while building the model config it loads to resolve the tokenizer class,
    retry by loading the repo's self-contained ``tokenizer.json`` directly (or
    with a generic ``PreTrainedConfig`` and optional-import filter for reviewed
    ``trust_remote_code=True`` tokenizers such as Qwen4). The original error is
    re-raised if all fallbacks fail.
    """
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_name_or_path, **kwargs)
    except Exception as exc:
        if kwargs.get("trust_remote_code"):
            try:
                return _load_remote_tokenizer_fallback(model_name_or_path, kwargs)
            except Exception:
                pass
        tok = _load_fast_tokenizer_directly(
            model_name_or_path, revision=kwargs.get("revision")
        )
        if tok is None:
            raise
        logger.debug(
            "AutoTokenizer.from_pretrained(%r) failed building the model config "
            "(%s: %s); loaded the tokenizer directly from tokenizer.json.",
            model_name_or_path,
            type(exc).__name__,
            str(exc)[:160],
        )
        return tok


def load_tokenizer(model_name_or_path: str, *, revision: str | None = None):
    """Load a tokenizer with the renderers-package security policy.

    Default ``trust_remote_code=False``. Models listed in
    ``TRUSTED_REVISIONS`` (Moonshot Kimi-K2 family) load with
    ``trust_remote_code=True`` AND a pinned ``revision=<sha>`` so
    transformers only executes the reviewed commit's tokenizer Python.
    ``revision`` pins ordinary assets without overriding reviewed remote code.

    ``AutoTokenizer.from_pretrained`` eagerly builds the model config to
    resolve the tokenizer class. If that construction raises on a
    modeling-only concern the tokenizer doesn't need (e.g. RoPE
    validation for configs with nested ``rope_parameters``), we fall
    back to loading the repo's self-contained ``tokenizer.json``
    directly — see ``_load_tokenizer_via_auto``.

    Canonical Meta Llama-3.2 Instruct repos are gated on HuggingFace. For
    those exact IDs we load tokenizer files from the audited unrestricted
    ``unsloth`` mirrors instead, then restore ``tokenizer.name_or_path`` to
    the requested Meta ID so auto-resolution still selects ``Llama3Renderer``.
    Requires the ``renderers[transformers]`` extra.
    """
    try:
        _require_transformers("Loading a tokenizer")
        load_name_or_path = _tokenizer_source_for(model_name_or_path)
        kwargs = _tokenizer_load_kwargs(load_name_or_path)
        if revision is not None:
            trusted_revision = kwargs.get("revision")
            if trusted_revision is not None and revision != trusted_revision:
                raise ValueError("Cannot override the reviewed remote-code revision")
            kwargs["revision"] = revision
        tok = _load_tokenizer_via_auto(load_name_or_path, **kwargs)
        return _preserve_requested_tokenizer_name(
            tok,
            requested_name_or_path=model_name_or_path,
            loaded_name_or_path=load_name_or_path,
        )
    except Exception as exc:
        exc.add_note(f"While loading tokenizer {model_name_or_path!r}.")
        raise


def _populate_registry():
    if RENDERER_REGISTRY:
        return
    from renderers.deepseek_r1 import DeepSeekR1Renderer
    from renderers.deepseek_v3 import DeepSeekV3Renderer
    from renderers.deepseek_v4 import DeepSeekV4Renderer
    from renderers.deepseek_v41 import DeepSeekV41Renderer
    from renderers.default import DefaultRenderer
    from renderers.gemma4 import Gemma4Renderer
    from renderers.glm5 import (
        GLM5Renderer,
        GLM51Renderer,
        GLM53FlashRenderer,
        GLM53Renderer,
    )
    from renderers.glm45 import GLM45Renderer
    from renderers.gpt_oss import GptOssRenderer
    from renderers.hy3 import Hy3Renderer
    from renderers.inkling import InklingRenderer
    from renderers.inkling2 import Inkling2Renderer
    from renderers.intellect4 import Intellect4Renderer
    from renderers.kimi_k2 import KimiK2Renderer
    from renderers.kimi_k25 import KimiK25Renderer
    from renderers.laguna_s21 import LagunaS21Renderer
    from renderers.laguna_xs2 import (
        LagunaM1Renderer,
        LagunaXS2Renderer,
        LagunaXS21Renderer,
    )
    from renderers.llama_3 import Llama3Renderer
    from renderers.minimax_m2 import MiniMaxM2Renderer
    from renderers.muse_glimmer import MuseGlimmerRenderer
    from renderers.nemotron3 import (
        Nemotron3Renderer,
        Nemotron3UltraRenderer,
        Nemotron35Renderer,
    )
    from renderers.prime_qwen3 import PrimeQwen3Renderer
    from renderers.qwen3 import Qwen3Renderer
    from renderers.qwen3_vl import Qwen3VLRenderer
    from renderers.qwen35 import Qwen35Renderer
    from renderers.qwen36 import Qwen36Renderer
    from renderers.qwen38 import Qwen38Renderer
    from renderers.qwen4 import Qwen4Renderer

    RENDERER_REGISTRY.update(
        {
            "default": DefaultRenderer,
            "qwen3": Qwen3Renderer,
            "prime-qwen3": PrimeQwen3Renderer,
            "qwen3-vl": Qwen3VLRenderer,
            "gemma4": Gemma4Renderer,
            "qwen3.5": Qwen35Renderer,
            "qwen3.6": Qwen36Renderer,
            "qwen3.8": Qwen38Renderer,
            "qwen4": Qwen4Renderer,
            "glm-5": GLM5Renderer,
            "glm-5.1": GLM51Renderer,
            "glm-5.3": GLM53Renderer,
            "glm-5.3-flash": GLM53FlashRenderer,
            "glm-4.5": GLM45Renderer,
            "minimax-m2": MiniMaxM2Renderer,
            "deepseek-v3": DeepSeekV3Renderer,
            "deepseek-r1": DeepSeekR1Renderer,
            "deepseek-v4": DeepSeekV4Renderer,
            "deepseek-v4.1": DeepSeekV41Renderer,
            "hy3": Hy3Renderer,
            "intellect-4": Intellect4Renderer,
            "inkling": InklingRenderer,
            "inkling-2": Inkling2Renderer,
            "kimi-k2": KimiK2Renderer,
            "kimi-k2.5": KimiK25Renderer,
            "laguna-xs.2": LagunaXS2Renderer,
            "laguna-m.1": LagunaM1Renderer,
            "laguna-xs-2.1": LagunaXS21Renderer,
            "laguna-s-2.1": LagunaS21Renderer,
            "llama-3": Llama3Renderer,
            "nemotron-3": Nemotron3Renderer,
            "nemotron-3-ultra": Nemotron3UltraRenderer,
            "nemotron-3.5": Nemotron35Renderer,
            "gpt-oss": GptOssRenderer,
            "muse-glimmer": MuseGlimmerRenderer,
        }
    )


def create_renderer(
    tokenizer,
    config: "RendererConfig | None" = None,
    *,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> Renderer:
    """Create a Renderer from a typed config.

    Args:
        tokenizer: An object satisfying :class:`Tokenizer`; the generic
            fallback additionally requires :class:`ChatTemplateTokenizer`.
        config: Typed renderer config — one of the variants of
            :data:`renderers.RendererConfig`. ``None`` defaults to
            :class:`AutoRendererConfig`, which resolves to a concrete
            renderer using ``tokenizer.name_or_path`` against
            ``MODEL_RENDERER_MAP``. To enable structured-output parsing
            on the default renderer, pass :class:`DefaultRendererConfig`
            with ``tool_parser`` / ``reasoning_parser`` set. To override
            template-control kwargs (e.g. ``enable_thinking``), pass
            the specific :class:`Qwen3RendererConfig`,
            :class:`GLM5RendererConfig` etc. and set those fields.
        chat_template_kwargs: Optional per-run chat-template kwargs. When
            ``config`` is auto/``None``, renderers first resolves the concrete
            config from ``tokenizer.name_or_path`` and then validates these
            kwargs against that config.

    Selecting the auto-renderer for a model without a registered renderer
    probes Hugging Face ``AutoConfig`` before falling back to
    :class:`DefaultRenderer`, so unknown VLMs fail instead of silently dropping
    media. Without the ``transformers`` extra, pass an explicit renderer config
    for unregistered model names.
    """
    _populate_registry()

    try:
        config = _resolve_renderer_config(
            tokenizer,
            config,
            chat_template_kwargs=chat_template_kwargs,
        )
        from renderers.configs import CustomRendererConfig
        from renderers.custom import custom_renderer_config, load_custom_renderer

        if isinstance(config, CustomRendererConfig):
            renderer_cls = load_custom_renderer(config.import_path)
            return renderer_cls(tokenizer, custom_renderer_config(config))
        cls = RENDERER_REGISTRY.get(config.name)
        if cls is None:
            raise ValueError(
                f"Unknown renderer {config.name!r}. Available: {', '.join(sorted(RENDERER_REGISTRY))}"
            )
        return cls(tokenizer, config)
    except Exception as exc:
        model_name = getattr(tokenizer, "name_or_path", "<unnamed tokenizer>")
        renderer_name = config.name if config is not None else "auto"
        exc.add_note(
            f"While creating renderer {renderer_name!r} for tokenizer {model_name!r}."
        )
        raise


def template_field_names(config: "RendererConfig") -> frozenset[str]:
    """Chat-template kwargs that ``config``'s renderer accepts, custom renderers included."""
    from renderers.configs import CustomRendererConfig
    from renderers.custom import load_custom_renderer

    if isinstance(config, CustomRendererConfig):
        return load_custom_renderer(
            config.import_path
        ).config_class.template_field_names()
    return type(config).template_field_names()


def merge_chat_template_kwargs(
    config: "RendererConfig",
    chat_template_kwargs: Mapping[str, Any] | None,
) -> "RendererConfig":
    """Return ``config`` with the template kwargs applied, validated against its allowlist."""
    if not chat_template_kwargs:
        return config
    if not isinstance(chat_template_kwargs, Mapping):
        raise TypeError("chat_template_kwargs must be a mapping.")
    from renderers.configs import CustomRendererConfig
    from renderers.custom import load_custom_renderer

    kwargs = dict(chat_template_kwargs)
    config_cls = type(config)
    # A custom config carries its renderer's fields as extras, so the renderer's
    # own config class decides which kwargs are template controls.
    fields_cls = (
        load_custom_renderer(config.import_path).config_class
        if isinstance(config, CustomRendererConfig)
        else config_cls
    )
    allowed = fields_cls.template_field_names()
    if fields_cls._allow_opaque_template_kwargs:
        reserved = frozenset(fields_cls.model_fields) - allowed - {"name"}
        unsupported = frozenset(kwargs) & reserved
    else:
        unsupported = frozenset(kwargs) - allowed
    if unsupported:
        allowed_text = (
            "opaque Jinja kwargs"
            if fields_cls._allow_opaque_template_kwargs
            else ", ".join(sorted(allowed)) or "(none)"
        )
        raise ValueError(
            f"Unsupported chat_template_kwargs for {config.name!r}: "
            f"{sorted(unsupported)}. Allowed: {allowed_text}. Pass "
            "renderer-internal options through the typed config instead."
        )
    data: dict[str, Any] = {"name": config.name}
    for field_name in config.__pydantic_fields_set__:
        data[field_name] = getattr(config, field_name)
    data.update(getattr(config, "model_extra", None) or {})
    data.update(kwargs)
    return config_cls.model_validate(data)


def _resolve_renderer_config(
    tokenizer,
    config: "RendererConfig | None",
    *,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> "RendererConfig":
    """Resolve auto/default config and merge chat-template kwargs."""
    from renderers.configs import AutoRendererConfig

    if config is None:
        config = AutoRendererConfig()

    if isinstance(config, AutoRendererConfig):
        return _resolve_auto_config(
            tokenizer,
            config,
            chat_template_kwargs=chat_template_kwargs,
        )

    return merge_chat_template_kwargs(config, chat_template_kwargs)


def _resolve_auto_config(
    tokenizer,
    auto: "AutoRendererConfig",
    *,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> "RendererConfig":
    """Map ``AutoRendererConfig`` → concrete typed config via the
    tokenizer's ``name_or_path``.

    Fine-tunes and renamed checkpoints miss on purpose — their chat
    template may differ from the original even when the architecture
    matches, so silently mapping them would produce template-parity
    bugs. Set ``config=<typed renderer config>`` explicitly for those.
    """
    from renderers.configs import DefaultRendererConfig, _config_class_for

    model_name = getattr(tokenizer, "name_or_path", "")
    renderer_name = MODEL_RENDERER_MAP.get(model_name)

    preserve_carry = {}
    if auto.thinking_retention is not None:
        preserve_carry["thinking_retention"] = auto.thinking_retention

    if renderer_name is not None:
        cfg_cls = _config_class_for(renderer_name)
        return merge_chat_template_kwargs(
            cfg_cls(**preserve_carry),
            chat_template_kwargs,
        )

    if chat_template_kwargs:
        raise ValueError(
            "AutoRendererConfig cannot apply chat_template_kwargs for unknown "
            f"model {model_name!r}. Pass an explicit model-specific renderer "
            "config, or use DefaultRendererConfig explicitly for opaque "
            "apply_chat_template kwargs."
        )

    # No match. For VLMs this must be fatal: DefaultRenderer only knows
    # ``apply_chat_template`` + text tokens, so it would silently drop
    # images and produce a token stream the trainer can't reconstruct.
    # Catch this at the renderer-selection seam — well before any
    # rollout — so the failure mode is "config error at startup," not
    # "mysterious KL divergence after 100 steps."
    if model_name in MULTIMODAL_MODELS or _model_has_vision_config(model_name):
        supported_vlms = sorted(MULTIMODAL_MODELS)
        raise ValueError(
            f"No multimodal renderer registered for {model_name!r}, and "
            f"DefaultRenderer would silently drop images. Register a "
            f"renderer in MODEL_RENDERER_MAP (currently supported VLMs: "
            f"{supported_vlms}), or pass an explicit typed renderer "
            f"config if you know what you're doing."
        )

    # Text-only fall back to default (apply_chat_template). For fine-tunes
    # with customized chat templates this is the *correct* choice, so we
    # don't warn. Note the pick at INFO and advertise the parser knobs.
    if auto.thinking_retention is not None:
        raise NotImplementedError(
            "Auto-resolved DefaultRenderer can't selectively re-emit "
            "dropped reasoning_content. Pass an explicit typed renderer "
            "config (model-specific) if you need thinking_retention != "
            "'template'."
        )
    logger.info(
        "No model-specific renderer matched %r. Using DefaultRenderer "
        "(apply_chat_template). Pass DefaultRendererConfig(tool_parser=..., "
        "reasoning_parser=...) to enable structured output parsing.",
        model_name or "<unnamed tokenizer>",
    )
    return DefaultRendererConfig()


# ---------------------------------------------------------------------------
# Standalone helpers that work with any Renderer implementation
# ---------------------------------------------------------------------------


# Match prime-rl's multimodal token type convention: 0=text, 1=image, 2=video.
_MM_TYPE_ID: dict[str, int] = {"image": 1, "video": 2}


@dataclass(frozen=True)
class RenderedTrainingSample:
    """Output of :func:`build_training_sample`.

    ``token_ids`` and ``loss_mask`` are always populated. ``multi_modal_data``
    and ``mm_token_type_ids`` are populated only when a multimodal renderer
    actually emitted media (both ``None`` for text-only renderers and for
    text-only samples through a VLM renderer), so the text path is unchanged.
    """

    token_ids: list[int]
    loss_mask: list[bool]
    multi_modal_data: "MultiModalData | None" = None
    mm_token_type_ids: list[int] | None = None


def _build_mm_token_type_ids(
    mm_placeholders: dict[str, list[PlaceholderRange]], length: int
) -> list[int]:
    """Per-token modality flags (0=text, 1=image, 2=video) from placeholder ranges."""
    ids = [0] * length
    for modality, ranges in mm_placeholders.items():
        type_id = _MM_TYPE_ID.get(modality, 0)
        if type_id == 0:
            continue
        for r in ranges:
            end = min(r.offset + r.length, length)
            for i in range(r.offset, end):
                ids[i] = type_id
    return ids


def build_training_sample(
    renderer: Renderer,
    messages: list[Message],
    *,
    role_to_mask: Callable[[Message], bool] | None = None,
    tools: list[ToolSpec] | None = None,
    content_sft_roles: "set[str] | frozenset[str] | None" = None,
    ensure_final_stop: bool = False,
    message_loss_mask: list[bool | int] | None = None,
) -> RenderedTrainingSample:
    """Build a :class:`RenderedTrainingSample` for supervised training.

    Returns ``token_ids`` + ``loss_mask`` (always), plus ``multi_modal_data``
    and ``mm_token_type_ids`` when the renderer emitted media (``None`` for
    text — the text token_ids/loss_mask are byte-identical to before).

    Single render() call + message_indices → per-token mask.
    Replaces build_incremental_token_mask (O(N) renders → O(1)).

    When ``role_to_mask`` is omitted, ``loss_mask`` is the renderer's
    ``sampled_mask`` directly: every token the model would have
    produced at inference is trainable, regardless of which message
    it's attributed to. This is the recommended default for renderer
    callers — the renderer owns the per-token "is this model output"
    signal, so role-level filtering becomes a downstream constraint
    rather than a precondition. Sampled closing markers, including GLM's
    ``<|user|>`` / ``<|observation|>``, are attributed to their assistant.

    When ``role_to_mask`` is provided, ``loss_mask`` is the AND of the
    role-based attribution and the sampled signal: only tokens the
    model would have produced at inference AND attributed to a
    trainable role pass through. Useful when the caller needs to
    restrict training to a specific role (e.g. assistant-only) even on
    a renderer whose ``sampled_mask`` already covers other roles.

    Renderers that don't populate ``sampled_mask`` (empty list) fall
    back to attribution-only masking — every token attributed to a
    trainable role is trained on, including template-injected
    ``<|im_start|>role\\n`` openers. In this fallback mode
    ``role_to_mask`` is required; calling without it raises
    ``ValueError``.

    ``content_sft_roles`` opts in additional roles for "body-only"
    supervision: for every message whose role is in this set, tokens
    with ``is_content=True`` are marked trainable even though the
    ``sampled_mask`` gate excludes them (the model never samples
    tool / user / system tokens). Template scaffolding around those
    messages — ``<|im_start|>role\\n`` openers, ``<|im_end|>``
    closers, ``<|tool_response>`` wraps, inter-turn ``\\n`` — stays
    masked out, so the model learns to anticipate the body text
    without producing the surrounding special tokens (which would
    interrupt a real rollout). The canonical use case is RL on
    assistant tokens (``role_to_mask=lambda m: m["role"] ==
    "assistant"``) plus SFT on tool response bodies
    (``content_sft_roles={"tool"}``).

    Requires the renderer to populate ``is_content`` for the body-only
    path to fire. Renderers that leave it empty (``DefaultRenderer``,
    or hand-coded renderers that haven't been wired up yet) ignore
    ``content_sft_roles`` silently — falling back to the original
    ``role_to_mask`` + ``sampled_mask`` behaviour.

    ``ensure_final_stop`` appends the renderer's canonical stop token
    when the sample ends with an assistant message that the template
    leaves unterminated. Some templates close an assistant turn only
    via the *next* message's role marker (e.g. GLM's ``<|user|>`` /
    ``<|observation|>``), so a final assistant message renders with no
    stop token at all. No-op when the template already closes the turn
    in-message (ChatML ``<|im_end|>``, Llama ``<|eot_id|>``); where it
    fires, the output intentionally diverges from ``apply_chat_template``.
    Ignored for renderers without ``sampled_mask`` (``DefaultRenderer``) —
    the close of an opaque template can't be located reliably.

    ``message_loss_mask`` optionally selects messages for supervision with
    one boolean or integer 0/1 per message. It only restricts the existing
    mask: selecting a message never enables targets disabled by the role,
    sampled, or content settings. Unselected messages remain context,
    including prefilled assistant turns at arbitrary positions. Sampled
    closing tokens follow their owning assistant, even when a template
    emits them at the next message boundary. A synthesized final stop
    follows the final message's selection. Token ids are unaffected.
    ``None`` preserves the existing mask.
    """
    if message_loss_mask is not None:
        if len(message_loss_mask) != len(messages):
            raise ValueError("message_loss_mask must have one entry per message")
        if any(
            not isinstance(value, (bool, int)) or value not in (0, 1)
            for value in message_loss_mask
        ):
            raise ValueError(
                "message_loss_mask entries must be booleans or integers 0/1"
            )
    rendered = renderer.render(messages, tools=tools)
    has_sampled_info = len(rendered.sampled_mask) == len(rendered.token_ids)
    has_content_info = len(rendered.is_content) == len(rendered.token_ids)
    body_roles: "frozenset[str]"
    if content_sft_roles and has_content_info:
        body_roles = frozenset(content_sft_roles)
    else:
        body_roles = frozenset()

    if role_to_mask is None and not has_sampled_info:
        raise ValueError(
            "role_to_mask is required when the renderer does not populate "
            "sampled_mask. Pass an explicit role filter (e.g. "
            "lambda m: m['role'] == 'assistant') for this renderer."
        )

    loss_mask: list[bool] = []
    for k, msg_idx in enumerate(rendered.message_indices):
        if msg_idx < 0:
            loss_mask.append(False)
            continue
        msg = messages[msg_idx]
        # Body-only path for opt-in roles. Fires only on tokens whose
        # is_content bit is set; never adds the scaffolding around the
        # message, so the model isn't supervised on emitting the role
        # tags / wraps that would derail a rollout.
        if body_roles and msg.get("role") in body_roles:
            loss_mask.append(rendered.is_content[k])
            continue
        if has_sampled_info and not rendered.sampled_mask[k]:
            loss_mask.append(False)
        elif role_to_mask is None:
            # sampled_mask alone gates the loss when no role filter is
            # supplied. ``sampled_mask[k]`` is True here (handled by the
            # branch above), so this token is trainable.
            loss_mask.append(True)
        else:
            loss_mask.append(role_to_mask(msg))

    token_ids = list(rendered.token_ids)
    # Requires sampled_mask (opaque templates hide the assistant close)
    # and a final assistant message the role filter trains.
    if (
        ensure_final_stop
        and has_sampled_info
        and messages[-1].get("role") == "assistant"
        and (role_to_mask is None or role_to_mask(messages[-1]))
    ):
        stop_ids = set(renderer.get_stop_token_ids())
        last_trainable = next(
            (k for k in range(len(loss_mask) - 1, -1, -1) if loss_mask[k]), None
        )
        if last_trainable is None or token_ids[last_trainable] not in stop_ids:
            token_ids.append(renderer.get_stop_token_ids()[0])
            # loss_mask=True marks the token as trainable — the appended
            # stop is a training target, like any sampled token.
            loss_mask.append(True)

    if message_loss_mask is not None:
        for k in range(len(loss_mask)):
            # Any synthesized stop after the rendered sequence belongs to
            # the final assistant, just like an in-message closing token.
            msg_idx = (
                rendered.message_indices[k]
                if k < len(rendered.message_indices)
                else len(messages) - 1
            )
            loss_mask[k] = (
                loss_mask[k] and msg_idx >= 0 and bool(message_loss_mask[msg_idx])
            )

    # Surface the multimodal payload for VLM renderers. ``None`` for text
    # renderers and for text-only samples (empty media) so downstream
    # ``multi_modal_data is not None`` is a reliable "has media" check.
    mm = rendered.multi_modal_data
    if mm is not None and mm.is_empty():
        mm = None
    mm_token_type_ids = (
        _build_mm_token_type_ids(mm.mm_placeholders, len(token_ids))
        if mm is not None and mm.mm_placeholders
        else None
    )
    return RenderedTrainingSample(
        token_ids=token_ids,
        loss_mask=loss_mask,
        multi_modal_data=mm,
        mm_token_type_ids=mm_token_type_ids,
    )


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    max_len = min(len(a), len(b))
    for idx in range(max_len):
        if a[idx] != b[idx]:
            return idx
    return max_len


def trim_to_turn_close(
    previous_prompt_ids: list[int],
    previous_completion_ids: list[int],
    close_token_ids: set[int],
    *,
    synthesize_close: int | None = None,
) -> list[int] | None:
    """Return the longest prefix of ``prev_prompt + prev_completion`` that
    ends at a turn-close token, or ``None`` if none exists and
    ``synthesize_close`` is not provided.

    Scans only within ``prev_completion_ids`` — a close token in
    ``prev_prompt_ids`` is structural template scaffolding, not a turn
    boundary the current step's completion produced.

    When ``prev_completion_ids`` has no close token, the prior turn was
    truncated at max_tokens. The caller opts in to synthesising the
    canonical close by passing ``synthesize_close`` (its token id).
    Otherwise the caller falls back to a fresh re-render.

    An empty ``prev_completion_ids`` means the step sampled nothing, so no
    turn was truncated: ``prev_prompt_ids`` is returned unchanged and
    ``synthesize_close`` is not appended. This keeps the result a prefix of
    the caller's input.

    Synthesis is the one path that can return more tokens than the input:
    ``prev_prompt + prev_completion + [synthesize_close]``. That is
    deliberate — the synthetic close replaces content the model never
    emitted — and only happens for a *non-empty* completion that contains no
    close token.

    Hand-coded renderers pass this helper a set they know describes their
    turn boundaries. DefaultRenderer can't know its template's close, so
    it doesn't call this — it returns ``None`` from ``bridge_to_next_turn``
    unconditionally.
    """
    if not previous_completion_ids:
        # Nothing was sampled, so no turn was truncated and there is no turn
        # boundary to close. The close token already terminating the prompt is
        # structural scaffolding (see above), so synthesising another one here
        # would append a duplicate past the end of the caller's input.
        return list(previous_prompt_ids)
    previous_ids = list(previous_prompt_ids) + list(previous_completion_ids)
    for idx in range(len(previous_ids) - 1, len(previous_prompt_ids) - 1, -1):
        if previous_ids[idx] in close_token_ids:
            return previous_ids[: idx + 1]
    if synthesize_close is None:
        return None
    previous_ids.append(synthesize_close)
    return previous_ids


class AttributedTextSegments(list[tuple[int, bool]]):
    """Token/content pairs with an explicit attribution-availability flag."""

    def __init__(
        self,
        values=(),
        *,
        has_content_attribution: bool,
    ) -> None:
        super().__init__(values)
        self.has_content_attribution = has_content_attribution


def _get_offset_tokenizer(tokenizer: Tokenizer) -> OffsetTokenizer | None:
    """Return ``tokenizer`` when it supports character offsets, else ``None``.

    Hand-coded renderers concatenate scaffold + body in one BPE pass to
    preserve cross-boundary merges, then attribute each resulting token
    back to its source segment via the fast tokenizer's
    ``offset_mapping`` (see :func:`attribute_text_segments`). Tokenizers
    loaded via :func:`load_tokenizer` are ``PreTrainedTokenizerFast``
    instances that satisfy this capability, but BYO tokenizers need not.
    """
    call = getattr(tokenizer, "__call__", None)
    if not callable(call):
        return None
    try:
        encoding = call("a", add_special_tokens=False, return_offsets_mapping=True)
        encoding["input_ids"]
        encoding["offset_mapping"]
    except (KeyError, NotImplementedError, TypeError, ValueError):
        return None
    return cast(OffsetTokenizer, tokenizer)


def _infer_offsets_from_decode(
    tokenizer: Tokenizer,
    token_ids: list[int],
    text: str,
) -> list[tuple[int, int]] | None:
    """Recover token character spans from an exact decoder round-trip.

    This is a narrow fallback for metadata that does not require exposing
    content attribution. Some renderers join text from multiple messages in a
    single BPE pass, so they still need to associate the resulting tokens with
    the right message when a BYO tokenizer has no native offset mapping.

    Decoding individual tokens is linear and exact for the common BPE/SentencePiece
    backends. Byte-fallback tokenizers can require multiple tokens before text
    becomes valid, so a validated cumulative-prefix pass handles that case.
    If either strategy cannot reconstruct ``text`` exactly, callers must use a
    conservative renderer-specific message-index fallback. This helper never
    upgrades the tokenizer's content-attribution capability: ``is_content``
    remains unavailable without native offsets.
    """

    def decode(ids: list[int]) -> str | None:
        variants = (
            {"skip_special_tokens": False, "clean_up_tokenization_spaces": False},
            {"skip_special_tokens": False},
            {},
        )
        for kwargs in variants:
            try:
                decoded = tokenizer.decode(ids, **kwargs)
            except TypeError:
                continue
            except (KeyError, NotImplementedError, UnicodeError, ValueError):
                return None
            return decoded if isinstance(decoded, str) else None
        return None

    pieces: list[str] = []
    for token_id in token_ids:
        piece = decode([token_id])
        if piece is None:
            break
        pieces.append(piece)
    if len(pieces) == len(token_ids) and "".join(pieces) == text:
        offsets: list[tuple[int, int]] = []
        position = 0
        for piece in pieces:
            end = position + len(piece)
            offsets.append((position, end))
            position = end
        return offsets

    offsets = []
    previous_end = 0
    for end_index in range(1, len(token_ids) + 1):
        prefix = decode(token_ids[:end_index])
        if prefix is None or len(prefix) < previous_end or not text.startswith(prefix):
            return None
        current_end = len(prefix)
        offsets.append((previous_end, current_end))
        previous_end = current_end
    if previous_end != len(text):
        return None
    return offsets


def _content_mask_or_empty(
    tokenizer: Tokenizer, content_mask: list[bool]
) -> list[bool]:
    """Return exact content attribution, or the empty-list unavailable sentinel."""
    if _get_offset_tokenizer(tokenizer) is None:
        return []
    return content_mask


def attribute_text_segments(
    tokenizer: Tokenizer,
    segments: "list[tuple[str, bool]]",
    *,
    overlap_is_content: bool = False,
) -> AttributedTextSegments:
    """Tokenize concatenated segments as a single BPE pass and return
    ``(token_id, is_content)`` pairs.

    ``segments`` is a list of ``(text, is_content)`` chunks the renderer
    wants to emit contiguously — for example ``[("user\\n", False),
    (content, True)]`` for a user message. Concatenation is done before
    encoding to preserve BPE merges across the wrap/body boundary; the
    resulting tokens are then attributed back to their source segment
    via the fast tokenizer's ``offset_mapping``.

    A token is attributed to the segment containing its first source
    character (``offset_mapping[k][0]``). Tokens whose first character
    falls exactly on a segment boundary are attributed to the segment
    that *starts* at that offset (the "later" segment). Zero-length
    tokens (rare; usually pre-tokenizer artefacts) are attributed to
    the most recently entered segment.

    ``overlap_is_content=True`` widens the content bit: a token counts
    as content when *any* of its source characters fall in a content
    segment, not just its first. Templates whose wrap glues directly
    onto the body with no whitespace (e.g. ``<user>{content}</user>``)
    can merge wrap and body bytes into one token; under the first-char
    policy such a token would land on the wrap side and the body would
    no longer be recoverable from the content run. Over-inclusion keeps
    every body byte inside the ``is_content=True`` run at the cost of a
    few adjacent wrap bytes.

    When ``tokenizer`` implements :class:`OffsetTokenizer`, the result's
    ``has_content_attribution`` flag is true and each bool is exact. For a
    basic :class:`Tokenizer`, the joined text is still encoded in one pass so
    token IDs remain identical, but the bools are placeholders and
    ``has_content_attribution`` is false. Renderers propagate that state as an
    empty ``RenderedTokens.is_content`` list rather than exposing a partial or
    inaccurate mask.

    Empty input or empty joined text returns an empty list.
    """
    if not segments:
        return AttributedTextSegments([], has_content_attribution=True)
    full_text = "".join(text for text, _ in segments)
    if not full_text:
        return AttributedTextSegments([], has_content_attribution=True)

    offset_tokenizer = _get_offset_tokenizer(tokenizer)
    if offset_tokenizer is None:
        token_ids = tokenizer.encode(full_text, add_special_tokens=False)
        return AttributedTextSegments(
            ((token_id, False) for token_id in token_ids),
            has_content_attribution=False,
        )
    encoding = offset_tokenizer(
        full_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    token_ids = list(encoding["input_ids"])
    offsets = list(encoding["offset_mapping"])

    # Build segment char-span lookup. Track the half-open span
    # [seg_start, seg_end) of each segment and its is_content bit.
    spans: list[tuple[int, int, bool]] = []
    pos = 0
    for text, is_content in segments:
        spans.append((pos, pos + len(text), is_content))
        pos += len(text)
    total_len = pos

    out: list[tuple[int, bool]] = []
    last_is_content = spans[-1][2] if spans else False
    for tok_id, (start, end) in zip(token_ids, offsets):
        if start >= total_len:
            # Token's character offset is past every segment (shouldn't
            # normally happen for add_special_tokens=False, but defensive
            # against tokenizer-specific edge cases).
            out.append((tok_id, last_is_content))
            continue
        if overlap_is_content and end > start:
            out.append(
                (
                    tok_id,
                    any(
                        seg_is_content
                        for seg_start, seg_end, seg_is_content in spans
                        if seg_start < end and start < seg_end
                    ),
                )
            )
            continue
        # Find the segment that contains `start`. Segments are
        # contiguous and ordered, so a linear scan is fine — the inner
        # loop runs at most len(segments) times per token and segments
        # is typically 2-3 in practice.
        is_content = last_is_content
        for seg_start, seg_end, seg_is_content in spans:
            if seg_start <= start < seg_end:
                is_content = seg_is_content
                break
        else:
            # start == total_len handled above; the remaining case is
            # an empty segment in the middle. Empty segments emit no
            # characters, so no token can land in them; fall through to
            # the last non-empty segment's bit.
            pass
        out.append((tok_id, is_content))
    return AttributedTextSegments(out, has_content_attribution=True)


def reject_assistant_in_extension(new_messages: list[Message]) -> bool:
    """Return True if any message in ``new_messages`` is an assistant turn.

    Bridges refuse to re-tokenize assistant content because it would
    replace model-sampled tokens with canonical template text — violating
    the contract that sampled tokens land in training exactly as emitted.
    """
    return any(m.get("role") == "assistant" for m in new_messages)


def _is_user_message(message: Message) -> bool:
    return message.get("role") == "user"


def introduces_user_query(
    new_messages: list[Message],
    *,
    is_user_query: Callable[[Message], bool] = _is_user_message,
) -> bool:
    """Return True if ``new_messages`` opens a new user-query turn.

    The generic boundary is any ``role="user"`` message. Renderers whose
    chat templates define a narrower notion of query boundary can pass their
    own predicate, but the shared default stays role-based.
    """
    return any(is_user_query(m) for m in new_messages)


def resolve_thinking_retention(
    config: Any,
    implied: "ResolvedThinkingRetention",
) -> "ResolvedThinkingRetention":
    """Resolve the effective bridge policy for a renderer instance.

    ``config.thinking_retention is None`` means "derive from template knobs";
    otherwise the explicit generic bridge policy wins. Conflicting explicit
    template/generic knobs are rejected by the typed config validators.
    """
    requested = getattr(config, "thinking_retention", None)
    if requested is None:
        return implied
    return requested


def should_rerender_for_thinking_retention(
    thinking_retention: "ResolvedThinkingRetention",
    new_messages: list[Message],
    *,
    is_user_query: Callable[[Message], bool] = _is_user_message,
) -> bool:
    """Return True when the resolved policy requires a full re-render."""
    if thinking_retention == "template":
        return True
    if thinking_retention == "all":
        return False
    return introduces_user_query(new_messages, is_user_query=is_user_query)


def build_trajectory_step(
    renderer: Renderer,
    prompt_messages: list[Message],
    completion_messages: list[Message],
    *,
    tools: list[ToolSpec] | None = None,
) -> dict[str, Any]:
    """Build prompt_ids / completion_ids / masks for a trajectory step.

    Uses common_prefix_len to find the split point because generation prompts
    may diverge from the full sequence at token boundaries (e.g., ``\\n`` vs
    ``\\n\\n`` when thinking content is empty in Qwen3.5).

    For multimodal renderers, attaches ``multi_modal_data`` keyed on the
    full message sequence (assistant text doesn't carry placeholders, so
    the full-render's mm sidecar covers every image up to and including
    the completion).
    """
    has_completion = len(completion_messages) > 0
    prompt_ids = renderer.render_ids(
        prompt_messages, tools=tools, add_generation_prompt=has_completion
    )
    full_rendered = renderer.render(prompt_messages + completion_messages, tools=tools)
    full_ids = full_rendered.token_ids

    split_idx = _common_prefix_len(prompt_ids, full_ids)
    completion_ids = full_ids[split_idx:]

    out: dict[str, Any] = {
        "prompt_ids": full_ids[:split_idx],
        "prompt_mask": [False] * split_idx,
        "completion_ids": completion_ids,
        "completion_mask": [True] * len(completion_ids),
        "completion_logprobs": [0.0] * len(completion_ids),
        "routed_experts": None,
        "sampler_support": None,
    }
    if (
        full_rendered.multi_modal_data is not None
        and not full_rendered.multi_modal_data.is_empty()
    ):
        out["multi_modal_data"] = full_rendered.multi_modal_data
    return out
