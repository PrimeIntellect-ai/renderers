"""Reasoning boundaries, independent of response parsing and renderer classes."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ReasoningBoundary:
    """Reasoning state and text; None means no reasoning region was opened.

    ``closed_by_tool`` marks a region ended by a tool-call opener rather than
    the format's close marker; the tool call then starts the content.
    """

    is_open: bool
    text: str | None
    closed_by_tool: bool = False


def _decode(tokenizer, ids: list[int]) -> str:
    return tokenizer.decode(ids, skip_special_tokens=False) if ids else ""


def _single_marker_id(tokenizer, marker: str) -> int | None:
    """Prefer grammar token IDs when the tokenizer exposes atomic markers."""
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if convert is None:
        return None
    token = convert(marker)
    if isinstance(token, int) and token != getattr(tokenizer, "unk_token_id", None):
        return token
    return None


def _after_header(
    tokenizer, ids: list[int], header: str, *, last: bool = False
) -> list[int]:
    """Skip a renderer-declared assistant header, including its framing newlines."""
    prefix = list(tokenizer.encode(header, add_special_tokens=False))
    positions = range(len(ids) - len(prefix), -1, -1) if last else [0]
    for i in positions:
        if prefix and ids[i : i + len(prefix)] == prefix:
            ids = ids[i + len(prefix) :]
            while ids and _decode(tokenizer, ids[:1]).strip("\n") == "":
                ids = ids[1:]
            break
    return ids


def prompt_ends_in_reasoning(
    tokenizer,
    prompt_ids: list[int] | None,
    *,
    open_marker: str = "<think>",
    close_marker: str = "</think>",
    stop_ids: set[int] | frozenset[int] = frozenset(),
    assistant_prefix: str = "<|im_start|>assistant\n",
    initial_only: bool = True,
) -> bool:
    """Determine the initial channel from the current assistant prompt prefix."""
    if not prompt_ids:
        return False
    start = next(
        (
            i + 1
            for i in range(len(prompt_ids) - 1, -1, -1)
            if prompt_ids[i] in stop_ids
        ),
        0,
    )
    tail = _after_header(tokenizer, prompt_ids[start:], assistant_prefix, last=True)
    if not initial_only:
        text = _decode(tokenizer, tail)
        return text.rfind(open_marker) > text.rfind(close_marker)
    return scan_reasoning(
        tokenizer,
        tail,
        open_id=_single_marker_id(tokenizer, open_marker),
        close_id=_single_marker_id(tokenizer, close_marker),
        open_marker=open_marker,
        close_marker=close_marker,
        assistant_prefix=assistant_prefix,
    ).is_open


def scan_reasoning(
    tokenizer,
    ids: list[int],
    *,
    prefilled: bool = False,
    assistant_prefix: str = "<|im_start|>assistant\n",
    open_id: int | None = None,
    close_id: int | None = None,
    tool_start_id: int | None = None,
    tool_start_closes_reasoning: bool = False,
    prompt_ids: list[int] | None = None,
    stop_ids: set[int] | frozenset[int] = frozenset(),
    open_marker: str = "<think>",
    close_marker: str = "</think>",
) -> ReasoningBoundary:
    """Read the initial reasoning region without interpreting final content.

    Tagged formats recognize an opener after leading whitespace in the assistant
    body, or continue reasoning opened in the prompt. A first close permanently
    switches to content. Atomic delimiters match token IDs, not lookalike text.

    ``tool_start_closes_reasoning`` lets an atomic tool-call opener end a
    region that has no close marker, as vLLM's parsers do for these formats.
    An explicit close still wins: tool markup before it stays reasoning.
    """
    if prompt_ids is not None:
        prefilled = prompt_ends_in_reasoning(
            tokenizer,
            prompt_ids,
            stop_ids=stop_ids,
            open_marker=open_marker,
            close_marker=close_marker,
            assistant_prefix=assistant_prefix,
        )
    end = next((i for i, token in enumerate(ids) if token in stop_ids), len(ids))
    ids = _after_header(tokenizer, ids[:end], assistant_prefix)
    if open_id is None:
        open_id = _single_marker_id(tokenizer, "<think>")
    if close_id is None:
        close_id = _single_marker_id(tokenizer, "</think>")
    # Reasoning-first grammars have one initial reasoning region. Once it
    # closes, later markers are content, not a new reasoning channel.
    if open_id is not None and close_id is not None:
        opening = next((i for i, token in enumerate(ids) if token == open_id), -1)
        explicit = opening != -1 and not _decode(tokenizer, ids[:opening]).strip()
        if not prefilled and not explicit:
            return ReasoningBoundary(False, None)
        start = opening + 1 if explicit else 0
        close = next((i for i in range(start, len(ids)) if ids[i] == close_id), -1)
        by_tool = False
        if close == -1 and tool_start_closes_reasoning:
            close = next(
                (i for i in range(start, len(ids)) if ids[i] == tool_start_id), -1
            )
            by_tool = close != -1
        return ReasoningBoundary(
            close == -1,
            _decode(
                tokenizer,
                [
                    token
                    for token in ids[start : close if close != -1 else len(ids)]
                    if token != open_id
                ],
            ),
            by_tool,
        )
    text = _decode(tokenizer, ids)
    opening = text.find(open_marker)
    explicit = opening != -1 and not text[:opening].strip()
    if not prefilled and not explicit:
        return ReasoningBoundary(False, None)
    start = opening + len(open_marker) if explicit else 0
    close = text.find(close_marker, start)
    by_tool = False
    if close == -1 and tool_start_closes_reasoning:
        tool = next((i for i, t in enumerate(ids) if t == tool_start_id), -1)
        tool_pos = len(_decode(tokenizer, ids[:tool])) if tool != -1 else -1
        if tool_pos >= start:
            close, by_tool = tool_pos, True
    return ReasoningBoundary(
        close == -1,
        text[start : close if close != -1 else len(text)].replace(open_marker, ""),
        by_tool,
    )
