"""Parse completion tokens into content, reasoning, and tool-call attempts.

Malformed attempts retain their status and token span for training.
"""

from __future__ import annotations

import json
import math
import re
import uuid
from collections.abc import Mapping
from typing import Any

from renderers.base import (
    ParsedResponse,
    ParsedToolCall,
    ToolCallParseStatus,
    ToolSpec,
)
from renderers.reasoning import ReasoningBoundary, scan_reasoning
from renderers.tagged import (
    DEEPSEEK_V4_GRAMMAR,
    GLM_GRAMMAR,
    TaggedGrammar,
    TaggedToolBlock,
    scan_tagged_response,
)

_LAGUNA_ARG_RE = re.compile(
    r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL
)
_MINIMAX_NAME_RE = re.compile(r'\s+name="([^"]+)">')
# A parameter tag in the middle of a line is text inside an argument.
_TAG_START_RE = re.compile(r"(?:^|[\n>])[ \t]*\Z")


def _split_calls(
    text: str, call: tuple[str, str], parameter: tuple[str, str]
) -> list[tuple[str, bool]]:
    """Return the text of each call in ``text``, and whether it is closed.

    ``call`` and ``parameter`` are the opening and closing tag. If the next
    parameter tag closes one, a call tag is part of that argument. Otherwise an
    opening tag starts the next call, also when the last one was not closed.
    """
    tags = [*re.finditer("|".join(map(re.escape, (*call, *parameter))), text)]
    call_tags = []
    in_argument = False
    for tag in reversed(tags):
        if tag[0] == parameter[1]:
            in_argument = True
        elif tag[0] == parameter[0]:
            before = text[max(0, tag.start() - 16) : tag.start()]
            if _TAG_START_RE.search(before):
                in_argument = False
        elif not in_argument:
            call_tags.append(tag)

    calls = []
    start: int | None = None
    for tag in reversed(call_tags):
        if start is not None:
            calls.append((text[start : tag.start()], tag[0] == call[1]))
        start = tag.end() if tag[0] == call[0] else None
    if start is not None:
        calls.append((text[start:], False))
    return calls


def _parameter_re(opening: str, params: Mapping[str, Any]) -> re.Pattern[str]:
    """Match ``(name, value)`` pairs. ``opening`` has ``%s`` for the name.

    A parameter without its closing tag ends where the next one starts, or with
    the call. A tag that names no parameter of the tool is text, and so is one
    in the middle of a line.
    """
    known = "|".join(map(re.escape, params)) or "[^<>]*"
    next_tag = f"(?=[ \\t]*{opening % f'(?:{known})'})"
    return re.compile(
        f"{opening % '([^<>]*)'}(.*?)(?:</parameter>|(?:\\n|(?<=>)){next_tag}|\\n?\\Z)",
        re.DOTALL,
    )


# Schema coercion follows vLLM v0.32.0:
# https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/tool_parsers/utils.py
_TYPE_ALIASES: dict[str, str] = {
    "str": "string",
    "text": "string",
    "varchar": "string",
    "char": "string",
    "enum": "string",
    "int": "integer",
    "int32": "integer",
    "int64": "integer",
    "uint": "integer",
    "uint32": "integer",
    "uint64": "integer",
    "long": "integer",
    "short": "integer",
    "unsigned": "integer",
    "float": "number",
    "float32": "number",
    "float64": "number",
    "double": "number",
    "bool": "boolean",
    "dict": "object",
    "arr": "array",
    "list": "array",
    "sequence": "array",
}


def _build_param_type_index(
    tools: list[ToolSpec] | None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Index parameter schemas by tool name and parameter name."""
    if not tools:
        return {}
    index: dict[str, dict[str, dict[str, Any]]] = {}
    for tool in tools:
        spec = tool.get("function", tool) if isinstance(tool, dict) else None
        if not isinstance(spec, dict):
            continue
        name = spec.get("name")
        if not isinstance(name, str):
            continue
        params = spec.get("parameters") or {}
        props = params.get("properties") if isinstance(params, dict) else None
        if isinstance(props, dict):
            index[name] = {k: v for k, v in props.items() if isinstance(v, dict)}
    return index


def _extract_types_from_schema(schema: Any) -> list[str]:
    """Collect declared, enum, and union types; default to string."""
    if not isinstance(schema, dict):
        return ["string"]

    types: set[str] = set()

    declared = schema.get("type")
    if isinstance(declared, str):
        types.add(declared)
    elif isinstance(declared, list):
        types.update(t for t in declared if isinstance(t, str))

    enum = schema.get("enum")
    if isinstance(enum, list):
        for value in enum:
            if value is None:
                types.add("null")
            elif isinstance(value, bool):
                types.add("boolean")
            elif isinstance(value, int):
                types.add("integer")
            elif isinstance(value, float):
                types.add("number")
            elif isinstance(value, str):
                types.add("string")
            elif isinstance(value, list):
                types.add("array")
            elif isinstance(value, dict):
                types.add("object")

    for field in ("anyOf", "oneOf", "allOf"):
        choices = schema.get(field)
        if isinstance(choices, list):
            for choice in choices:
                types.update(_extract_types_from_schema(choice))

    return list(types) if types else ["string"]


def _extract_tool_names(tools: list[ToolSpec] | None) -> set[str] | None:
    """Return declared tool names, or None to disable name validation."""
    if not tools:
        return None
    names: set[str] = set()
    for tool in tools:
        spec = tool.get("function", tool) if isinstance(tool, dict) else None
        if isinstance(spec, dict) and isinstance(spec.get("name"), str):
            names.add(spec["name"])
    return names


def _parse_json_arg(text: str) -> tuple[Any, bool]:
    """Decode finite JSON, or return the text with a parse-error flag."""
    try:
        value = json.loads(text)
        json.dumps(value, allow_nan=False)
    except (ValueError, TypeError):
        return text, True
    return value, False


def _coerce_arg_value(
    text: str, param_schema: dict[str, Any] | None
) -> tuple[Any, bool]:
    """Coerce an XML argument; the flag marks an unparseable fallback."""
    types = {t.strip().lower() for t in _extract_types_from_schema(param_schema)}
    types = {_TYPE_ALIASES.get(t, t) for t in types}

    if "null" in types and text.lower() == "null":
        return None, False
    if "integer" in types:
        try:
            return int(text), False
        except (ValueError, TypeError):
            pass
    if "number" in types:
        try:
            value = float(text)
        except (ValueError, TypeError):
            pass
        else:
            if math.isfinite(value):
                return (int(value) if value.is_integer() else value), False
    if "boolean" in types:
        lowered = text.lower().strip()
        if lowered in ("true", "1"):
            return True, False
        if lowered in ("false", "0"):
            return False, False
    if types & {"object", "array"}:
        value, invalid = _parse_json_arg(text)
        if not invalid:
            return value, False
    if "string" in types:
        return text, False
    return _parse_json_arg(text)


def _find(ids: list[int], target: int, start: int = 0) -> int:
    """Find index of target in ids, or -1."""
    for i in range(start, len(ids)):
        if ids[i] == target:
            return i
    return -1


def _find_any(ids: list[int], targets: set[int], start: int = 0) -> int:
    """Find first index in ids whose value is in targets, or -1."""
    for i in range(start, len(ids)):
        if ids[i] in targets:
            return i
    return -1


def _find_all(ids: list[int], target: int) -> list[int]:
    """Find all indices of target in ids."""
    return [i for i, t in enumerate(ids) if t == target]


def _strip_stop_tokens(ids: list[int], stop_ids: set[int]) -> list[int]:
    """Truncate at first stop token (model shouldn't generate past it)."""
    for i, t in enumerate(ids):
        if t in stop_ids:
            return ids[:i]
    return ids


def _decode(tokenizer, ids: list[int]) -> str:
    """Decode token IDs to text, skipping special tokens."""
    if not ids:
        return ""
    return tokenizer.decode(ids, skip_special_tokens=False)


def _reasoning_end_token_index(
    tokenizer, ids: list[int], marker: str = "</think>"
) -> int:
    """Token index immediately past the first ``</think>`` in ``ids``.

    Returns 0 when ``ids`` has no closed reasoning region — callers treat
    that as "scan from the start" (preserves pre-existing behavior for
    non-thinking / truncated-reasoning completions).

    Used by parsers whose ``</think>`` is *not* a single special token
    (DeepSeek-V3, Kimi-K2.5) — where it tokenizes to several pieces and is
    context-sensitive (the closing ``>`` merges differently depending on the
    next char), so a token-id or fixed-subsequence search isn't reliable. We
    instead locate the boundary in decoded text via binary search over prefix
    decodes, which holds as long as ``decode(ids[:k])`` is prefix-stable in
    ``k`` (true for the byte-level BPE tokenizers here; ``</think>`` is clean
    ASCII that won't straddle a byte boundary). Single-token ``</think>``
    parsers (Qwen3) anchor on the token id directly and don't need this.
    """
    if not ids or marker not in _decode(tokenizer, ids):
        return 0
    # Smallest prefix length (in tokens) whose decode already contains the
    # full marker — i.e. the index just past where </think> completes.
    lo, hi = 1, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if marker in _decode(tokenizer, ids[:mid]):
            hi = mid
        else:
            lo = mid + 1
    return lo


# ── Qwen3: <tool_call> JSON </tool_call> ────────────────────────────


def parse_qwen3(
    tokenizer,
    token_ids: list[int],
    *,
    stop_ids: set[int],
    tool_call_id: int,
    tool_call_end_id: int,
    reasoning_end_id: int | None = None,
    prefilled_thinking: bool = False,
    has_reasoning: bool = True,
) -> ParsedResponse:
    """Parse Qwen3 completion tokens. Hermes-style JSON tool calls.

    Without ``has_reasoning``, think tags are ordinary content.
    """
    ids = _strip_stop_tokens(token_ids, stop_ids)
    boundary = ReasoningBoundary(False, None)
    if has_reasoning:
        boundary = scan_reasoning(
            tokenizer,
            ids,
            prefilled=prefilled_thinking,
            close_id=reasoning_end_id,
            tool_start_id=tool_call_id,
            tool_start_closes_reasoning=True,
        )
    if boundary.is_open:
        return ParsedResponse(
            content="", reasoning_content=boundary.text, reasoning_complete=False
        )

    # Tool calls are parsed only after the initial reasoning region. An open
    # region returned above; a closed region can contain non-executable drafts.
    if boundary.closed_by_tool:
        scan_start = _find(ids, tool_call_id)
    else:
        reasoning_end = (
            _find(ids, reasoning_end_id)
            if reasoning_end_id is not None and boundary.text is not None
            else -1
        )
        scan_start = reasoning_end + 1 if reasoning_end != -1 else 0

    tc_start = _find(ids, tool_call_id, scan_start)
    tool_calls: list[ParsedToolCall] = []
    if tc_start != -1:
        content_ids = ids[:tc_start]
        i = tc_start
        while i < len(ids):
            if ids[i] == tool_call_id:
                end = _find(ids, tool_call_end_id, i + 1)
                if end == -1:
                    # No closing delim — block runs to end of stripped ids.
                    raw = _decode(tokenizer, ids[i + 1 :]).strip()
                    tool_calls.append(
                        ParsedToolCall(
                            raw=raw,
                            token_span=(i, len(ids)),
                            status=ToolCallParseStatus.UNCLOSED_BLOCK,
                        )
                    )
                    break
                tc_text = _decode(tokenizer, ids[i + 1 : end]).strip()
                span = (i, end + 1)
                try:
                    parsed = json.loads(tc_text)
                except json.JSONDecodeError:
                    tool_calls.append(
                        ParsedToolCall(
                            raw=tc_text,
                            token_span=span,
                            status=ToolCallParseStatus.INVALID_JSON,
                        )
                    )
                else:
                    name = parsed.get("name", "") if isinstance(parsed, dict) else ""
                    arguments = (
                        parsed.get("arguments", {}) if isinstance(parsed, dict) else {}
                    )
                    if not name:
                        status = ToolCallParseStatus.MISSING_NAME
                    elif not isinstance(name, str) or not isinstance(arguments, dict):
                        status = ToolCallParseStatus.MALFORMED_STRUCTURE
                    else:
                        status = ToolCallParseStatus.OK
                    tool_calls.append(
                        ParsedToolCall(
                            raw=tc_text,
                            name=name if name and isinstance(name, str) else None,
                            arguments=arguments,
                            token_span=span,
                            status=status,
                        )
                    )
                i = end + 1
            else:
                i += 1
    else:
        content_ids = ids

    text = _decode(tokenizer, content_ids)
    # Extract reasoning from text (Qwen3 doesn't have <think> as special token)
    reasoning = None
    if boundary.closed_by_tool:
        reasoning = boundary.text.strip("\n").strip()
        text = _decode(tokenizer, content_ids[scan_start:])
    elif boundary.text is not None and "</think>" in text:
        before, _, after = text.partition("</think>")
        reasoning = boundary.text.strip("\n").strip()
        text = after.strip("\n")

    return ParsedResponse(
        content=text.strip(),
        reasoning_content=reasoning or None,
        tool_calls=tool_calls,
    )


# ── Qwen3.5: <tool_call> <function=name> <parameter=name> v </parameter> </function> </tool_call>


def parse_qwen35(
    tokenizer,
    token_ids: list[int],
    *,
    stop_ids: set[int],
    think_id: int,
    think_end_id: int,
    tool_call_id: int,
    tool_call_end_id: int,
    tools: list[ToolSpec] | None = None,
    prefilled_thinking: bool = False,
) -> ParsedResponse:
    """Parse XML tool calls and token-delimited reasoning."""
    ids = _strip_stop_tokens(token_ids, stop_ids)
    boundary = scan_reasoning(
        tokenizer,
        ids,
        prefilled=bool(prefilled_thinking),
        open_id=think_id,
        close_id=think_end_id,
        tool_start_id=tool_call_id,
        tool_start_closes_reasoning=True,
    )
    if boundary.is_open:
        return ParsedResponse(
            content="", reasoning_content=boundary.text, reasoning_complete=False
        )

    reasoning = None
    parse_offset = 0
    think_end = _find(ids, think_end_id)
    if boundary.closed_by_tool:
        reasoning = boundary.text.strip()
        parse_offset = _find(ids, tool_call_id)
    elif boundary.text is not None and think_end != -1:
        reasoning = boundary.text.strip()
        parse_offset = think_end + 1
    ids = ids[parse_offset:]

    full_text = _decode(tokenizer, ids)
    tc_start = _find(ids, tool_call_id)
    param_index = _build_param_type_index(tools)
    try:
        if tc_start != -1:
            content_text = _decode(tokenizer, ids[:tc_start])
            tool_calls = _parse_xml_tool_calls(
                tokenizer,
                ids[tc_start:],
                tool_call_id,
                tool_call_end_id,
                section_offset=parse_offset + tc_start,
                param_index=param_index,
            )
        else:
            # Qwen's grammar also accepts functions without a tool wrapper.
            tool_calls = _parse_xml_function_blocks(
                full_text,
                param_index=param_index,
                token_span=(parse_offset, parse_offset + len(ids)),
                wrapper_unclosed=False,
            )
            content_text = (
                full_text.partition("<function=")[0] if tool_calls else full_text
            )
    except Exception:
        # Keep the raw response available when extraction fails.
        content_text = full_text
        tool_calls = []

    # Empty reasoning blocks must survive parse/render round trips.
    return ParsedResponse(
        content=content_text,
        reasoning_content=reasoning,
        tool_calls=tool_calls,
    )


def _parse_xml_tool_calls(
    tokenizer,
    ids: list[int],
    tc_id: int,
    tc_end_id: int,
    *,
    section_offset: int,
    param_index: dict[str, dict[str, dict[str, Any]]],
) -> list[ParsedToolCall]:
    """Parse XML wrappers, keeping their token spans for training."""
    tool_calls: list[ParsedToolCall] = []
    i = 0
    while i < len(ids):
        if ids[i] != tc_id:
            i += 1
            continue

        end = _find(ids, tc_end_id, i + 1)
        unclosed = end == -1
        if unclosed:
            end = len(ids)
        block_text = _decode(tokenizer, ids[i + 1 : end])
        span = (section_offset + i, section_offset + end + (0 if unclosed else 1))

        block_calls = _parse_xml_function_blocks(
            block_text,
            param_index=param_index,
            token_span=span,
            wrapper_unclosed=unclosed,
        )
        if block_calls:
            tool_calls.extend(block_calls)
        else:
            tool_calls.append(
                ParsedToolCall(
                    raw=block_text,
                    token_span=span,
                    status=(
                        ToolCallParseStatus.UNCLOSED_BLOCK
                        if unclosed
                        else ToolCallParseStatus.MALFORMED_STRUCTURE
                    ),
                )
            )

        if unclosed:
            break
        i = end + 1
    return tool_calls


def _parse_xml_function_blocks(
    text: str,
    *,
    param_index: dict[str, dict[str, dict[str, Any]]],
    token_span: tuple[int, int] | None,
    wrapper_unclosed: bool,
) -> list[ParsedToolCall]:
    """Recover function blocks; sibling calls share the enclosing token span."""
    tool_calls: list[ParsedToolCall] = []
    for body, closed in _split_calls(
        text, ("<function=", "</function>"), ("<parameter=", "</parameter>")
    ):
        name, separator, params_text = body.partition(">")
        if not separator or "<" in name:
            tool_calls.append(
                ParsedToolCall(
                    raw=body,
                    token_span=token_span,
                    status=ToolCallParseStatus.MALFORMED_STRUCTURE,
                )
            )
            continue

        name = name.strip()
        params = param_index.get(name, {})
        arguments: dict = {}
        any_fallback = False
        parameter_re = _parameter_re("<parameter=%s>", params)
        for arg_name, arg_value in parameter_re.findall(params_text):
            arg_value = arg_value.removeprefix("\n").removesuffix("\n")
            value, used_fallback = _coerce_arg_value(arg_value, params.get(arg_name))
            arguments[arg_name] = value
            any_fallback = any_fallback or used_fallback

        # Truncation takes precedence over argument parsing errors.
        if wrapper_unclosed or not closed:
            status = ToolCallParseStatus.UNCLOSED_BLOCK
        elif not name:
            status = ToolCallParseStatus.MISSING_NAME
        elif any_fallback:
            status = ToolCallParseStatus.INVALID_JSON
        else:
            status = ToolCallParseStatus.OK
        tool_calls.append(
            ParsedToolCall(
                raw=body,
                name=name or None,
                arguments=arguments,
                id=f"chatcmpl-tool-{uuid.uuid4().hex[-16:]}",
                token_span=token_span,
                status=status,
            )
        )
    return tool_calls


# ── Qwen4: token-ID <think>/<tool_call> + strict <function>/<parameter> XML ──


_QWEN4_TOOLCALL_INNER_RE = re.compile(
    r"\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n",
    re.DOTALL,
)
_QWEN4_PARAMETER_RE = re.compile(
    r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>",
    re.DOTALL,
)


def parse_qwen4(
    tokenizer,
    token_ids: list[int],
    *,
    stop_ids: set[int],
    think_id: int,
    think_end_id: int,
    tool_call_id: int,
    tool_call_end_id: int,
    tools: list[ToolSpec] | None = None,
    prefilled_thinking: bool = False,
) -> ParsedResponse:
    """Parse Qwen4 completion tokens using control-token IDs.

    Boundaries for ``<think>``/``</think>`` and ``<tool_call>``/``</tool_call>``
    are matched strictly by control token ID. Unlike Qwen3, bare ``<function=``
    text outside a ``<tool_call>`` control token stays normal content.
    """
    ids = _strip_stop_tokens(token_ids, stop_ids)
    boundary = scan_reasoning(
        tokenizer,
        ids,
        prefilled=bool(prefilled_thinking),
        open_id=think_id,
        close_id=think_end_id,
        tool_start_id=tool_call_id,
        tool_start_closes_reasoning=True,
    )
    if boundary.is_open:
        return ParsedResponse(
            content="", reasoning_content=boundary.text, reasoning_complete=False
        )

    reasoning = None
    parse_offset = 0
    think_end = _find(ids, think_end_id)
    if boundary.closed_by_tool:
        reasoning = boundary.text.strip()
        parse_offset = _find(ids, tool_call_id)
    elif boundary.text is not None and think_end != -1:
        reasoning = boundary.text.strip()
        parse_offset = think_end + 1
    ids = ids[parse_offset:]

    tc_start = _find(ids, tool_call_id)
    tool_calls: list[ParsedToolCall] = []
    if tc_start != -1:
        content_text = _decode(tokenizer, ids[:tc_start]).strip()
        tool_calls = _parse_qwen4_tool_calls(
            tokenizer,
            ids[tc_start:],
            tool_call_id,
            tool_call_end_id,
            section_offset=parse_offset + tc_start,
            param_index=_build_param_type_index(tools),
        )
    else:
        content_text = _decode(tokenizer, ids).strip()

    return ParsedResponse(
        content=content_text,
        reasoning_content=reasoning,
        tool_calls=tool_calls,
    )


def _parse_qwen4_tool_calls(
    tokenizer,
    ids: list[int],
    tc_id: int,
    tc_end_id: int,
    *,
    section_offset: int,
    param_index: dict[str, dict[str, dict[str, Any]]],
) -> list[ParsedToolCall]:
    """Parse Qwen4 XML tool calls strictly inside ``<tool_call>`` token spans."""
    tool_calls: list[ParsedToolCall] = []
    i = 0
    while i < len(ids):
        if ids[i] == tc_id:
            end = _find(ids, tc_end_id, i + 1)
            if end == -1:
                raw = _decode(tokenizer, ids[i + 1 :])
                tool_calls.append(
                    ParsedToolCall(
                        raw=raw,
                        token_span=(section_offset + i, section_offset + len(ids)),
                        status=ToolCallParseStatus.UNCLOSED_BLOCK,
                    )
                )
                break
            block_text = _decode(tokenizer, ids[i + 1 : end])
            span = (section_offset + i, section_offset + end + 1)
            match = _QWEN4_TOOLCALL_INNER_RE.fullmatch(block_text)
            if match is None:
                tool_calls.append(
                    ParsedToolCall(
                        raw=block_text,
                        token_span=span,
                        status=ToolCallParseStatus.MALFORMED_STRUCTURE,
                    )
                )
                i = end + 1
                continue

            name = match.group("name")
            body = match.group("body")
            params = param_index.get(name, {})
            arguments: dict[str, Any] = {}
            any_json_fallback = False
            for pm in _QWEN4_PARAMETER_RE.finditer(body):
                arg_name = pm.group("key")
                arg_value = pm.group("value")
                value, used_fallback = _coerce_arg_value(
                    arg_value, params.get(arg_name)
                )
                arguments[arg_name] = value
                any_json_fallback = any_json_fallback or used_fallback
            if not name:
                status = ToolCallParseStatus.MISSING_NAME
            elif any_json_fallback:
                status = ToolCallParseStatus.INVALID_JSON
            else:
                status = ToolCallParseStatus.OK
            tool_calls.append(
                ParsedToolCall(
                    raw=block_text,
                    name=name or None,
                    arguments=arguments,
                    token_span=span,
                    status=status,
                )
            )
            i = end + 1
        else:
            i += 1
    return tool_calls


# ── GLM-5/4.7/4.5: <tool_call> name <arg_key>k</arg_key> <arg_value>v</arg_value> </tool_call>


def parse_glm(
    tokenizer,
    token_ids: list[int],
    *,
    stop_ids: set[int],
    think_id: int,
    think_end_id: int,
    tool_call_id: int,
    tool_call_end_id: int,
    arg_key_id: int,
    arg_key_end_id: int,
    arg_value_id: int,
    arg_value_end_id: int,
    tools: list[ToolSpec] | None = None,
    prefilled_thinking: bool = False,
    thinking_enabled: bool | None = None,
) -> ParsedResponse:
    """Parse GLM completion tokens. Token-level thinking + arg_key/arg_value tool calls.

    When ``tools`` is passed, tool names are validated against it: a call
    whose name isn't declared gets ``status=UNKNOWN_TOOL`` instead of
    ``OK``. This mirrors vLLM ≥ 0.24, where the ``glm45``/``glm47`` tool
    parsers run with ``validate_tool_names=True`` and silently drop
    unknown-name calls (``vllm/parser/glm47_moe.py``,
    ``ParserEngine._is_valid_tool_name``) — so a completion that yields no
    tool call from the engine also yields no ``OK`` call here, and
    downstream finish-reason promotion (``renderers/client.py``) agrees
    with an OpenAI chat-completions client talking to the same engine.
    Notably this covers the missing-``<arg_key>`` shape
    (``<tool_call>bash\\n<arg_value>...</arg_value></tool_call>``): both
    this parser and vLLM's resolve the whole block as the name, which then
    fails validation. Without ``tools``, no validation happens (vLLM
    behaves the same when the request carries no tools).
    """
    ids = _strip_stop_tokens(token_ids, stop_ids)
    atomic_markers = {tool_call_id: "tool_start", tool_call_end_id: "tool_end"}
    if thinking_enabled is not False:
        atomic_markers.update({think_id: "think_start", think_end_id: "think_end"})
    parsed = scan_tagged_response(
        tokenizer,
        ids,
        thinking=prefilled_thinking if thinking_enabled is None else thinking_enabled,
        atomic_markers=atomic_markers,
        grammar=GLM_GRAMMAR,
    )
    param_index = _build_param_type_index(tools)
    known_names = _extract_tool_names(tools)
    tool_calls = [
        _parse_glm_tool_call(
            tokenizer,
            ids,
            block,
            arg_key_id,
            arg_key_end_id,
            arg_value_id,
            arg_value_end_id,
            param_index=param_index,
            known_names=known_names,
        )
        for block in parsed.tools
    ]
    reasoning = parsed.boundary.text
    return ParsedResponse(
        content=parsed.content.strip() if tool_calls else parsed.content,
        reasoning_content=(
            (reasoning or "").rstrip()
            if parsed.boundary.is_open
            else (reasoning or "").rstrip() or None
        ),
        tool_calls=tool_calls,
        reasoning_complete=not parsed.boundary.is_open,
    )


def _parse_glm_tool_call(
    tokenizer,
    ids: list[int],
    region: TaggedToolBlock,
    ak_id: int,
    ake_id: int,
    av_id: int,
    ave_id: int,
    *,
    param_index: dict[str, dict[str, dict[str, Any]]],
    known_names: set[str] | None = None,
) -> ParsedToolCall:
    """Convert arguments inside one block delimited by the shared scanner."""
    start, end = region.token_span
    block = ids[start + 1 : end - 1 if region.closed else end]
    block_text = _decode(tokenizer, block)
    if not region.closed:
        return ParsedToolCall(
            raw=block_text,
            token_span=region.token_span,
            status=ToolCallParseStatus.UNCLOSED_BLOCK,
        )
    first_ak = _find(block, ak_id)
    any_json_fallback = False
    structure_broke = False
    if first_ak == -1:
        name = _decode(tokenizer, block).strip()
        arguments: dict = {}
    else:
        name = _decode(tokenizer, block[:first_ak]).strip()
        params = param_index.get(name, {})
        arguments = {}
        j = first_ak
        while j < len(block):
            if block[j] == ak_id:
                ake = _find(block, ake_id, j + 1)
                if ake == -1:
                    structure_broke = True
                    break
                key = _decode(tokenizer, block[j + 1 : ake]).strip()
                av = _find(block, av_id, ake + 1)
                if av == -1:
                    structure_broke = True
                    break
                ave = _find(block, ave_id, av + 1)
                if ave == -1:
                    structure_broke = True
                    break
                val_text = _decode(tokenizer, block[av + 1 : ave])
                value, used_fallback = _coerce_arg_value(val_text, params.get(key))
                arguments[key] = value
                any_json_fallback = any_json_fallback or used_fallback
                j = ave + 1
            else:
                j += 1
    if not name:
        status = ToolCallParseStatus.MISSING_NAME
    elif known_names is not None and name not in known_names:
        # vLLM ≥ 0.24 drops the call entirely here; we keep the
        # attempt visible but deny it OK so consumers agree with
        # the engine on "no tool was called."
        status = ToolCallParseStatus.UNKNOWN_TOOL
    elif structure_broke:
        status = ToolCallParseStatus.MALFORMED_STRUCTURE
    elif any_json_fallback:
        status = ToolCallParseStatus.INVALID_JSON
    else:
        status = ToolCallParseStatus.OK
    return ParsedToolCall(
        raw=block_text,
        name=name or None,
        arguments=arguments,
        token_span=region.token_span,
        status=status,
    )


# ── Hy3: <think>…</think> content <tool_calls> <tool_call>name<tool_sep> …
#        <arg_key>k</arg_key> <arg_value>v</arg_value> … </tool_call> </tool_calls>
# Same arg_key/arg_value token scheme as GLM, but each call names the function
# between <tool_call> and <tool_sep>, and the calls are wrapped in an outer
# <tool_calls></tool_calls> pair. All markers are single special tokens.


def parse_hy3(
    tokenizer,
    token_ids: list[int],
    *,
    stop_ids: set[int],
    assistant_id: int,
    think_id: int,
    think_end_id: int,
    tool_calls_id: int,
    tool_call_id: int,
    tool_call_end_id: int,
    tool_sep_id: int,
    arg_key_id: int,
    arg_key_end_id: int,
    arg_value_id: int,
    arg_value_end_id: int,
    tools: list[ToolSpec] | None = None,
    prefilled_thinking: bool = False,
) -> ParsedResponse:
    """Parse Hy3 completion tokens.

    Handles both the inference stream (``reasoning</think>content…`` in
    ``low``/``high`` mode, or bare ``content…`` in ``no_think`` mode, since
    the ``<think>`` opener lives in the generation prompt) and a round-trip
    slice that still carries a leading ``<｜hy_Assistant｜>`` opener and a
    full ``<think>…</think>`` block.
    """
    ids = _strip_stop_tokens(token_ids, stop_ids)
    boundary = scan_reasoning(
        tokenizer,
        ids,
        prefilled=prefilled_thinking,
        open_id=think_id,
        close_id=think_end_id,
        tool_start_id=tool_calls_id,
        assistant_prefix="<｜hy_Assistant:opensource｜>",
    )
    if boundary.is_open:
        return ParsedResponse(
            content="", reasoning_content=boundary.text, reasoning_complete=False
        )

    # ``token_span`` values are reported relative to this stop-stripped stream
    # (the documented contract), so track every prefix we slice off below.
    offset = 0

    # A round-trip slice includes the assistant role marker; the live
    # inference stream does not. Drop a single leading opener so both paths
    # land on the same downstream logic.
    if ids and ids[0] == assistant_id:
        ids = ids[1:]
        offset += 1

    reasoning = None
    think_end = _find(ids, think_end_id)
    if boundary.text is not None and think_end != -1:
        reasoning = boundary.text.strip()
        ids = ids[think_end + 1 :]
        offset += think_end + 1

    # Content ends at the first tool marker — the outer <tool_calls> wrapper
    # or, defensively, a bare <tool_call> the model emitted without it.
    marker_positions = [
        p for p in (_find(ids, tool_calls_id), _find(ids, tool_call_id)) if p != -1
    ]
    tool_calls: list[ParsedToolCall] = []
    if marker_positions:
        tool_start = min(marker_positions)
        content_text = _decode(tokenizer, ids[:tool_start]).strip()
        tool_calls = _parse_hy3_tool_calls(
            tokenizer,
            ids[tool_start:],
            tool_call_id,
            tool_call_end_id,
            tool_sep_id,
            arg_key_id,
            arg_key_end_id,
            arg_value_id,
            arg_value_end_id,
            section_offset=offset + tool_start,
            param_index=_build_param_type_index(tools),
        )
    else:
        content_text = _decode(tokenizer, ids).strip()

    return ParsedResponse(
        content=content_text,
        reasoning_content=reasoning or None,
        tool_calls=tool_calls,
    )


def _parse_hy3_tool_calls(
    tokenizer,
    ids,
    tc_id,
    tc_end_id,
    sep_id,
    ak_id,
    ake_id,
    av_id,
    ave_id,
    *,
    section_offset: int,
    param_index: dict[str, dict[str, dict[str, Any]]],
) -> list[ParsedToolCall]:
    """Parse Hy3-style tool calls: ``<tool_call>name<tool_sep>`` then
    arg_key/arg_value pairs, all by token ID. The outer ``<tool_calls>``
    wrapper and inter-block newlines are skipped by scanning for the
    per-call ``<tool_call>`` opener. ``section_offset`` shifts recorded
    ``token_span`` values back into the stop-stripped completion stream
    (``ids`` here is a suffix of it)."""
    tool_calls: list[ParsedToolCall] = []
    i = 0
    while i < len(ids):
        if ids[i] == tc_id:
            end = _find(ids, tc_end_id, i + 1)
            if end == -1:
                raw = _decode(tokenizer, ids[i + 1 :])
                tool_calls.append(
                    ParsedToolCall(
                        raw=raw,
                        token_span=(section_offset + i, section_offset + len(ids)),
                        status=ToolCallParseStatus.UNCLOSED_BLOCK,
                    )
                )
                break
            block = ids[i + 1 : end]
            block_text = _decode(tokenizer, block)
            span = (section_offset + i, section_offset + end + 1)

            # Name sits between <tool_call> and <tool_sep>. Fall back to the
            # first <arg_key> boundary if the separator is missing.
            sep = _find(block, sep_id)
            if sep != -1:
                name = _decode(tokenizer, block[:sep]).strip()
                arg_ids = block[sep + 1 :]
            else:
                first_ak = _find(block, ak_id)
                if first_ak == -1:
                    name = _decode(tokenizer, block).strip()
                    arg_ids = []
                else:
                    name = _decode(tokenizer, block[:first_ak]).strip()
                    arg_ids = block[first_ak:]

            params = param_index.get(name, {})
            arguments: dict = {}
            structure_broke = False
            any_json_fallback = False
            j = 0
            while j < len(arg_ids):
                if arg_ids[j] == ak_id:
                    ake = _find(arg_ids, ake_id, j + 1)
                    if ake == -1:
                        structure_broke = True
                        break
                    key = _decode(tokenizer, arg_ids[j + 1 : ake]).strip()
                    av = _find(arg_ids, av_id, ake + 1)
                    if av == -1:
                        structure_broke = True
                        break
                    ave = _find(arg_ids, ave_id, av + 1)
                    if ave == -1:
                        structure_broke = True
                        break
                    val_text = _decode(tokenizer, arg_ids[av + 1 : ave])
                    value, used_fallback = _coerce_arg_value(val_text, params.get(key))
                    arguments[key] = value
                    any_json_fallback = any_json_fallback or used_fallback
                    j = ave + 1
                else:
                    j += 1

            if not name:
                status = ToolCallParseStatus.MISSING_NAME
            elif structure_broke:
                status = ToolCallParseStatus.MALFORMED_STRUCTURE
            elif any_json_fallback:
                status = ToolCallParseStatus.INVALID_JSON
            else:
                status = ToolCallParseStatus.OK
            tool_calls.append(
                ParsedToolCall(
                    raw=block_text,
                    name=name or None,
                    arguments=arguments,
                    token_span=span,
                    status=status,
                )
            )
            i = end + 1
        else:
            i += 1
    return tool_calls


# ── Laguna-XS.2: <tool_call> name\n<arg_key>k</arg_key>\n<arg_value>v</arg_value> </tool_call>
# Same outer skeleton as parse_glm, but <arg_key>/<arg_value> are plain text
# (multi-token BPE), not single special tokens — so the inner block is decoded
# to text and the key/value pairs are pulled out by regex.


def parse_laguna_xs2(
    tokenizer,
    token_ids: list[int],
    *,
    stop_ids: set[int],
    think_id: int,
    think_end_id: int,
    tool_call_id: int,
    tool_call_end_id: int,
    tools: list[ToolSpec] | None = None,
    strip_newlines: bool = True,
    prefilled_thinking: bool = False,
) -> ParsedResponse:
    """Parse Laguna-XS.2 / XS-2.1 completion tokens.

    Thinking uses single-token ``<think>`` / ``</think>`` (ids found by
    scan). Tool calls are delimited by single-token ``<tool_call>`` /
    ``</tool_call>``, but ``<arg_key>`` / ``<arg_value>`` inside are
    plain text — regex-extracted from the decoded inner block.

    ``strip_newlines`` mirrors the template's whitespace around reasoning
    and content. XS.2 wraps reasoning with ``\\n`` on both sides
    (``<think>\\n{r}\\n</think>``) and brackets post-think content with
    ``\\n`` too (``</think>\\n{c}\\n``) — strip exactly those newlines,
    never a bare ``.strip()``, which would also eat whitespace the model
    emitted intentionally. XS-2.1 renders both segments verbatim, so it
    parses with ``strip_newlines=False``.

    ``prefilled_thinking`` means the generation prompt already opened
    ``<think>``. Without a sampled ``</think>``, all output is still
    reasoning, including any tool-call-looking text drafted inside it.
    """
    ids = _strip_stop_tokens(token_ids, stop_ids)
    boundary = scan_reasoning(
        tokenizer,
        ids,
        prefilled=prefilled_thinking,
        open_id=think_id,
        close_id=think_end_id,
        tool_start_id=tool_call_id,
        assistant_prefix="<assistant>",
    )
    if boundary.is_open:
        return ParsedResponse(
            content="", reasoning_content=boundary.text, reasoning_complete=False
        )

    def _segment(segment_ids: list[int]) -> str:
        text = _decode(tokenizer, segment_ids)
        return text.strip("\n") if strip_newlines else text

    reasoning = None
    parse_offset = 0
    think_end = _find(ids, think_end_id)
    if boundary.text is not None and think_end != -1:
        reasoning = boundary.text.strip("\n") if strip_newlines else boundary.text
        ids = ids[think_end + 1 :]
        parse_offset = think_end + 1

    tc_start = _find(ids, tool_call_id)
    tool_calls: list[ParsedToolCall] = []
    if tc_start != -1:
        content_text = _segment(ids[:tc_start])
        tool_calls = _parse_laguna_xs2_tool_calls(
            tokenizer,
            ids[tc_start:],
            tool_call_id,
            tool_call_end_id,
            section_offset=parse_offset + tc_start,
            param_index=_build_param_type_index(tools),
        )
    else:
        content_text = _segment(ids)

    return ParsedResponse(
        content=content_text,
        reasoning_content=reasoning or None,
        tool_calls=tool_calls,
    )


def _parse_laguna_xs2_tool_calls(
    tokenizer,
    ids: list[int],
    tc_id: int,
    tc_end_id: int,
    *,
    section_offset: int,
    param_index: dict[str, dict[str, dict[str, Any]]],
) -> list[ParsedToolCall]:
    """Parse Laguna-XS.2 / XS-2.1 tool calls.

    Inside each ``<tool_call>...</tool_call>`` block, the format is::

        {name}
        <arg_key>{k1}</arg_key><arg_value>{v1}</arg_value>
        ...
        <arg_key>{kn}</arg_key><arg_value>{vn}</arg_value>

    XS.2 puts a ``\\n`` after the name and between the tag pairs; XS-2.1
    packs everything tightly. The function name is everything before the
    first ``<arg_key>`` literal in the decoded block (stripped), and the
    key/value regex allows optional whitespace between the tags, so both
    layouts parse identically.
    """
    tool_calls: list[ParsedToolCall] = []
    i = 0
    while i < len(ids):
        if ids[i] == tc_id:
            tc_end = _find(ids, tc_end_id, i + 1)
            if tc_end == -1:
                raw = _decode(tokenizer, ids[i + 1 :])
                tool_calls.append(
                    ParsedToolCall(
                        raw=raw,
                        token_span=(section_offset + i, section_offset + len(ids)),
                        status=ToolCallParseStatus.UNCLOSED_BLOCK,
                    )
                )
                break
            block_text = _decode(tokenizer, ids[i + 1 : tc_end])
            span = (section_offset + i, section_offset + tc_end + 1)

            ak_pos = block_text.find("<arg_key>")
            if ak_pos != -1:
                name = block_text[:ak_pos].strip()
                args_section = block_text[ak_pos:]
            else:
                name = block_text.strip()
                args_section = ""

            params = param_index.get(name, {})
            arguments: dict = {}
            any_json_fallback = False
            for m in _LAGUNA_ARG_RE.finditer(args_section):
                k = m.group(1).strip()
                v = m.group(2)
                value, used_fallback = _coerce_arg_value(v, params.get(k))
                arguments[k] = value
                any_json_fallback = any_json_fallback or used_fallback

            if not name:
                status = ToolCallParseStatus.MISSING_NAME
            elif any_json_fallback:
                status = ToolCallParseStatus.INVALID_JSON
            else:
                status = ToolCallParseStatus.OK

            tool_calls.append(
                ParsedToolCall(
                    raw=block_text,
                    name=name or None,
                    arguments=arguments,
                    token_span=span,
                    status=status,
                )
            )
            i = tc_end + 1
        else:
            i += 1
    return tool_calls


# ── DeepSeek V3: <｜tool▁calls▁begin｜>...<｜tool▁calls▁end｜> + text <think> tags ──


def parse_deepseek_v3(
    tokenizer,
    token_ids: list[int],
    *,
    stop_ids: set[int],
    tool_calls_begin_id: int,
    tool_calls_end_id: int,
    tool_call_begin_id: int,
    tool_call_end_id: int,
    tool_sep_id: int,
    prefilled_thinking: bool = False,
) -> ParsedResponse:
    """Parse DeepSeek V3 completion tokens.

    Thinking is embedded as plain text <think>...</think> tags (not special tokens).
    Tool calls are delimited by special tokens:
        <｜tool▁calls▁begin｜>
          <｜tool▁call▁begin｜>function<｜tool▁sep｜>{name}\\n```json\\n{args}\\n```<｜tool▁call▁end｜>
        <｜tool▁calls▁end｜>
    """
    ids = _strip_stop_tokens(token_ids, stop_ids)
    boundary = scan_reasoning(
        tokenizer,
        ids,
        prefilled=prefilled_thinking,
        tool_start_id=tool_calls_begin_id,
        assistant_prefix="<｜Assistant｜>",
    )
    if boundary.is_open:
        return ParsedResponse(
            content="", reasoning_content=boundary.text, reasoning_complete=False
        )

    # Reasoning first: skip past </think> before looking for the tool-call
    # section, so a section the model drafts *inside* its <think> trace isn't
    # parsed as a real call (regression #78 — cf. parse_qwen3). content_ids
    # still starts at 0, so the </think> text-split below recovers reasoning.
    # DeepSeek-V3 renders </think> as multi-token text, hence the decode-based
    # boundary finder rather than a token-id anchor.
    reasoning_end = (
        _reasoning_end_token_index(tokenizer, ids) if boundary.text is not None else 0
    )

    tc_section_start = _find(ids, tool_calls_begin_id, reasoning_end)
    tool_calls: list[ParsedToolCall] = []
    if tc_section_start != -1:
        content_ids = ids[:tc_section_start]
        tool_calls = _parse_deepseek_tool_calls(
            tokenizer,
            ids[tc_section_start:],
            tool_calls_begin_id,
            tool_calls_end_id,
            tool_call_begin_id,
            tool_call_end_id,
            tool_sep_id,
            section_offset=tc_section_start,
        )
    else:
        content_ids = ids

    text = _decode(tokenizer, content_ids)

    reasoning = None
    if boundary.text is not None and "</think>" in text:
        before, _, after = text.partition("</think>")
        reasoning = boundary.text.strip()
        text = after.lstrip("\n")

    return ParsedResponse(
        content=text.strip(),
        reasoning_content=reasoning or None,
        tool_calls=tool_calls,
    )


def _parse_deepseek_tool_calls(
    tokenizer,
    ids: list[int],
    tc_begin_id: int,
    tc_end_id: int,
    call_begin_id: int,
    call_end_id: int,
    sep_id: int,
    *,
    section_offset: int,
) -> list[ParsedToolCall]:
    """Parse DeepSeek V3-style tool calls from token IDs."""
    tool_calls: list[ParsedToolCall] = []

    section_start = _find(ids, tc_begin_id)
    if section_start == -1:
        return tool_calls
    section_end = _find(ids, tc_end_id, section_start + 1)
    section_end_clipped = section_end == -1
    if section_end == -1:
        section_end = len(ids)

    inner_offset = section_offset + section_start + 1
    section_ids = ids[section_start + 1 : section_end]

    i = 0
    while i < len(section_ids):
        if section_ids[i] == call_begin_id:
            end = _find(section_ids, call_end_id, i + 1)
            unclosed = end == -1
            if unclosed:
                end = len(section_ids)
            call_ids = section_ids[i + 1 : end]
            block_text = _decode(tokenizer, call_ids)
            # Span for this call covers its <tool_call_begin>..<tool_call_end> range
            # within the (stop-stripped) parent token stream.
            span = (
                inner_offset + i,
                inner_offset + end + (0 if unclosed else 1),
            )

            sep_pos = _find(call_ids, sep_id)
            if sep_pos == -1:
                tool_calls.append(
                    ParsedToolCall(
                        raw=block_text,
                        token_span=span,
                        status=ToolCallParseStatus.MALFORMED_STRUCTURE,
                    )
                )
                i = end + 1
                continue

            after_sep_ids = call_ids[sep_pos + 1 :]
            after_sep_text = _decode(tokenizer, after_sep_ids).strip()

            name = ""
            args_str = ""
            newline_pos = after_sep_text.find("\n")
            if newline_pos != -1:
                name = after_sep_text[:newline_pos].strip()
                rest = after_sep_text[newline_pos + 1 :].strip()
                fence_match = re.match(r"```(?:json)?\s*([\s\S]*?)\s*```$", rest)
                args_str = fence_match.group(1).strip() if fence_match else rest
            else:
                name = after_sep_text

            arguments: dict | str
            invalid_json = False
            try:
                arguments = json.loads(args_str) if args_str else {}
            except json.JSONDecodeError:
                arguments = args_str
                invalid_json = True

            if unclosed:
                status = ToolCallParseStatus.UNCLOSED_BLOCK
            elif not name:
                status = ToolCallParseStatus.MISSING_NAME
            elif invalid_json:
                status = ToolCallParseStatus.INVALID_JSON
            elif not isinstance(arguments, dict):
                status = ToolCallParseStatus.MALFORMED_STRUCTURE
            else:
                status = ToolCallParseStatus.OK

            tool_calls.append(
                ParsedToolCall(
                    raw=block_text,
                    name=name or None,
                    arguments=arguments,
                    token_span=span,
                    status=status,
                )
            )
            i = end + 1
            if unclosed:
                break
        else:
            i += 1

    # If the outer <tool_calls_begin> had no matching <tool_calls_end>, any
    # call inside that didn't itself flag UNCLOSED_BLOCK is still nested in
    # a truncated section — but we already mark individual unclosed calls,
    # so we don't double-flag here. The section_end_clipped variable is
    # carried for the (rare) caller that wants section-level UX.
    _ = section_end_clipped
    return tool_calls


# ── DeepSeek V4: DSML tool calls + single-token </think> ────────────


def parse_deepseek_v4(
    tokenizer,
    token_ids: list[int],
    *,
    stop_ids: set[int],
    thinking_enabled: bool,
    think_end_id: int,
    think_start_id: int,
    grammar: TaggedGrammar = DEEPSEEK_V4_GRAMMAR,
    invoke_tag: str = "｜DSML｜invoke",
    parameter_tag: str = "｜DSML｜parameter",
) -> ParsedResponse:
    """Parse a DeepSeek V4 completion.

    Thinking mode prefills ``<think>`` in the prompt, so the completion starts
    with reasoning and closes it with the single-token ``</think>``.  Tool
    calls use DSML markup; the ``｜DSML｜`` marker is a special token, and the
    decoded grammar carries an explicit ``string=`` flag for lossless argument
    type recovery. ``thinking_enabled`` describes the prompt's initial channel;
    reasoning opened in the completion is recognized independently.
    DeepSeek-V4.1 spells its DSML tags differently and passes its own
    ``grammar`` and tag names.
    """
    ids = _strip_stop_tokens(token_ids, stop_ids)
    parsed = scan_tagged_response(
        tokenizer,
        ids,
        thinking=thinking_enabled,
        atomic_markers={think_start_id: "think_start", think_end_id: "think_end"},
        grammar=grammar,
    )
    reasoning = parsed.boundary.text
    content = parsed.content if parsed.content.strip() else ""
    if parsed.tools and content.endswith("\n\n"):
        # The encoder writes "\n\n" before the tool-call block, and the reference parser reads it
        # as part of the block's opener: keep it out of the content so a re-render reproduces it once.
        content = content[:-2]
    return ParsedResponse(
        content=content,
        reasoning_content=(
            (reasoning or "").rstrip()
            if parsed.boundary.is_open
            else (reasoning or "").rstrip() or None
        ),
        tool_calls=[
            _parse_deepseek_v4_tool_call(block, invoke_tag, parameter_tag)
            for block in parsed.tools
        ],
        reasoning_complete=not parsed.boundary.is_open,
    )


def _parse_deepseek_v4_tool_call(
    region: TaggedToolBlock, invoke_tag: str, parameter_tag: str
) -> ParsedToolCall:
    """Convert one DSML attempt; the shared grammar owns its boundaries."""
    invoke_end = f"</{invoke_tag}>"
    parameter = re.escape(parameter_tag)
    parameter_pattern = re.compile(
        rf'<{parameter} name="(.*?)" string="(true|false)">(.*?)</{parameter}>',
        re.DOTALL,
    )
    raw = region.text
    header_end = raw.find(">\n")
    name: str | None = None
    malformed = False
    if header_end == -1:
        malformed = True
        body = ""
    else:
        header = raw[: header_end + 2]
        name_match = re.fullmatch(
            rf'<{re.escape(invoke_tag)} name="(.*?)">\n',
            header,
            flags=re.DOTALL,
        )
        if name_match:
            name = name_match.group(1)
        else:
            malformed = True
        body_end = len(raw) - len(invoke_end) if region.closed else len(raw)
        body = raw[header_end + 2 : body_end]

    arguments: dict[str, Any] = {}
    invalid_json = False
    matched_ranges: list[tuple[int, int]] = []
    for match in parameter_pattern.finditer(body):
        key, is_string, raw_value = match.groups()
        matched_ranges.append(match.span())
        if key in arguments:
            malformed = True
            continue
        if is_string == "true":
            arguments[key] = raw_value
        else:
            try:
                arguments[key] = json.loads(raw_value)
            except (json.JSONDecodeError, ValueError):
                arguments[key] = raw_value
                invalid_json = True

    remainder_parts: list[str] = []
    previous_end = 0
    for match_start, match_end in matched_ranges:
        remainder_parts.append(body[previous_end:match_start])
        previous_end = match_end
    remainder_parts.append(body[previous_end:])
    remainder = "".join(remainder_parts)
    # The canonical form has one newline before ``</invoke>`` and newlines
    # between parameters.  Anything else left after removing parameter
    # blocks is structural debris.
    if remainder.strip("\n"):
        malformed = True

    if not region.closed:
        status = ToolCallParseStatus.UNCLOSED_BLOCK
    elif not name:
        status = ToolCallParseStatus.MISSING_NAME
    elif malformed:
        status = ToolCallParseStatus.MALFORMED_STRUCTURE
    elif invalid_json:
        status = ToolCallParseStatus.INVALID_JSON
    else:
        status = ToolCallParseStatus.OK

    return ParsedToolCall(
        raw=raw,
        name=name,
        arguments=arguments,
        token_span=region.token_span,
        status=status,
    )


# ── MiniMax: <minimax:tool_call> ... </minimax:tool_call> ────────────


def parse_minimax(
    tokenizer,
    token_ids: list[int],
    *,
    stop_ids: set[int],
    think_id: int,
    think_end_id: int,
    tool_call_id: int,
    tool_call_end_id: int,
    tools: list[ToolSpec] | None = None,
    prefilled_thinking: bool = False,
) -> ParsedResponse:
    """Parse MiniMax M2 completion tokens."""
    ids = _strip_stop_tokens(token_ids, stop_ids)
    boundary = scan_reasoning(
        tokenizer,
        ids,
        prefilled=prefilled_thinking,
        open_id=think_id,
        close_id=think_end_id,
        tool_start_id=tool_call_id,
        tool_start_closes_reasoning=True,
        assistant_prefix="]~b]ai\n",
    )
    if boundary.is_open:
        return ParsedResponse(
            content="", reasoning_content=boundary.text, reasoning_complete=False
        )
    param_index = _build_param_type_index(tools)

    reasoning = None
    parse_offset = 0
    think_end = _find(ids, think_end_id)
    if boundary.closed_by_tool:
        reasoning = boundary.text.strip()
        parse_offset = _find(ids, tool_call_id)
    elif boundary.text is not None and think_end != -1:
        reasoning = boundary.text.strip()
        parse_offset = think_end + 1
    ids = ids[parse_offset:]

    tc_start = _find(ids, tool_call_id)
    tool_calls: list[ParsedToolCall] = []
    if tc_start != -1:
        content_text = _decode(tokenizer, ids[:tc_start]).strip()
        i = tc_start
        while i < len(ids):
            if ids[i] == tool_call_id:
                end = _find(ids, tool_call_end_id, i + 1)
                if end == -1:
                    raw = _decode(tokenizer, ids[i + 1 :])
                    tool_calls.append(
                        ParsedToolCall(
                            raw=raw,
                            token_span=(
                                parse_offset + i,
                                parse_offset + len(ids),
                            ),
                            status=ToolCallParseStatus.UNCLOSED_BLOCK,
                        )
                    )
                    break
                block_text = _decode(tokenizer, ids[i + 1 : end])
                span = (parse_offset + i, parse_offset + end + 1)

                invokes = _split_calls(
                    block_text,
                    ("<invoke", "</invoke>"),
                    ("<parameter name=", "</parameter>"),
                )
                # Without an <invoke>, the block as a whole is malformed.
                for body, closed in invokes or [(block_text, True)]:
                    header = _MINIMAX_NAME_RE.match(body)
                    if header is None:
                        tool_calls.append(
                            ParsedToolCall(
                                raw=block_text,
                                token_span=span,
                                status=ToolCallParseStatus.MALFORMED_STRUCTURE,
                            )
                        )
                        continue
                    name = header[1]
                    params = param_index.get(name, {})
                    arguments: dict = {}
                    any_json_fallback = False
                    parameter_re = _parameter_re('<parameter name="%s">', params)
                    for pname, pval in parameter_re.findall(body, header.end()):
                        value, used_fallback = _coerce_arg_value(
                            pval, params.get(pname)
                        )
                        arguments[pname] = value
                        any_json_fallback = any_json_fallback or used_fallback
                    if not closed:
                        status = ToolCallParseStatus.UNCLOSED_BLOCK
                    elif any_json_fallback:
                        status = ToolCallParseStatus.INVALID_JSON
                    else:
                        status = ToolCallParseStatus.OK
                    tool_calls.append(
                        ParsedToolCall(
                            raw=block_text,
                            name=name,
                            arguments=arguments,
                            # All invokes in a block share the wrapper span.
                            token_span=span,
                            status=status,
                        )
                    )
                i = end + 1
            else:
                i += 1
    else:
        content_text = _decode(tokenizer, ids).strip()

    return ParsedResponse(
        content=content_text,
        reasoning_content=reasoning or None,
        tool_calls=tool_calls,
    )


# ── Kimi K2: <|tool_calls_section_begin|> ... <|tool_calls_section_end|> ────


def parse_kimi_k2_section(
    tokenizer,
    ids: list[int],
    *,
    tool_calls_section_begin_ids: set[int],
    tool_calls_section_end_ids: set[int],
    tool_call_begin_id: int,
    tool_call_argument_begin_id: int,
    tool_call_end_id: int,
    scan_start: int = 0,
) -> tuple[list[int], list[ParsedToolCall]]:
    """Split ``ids`` into ``(content_before_section, tool_calls)`` by finding
    the Kimi-style tool-call section delimiters.

    Accepts *sets* of begin/end token IDs so callers can express models with
    multiple delimiter variants (K2.5 has both plural ``<|tool_calls_section_*|>``
    and singular ``<|tool_call_section_*|>`` forms, though only the plural form
    is in the special-token vocab in practice). Returns the content ids ahead
    of the section and a list of ``ParsedToolCall`` covering every attempted
    block inside it; an unclosed section is still walked to whatever the model
    emitted before EOS. Returns ``(ids, [])`` when no section is present.

    ``scan_start`` restricts the section search to ``ids[scan_start:]`` while
    keeping ``content_ids = ids[:section_start]`` and all token spans relative
    to the full ``ids``. Callers pass the post-``</think>`` index so a section
    the model drafts inside its reasoning trace isn't parsed as a real call;
    because ``content_ids`` still starts at 0, downstream text-based reasoning
    extraction is unaffected (regression #78).
    """
    section_start = _find_any(ids, tool_calls_section_begin_ids, scan_start)
    if section_start == -1:
        return list(ids), []
    content_ids = ids[:section_start]
    section_end = _find_any(ids, tool_calls_section_end_ids, section_start + 1)
    if section_end == -1:
        section_end = len(ids)
    section_ids = ids[section_start + 1 : section_end]
    tool_calls = _parse_kimi_k2_tool_calls(
        tokenizer,
        section_ids,
        tool_call_begin_id,
        tool_call_argument_begin_id,
        tool_call_end_id,
        section_offset=section_start + 1,
    )
    return content_ids, tool_calls


def parse_kimi_k2(
    tokenizer,
    token_ids: list[int],
    *,
    stop_ids: set[int],
    tool_calls_section_begin_id: int,
    tool_calls_section_end_id: int,
    tool_call_begin_id: int,
    tool_call_argument_begin_id: int,
    tool_call_end_id: int,
    prefilled_thinking: bool = False,
) -> ParsedResponse:
    """Parse Kimi K2 completion tokens.

    Thinking is encoded as text tags <think>...</think>.
    Tool calls use section/call-level special tokens.
    Tool call IDs are in format ``functions.name:index``.
    """
    ids = _strip_stop_tokens(token_ids, stop_ids)
    boundary = scan_reasoning(
        tokenizer,
        ids,
        prefilled=prefilled_thinking,
        tool_start_id=tool_calls_section_begin_id,
        tool_start_closes_reasoning=True,
        assistant_prefix="<|im_assistant|>assistant<|im_middle|>",
    )
    if boundary.is_open:
        return ParsedResponse(
            content="", reasoning_content=boundary.text, reasoning_complete=False
        )

    if boundary.closed_by_tool:
        scan_start = _find(ids, tool_calls_section_begin_id)
    elif boundary.text is not None:
        scan_start = _reasoning_end_token_index(tokenizer, ids)
    else:
        scan_start = 0
    content_ids, tool_calls = parse_kimi_k2_section(
        tokenizer,
        ids,
        tool_calls_section_begin_ids={tool_calls_section_begin_id},
        tool_calls_section_end_ids={tool_calls_section_end_id},
        tool_call_begin_id=tool_call_begin_id,
        tool_call_argument_begin_id=tool_call_argument_begin_id,
        tool_call_end_id=tool_call_end_id,
        scan_start=scan_start,
    )

    text = _decode(tokenizer, content_ids)
    reasoning: str | None = None
    if boundary.closed_by_tool:
        reasoning = boundary.text.strip("\n").strip() or None
        text = _decode(tokenizer, content_ids[scan_start:])
    elif boundary.text is not None and "</think>" in text:
        before, _, after = text.partition("</think>")
        raw_think = boundary.text
        reasoning = raw_think.strip("\n").strip() or None
        text = after.strip("\n")

    return ParsedResponse(
        content=text.strip(),
        reasoning_content=reasoning,
        tool_calls=tool_calls,
    )


def _parse_kimi_k2_tool_calls(
    tokenizer,
    ids: list[int],
    tc_begin_id: int,
    tc_arg_begin_id: int,
    tc_end_id: int,
    *,
    section_offset: int,
) -> list[ParsedToolCall]:
    """Parse individual Kimi K2 tool calls from the section token IDs.

    Format per call:
        <|tool_call_begin|>{id}<|tool_call_argument_begin|>{json_args}<|tool_call_end|>

    The ``id`` is in format ``functions.name:index``; the function name is
    extracted by stripping the ``functions.`` prefix and ``:index`` suffix.
    """
    tool_calls: list[ParsedToolCall] = []
    i = 0
    while i < len(ids):
        if ids[i] == tc_begin_id:
            # A call never reaches into the next one.
            next_call = _find(ids, tc_begin_id, i + 1)
            limit = len(ids) if next_call == -1 else next_call
            tc_end = _find(ids, tc_end_id, i + 1)
            unclosed = tc_end == -1 or tc_end > limit
            if unclosed:
                tc_end = limit
            next_i = tc_end if unclosed else tc_end + 1
            arg_begin = _find(ids, tc_arg_begin_id, i + 1)
            if arg_begin == -1 or arg_begin > tc_end:
                tool_calls.append(
                    ParsedToolCall(
                        raw=_decode(tokenizer, ids[i + 1 : tc_end]),
                        token_span=(section_offset + i, section_offset + next_i),
                        status=ToolCallParseStatus.MALFORMED_STRUCTURE,
                    )
                )
                i = next_i
                continue

            raw_id = _decode(tokenizer, ids[i + 1 : arg_begin]).strip()
            args_str = _decode(tokenizer, ids[arg_begin + 1 : tc_end]).strip()
            block_text = _decode(tokenizer, ids[i + 1 : tc_end])
            span = (section_offset + i, section_offset + next_i)

            name_part = raw_id.split(":", 1)[0]
            if "." in name_part:
                _, func_name = name_part.split(".", 1)
            else:
                func_name = name_part

            arguments: dict | str
            invalid_json = False
            try:
                arguments = json.loads(args_str)
            except json.JSONDecodeError:
                arguments = args_str
                invalid_json = True

            if unclosed:
                status = ToolCallParseStatus.UNCLOSED_BLOCK
            elif not func_name:
                status = ToolCallParseStatus.MISSING_NAME
            elif invalid_json:
                status = ToolCallParseStatus.INVALID_JSON
            elif not isinstance(arguments, dict):
                status = ToolCallParseStatus.MALFORMED_STRUCTURE
            else:
                status = ToolCallParseStatus.OK

            tool_calls.append(
                ParsedToolCall(
                    raw=block_text,
                    name=func_name or None,
                    arguments=arguments,
                    token_span=span,
                    status=status,
                    id=raw_id or None,
                )
            )
            i = next_i
        else:
            i += 1
    return tool_calls


# ── GptOss (Harmony): <|start|>role<|channel|>ch<|message|>content<|end|/return|/call|>


def harmony_blocks(
    ids: list[int], *, start_id: int, message_id: int, end_id: int, call_id: int
):
    """Yield (block start, header end, body end, closed) without parsing payloads."""
    i = 0
    while i < len(ids):
        if ids[i] != start_id:
            i += 1
            continue

        block_start = i
        msg_pos = _find(ids, message_id, i + 1)
        if msg_pos == -1:
            break

        body_start = msg_pos + 1
        candidates = [
            pos
            for pos in (
                _find(ids, start_id, body_start),
                _find(ids, end_id, body_start),
                _find(ids, call_id, body_start),
            )
            if pos != -1
        ]
        body_end = min(candidates) if candidates else len(ids)
        body_closed = bool(candidates) and ids[body_end] in (end_id, call_id)

        yield block_start, msg_pos, body_end, body_closed
        i = body_end
        if i < len(ids) and ids[i] in (end_id, call_id):
            i += 1


def parse_gpt_oss(
    tokenizer,
    token_ids: list[int],
    *,
    return_id: int,
    call_id: int,
    start_id: int,
    end_id: int,
    channel_id: int,
    message_id: int,
    constrain_id: int,
) -> ParsedResponse:
    """Parse GptOss (Harmony) completion tokens.

    Stops at the first <|return|>, then walks message blocks to extract:

    - analysis channel              → reasoning_content
    - final channel                 → content
    - commentary with to=functions.*  → tool_calls (JSON arguments)
    - commentary without recipient  → content (preamble text)
    """
    # Only <|return|> terminates the whole turn. <|call|> closes an
    # individual tool-call commentary block — a single turn may contain
    # several, so we must NOT truncate at the first <|call|>.
    return_pos = _find(token_ids, return_id)
    if return_pos != -1:
        ids = token_ids[:return_pos]
    else:
        ids = list(token_ids)

    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[ParsedToolCall] = []
    reasoning_complete = True

    for block_start, msg_pos, body_end, body_closed in harmony_blocks(
        ids,
        start_id=start_id,
        message_id=message_id,
        end_id=end_id,
        call_id=call_id,
    ):
        header_ids = ids[block_start + 1 : msg_pos]
        header_text = _decode(tokenizer, header_ids)
        body_start = msg_pos + 1
        body_text = _decode(tokenizer, ids[body_start:body_end])

        channel = _gptoss_extract_after_token(tokenizer, header_ids, channel_id)

        recipient_match = re.search(r"to=([^\s<]+)", header_text)
        recipient = recipient_match.group(1) if recipient_match else None

        if recipient and recipient.startswith("functions."):
            tool_name = recipient[len("functions.") :]
            block_end = body_end + 1 if body_closed else body_end
            span = (block_start, block_end)
            try:
                arguments = json.loads(body_text)
            except json.JSONDecodeError:
                tool_calls.append(
                    ParsedToolCall(
                        raw=body_text,
                        name=tool_name or None,
                        arguments=body_text,
                        token_span=span,
                        status=ToolCallParseStatus.INVALID_JSON,
                    )
                )
            else:
                if not body_closed:
                    status = ToolCallParseStatus.UNCLOSED_BLOCK
                elif not tool_name:
                    status = ToolCallParseStatus.MISSING_NAME
                elif not isinstance(arguments, dict):
                    status = ToolCallParseStatus.MALFORMED_STRUCTURE
                else:
                    status = ToolCallParseStatus.OK
                tool_calls.append(
                    ParsedToolCall(
                        raw=body_text,
                        name=tool_name or None,
                        arguments=arguments,
                        token_span=span,
                        status=status,
                    )
                )
        elif channel == "analysis":
            reasoning_parts.append(body_text)
            # A new message ends this channel even without a message closer.
            # Only analysis that reaches the end of the stream remains open.
            reasoning_complete = body_closed or body_end < len(ids)
        elif channel == "final":
            content_parts.append(body_text)
        elif channel == "commentary":
            content_parts.append(body_text)

    reasoning = "".join(reasoning_parts).strip() or (None if reasoning_complete else "")
    content = "".join(content_parts).strip()

    return ParsedResponse(
        content=content,
        reasoning_content=reasoning,
        tool_calls=tool_calls,
        reasoning_complete=reasoning_complete,
    )


def _gptoss_extract_after_token(
    tokenizer,
    header_ids: list[int],
    marker_id: int,
) -> str | None:
    """Return the first decoded word appearing after marker_id in header_ids."""
    pos = _find(header_ids, marker_id)
    if pos == -1:
        return None
    after = _decode(tokenizer, header_ids[pos + 1 :]).strip()
    return after.split()[0] if after else None


# ── Llama-3: single JSON tool call {"name": "...", "parameters": {...}} ─


def parse_llama_3(
    tokenizer,
    token_ids: list[int],
    *,
    stop_ids: set[int],
) -> ParsedResponse:
    """Parse Llama-3 completion tokens.

    The Llama-3 chat template emits tool calls as a single JSON blob in
    the assistant body — ``{"name": "...", "parameters": {...}}`` — with
    no surrounding XML tags or special tokens. Plain replies are just
    text. Only a JSON object with a string ``name`` and a ``parameters`` or
    ``arguments`` key is a tool call; anything else is content. Llama-3 doesn't have a built-in reasoning channel, so
    ``reasoning_content`` is always ``None``.

    Unlike the delimiter-based formats (Qwen/GLM), the tool call has no
    special token to anchor on, so a leading assistant role-header
    (``<|start_header_id|>assistant<|end_header_id|>\\n\\n``) would defeat
    the starts-with-``{`` check. Callers that slice a completion without
    dropping the generation prompt include that scaffold; we skip past the
    final ``<|end_header_id|>`` so the body is what we parse. The sampled
    stream in production carries no header, making this a no-op there.
    """
    ids = _strip_stop_tokens(token_ids, stop_ids)

    # Skip a leading assistant role-header scaffold if present.
    body_start = 0
    end_header_id = tokenizer.convert_tokens_to_ids("<|end_header_id|>")
    if isinstance(end_header_id, int):
        eh_positions = _find_all(ids, end_header_id)
        if eh_positions:
            body_start = eh_positions[-1] + 1
    body_ids = ids[body_start:]
    text = _decode(tokenizer, body_ids).strip()

    if text.startswith("{") and text.endswith("}"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        # Require the arguments key too: any other JSON answer may have a "name".
        # The template writes "parameters"; vLLM reads "arguments" first.
        call = parsed if isinstance(parsed, dict) else {}
        name = call.get("name")
        key = "arguments" if "arguments" in call else "parameters"
        if name and isinstance(name, str) and key in call:
            return ParsedResponse(
                content="",
                reasoning_content=None,
                tool_calls=[
                    ParsedToolCall(
                        raw=text,
                        name=name,
                        arguments=call[key],
                        token_span=(body_start, len(ids)),
                        status=(
                            ToolCallParseStatus.OK
                            if isinstance(call[key], dict)
                            else ToolCallParseStatus.MALFORMED_STRUCTURE
                        ),
                    )
                ],
            )

    # Not a tool-call shape (plain reply, or a ``{...}`` body that didn't
    # parse / lacked a name). Llama-3 has no delimiter to anchor a
    # "malformed attempt" against, so it falls through to content rather
    # than producing a non-OK ParsedToolCall.
    return ParsedResponse(content=text, reasoning_content=None)


def parse_inkling(
    tokenizer,
    token_ids: list[int],
    *,
    stop_ids: set[int],
    message_model_id: int,
    content_text_id: int,
    content_thinking_id: int,
    invoke_json_id: int,
    invoke_text_id: int,
    end_message_id: int,
    prefilled_thinking: bool = False,
) -> ParsedResponse:
    """Parse Inkling completion tokens.

    Inkling's assistant turn is a sequence of ``<|end_message|>``-terminated
    segments; the model re-emits ``<|message_model|>`` before each segment
    after the first (the first's opener is the generation prompt). Each
    segment is classified by its leading content marker:

    - ``<|content_thinking|>{reasoning}`` → reasoning
    - ``<|content_text|>{content}`` → visible content
    - ``{name}<|content_invoke_tool_json|>{"name":…,"args":…}`` → tool call

    Content and reasoning are decoded verbatim (the template renders them
    without whitespace normalisation). Tool-call arguments arrive as native
    JSON (the template ``tojson``-encodes them), so types are preserved
    without the schema-driven coercion the XML formats need — ``tools`` is
    accepted for signature uniformity but unused.

    ``token_span`` on each ``ParsedToolCall`` is the half-open slice of the
    stop-stripped stream covering that tool-call segment (from its leading
    ``<|message_model|>`` through the terminating ``<|end_message|>``).
    """
    ids = _strip_stop_tokens(token_ids, stop_ids)

    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[ParsedToolCall] = []

    if prefilled_thinking and not ids:
        return ParsedResponse(
            content="", reasoning_content="", reasoning_complete=False
        )
    pos = 0
    n = len(ids)
    while pos < n:
        em = _find(ids, end_message_id, pos)
        terminated = em != -1
        seg_end = em if terminated else n
        seg = ids[pos:seg_end]
        # A non-first segment re-opens with <|message_model|>; drop it so the
        # content marker is at the head. (The first segment's opener lives in
        # the prompt, so it is usually already absent.)
        s = 1 if seg and seg[0] == message_model_id else 0
        body = seg[s:]

        if not body:
            pass
        elif body[0] == content_thinking_id or (pos == 0 and prefilled_thinking):
            reasoning_ids = body[1:] if body[0] == content_thinking_id else body
            # A tool-call opener ends the thinking segment (as in vLLM); the
            # rest of the segment is the call's payload. Thinking and tool
            # segments share <|end_message|>, so it cannot arbitrate here.
            invoke = _find(reasoning_ids, invoke_json_id)
            if invoke != -1:
                reasoning_parts.append(_decode(tokenizer, reasoning_ids[:invoke]))
                tool_calls.append(
                    _build_inkling_tool_call(
                        name="",
                        payload=_decode(tokenizer, reasoning_ids[invoke + 1 :]),
                        token_span=(
                            seg_end - len(reasoning_ids) + invoke,
                            seg_end + 1 if terminated else n,
                        ),
                        terminated=terminated,
                    )
                )
                if not terminated:
                    break
                pos = em + 1
                continue
            reasoning_parts.append(_decode(tokenizer, reasoning_ids))
            if not terminated:
                return ParsedResponse(
                    content="",
                    reasoning_content="".join(reasoning_parts),
                    reasoning_complete=False,
                )
        elif body[0] == content_text_id:
            content_parts.append(_decode(tokenizer, body[1:]))
        else:
            marker = _find_any(body, {invoke_json_id, invoke_text_id})
            if marker != -1:
                name = _decode(tokenizer, body[:marker]).strip()
                payload = _decode(tokenizer, body[marker + 1 :])
                tool_calls.append(
                    _build_inkling_tool_call(
                        name=name,
                        payload=payload,
                        token_span=(pos, seg_end + 1 if terminated else n),
                        terminated=terminated,
                    )
                )
            else:
                # No content marker and no invoke marker — treat the decoded
                # bytes as content rather than dropping them.
                content_parts.append(_decode(tokenizer, body))

        if not terminated:
            break
        pos = em + 1

    return ParsedResponse(
        content="".join(content_parts),
        reasoning_content="".join(reasoning_parts) or None,
        tool_calls=tool_calls,
    )


def _build_inkling_tool_call(
    *, name: str, payload: str, token_span: tuple[int, int], terminated: bool
) -> ParsedToolCall:
    """Build a ``ParsedToolCall`` from an Inkling ``<|content_invoke_tool_json|>``
    payload — ``{"name": …, "args": …}`` (native JSON, types preserved).

    The function name inside the JSON is authoritative; the pre-marker text
    (rendered as ``<|message_model|>{name}<|content_invoke_tool_json|>``) is a
    fallback for a truncated / malformed payload.
    """
    parsed: Any = None
    invalid_json = False
    try:
        parsed = json.loads(payload)
    except (json.JSONDecodeError, ValueError):
        invalid_json = True

    fn_name: str | None = None
    arguments: dict[str, Any] | str | None = None
    if isinstance(parsed, dict):
        raw_name = parsed.get("name")
        fn_name = raw_name if isinstance(raw_name, str) and raw_name else (name or None)
        arguments = parsed.get("args", {})
    else:
        fn_name = name or None
        arguments = payload

    if not terminated:
        status = ToolCallParseStatus.UNCLOSED_BLOCK
    elif invalid_json:
        status = ToolCallParseStatus.INVALID_JSON
    elif fn_name is None:
        status = ToolCallParseStatus.MISSING_NAME
    elif not isinstance(arguments, dict):
        status = ToolCallParseStatus.MALFORMED_STRUCTURE
    else:
        status = ToolCallParseStatus.OK

    return ParsedToolCall(
        raw=payload,
        name=fn_name,
        arguments=arguments,
        token_span=token_span,
        status=status,
    )
