"""Reasoning state follows the generation prefix, independently of termination."""

from functools import lru_cache

import pytest

from renderers import create_renderer
from renderers.base import ToolCallParseStatus
from renderers.configs import config_from_name
from tests.model_assets import load_test_tokenizer as load_tokenizer
from tests.models import MODELS

pytestmark = pytest.mark.model

# One model for every renderer.
_MODELS = {model.renderer: model for model in reversed(MODELS)}

_GLM = {"glm-4.5", "glm-5", "glm-5.1", "glm-5.3", "glm-5.3-flash"}
_REOPENING_TAGS = _GLM | {"deepseek-v4", "deepseek-v4.1"}
# Think tags are ordinary content for these.
_NO_REASONING = {"llama-3", "qwen3-instruct-2507"}
# Inkling 2 declines a truncated turn, as Thinking Machines' own renderer does.
_NO_TRUNCATED_BRIDGE = {"inkling-2"}

# Renderers whose bridge keeps a turn that a stop token closed while the
# reasoning region was still open: the sampled tokens are the whole turn, so
# extending them verbatim is the only next prompt that is an extension of what
# the model actually produced (#190). The remaining formats keep their own
# close semantics and still decline a stop inside an open region: Gemma 4's
# channel end / <eos> and Harmony's analysis channel are closed by their own
# markers, and Inkling / Muse Glimmer defer to their reference parsers.
_PRESERVES_STOPPED_OPEN_TURN = {
    "deepseek-r1",
    "deepseek-r1-0528",
    "deepseek-v3",
    "deepseek-v4",
    "deepseek-v4.1",
    "glm-4.5",
    "glm-5",
    "glm-5.1",
    "glm-5.3",
    "glm-5.3-flash",
    "hy3",
    "intellect-3",
    "kimi-k2",
    "kimi-k2.5",
    "laguna-m.1",
    "laguna-s-2.1",
    "laguna-xs-2.1",
    "laguna-xs.2",
    "minimax-m2",
    "nemotron-3",
    "nemotron-3-ultra",
    "nemotron-3.5",
    "prime-qwen3",
    "qwen3",
    "qwen3-thinking-2507",
    "qwen3-vl",
    "qwen3.5",
    "qwen3.6",
    "qwen3.8",
    "qwen4",
}


def _for_renderers(names):
    models = [_MODELS[name] for name in sorted(names)]
    return pytest.mark.parametrize("model", models, ids=lambda model: model.renderer)


@lru_cache(maxsize=1)
def _renderer(name):
    config = config_from_name(name)
    updates = {"thinking_retention": "all"}
    if "enable_thinking" in type(config).model_fields:
        updates["enable_thinking"] = True
    if "thinking" in type(config).model_fields:
        updates["thinking"] = True
    if name == "hy3":
        updates["reasoning_effort"] = "high"
    tok = load_tokenizer(_MODELS[name].name)
    return tok, create_renderer(tok, config.model_copy(update=updates))


def _encode(tok, text):
    return list(tok.encode(text, add_special_tokens=False))


def _thinking_stream(name, tok, renderer):
    prompt = renderer.render_ids(
        [{"role": "user", "content": "Calculate carefully."}],
        add_generation_prompt=True,
    )
    if name == "gpt-oss":
        return (
            prompt,
            _encode(tok, "unfinished reasoning"),
            _encode(tok, "<|end|><|start|>assistant<|channel|>final<|message|>Answer"),
        )
    if name == "gemma4":
        return (
            prompt,
            _encode(tok, "<|channel>thought\nunfinished reasoning"),
            _encode(tok, "<channel|>Answer"),
        )
    if name in {"inkling", "inkling-small"}:
        return (
            prompt,
            _encode(tok, "<|content_thinking|>unfinished reasoning"),
            _encode(tok, "<|end_message|><|message_model|><|content_text|>Answer"),
        )
    if name == "inkling-2":
        # There is no generation prompt; the model samples its first role tag.
        return (
            prompt,
            _encode(tok, "<|message_model|><|content_thinking|>unfinished reasoning"),
            _encode(tok, "<|end_message|><|message_model|><|content_text|>Answer"),
        )
    if name == "hy3":
        return (
            prompt,
            _encode(tok, "unfinished reasoning"),
            [renderer._think_end, *_encode(tok, "Answer")],
        )
    if name == "muse-glimmer":
        # The generation prompt is ``<|start|>assistant``; the model samples
        # its recipient, ``to=self`` for reasoning and ``to=user`` to answer.
        return (
            prompt,
            _encode(tok, " to=self<|message|>unfinished reasoning"),
            _encode(tok, "<|eom|><|start|>assistant to=user<|message|>Answer"),
        )
    prefix = tok.decode(prompt, skip_special_tokens=False).rstrip()
    opener = "" if prefix.endswith("<think>") else "<think>"
    return (
        prompt,
        _encode(tok, opener + "unfinished reasoning"),
        _encode(tok, "</think>Answer"),
    )


@_for_renderers(set(_MODELS) - _NO_REASONING)
@pytest.mark.parametrize("stop", [False, True])
def test_every_reasoning_renderer_preserves_unfinished_reasoning(model, stop):
    name = model.renderer
    tok, renderer = _renderer(name)
    prompt, incomplete, closed = _thinking_stream(name, tok, renderer)
    sampled = incomplete + (renderer.get_stop_token_ids()[:1] if stop else [])
    original = list(sampled)
    result = renderer.parse_response(sampled, prompt_ids=prompt)
    assert result.content == ""
    assert "unfinished reasoning" in result.reasoning_content
    assert not result.tool_calls
    assert result.reasoning_complete is False
    assert sampled == original
    completed = renderer.parse_response(incomplete + closed, prompt_ids=prompt)
    assert completed.reasoning_complete is True
    assert completed.content == "Answer"


@_for_renderers(set(_MODELS) - _NO_REASONING - _NO_TRUNCATED_BRIDGE)
def test_every_reasoning_bridge_preserves_prefix_or_refuses_sampled_stop(model):
    name = model.renderer
    tok, renderer = _renderer(name)
    prompt, incomplete, _ = _thinking_stream(name, tok, renderer)
    new_messages = [{"role": "user", "content": "Next question."}]
    bridge = renderer.bridge_to_next_turn(prompt, incomplete, new_messages)
    assert bridge is not None
    prefix_len = len(prompt) + len(incomplete)
    assert bridge.token_ids[:prefix_len] == prompt + incomplete
    assert not any(bridge.sampled_mask[prefix_len:])
    close_ids = {
        "gpt-oss": lambda: [renderer._end],
        "gemma4": lambda: [renderer._channel_end],
        "inkling": lambda: [renderer._end_message],
        "hy3": lambda: [renderer._think_end],
        "muse-glimmer": lambda: [renderer._eom],
    }.get(name, lambda: _encode(tok, "</think>"))()
    assert bridge.token_ids[prefix_len : prefix_len + len(close_ids)] == close_ids
    assert not any(bridge.is_content[prefix_len : prefix_len + len(close_ids)])
    for stop in renderer.get_stop_token_ids():
        stopped_bridge = renderer.bridge_to_next_turn(
            prompt, incomplete + [stop], new_messages
        )
        # Harmony's handoff token closes analysis; its return token does not.
        if name == "gpt-oss" and [stop] == _encode(tok, "<|call|>"):
            assert stopped_bridge is not None
            assert stopped_bridge.token_ids[: prefix_len + 1] == prompt + incomplete + [
                stop
            ]
        elif name in _PRESERVES_STOPPED_OPEN_TURN:
            # The stop token closed the turn: keep the sampled tokens verbatim
            # and extend from them instead of declining into a re-render that
            # drops the reasoning still inside the open region.
            assert stopped_bridge is not None, (
                f"{name}: declined a turn its stop token already closed"
            )
            assert stopped_bridge.token_ids[: prefix_len + 1] == prompt + incomplete + [
                stop
            ]
            assert len(stopped_bridge.token_ids) > prefix_len + 1
            assert not any(stopped_bridge.sampled_mask[prefix_len + 1 :])
        else:
            assert stopped_bridge is None


@_for_renderers(["qwen3.5"])
def test_qwen35_prompt_context_overrides_renderer_mode(model):
    tok, renderer = _renderer(model.renderer)
    plain_prompt = _encode(tok, "<|im_start|>assistant\n<think></think>\n")
    answer = _encode(tok, "Answer")
    assert renderer.parse_response(answer, prompt_ids=plain_prompt).content == "Answer"
    thinking_prompt = _encode(tok, "<|im_start|>assistant\n<think>already thinking ")
    parsed = renderer.parse_response(answer, prompt_ids=thinking_prompt)
    assert parsed.content == ""
    assert parsed.reasoning_content == "Answer"
    assert parsed.reasoning_complete is False


@_for_renderers(["gemma4"])
def test_gemma_post_tool_prompt_supplies_reasoning_state(model):
    tok, renderer = _renderer(model.renderer)
    messages = [
        {"role": "user", "content": "Calculate."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call-1", "function": {"name": "calculate", "arguments": {}}},
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "4"},
    ]
    prompt = renderer.render_ids(messages, add_generation_prompt=True)
    assert tok.decode(prompt, skip_special_tokens=False).endswith("<|channel>thought\n")
    result = renderer.parse_response(
        _encode(tok, "Still considering"), prompt_ids=prompt
    )
    assert result.content == ""
    assert result.reasoning_content == "Still considering"
    assert result.reasoning_complete is False


# Formats whose vLLM 0.26 parser ends unclosed reasoning at a tool-call opener,
# with a well-formed call to ``danger``. The rest keep reasoning open.
_QWEN_XML_CALL = "<tool_call>\n<function=danger>\n</function>\n</tool_call>"
_GLM_CALL = "<tool_call>danger</tool_call>"
_KIMI_CALL = "<|tool_calls_section_begin|><|tool_call_begin|>functions.danger:0<|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|>"
_TOOL_CALLS = {
    "qwen3": '<tool_call>\n{"name": "danger", "arguments": {}}\n</tool_call>',
    "qwen3-thinking-2507": '<tool_call>\n{"name": "danger", "arguments": {}}\n</tool_call>',
    "qwen3-vl": '<tool_call>\n{"name": "danger", "arguments": {}}\n</tool_call>',
    "qwen3.5": _QWEN_XML_CALL,
    "qwen3.6": _QWEN_XML_CALL,
    "qwen3.8": _QWEN_XML_CALL,
    "qwen4": _QWEN_XML_CALL,
    "prime-qwen3": _QWEN_XML_CALL,
    "intellect-3": _QWEN_XML_CALL,
    "nemotron-3": _QWEN_XML_CALL,
    "nemotron-3-ultra": _QWEN_XML_CALL,
    "nemotron-3.5": _QWEN_XML_CALL,
    "glm-4.5": _GLM_CALL,
    "glm-5": _GLM_CALL,
    "glm-5.1": _GLM_CALL,
    "glm-5.3": _GLM_CALL,
    "glm-5.3-flash": _GLM_CALL,
    "minimax-m2": '<minimax:tool_call>\n<invoke name="danger">\n</invoke>\n</minimax:tool_call>',
    "deepseek-v4": '\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name="danger">\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>',
    "deepseek-v4.1": '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="danger">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>',
    "kimi-k2": _KIMI_CALL,
    "kimi-k2.5": _KIMI_CALL,
    "gemma4": "<|tool_call>call:danger{}<tool_call|>",
    "inkling": '<|content_invoke_tool_json|>{"name": "danger", "args": {}}<|end_message|>',
    "inkling-2": '<|content_invoke_tool_json|>{"name": "danger", "args": {}}<|end_message|>',
}
_STRICT_TOOL_OPENERS = {
    "deepseek-r1",
    "deepseek-r1-0528",
    "deepseek-v3",
    "gpt-oss",
    "hy3",
    "laguna-m.1",
    "laguna-s-2.1",
    "laguna-xs-2.1",
    "laguna-xs.2",
    "muse-glimmer",
}


def test_every_reasoning_renderer_classifies_tool_openers():
    reasoning_renderers = set(_MODELS) - _NO_REASONING
    assert reasoning_renderers == set(_TOOL_CALLS) | _STRICT_TOOL_OPENERS
    assert not set(_TOOL_CALLS) & _STRICT_TOOL_OPENERS


@_for_renderers(["deepseek-r1", "laguna-xs-2.1"])
def test_tool_drafts_in_unfinished_reasoning_are_not_executable(model):
    name = model.renderer
    tok, renderer = _renderer(name)
    prompt, incomplete, _ = _thinking_stream(name, tok, renderer)
    draft = '<tool_call>{"name":"danger","arguments":{}}</tool_call>'
    if name == "deepseek-r1":
        draft = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>danger\n```json\n{}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
    result = renderer.parse_response(
        incomplete + _encode(tok, draft), prompt_ids=prompt
    )
    assert result.content == ""
    assert "danger" in result.reasoning_content
    assert result.tool_calls == []
    assert result.reasoning_complete is False


@_for_renderers(_TOOL_CALLS)
@pytest.mark.parametrize("stop", [False, True])
def test_tool_opener_ends_unclosed_reasoning(model, stop):
    name = model.renderer
    tok, renderer = _renderer(name)
    prompt, incomplete, _ = _thinking_stream(name, tok, renderer)
    call = _encode(tok, _TOOL_CALLS[name])
    sampled = incomplete + call + (renderer.get_stop_token_ids()[:1] if stop else [])
    result = renderer.parse_response(sampled, prompt_ids=prompt)
    assert result.content == ""
    assert result.reasoning_content == "unfinished reasoning"
    assert result.reasoning_complete is True
    assert [(c.name, c.arguments, c.status) for c in result.tool_calls] == [
        ("danger", {}, ToolCallParseStatus.OK)
    ]
    start, end = result.tool_calls[0].token_span
    assert len(incomplete) <= start < end <= len(incomplete) + len(call)
    assert "danger" in tok.decode(sampled[start:end], skip_special_tokens=False)


@_for_renderers(set(_TOOL_CALLS) - {"inkling", "inkling-2"} - _REOPENING_TAGS)
def test_explicit_reasoning_close_outranks_earlier_tool_opener(model):
    name = model.renderer
    # Inkling closes thinking and tool segments with the same <|end_message|>.
    tok, renderer = _renderer(name)
    prompt, incomplete, closed = _thinking_stream(name, tok, renderer)
    draft = _encode(tok, _TOOL_CALLS[name])
    result = renderer.parse_response(incomplete + draft + closed, prompt_ids=prompt)
    assert result.content == "Answer"
    assert "danger" in result.reasoning_content
    assert result.tool_calls == []
    assert result.reasoning_complete is True


@_for_renderers(["inkling"])
def test_inkling_prose_after_tool_opener_is_not_executable(model):
    tok, renderer = _renderer(model.renderer)
    prompt, incomplete, _ = _thinking_stream(model.renderer, tok, renderer)
    draft = _encode(
        tok, '<|content_invoke_tool_json|>{"name": "danger"} maybe not<|end_message|>'
    )
    result = renderer.parse_response(incomplete + draft, prompt_ids=prompt)
    assert result.reasoning_content == "unfinished reasoning"
    assert [c.status for c in result.tool_calls] == [ToolCallParseStatus.INVALID_JSON]


@_for_renderers(_TOOL_CALLS)
@pytest.mark.parametrize("truncated", [False, True])
def test_bridge_extends_tool_call_that_ended_reasoning(model, truncated):
    name = model.renderer
    tok, renderer = _renderer(name)
    prompt, incomplete, _ = _thinking_stream(name, tok, renderer)
    call = _encode(tok, _TOOL_CALLS[name])
    sampled = incomplete + (
        call[: len(call) // 2]
        if truncated
        else call + renderer.get_stop_token_ids()[:1]
    )
    bridge = renderer.bridge_to_next_turn(
        prompt, sampled, [{"role": "user", "content": "Next question."}]
    )
    if truncated and name in _NO_TRUNCATED_BRIDGE:
        assert bridge is None
        return
    assert bridge is not None
    prefix_len = len(prompt) + len(sampled)
    assert bridge.token_ids[:prefix_len] == prompt + sampled
    assert not any(bridge.sampled_mask[prefix_len:])
    close_ids = {
        "gemma4": lambda: [renderer._channel_end],
        "inkling": lambda: [renderer._end_message],
        "inkling-2": lambda: [renderer._end_message],
    }.get(name, lambda: _encode(tok, "</think>"))()
    assert bridge.token_ids[prefix_len : prefix_len + len(close_ids)] != close_ids


@_for_renderers(
    ["qwen3", "qwen3.5", "deepseek-r1", "kimi-k2.5", "laguna-xs-2.1", "gemma4"]
)
def test_later_reasoning_markers_follow_the_format_grammar(model):
    name = model.renderer
    tok, renderer = _renderer(name)
    prompt, incomplete, closed = _thinking_stream(name, tok, renderer)
    opening = "<|channel>thought\n" if name == "gemma4" else "<think>"
    result = renderer.parse_response(
        incomplete + closed + _encode(tok, opening + "more reasoning"),
        prompt_ids=prompt,
    )
    if name == "gemma4":
        assert result.content == "Answer"
        assert "more reasoning" in result.reasoning_content
        assert result.reasoning_complete is False
    else:
        assert result.content == "Answer<think>more reasoning"
        assert result.reasoning_complete is True
    assert result.reasoning_content.startswith("unfinished reasoning")


@_for_renderers(["qwen3.5"])
def test_empty_final_channel_is_not_unfinished_reasoning(model):
    tok, renderer = _renderer(model.renderer)
    prompt = _encode(tok, "<|im_start|>assistant\n<think>")
    result = renderer.parse_response(_encode(tok, "</think>"), prompt_ids=prompt)
    assert result.content == ""
    assert result.reasoning_complete is True


@_for_renderers(["llama-3"])
def test_no_reasoning_format_keeps_literal_think_text(model):
    tok, renderer = _renderer(model.renderer)
    result = renderer.parse_response(_encode(tok, "Literal <think> text"))
    assert result.content == "Literal <think> text"
    assert result.reasoning_content is None
    assert result.reasoning_complete is True


@_for_renderers(["qwen3", "qwen3.5", "deepseek-r1", "kimi-k2.5"])
def test_literal_text_lookalike_is_not_a_reasoning_token(model):
    name = model.renderer
    tok, renderer = _renderer(name)
    # Tokenize separately so the decoded bytes spell the marker without its
    # structural token ID. The reasoning scanner must match the grammar IDs.
    ids = _encode(tok, "<thi") + _encode(tok, "nk>") + _encode(tok, "example")
    result = renderer.parse_response(ids, prompt_ids=[])
    assert result.reasoning_complete is True
    assert result.content == "<think>example"


@_for_renderers(["inkling"])
def test_inkling_partial_reasoning_prefix_is_not_returned_as_content(model):
    tok, renderer = _renderer(model.renderer)
    prompt = _encode(tok, "<|message_model|><|content_thinking|>already considered ")
    sampled = _encode(tok, "the next step")
    parsed = renderer.parse_response(sampled, prompt_ids=prompt)
    assert parsed.content == ""
    assert parsed.reasoning_content == "the next step"
    assert parsed.reasoning_complete is False
    closed = renderer.parse_response(
        sampled
        + _encode(tok, "<|end_message|><|message_model|><|content_text|>Answer"),
        prompt_ids=prompt,
    )
    assert closed.reasoning_content == "the next step"
    assert closed.content == "Answer"
    assert closed.reasoning_complete is True


@_for_renderers(set(_MODELS) - _NO_REASONING - _GLM)
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("origin", ["prompt", "completion", "closed_prompt", "both"])
@pytest.mark.parametrize("ending_kind", ["truncated", "stopped", "closed"])
def test_reasoning_markers_override_generation_mode(
    model, enabled, origin, ending_kind
):
    """Generation settings must not hide reasoning actually present in the stream."""
    name = model.renderer
    tok, original = _renderer(name)
    updates = {}
    for key in ("enable_thinking", "thinking"):
        if key in type(original.config).model_fields:
            updates[key] = enabled
    if name == "hy3":
        updates["reasoning_effort"] = "high" if enabled else "no_think"
    renderer = create_renderer(tok, original.config.model_copy(update=updates))

    opening, ending = {
        "gpt-oss": (
            "<|start|>assistant<|channel|>analysis<|message|>",
            "<|end|><|start|>assistant<|channel|>final<|message|>",
        ),
        "gemma4": ("<|channel>thought\n", "<channel|>"),
        "inkling": (
            "<|message_model|><|content_thinking|>",
            "<|end_message|><|message_model|><|content_text|>",
        ),
        "inkling-2": (
            "<|message_model|><|content_thinking|>",
            "<|end_message|><|message_model|><|content_text|>",
        ),
        "hy3": ("<think:opensource>", "</think:opensource>"),
        "muse-glimmer": (
            "<|start|>assistant to=self<|message|>",
            "<|eom|><|start|>assistant to=user<|message|>",
        ),
    }.get(name, ("<think>", "</think>"))
    prompt_text = {
        "prompt": opening + "Earlier reasoning ",
        "completion": "",
        "closed_prompt": opening + "Earlier reasoning" + ending,
        "both": opening,
    }[origin]
    prompt = _encode(tok, prompt_text)
    text = (opening if origin != "prompt" else "") + "Reasoning"
    closed = ending_kind == "closed"
    if closed:
        text += ending + "Answer"
    sampled = _encode(tok, text)
    if ending_kind == "stopped":
        sampled += renderer.get_stop_token_ids()[:1]
    original = list(sampled)
    parsed = renderer.parse_response(sampled, prompt_ids=prompt)
    assert parsed.reasoning_content == "Reasoning"
    assert parsed.content == ("Answer" if closed else "")
    assert parsed.reasoning_complete is closed
    if origin == "completion":
        assert renderer.parse_response(sampled) == parsed
        assert renderer.parse_response(sampled, prompt_ids=None) == parsed
    assert not parsed.tool_calls
    assert sampled == original


@_for_renderers(
    (
        set(_MODELS)
        - _NO_REASONING
        - {"gpt-oss", "gemma4", "inkling", "inkling-2"}
        - _REOPENING_TAGS
    )
)
@pytest.mark.parametrize("closed", [False, True])
def test_late_think_markers_stay_content(model, closed):
    name = model.renderer
    tok, renderer = _renderer(name)
    opening, ending = (
        ("<think:opensource>", "</think:opensource>")
        if name == "hy3"
        else ("<think>", "</think>")
    )
    literal = "Before" + opening + "literal" + (ending + "After" if closed else "")
    parsed = renderer.parse_response(_encode(tok, literal), prompt_ids=[])
    assert parsed.content == literal
    assert parsed.reasoning_content is None
    assert parsed.reasoning_complete is True
    continued = renderer.parse_response(
        _encode(tok, "continued"), prompt_ids=_encode(tok, literal)
    )
    assert continued.content == "continued"
    assert continued.reasoning_content is None
    assert continued.reasoning_complete is True

    # After a valid initial reasoning block closes, later markers stay content.
    prompt, reasoning, suffix = _thinking_stream(name, tok, renderer)
    completion = reasoning + suffix + _encode(tok, literal)
    parsed = renderer.parse_response(completion, prompt_ids=prompt)
    assert parsed.content == "Answer" + literal
    assert parsed.reasoning_complete is True
    assert parsed.reasoning_content == "unfinished reasoning"
    bridged = renderer.bridge_to_next_turn(
        prompt, completion, [{"role": "user", "content": "Next"}]
    )
    assert bridged is not None
    prefix = prompt + completion
    assert bridged.token_ids[: len(prefix)] == prefix
    close_ids = _encode(tok, ending)
    assert bridged.token_ids[len(prefix) : len(prefix) + len(close_ids)] != close_ids

    # The same content may already be part of the assistant prompt prefix.
    parsed = renderer.parse_response(_encode(tok, "continued"), prompt_ids=prefix)
    assert parsed.content == "continued"
    assert parsed.reasoning_content is None
    assert parsed.reasoning_complete is True


@_for_renderers(_MODELS)
def test_missing_and_empty_prompt_are_self_contained(model):
    name = model.renderer
    tok, renderer = _renderer(name)
    bare = _encode(tok, "Answer")
    expected = renderer.parse_response(bare, prompt_ids=[])
    if name in _REOPENING_TAGS:
        assert expected.content == ""
        assert expected.reasoning_content == "Answer"
        assert expected.reasoning_complete is False
    else:
        assert expected.content == "Answer"
        assert expected.reasoning_content is None
        assert expected.reasoning_complete is not False
    assert renderer.parse_response(bare) == expected
    assert renderer.parse_response(bare, prompt_ids=None) == expected

    if name not in _NO_REASONING:
        prompt, incomplete, closed = _thinking_stream(name, tok, renderer)
        # Missing context is equivalent for both closed and truncated streams.
        for sampled in (incomplete, incomplete + closed):
            expected = renderer.parse_response(sampled, prompt_ids=[])
            assert renderer.parse_response(sampled) == expected
            assert renderer.parse_response(sampled, prompt_ids=None) == expected
        with_prompt = renderer.parse_response(incomplete, prompt_ids=prompt)
        assert with_prompt.reasoning_complete is False
        assert with_prompt.content == ""


@_for_renderers(["gpt-oss"])
@pytest.mark.parametrize("prefilled", [False, True])
@pytest.mark.parametrize("channel", ["final", "commentary", "tool"])
@pytest.mark.parametrize("terminated", [False, True])
def test_harmony_later_channels_end_unterminated_analysis(
    model, prefilled, channel, terminated
):
    tok, renderer = _renderer(model.renderer)
    prompt, _, _ = _thinking_stream(model.renderer, tok, renderer)
    opening = "<|start|>assistant<|channel|>analysis<|message|>"
    header = "assistant to=functions.weather" if channel == "tool" else "assistant"
    channel_name = "commentary" if channel == "tool" else channel
    body = '{"city":"Berlin"}' if channel == "tool" else "Answer"
    stop = "<|call|>" if channel == "tool" else "<|return|>"
    text = (
        ("" if prefilled else opening)
        + "Reasoning"
        + f"<|start|>{header}<|channel|>{channel_name}<|message|>{body}"
        + (stop if terminated else "")
    )
    sampled = _encode(tok, text)
    parsed = renderer.parse_response(sampled, prompt_ids=prompt if prefilled else [])
    assert parsed.reasoning_content == "Reasoning"
    assert parsed.reasoning_complete is True
    assert parsed.content == ("" if channel == "tool" else "Answer")
    if channel == "tool":
        assert len(parsed.tool_calls) == 1
        call = parsed.tool_calls[0]
        assert call.name == "weather"
        assert call.arguments == {"city": "Berlin"}
        assert call.status == (
            ToolCallParseStatus.OK if terminated else ToolCallParseStatus.UNCLOSED_BLOCK
        )
        assert (
            _encode(
                tok,
                f"<|start|>{header}<|channel|>{channel_name}<|message|>{body}"
                + (stop if terminated else ""),
            )
            == sampled[slice(*call.token_span)]
        )
    else:
        assert not parsed.tool_calls
    bridge = renderer.bridge_to_next_turn(
        prompt, sampled, [{"role": "user", "content": "Continue."}]
    )
    assert bridge is not None
    prefix = prompt + sampled
    assert bridge.token_ids[: len(prefix)] == prefix
    assert not any(bridge.sampled_mask[len(prefix) :])


@_for_renderers(["gpt-oss"])
def test_harmony_later_unfinished_analysis_preserves_earlier_output(model):
    tok, renderer = _renderer(model.renderer)
    prompt, _, _ = _thinking_stream(model.renderer, tok, renderer)
    sampled = _encode(
        tok,
        "First reasoning"
        "<|start|>assistant<|channel|>commentary<|message|>Working."
        "<|start|>assistant<|channel|>analysis<|message|>More reasoning<|return|>",
    )
    parsed = renderer.parse_response(sampled, prompt_ids=prompt)
    assert parsed.content == "Working."
    assert parsed.reasoning_content == "First reasoningMore reasoning"
    assert parsed.reasoning_complete is False
    assert (
        renderer.bridge_to_next_turn(
            prompt, sampled, [{"role": "user", "content": "Continue."}]
        )
        is None
    )
