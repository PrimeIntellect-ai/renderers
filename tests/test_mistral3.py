"""Mistral-3 renderer coverage.

Covers ``Mistral3Renderer`` and the ``mistralai/Mistral-Nemo-Instruct-2407``
entry in ``MODEL_RENDERER_MAP`` (Mistral's v3 / Tekken prompt format).

The shared parity matrix cannot exercise tool calls for this checkpoint: its
chat template raises on tool-call ids that are not exactly nine characters,
and the shared corpus uses ``call_1``-style ids. Those scenarios are excluded
from the matrix in ``tests/parity.py`` and replayed here with nine-character
ids against the same oracle. The rest of the file pins the format, the token
attribution, the parser, and the bridge.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from parity import MODEL_CATALOG, SCENARIOS

from renderers import Mistral3Renderer, Mistral3RendererConfig, create_renderer
from renderers.base import MODEL_RENDERER_MAP, ParsedResponse, ToolCallParseStatus
from tests.model_assets import load_test_tokenizer as load_tokenizer
from tests.reference_rendering import render_reference

pytestmark = pytest.mark.model

MODEL = "mistralai/Mistral-Nemo-Instruct-2407"

_WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
_TOOLS_TEXT = (
    '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", '
    '"description": "Get the weather", "parameters": {"type": "object", '
    '"properties": {"city": {"type": "string"}}, "required": ["city"]}}}]'
    "[/AVAILABLE_TOOLS]"
)
_PARIS = '{"name": "get_weather", "arguments": {"city": "Paris"}, "id": "abc123def"}'
_LONDON = '{"name": "get_weather", "arguments": {"city": "London"}, "id": "def456ghi"}'


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer(MODEL)


@pytest.fixture(scope="module")
def r(tok):
    return Mistral3Renderer(tok)


def _text(tok, ids: list[int]) -> str:
    return tok.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )


def _system(content: str = "You are helpful.") -> dict[str, Any]:
    return {"role": "system", "content": content}


def _user(content: str) -> dict[str, Any]:
    return {"role": "user", "content": content}


def _assistant(content: str) -> dict[str, Any]:
    return {"role": "assistant", "content": content}


def _call(city: str, call_id: str | None = "abc123def") -> dict[str, Any]:
    call: dict[str, Any] = {
        "type": "function",
        "function": {"name": "get_weather", "arguments": {"city": city}},
    }
    if call_id is not None:
        call["id"] = call_id
    return call


def _calls(*calls: dict[str, Any]) -> dict[str, Any]:
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


def _result(content: str, call_id: str | None = "abc123def") -> dict[str, Any]:
    message: dict[str, Any] = {"role": "tool", "content": content}
    if call_id is not None:
        message["tool_call_id"] = call_id
    return message


# ---------------------------------------------------------------------------
# Registry and config
# ---------------------------------------------------------------------------


def test_nemo_routes_to_mistral_3():
    assert MODEL_RENDERER_MAP[MODEL] == "mistral-3"


def test_create_renderer_auto_resolves(tok):
    assert isinstance(create_renderer(tok), Mistral3Renderer)


def test_create_renderer_via_explicit_config(tok):
    renderer = create_renderer(tok, Mistral3RendererConfig())
    assert isinstance(renderer, Mistral3Renderer)
    assert Mistral3RendererConfig().name == "mistral-3"


def test_thinking_retention_is_a_noop(tok):
    """There is no reasoning channel, so no level changes the tokens."""
    messages = [
        _user("Hi."),
        {"role": "assistant", "reasoning_content": "musing", "content": "Hello!"},
    ]
    base = Mistral3Renderer(tok).render_ids(messages)
    assert "musing" not in _text(tok, base)
    for level in ("tool_cycle", "all"):
        renderer = Mistral3Renderer(
            tok, Mistral3RendererConfig(thinking_retention=level)
        )
        assert renderer.render_ids(messages) == base


# ---------------------------------------------------------------------------
# Parity with the chat template for the scenarios the matrix cannot run
# ---------------------------------------------------------------------------

_CASE = next(case for case in MODEL_CATALOG if case.model == MODEL)
_ID_MAP = {"call_1": "call00001", "call_2": "call00002"}


def _has_tool_ids(messages) -> bool:
    return any(m.get("tool_calls") or m.get("role") == "tool" for m in messages)


def _nine_character_ids(messages) -> list[dict[str, Any]]:
    out = copy.deepcopy([dict(m) for m in messages])
    for message in out:
        for call in message.get("tool_calls") or []:
            call["id"] = _ID_MAP[call["id"]]
        if "tool_call_id" in message:
            message["tool_call_id"] = _ID_MAP[message["tool_call_id"]]
    return out


def test_matrix_exclusions_are_the_tool_scenarios():
    """The catalog excludes exactly the shared scenarios that carry tool ids."""
    assert _CASE.excluded_scenarios == {
        scenario.id
        for scenario in SCENARIOS
        if _has_tool_ids(scenario.messages)
        and (
            not scenario.only_renderers
            or _CASE.resolved_renderer in scenario.only_renderers
        )
    }


@pytest.mark.parametrize(
    "scenario",
    [s for s in SCENARIOS if s.id in _CASE.excluded_scenarios],
    ids=lambda scenario: scenario.id,
)
def test_excluded_scenarios_match_template_with_valid_ids(tok, r, scenario):
    messages = _nine_character_ids(scenario.messages)
    expected = render_reference(
        tok,
        copy.deepcopy(messages),
        oracle=_CASE.oracle,
        **scenario.render_kwargs,
    )
    assert r.render_ids(messages, **scenario.render_kwargs) == expected


# ---------------------------------------------------------------------------
# Format
# ---------------------------------------------------------------------------


def test_user_turn(tok, r):
    assert _text(tok, r.render_ids([_user("Hello")])) == "<s>[INST]Hello[/INST]"


def test_conversation_with_assistant_turns(tok, r):
    messages = [_user("A"), _assistant("B"), _user("C"), _assistant("D")]
    assert (
        _text(tok, r.render_ids(messages))
        == "<s>[INST]A[/INST]B</s>[INST]C[/INST]D</s>"
    )


def test_system_goes_in_front_of_the_last_user_turn(tok, r):
    messages = [_system(), _user("A"), _assistant("B"), _user("C")]
    assert (
        _text(tok, r.render_ids(messages))
        == "<s>[INST]A[/INST]B</s>[INST]You are helpful.\n\nC[/INST]"
    )


def test_system_stays_on_the_last_user_turn_after_a_tool_result(tok, r):
    """The chat template drops the system prompt here; the renderer keeps it."""
    messages = [_system(), _user("Hi"), _calls(_call("Paris")), _result("Sunny")]
    assert _text(tok, r.render_ids(messages)) == (
        "<s>[INST]You are helpful.\n\nHi[/INST]"
        f"[TOOL_CALLS][{_PARIS}]</s>"
        '[TOOL_RESULTS]{"content": Sunny, "call_id": "abc123def"}[/TOOL_RESULTS]'
    )


def test_empty_system_message_still_adds_its_separator(tok, r):
    messages = [_system(""), _user("Hi")]
    assert _text(tok, r.render_ids(messages)) == "<s>[INST]\n\nHi[/INST]"


def test_tools_block_sits_in_front_of_the_last_user_turn_only(tok, r):
    messages = [_user("A"), _assistant("B"), _user("C")]
    assert _text(tok, r.render_ids(messages, tools=[_WEATHER])) == (
        f"<s>[INST]A[/INST]B</s>{_TOOLS_TEXT}[INST]C[/INST]"
    )


def test_tools_block_comes_before_the_system_text(tok, r):
    messages = [_system(), _user("Hi")]
    assert _text(tok, r.render_ids(messages, tools=[_WEATHER])) == (
        f"<s>{_TOOLS_TEXT}[INST]You are helpful.\n\nHi[/INST]"
    )


def test_tool_spec_without_function_wrapper_and_return_schema(tok, r):
    bare = {"name": "f", "description": "d", "return": {"type": "string"}}
    wrapped = {"type": "function", "function": bare}
    expected = (
        '<s>[AVAILABLE_TOOLS][{"type": "function", "function": '
        '{"name": "f", "description": "d"}}][/AVAILABLE_TOOLS][INST]Hi[/INST]'
    )
    for spec in (bare, wrapped):
        assert _text(tok, r.render_ids([_user("Hi")], tools=[spec])) == expected


def test_there_is_no_generation_prompt(r):
    messages = [_system(), _user("Hi")]
    assert r.render_ids(messages, add_generation_prompt=True) == r.render_ids(messages)


def test_text_parts_render_like_a_plain_string(r):
    parts = [{"type": "text", "text": "Hel"}, {"type": "text", "text": "lo"}]
    assert r.render_ids([{"role": "user", "content": parts}]) == r.render_ids(
        [_user("Hello")]
    )


def test_assistant_text_is_written_verbatim(tok, r):
    messages = [_user("Hi"), _assistant("  spaced\n")]
    assert _text(tok, r.render_ids(messages)) == "<s>[INST]Hi[/INST]  spaced\n</s>"


def test_tool_calls_render_name_arguments_and_id(tok, r):
    messages = [_user("Hi"), _calls(_call("Paris"))]
    assert _text(tok, r.render_ids(messages)) == (
        f"<s>[INST]Hi[/INST][TOOL_CALLS][{_PARIS}]</s>"
    )


def test_parallel_calls_share_one_list(tok, r):
    messages = [
        _user("Hi"),
        _calls(_call("Paris"), _call("London", "def456ghi")),
        _result('{"temp": 20}'),
        _result('{"temp": 15}', "def456ghi"),
    ]
    assert _text(tok, r.render_ids(messages)) == (
        f"<s>[INST]Hi[/INST][TOOL_CALLS][{_PARIS}, {_LONDON}]</s>"
        '[TOOL_RESULTS]{"content": {"temp": 20}, "call_id": "abc123def"}[/TOOL_RESULTS]'
        '[TOOL_RESULTS]{"content": {"temp": 15}, "call_id": "def456ghi"}[/TOOL_RESULTS]'
    )


def test_text_next_to_tool_calls_is_not_rendered(tok, r):
    """Like the chat template, and ``mistral-common`` rejects the combination."""
    message = {**_calls(_call("Paris")), "content": "Let me check."}
    text = _text(tok, r.render_ids([_user("Hi"), message]))
    assert "Let me check." not in text
    assert text == f"<s>[INST]Hi[/INST][TOOL_CALLS][{_PARIS}]</s>"


def test_json_string_arguments_render_as_an_object(tok, r):
    call = _call("Paris")
    call["function"]["arguments"] = '{"city": "Paris"}'
    assert _text(tok, r.render_ids([_user("Hi"), _calls(call)])) == (
        f"<s>[INST]Hi[/INST][TOOL_CALLS][{_PARIS}]</s>"
    )


def test_calls_without_ids_and_results_without_call_ids_render(tok, r):
    """The checkpoint's template raises here; the renderer writes what it has."""
    messages = [
        _user("Hi"),
        _calls(_call("Paris", None)),
        _result("Sunny", None),
        _assistant("Done"),
    ]
    assert _text(tok, r.render_ids(messages)) == (
        '<s>[INST]Hi[/INST][TOOL_CALLS][{"name": "get_weather", '
        '"arguments": {"city": "Paris"}}]</s>'
        '[TOOL_RESULTS]{"content": Sunny}[/TOOL_RESULTS]Done</s>'
    )


def test_ids_that_are_not_nine_characters_are_kept(tok, r):
    messages = [_user("Hi"), _calls(_call("Paris", "call_1")), _result("x", "call_1")]
    text = _text(tok, r.render_ids(messages))
    assert '"id": "call_1"}' in text
    assert '"call_id": "call_1"}' in text


def test_unicode_is_not_escaped(tok, r):
    call = _call("Sulaymaniyah")
    call["function"]["arguments"] = {"city": "سلێمانی"}
    text = _text(tok, r.render_ids([_user("Hi"), _calls(call)]))
    assert '"arguments": {"city": "سلێمانی"}' in text


def test_non_leading_system_message_is_rejected(r):
    with pytest.raises(ValueError, match="initial system message"):
        r.render_ids([_user("Hi"), _system(), _user("Again")])


def test_unknown_role_is_rejected(r):
    with pytest.raises(ValueError, match="role"):
        r.render_ids([_user("Hi"), {"role": "narrator", "content": "x"}])


def test_empty_conversation_is_rejected(r):
    with pytest.raises(ValueError, match="No messages"):
        r.render_ids([])


# ---------------------------------------------------------------------------
# Token attribution
# ---------------------------------------------------------------------------


def _owned_text(tok, rendered, index: int) -> str:
    ids = [
        t for t, i in zip(rendered.token_ids, rendered.message_indices) if i == index
    ]
    return _text(tok, ids)


def test_inst_close_belongs_to_the_assistant_that_follows(tok, r):
    rendered = r.render([_user("Hi"), _assistant("Yo")])
    close = tok.convert_tokens_to_ids("[/INST]")
    k = rendered.token_ids.index(close)
    assert rendered.message_indices[k] == 1
    assert not rendered.sampled_mask[k]
    assert _owned_text(tok, rendered, 1) == "[/INST]Yo</s>"
    assert _owned_text(tok, rendered, 0) == "[INST]Hi"


def test_inst_close_is_the_generation_boundary_when_the_prompt_ends_on_user(tok, r):
    rendered = r.render([_user("Hi")])
    assert rendered.message_indices[-1] == -1
    assert _text(tok, rendered.token_ids[-1:]) == "[/INST]"
    assert not any(rendered.sampled_mask)


def test_system_owns_the_turn_preamble_it_is_merged_into(tok, r):
    rendered = r.render([_system(), _user("Hi")], tools=[_WEATHER])
    assert _owned_text(tok, rendered, 0).startswith(_TOOLS_TEXT + "[INST]You are")
    assert _owned_text(tok, rendered, 1).endswith("Hi")
    assert _owned_text(tok, rendered, 1) != ""
    # Spans stay in message order, which downstream slicing relies on.
    first = {i: rendered.message_indices.index(i) for i in (0, 1)}
    assert first[0] < first[1]


def test_user_owns_the_tools_block_without_a_system_message(tok, r):
    rendered = r.render([_user("A"), _assistant("B"), _user("C")], tools=[_WEATHER])
    assert _owned_text(tok, rendered, 2) == f"{_TOOLS_TEXT}[INST]C"
    assert _owned_text(tok, rendered, 0) == "[INST]A"


def test_assistant_tokens_are_sampled_and_the_rest_is_not(tok, r):
    messages = [_user("Hi"), _calls(_call("Paris")), _result("Sunny"), _assistant("Ok")]
    rendered = r.render(messages)
    for token, index, sampled in zip(
        rendered.token_ids, rendered.message_indices, rendered.sampled_mask
    ):
        text = _text(tok, [token])
        if index in (1, 3) and text != "[/INST]":
            assert sampled, text
        else:
            assert not sampled, (index, text)
    assert _owned_text(tok, rendered, 1) == f"[/INST][TOOL_CALLS][{_PARIS}]</s>"


def test_tool_result_body_is_content_and_scaffolding_is_not(tok, r):
    rendered = r.render([_user("Hi"), _calls(_call("Paris")), _result("Sunny")])
    assert rendered.is_content, "tokenizer must provide offsets"
    body = [
        t
        for t, i, c in zip(
            rendered.token_ids, rendered.message_indices, rendered.is_content
        )
        if i == 2 and c
    ]
    assert _text(tok, body).strip() == "Sunny"
    scaffold = [
        t
        for t, i, c in zip(
            rendered.token_ids, rendered.message_indices, rendered.is_content
        )
        if i == 2 and not c
    ]
    assert _text(tok, scaffold[:1]) == "[TOOL_RESULTS]"
    assert _text(tok, scaffold[-1:]) == "[/TOOL_RESULTS]"


# ---------------------------------------------------------------------------
# Prefix stability
# ---------------------------------------------------------------------------


def test_is_prefix_stable_is_false(r):
    assert r.is_prefix_stable is False


def test_a_new_user_turn_moves_the_system_prompt(r):
    """Why ``is_prefix_stable`` is False: earlier tokens change."""
    first = r.render_ids([_system(), _user("A"), _assistant("B")])
    second = r.render_ids(
        [_system(), _user("A"), _assistant("B"), _user("C"), _assistant("D")]
    )
    assert second[: len(first)] != first


def test_tool_results_extend_the_render_without_moving_anything(r):
    prefix = [_system(), _user("Hi"), _calls(_call("Paris"))]
    base = r.render_ids(prefix, tools=[_WEATHER])
    extended = r.render_ids([*prefix, _result("Sunny")], tools=[_WEATHER])
    assert extended[: len(base)] == base


# ---------------------------------------------------------------------------
# parse_response
# ---------------------------------------------------------------------------


def _ids(tok, text: str) -> list[int]:
    return tok.encode(text, add_special_tokens=False)


def test_parse_plain_content(tok, r):
    out = r.parse_response(_ids(tok, "Hello, world!</s>"))
    assert isinstance(out, ParsedResponse)
    assert out.content == "Hello, world!"
    assert out.tool_calls == []
    assert out.reasoning_content is None


def test_parse_keeps_text_verbatim(tok, r):
    out = r.parse_response(_ids(tok, "  padded \n</s>"))
    assert out.content == "  padded \n"


def test_parse_tool_call(tok, r):
    ids = _ids(tok, f"[TOOL_CALLS][{_PARIS}]</s>")
    out = r.parse_response(ids)
    assert out.content == ""
    (call,) = out.tool_calls
    assert call.status == ToolCallParseStatus.OK
    assert call.name == "get_weather"
    assert call.arguments == {"city": "Paris"}
    assert call.id == "abc123def"
    start, end = call.token_span
    assert _text(tok, ids[start:end]) == f"[{_PARIS}]"


def test_parse_tool_call_without_id(tok, r):
    out = r.parse_response(
        _ids(tok, '[TOOL_CALLS][{"name": "f", "arguments": {"x": 1}}]</s>')
    )
    (call,) = out.tool_calls
    assert call.status == ToolCallParseStatus.OK
    assert call.arguments == {"x": 1}
    assert call.id is None


def test_parse_parallel_calls_in_one_list(tok, r):
    out = r.parse_response(_ids(tok, f"[TOOL_CALLS][{_PARIS}, {_LONDON}]</s>"))
    assert [c.arguments for c in out.tool_calls] == [
        {"city": "Paris"},
        {"city": "London"},
    ]
    assert [c.id for c in out.tool_calls] == ["abc123def", "def456ghi"]


def test_parse_every_tool_calls_marker(tok, r):
    out = r.parse_response(
        _ids(tok, f"[TOOL_CALLS][{_PARIS}][TOOL_CALLS][{_LONDON}]</s>")
    )
    assert [c.arguments for c in out.tool_calls] == [
        {"city": "Paris"},
        {"city": "London"},
    ]
    assert all(c.status == ToolCallParseStatus.OK for c in out.tool_calls)


def test_parse_text_before_the_marker_is_content(tok, r):
    out = r.parse_response(_ids(tok, f"Let me check. [TOOL_CALLS][{_PARIS}]</s>"))
    assert out.content == "Let me check. "
    assert len(out.tool_calls) == 1


def test_parse_a_bare_object_instead_of_a_list(tok, r):
    out = r.parse_response(_ids(tok, f"[TOOL_CALLS]{_PARIS}</s>"))
    (call,) = out.tool_calls
    assert call.status == ToolCallParseStatus.OK
    assert call.name == "get_weather"


def test_parse_tolerates_text_around_the_list(tok, r):
    out = r.parse_response(_ids(tok, f"[TOOL_CALLS] [{_PARIS}] trailing</s>"))
    (call,) = out.tool_calls
    assert call.status == ToolCallParseStatus.OK
    assert call.arguments == {"city": "Paris"}


def test_parse_invalid_json(tok, r):
    out = r.parse_response(_ids(tok, '[TOOL_CALLS][{"name": "f", broken</s>'))
    (call,) = out.tool_calls
    assert call.status == ToolCallParseStatus.INVALID_JSON
    assert call.name is None
    assert "broken" in call.raw


def test_parse_truncated_call_is_invalid(tok, r):
    out = r.parse_response(_ids(tok, '[TOOL_CALLS][{"name": "f", "argu'))
    assert [c.status for c in out.tool_calls] == [ToolCallParseStatus.INVALID_JSON]


def test_parse_missing_name(tok, r):
    out = r.parse_response(_ids(tok, '[TOOL_CALLS][{"arguments": {}}]</s>'))
    assert [c.status for c in out.tool_calls] == [ToolCallParseStatus.MISSING_NAME]


def test_parse_malformed_item(tok, r):
    out = r.parse_response(_ids(tok, f"[TOOL_CALLS][1, {_PARIS}]</s>"))
    assert [c.status for c in out.tool_calls] == [
        ToolCallParseStatus.MALFORMED_STRUCTURE,
        ToolCallParseStatus.OK,
    ]


def test_parse_one_bad_block_does_not_hide_the_good_one(tok, r):
    out = r.parse_response(_ids(tok, f"[TOOL_CALLS]oops[TOOL_CALLS][{_PARIS}]</s>"))
    assert [c.status for c in out.tool_calls] == [
        ToolCallParseStatus.INVALID_JSON,
        ToolCallParseStatus.OK,
    ]


def test_stop_token_is_eos(tok, r):
    assert r.get_stop_token_ids() == [tok.eos_token_id]


# ---------------------------------------------------------------------------
# render → completion → parse
# ---------------------------------------------------------------------------


def _sampled(rendered, index: int) -> list[int]:
    return [
        t
        for t, i, s in zip(
            rendered.token_ids, rendered.message_indices, rendered.sampled_mask
        )
        if i == index and s
    ]


def test_rendered_tool_calls_parse_back(r):
    messages = [_user("Hi"), _calls(_call("Paris"), _call("London", "def456ghi"))]
    parsed = r.parse_response(_sampled(r.render(messages), 1))
    assert [(c.name, c.arguments, c.id) for c in parsed.tool_calls] == [
        ("get_weather", {"city": "Paris"}, "abc123def"),
        ("get_weather", {"city": "London"}, "def456ghi"),
    ]


@pytest.mark.parametrize("text", ["Hello there.", " leading and trailing \n", "日本語"])
def test_rendered_text_parses_back_exactly(r, text):
    parsed = r.parse_response(_sampled(r.render([_user("Hi"), _assistant(text)]), 1))
    assert parsed.content == text
    assert parsed.tool_calls == []


def test_parsed_reply_renders_to_the_sampled_tokens(r):
    """Parse → message → render reproduces the tokens that were sampled."""
    original = [_user("Hi"), _calls(_call("Paris"))]
    sampled = _sampled(r.render(original), 1)
    parsed = r.parse_response(sampled)
    (call,) = parsed.tool_calls
    rebuilt = {
        "role": "assistant",
        "content": parsed.content or None,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
        ],
    }
    assert r.render_ids([_user("Hi"), rebuilt]) == r.render_ids(original)


# ---------------------------------------------------------------------------
# Bridge contract
# ---------------------------------------------------------------------------


def _agent_turn(r):
    """Prompt and completion of a model turn that ends in a tool call."""
    prefix = [_system(), _user("Weather in Paris?")]
    prompt = r.render_ids(prefix, tools=[_WEATHER], add_generation_prompt=True)
    full = r.render_ids([*prefix, _calls(_call("Paris"))], tools=[_WEATHER])
    assert full[: len(prompt)] == prompt
    return prefix, prompt, full[len(prompt) :]


def test_bridge_tool_result_matches_a_fresh_render(r):
    prefix, prompt, completion = _agent_turn(r)
    bridged = r.bridge_to_next_turn(
        prompt, completion, [_result("Sunny")], tools=[_WEATHER]
    )
    assert bridged is not None
    fresh = r.render_ids(
        [*prefix, _calls(_call("Paris")), _result("Sunny")], tools=[_WEATHER]
    )
    assert bridged.token_ids == fresh
    assert not any(bridged.sampled_mask)
    assert len(bridged.message_indices) == len(bridged.token_ids)
    assert bridged.message_roles == ["tool"]


def test_bridge_several_tool_results_match_a_fresh_render(r):
    prefix = [_user("Weather in Paris and London?")]
    prompt = r.render_ids(prefix, tools=[_WEATHER])
    calls = _calls(_call("Paris"), _call("London", "def456ghi"))
    completion = r.render_ids([*prefix, calls], tools=[_WEATHER])[len(prompt) :]
    results = [_result("Sunny"), _result("Rain", "def456ghi")]
    bridged = r.bridge_to_next_turn(prompt, completion, results, tools=[_WEATHER])
    assert bridged is not None
    assert bridged.token_ids == r.render_ids(
        [*prefix, calls, *results], tools=[_WEATHER]
    )
    assert [i for i in dict.fromkeys(bridged.message_indices) if i >= 0] == [0, 1]


def test_bridge_synthesises_the_close_of_a_truncated_completion(r):
    prefix, prompt, completion = _agent_turn(r)
    assert completion[-1] == r.get_stop_token_ids()[0]
    bridged = r.bridge_to_next_turn(prompt, completion[:-1], [_result("Sunny")])
    assert bridged is not None
    fresh = r.render_ids(
        [*prefix, _calls(_call("Paris")), _result("Sunny")], tools=[_WEATHER]
    )
    assert bridged.token_ids == fresh


@pytest.mark.parametrize(
    "extension",
    [
        [_user("And in London?")],
        [_system("New rules.")],
        [_assistant("forbidden")],
        [_result("Sunny"), _user("Thanks")],
    ],
    ids=["user", "system", "assistant", "tool-then-user"],
)
def test_bridge_declines_what_would_move_earlier_tokens(r, extension):
    """A new user turn would take the system prompt and tools off the old one."""
    _, prompt, completion = _agent_turn(r)
    assert r.bridge_to_next_turn(prompt, completion, extension) is None


def test_bridge_declines_without_a_previous_prompt_or_new_messages(r):
    _, prompt, completion = _agent_turn(r)
    assert r.bridge_to_next_turn([], completion, [_result("Sunny")]) is None
    assert r.bridge_to_next_turn(prompt, completion, []) is None
