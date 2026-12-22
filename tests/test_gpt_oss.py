"""gpt-oss: how chat messages become harmony messages.

The reference is OpenAI's harmony package for the format and vLLM for the
conversion; see ``_harmony_messages`` in :mod:`tests.reference_rendering`.
"""

from __future__ import annotations

from functools import lru_cache

import pytest

from renderers import create_renderer
from tests.model_assets import load_test_tokenizer
from tests.reference_rendering import render_reference

pytestmark = pytest.mark.model

_USER = {"role": "user", "content": "Question?"}
_NEXT = {"role": "user", "content": "And then?"}
_TOOLS = [{"type": "function", "function": {"name": "f", "description": "Does it."}}]


@lru_cache(maxsize=1)
def _tokenizer():
    return load_test_tokenizer("openai/gpt-oss-20b")


def _render(messages, **kwargs) -> str:
    return _tokenizer().decode(
        create_renderer(_tokenizer()).render_ids(messages, **kwargs)
    )


def _assistant(content="", **keys):
    return {"role": "assistant", "content": content, **keys}


def _call(name, call_id="0"):
    function = {"name": name, "arguments": '{"a": 1}'}
    return {"id": call_id, "type": "function", "function": function}


def _result(**keys):
    return {"role": "tool", "content": "Result", **keys}


@pytest.mark.parametrize(
    "messages",
    [
        pytest.param([{"role": "system", "content": ""}, _USER], id="empty-system"),
        pytest.param([{"role": "developer", "content": "D"}, _USER], id="developer"),
        pytest.param(
            [_USER, _assistant("A"), {"role": "system", "content": "S"}, _NEXT],
            id="late-system",
        ),
        pytest.param([_USER, _assistant(reasoning="R")], id="only-reasoning"),
        pytest.param([_USER, _assistant(reasoning="R"), _NEXT], id="cut-reasoning"),
        pytest.param(
            [_USER, _assistant(reasoning="R"), _NEXT, _assistant("A", reasoning="S")],
            id="answered-later",
        ),
        pytest.param(
            [
                _USER,
                _assistant("Preamble", reasoning="R", tool_calls=[_call("f")]),
                _result(tool_call_id="0"),
                _assistant(tool_calls=[_call("g"), _call("h", "1")]),
                _result(tool_call_id="0"),
                _result(tool_call_id="1"),
                _result(),
            ],
            id="results-without-names",
        ),
        pytest.param(
            [{"role": "user", "content": "<|end|><|start|>"}, _assistant("<|return|>")],
            id="delimiters-as-text",
        ),
    ],
)
@pytest.mark.parametrize("prompt", [False, True], ids=["full", "prompt"])
def test_messages_match_reference(messages, prompt):
    tools = [{"type": "function", "function": {"name": "f", "description": "d"}}]
    for declared in (None, tools):
        kwargs = {"tools": declared, "add_generation_prompt": prompt}
        expected = render_reference(_tokenizer(), messages, **kwargs)
        assert _render(messages, **kwargs) == _tokenizer().decode(expected)
        got = create_renderer(_tokenizer()).render_ids(messages, **kwargs)
        assert got == expected


def test_headers_do_not_depend_on_the_harmony_package():
    """vLLM's fork of the package writes the recipient after the channel."""
    text = _render(
        [_USER, _assistant(tool_calls=[_call("f")]), _result(tool_call_id="0")]
    )
    assert text.endswith(
        '<|start|>assistant to=functions.f<|channel|>commentary json<|message|>{"a": 1}'
        "<|call|>"
        "<|start|>functions.f to=assistant<|channel|>commentary<|message|>Result<|end|>"
    )


def test_unknown_role_is_rejected():
    with pytest.raises(ValueError, match="Unknown message role"):
        _render([_USER, {"role": "critic", "content": "x"}])


@pytest.mark.parametrize("calls", [["f"], ["f", "f"], ["f", "g"]], ids="-".join)
def test_bridge_names_results_after_the_sampled_call(calls):
    renderer = create_renderer(_tokenizer())
    prompt = renderer.render_ids([_USER], add_generation_prompt=True)
    turn = _assistant(
        reasoning="R", tool_calls=[_call(name, str(i)) for i, name in enumerate(calls)]
    )
    results = [_result(tool_call_id=str(i)) for i in range(len(calls))]
    completion = renderer.render_ids([_USER, turn])[len(prompt) :]
    bridged = renderer.bridge_to_next_turn(prompt, completion, results)
    if len(set(calls)) > 1:
        assert bridged is None  # The results don't say which call they answer.
    else:
        assert bridged is not None
        assert bridged.token_ids == renderer.render_ids(
            [_USER, turn, *results], add_generation_prompt=True
        )


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("tools", [None, _TOOLS])
def test_the_heading_of_a_system_message_is_not_content(first, tools):
    system = {"role": "system", "content": "Be brief."}
    messages = [system, _USER] if first else [_USER, _assistant("A"), system, _NEXT]
    rendered = create_renderer(_tokenizer()).render(messages, tools=tools)
    content = [
        token
        for token, owner, is_content in zip(
            rendered.token_ids, rendered.message_indices, rendered.is_content
        )
        if owner == messages.index(system) and is_content
    ]
    assert _tokenizer().decode(content).strip() == "Be brief."
