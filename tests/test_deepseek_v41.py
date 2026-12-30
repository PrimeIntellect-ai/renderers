"""DeepSeek V4.1: its own names for the tags, and numbers as reasoning effort."""

import json

import pytest
from pydantic import TypeAdapter, ValidationError

from renderers import DeepSeekV41RendererConfig, RendererConfig, create_renderer
from renderers.base import ToolCallParseStatus as Status
from tests.model_assets import load_test_tokenizer
from tests.reference import render_reference

pytestmark = pytest.mark.model

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
USER = {"role": "user", "content": "Hi"}
RESULT = {"role": "tool", "tool_call_id": "0", "content": "done"}
FUNCTION = {"name": "f", "description": "d", "parameters": {"type": "object"}}
TOOLS = [{"type": "function", "function": FUNCTION}]


def _renderer(**options):
    config = DeepSeekV41RendererConfig(**options)
    return create_renderer(load_test_tokenizer(MODEL), config)


def _call(arguments):
    function = {"name": "f", "arguments": arguments}
    return {"id": "0", "type": "function", "function": function}


def test_config():
    options = {"name": "deepseek-v4.1", "reasoning_effort": 30}
    config = TypeAdapter(RendererConfig).validate_python(options)
    assert isinstance(config, DeepSeekV41RendererConfig)
    assert config.reasoning_effort == 30
    with pytest.raises(ValidationError):
        DeepSeekV41RendererConfig(reasoning_effort=101)


@pytest.mark.parametrize("effort", [1, 30, 100])
def test_effort_can_be_a_number(effort):
    expected = render_reference(
        load_test_tokenizer(MODEL), [USER], reasoning_effort=effort
    )
    assert _renderer(reasoning_effort=effort).render_ids([USER]) == expected


@pytest.mark.parametrize("arguments", [json.dumps('{"a": 1}'), "[1, 2]", "not JSON"])
def test_arguments_are_read_like_in_the_encoder(arguments):
    """It reads a string twice, and keeps what isn't an object as ``arguments``."""
    answer = {"role": "assistant", "content": "", "tool_calls": [_call(arguments)]}
    known = {"a": 1} if "a" in arguments else {"arguments": arguments}
    same = {**answer, "tool_calls": [_call(known)]}
    renderer = _renderer()
    assert renderer.render_ids([USER, answer]) == renderer.render_ids([USER, same])


def test_reasoning_can_be_in_the_content():
    inline = {"role": "assistant", "content": "<think>add</think>4"}
    split = {"role": "assistant", "content": "4", "reasoning_content": "add"}
    renderer = _renderer()
    assert renderer.render_ids([USER, inline]) == renderer.render_ids([USER, split])


def test_later_system_messages_are_refused():
    with pytest.raises(NotImplementedError):
        _renderer().render([USER, {"role": "system", "content": "Be terse."}])


@pytest.mark.parametrize("tools", [None, TOOLS], ids=["no tools", "tools"])
@pytest.mark.parametrize(
    "new",
    [
        [USER],
        [RESULT, USER],
        [RESULT, USER, USER],
        [RESULT, {"role": "user", "content": "Summarize the work so far."}],
    ],
    ids=["user", "result, user", "result, two users", "compaction"],
)
def test_a_user_message_is_bridged_if_reasoning_is_kept(new, tools):
    """Tools keep all reasoning in the prompt, so the next turn extends the last one."""
    renderer = _renderer()
    answer = {"role": "assistant", "content": "", "reasoning_content": "Hm."}
    answer["tool_calls"] = [_call({"a": 1})]
    prompt = renderer.render_ids([USER], tools=tools, add_generation_prompt=True)
    completion = renderer.render_ids([USER, answer], tools=tools)[len(prompt) :]
    bridged = renderer.bridge_to_next_turn(
        prompt, completion, new, tools=tools, previous_tool_call_ids=["0"]
    )
    full = renderer.render_ids(
        [USER, answer, *new], tools=tools, add_generation_prompt=True
    )
    extends = full[: len(prompt + completion)] == prompt + completion
    assert extends == bool(tools)
    assert (bridged and bridged.token_ids) == (full if extends else None)


def test_calls_need_no_newlines_before_them():
    text = (
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="f">\n'
        '<｜DSML｜ parameter name="a" string="true">a "b"</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="b" string="false">{"k": [1]}</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>"
    )
    ids = load_test_tokenizer(MODEL).encode(text, add_special_tokens=False)
    parsed = _renderer(enable_thinking=False).parse_response(ids)
    [call] = parsed.tool_calls
    assert parsed.content == ""
    assert (call.arguments, call.status) == ({"a": 'a "b"', "b": {"k": [1]}}, Status.OK)
