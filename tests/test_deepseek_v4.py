"""DeepSeek V4: tasks, developer messages and the DSML markup of tool calls."""

import pytest

from renderers import DeepSeekV4RendererConfig, create_renderer
from renderers.base import ToolCallParseStatus as Status
from tests.model_assets import load_test_tokenizer, parse_text
from tests.reference import render_reference

pytestmark = pytest.mark.model

MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731"
STRINGS = {"type": "object", "properties": {k: {"type": "string"} for k in "ab"}}
FUNCTION = {"name": "f", "description": "d", "parameters": STRINGS}
TOOLS = [{"type": "function", "function": FUNCTION}]


@pytest.fixture(scope="module")
def tokenizer():
    return load_test_tokenizer(MODEL)


def _renderer(tokenizer, **options):
    return create_renderer(tokenizer, DeepSeekV4RendererConfig(**options))


def _user(content, **task):
    return {"role": "user", "content": content, **task}


ACTION = _user("Classify", task="action")
ANSWER = {"role": "assistant", "reasoning_content": "Hm.", "content": "result"}
RESULT = {"role": "tool", "tool_call_id": "0", "content": "done"}


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize(
    "messages",
    [
        [ACTION],
        [ACTION, ANSWER],
        [ACTION, ANSWER, _user("Continue")],
        [_user("First", task="query"), _user("Second")],
        [ACTION, RESULT, ANSWER],
        [RESULT, ACTION],
        [{**_user("Old"), "role": "developer"}, ANSWER, _user("New")],
    ],
    ids=[
        "task",
        "answered",
        "continued",
        "of an earlier message",
        "before a result",
        "after a result",
        "developer message",
    ],
)
def test_tasks(tokenizer, messages, thinking):
    renderer = _renderer(tokenizer, enable_thinking=thinking)
    prompt = messages[-1]["role"] != "assistant"
    if messages == [ACTION]:
        prompt = False  # the task is the prompt
    assert renderer.render_ids(messages, add_generation_prompt=prompt) == (
        render_reference(
            tokenizer, messages, add_generation_prompt=prompt, enable_thinking=thinking
        )
    )


def test_tools_go_to_the_first_system_message(tokenizer):
    """As in vLLM, also if there is a developer message."""
    developer = {**_user("Search."), "role": "developer"}
    system = {"role": "system", "content": "Be concise."}
    for messages in ([developer, system, _user("Hi")], [developer, _user("Hi")]):
        expected = render_reference(tokenizer, messages, tools=TOOLS)
        assert _renderer(tokenizer).render_ids(messages, tools=TOOLS) == expected


@pytest.mark.parametrize("ids", [None, ["0"], ["0", "2"], ["0", "1"]])
def test_several_results_need_the_ids_of_the_calls_to_be_bridged(tokenizer, ids):
    renderer = _renderer(tokenizer)
    prompt = renderer.render_ids([_user("Hi")], add_generation_prompt=True)
    call = '<｜DSML｜invoke name="f">\n</｜DSML｜invoke>\n'
    text = f"\n\n<｜DSML｜tool_calls>\n{call * 2}</｜DSML｜tool_calls><｜end▁of▁sentence｜>"
    completion = tokenizer.encode(text, add_special_tokens=False)
    bridged = renderer.bridge_to_next_turn(
        prompt,
        completion,
        [RESULT, {**RESULT, "tool_call_id": "1"}],
        previous_tool_call_ids=ids,
    )
    assert (bridged is not None) == (ids == ["0", "1"])


@pytest.mark.parametrize(
    ("dropped", "tools"), [(True, None), (True, TOOLS), (False, None)]
)
def test_a_developer_message_is_a_new_question(tokenizer, dropped, tools):
    renderer = _renderer(tokenizer, enable_thinking=True, drop_thinking=dropped)
    prompt = renderer.render_ids([_user("Hi")], tools=tools, add_generation_prompt=True)
    completion = renderer.render_ids([_user("Hi"), ANSWER], tools=tools)[len(prompt) :]
    new = [{"role": "developer", "content": "Next."}, _user("Go on.")]
    bridged = renderer.bridge_to_next_turn(prompt, completion, new, tools=tools)
    if dropped and not tools:
        assert bridged is None
    else:
        assert bridged.token_ids == renderer.render_ids(
            [_user("Hi"), ANSWER, *new], tools=tools, add_generation_prompt=True
        )


def _parameter(value, name="a", string=None, end="</｜DSML｜parameter>\n"):
    string = f' string="{string}"' if string else ""
    return f'<｜DSML｜parameter name="{name}"{string}>{value}{end}'


@pytest.mark.parametrize(
    ("body", "arguments", "status"),
    [
        ("", {}, Status.OK),
        (_parameter("x"), {"a": "x"}, Status.OK),
        (_parameter("[1]"), {"a": [1]}, Status.OK),
        (
            _parameter("<think>x</think>", string="true"),
            {"a": "<think>x</think>"},
            Status.OK,
        ),
        (
            _parameter("x", string="true", end="")
            + _parameter("y", name="b", string="true"),
            {"a": "x", "b": "y"},
            Status.OK,
        ),
        (_parameter("x", string="false"), {"a": "x"}, Status.INVALID_JSON),
        (_parameter("x", string="true", end=""), {}, Status.MALFORMED_STRUCTURE),
        (
            _parameter('{"a": "x"}', name="arguments", string="false"),
            {"a": "x"},
            Status.OK,
        ),
        (
            _parameter('{"c": "x"}', name="arguments", string="false"),
            {"arguments": {"c": "x"}},
            Status.OK,
        ),
    ],
)
@pytest.mark.parametrize("newline", ["\n", ""])
@pytest.mark.parametrize("before", ["", "\n\n"])
def test_parameters(body, arguments, status, newline, before):
    text = (
        f"</think>{before}<｜DSML｜tool_calls>\n"
        f'<｜DSML｜invoke name="f">{newline}{body}</｜DSML｜invoke>\n'
        "</｜DSML｜tool_calls>"
    )
    parsed = parse_text(MODEL, text, TOOLS)
    assert parsed.content == ""
    [call] = parsed.tool_calls
    assert (call.arguments, call.status) == (arguments, status)


def test_the_span_of_a_call_starts_after_the_text(tokenizer):
    """An emoji is several tokens, which all belong to the text."""
    call = '<｜DSML｜invoke name="f">\n</｜DSML｜invoke>'
    ids = tokenizer.encode(f"</think>🤷🏽‍♀️{call}", add_special_tokens=False)
    [parsed] = _renderer(tokenizer).parse_response(ids).tool_calls
    assert tokenizer.decode(ids[slice(*parsed.token_span)]) == call
