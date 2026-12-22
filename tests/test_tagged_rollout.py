"""Replayed completions through render, ``parse_response`` and the turn bridge."""

import pytest

from renderers import create_renderer
from renderers.base import ToolCallParseStatus
from tests.conversations import TOOLS
from tests.model_assets import load_test_tokenizer
from tests.models import MODELS

_MODELS = [
    model for model in MODELS if model.renderer.startswith(("glm-", "deepseek-v4"))
]

pytestmark = [
    pytest.mark.model,
    pytest.mark.parametrize("model", _MODELS, ids=lambda model: model.name),
]


@pytest.fixture
def rollout(model):
    tokenizer = load_test_tokenizer(model.name)
    options = {"thinking_retention": "all"}
    if "enable_thinking" in model.config_class.model_fields:
        options["enable_thinking"] = True
    config = model.config_class(**options)
    return tokenizer, create_renderer(tokenizer, config), model.name


def _sample(renderer, messages, completion, tools=None):
    """The prompt ids, and what the renderer reads in the sampled ids."""
    prompt = renderer.render_ids(messages, tools=tools, add_generation_prompt=True)
    return prompt, renderer.parse_response(completion, prompt_ids=prompt, tools=tools)


def _tool_text(model, city):
    if model.startswith("deepseek"):
        # V4.1 has other names for the tags, with a space before them.
        mark, calls = (
            ("｜DSML｜ ", "calls") if "V4.1" in model else ("｜DSML｜", "tool_calls")
        )
        return (
            f'<{mark}{calls}>\n<{mark}invoke name="get_weather">\n'
            f'<{mark}parameter name="city" string="true">{city}</{mark}parameter>\n'
            f"</{mark}invoke>\n</{mark}{calls}>"
        )
    return (
        "<tool_call>get_weather<arg_key>city</arg_key>"
        f"<arg_value>{city}</arg_value></tool_call>"
    )


@pytest.mark.parametrize("with_call", [False, True])
def test_literal_delimiters_survive_parsing_and_tool_continuation(rollout, with_call):
    tok, renderer, model = rollout

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    # Split encoding deliberately produces ordinary tokens spelling delimiters.
    # These are sampled tokens, so re-encoding their decoded text is incorrect.
    literal = (
        encode("Before <thi")
        + encode("nk>literal</thi")
        + encode("nk> <tool_")
        + encode("call>example</tool_")
        + encode("call> After")
    )
    expected_content = (
        "Before <think>literal</think> <tool_call>example</tool_call> After"
    )
    assert tok.decode(literal, skip_special_tokens=False) == expected_content
    assert tok.convert_tokens_to_ids("<think>") not in literal
    assert tok.convert_tokens_to_ids("</think>") not in literal
    assert tok.convert_tokens_to_ids("<tool_call>") not in literal
    argument = "東京<think>literal</think>"
    call = _tool_text(model, argument)
    sampled = encode("\n<think>Reasoning</think>") + literal
    if with_call:
        sampled += encode(call)
    sampled += renderer.get_stop_token_ids()[:1]
    answer = encode("<think>Checked</think>Sunny.") + renderer.get_stop_token_ids()[:1]
    messages = [{"role": "user", "content": "Check the weather."}]
    prompt, parsed = _sample(renderer, messages, sampled, TOOLS)
    assert parsed.content == expected_content
    assert parsed.reasoning_content == "\nReasoning"
    assert parsed.reasoning_complete is True
    if not with_call:
        assert parsed.tool_calls == []
        return
    assert len(parsed.tool_calls) == 1
    tool = parsed.tool_calls[0]
    assert tool.status == ToolCallParseStatus.OK
    assert tool.name == "get_weather"
    assert tool.arguments == {"city": argument}
    assert tool.raw in tok.decode(sampled[slice(*tool.token_span)])
    # Feed the result of the parsed call into the next prompt.
    observation = {
        "role": "tool",
        "name": tool.name,
        "tool_call_id": "weather-1",
        "content": f"Sunny in {tool.arguments['city']}.",
    }
    bridge = renderer.bridge_to_next_turn(prompt, sampled, [observation], tools=TOOLS)
    assert bridge is not None
    prefix = prompt + sampled
    assert bridge.token_ids[: len(prefix)] == prefix
    assert not any(bridge.sampled_mask[len(prefix) :])
    followup = renderer.parse_response(answer, prompt_ids=bridge.token_ids, tools=TOOLS)
    assert followup.content == "Sunny."
    assert followup.reasoning_content == "Checked"
    assert followup.reasoning_complete is True
    assert followup.tool_calls == []


@pytest.mark.parametrize("truncated", [False, True])
def test_repeated_calls_keep_argument_markup_and_model_specific_tail(
    rollout, truncated
):
    tok, renderer, model = rollout
    # An opener inside a string argument must not become an additional call.
    argument = (
        '<｜DSML｜invoke name="literal">'
        if model.startswith("deepseek")
        else "<tool_call>literal"
    )
    first = _tool_text(model, argument)
    second = _tool_text(model, "Berlin")
    if truncated:
        second = second[: second.index("Berlin") + len("Berlin")]
    text = "\n<think>First<think>Second" + first + second
    if not truncated:
        text += "After<think>More"
    sampled = tok.encode(text, add_special_tokens=False)
    messages = [{"role": "user", "content": "Check two cities."}]
    prompt, parsed = _sample(renderer, messages, sampled, TOOLS)
    calls = parsed.tool_calls
    assert len(calls) == 2
    assert calls[0].arguments == {"city": argument}
    assert [c.status for c in calls] == [
        ToolCallParseStatus.OK,
        ToolCallParseStatus.UNCLOSED_BLOCK if truncated else ToolCallParseStatus.OK,
    ]
    for call in calls:
        assert call.raw in tok.decode(sampled[slice(*call.token_span)])
    if not truncated:
        assert calls[1].arguments == {"city": "Berlin"}
    reopened = not truncated and not model.startswith("deepseek")
    assert parsed.content == ("After" if reopened else "")
    assert parsed.reasoning_content == "\nFirstSecond" + ("More" if reopened else "")
    assert parsed.reasoning_complete is not reopened
    bridge = renderer.bridge_to_next_turn(
        prompt,
        sampled,
        [{"role": "user", "content": "Continue."}],
        tools=TOOLS,
    )
    assert bridge is not None
    prefix = prompt + sampled
    assert bridge.token_ids[: len(prefix)] == prefix
    extension = bridge.token_ids[len(prefix) :]
    close = tok.encode("</think>", add_special_tokens=False)
    assert (extension[: len(close)] == close) is reopened
    assert not any(bridge.sampled_mask[len(prefix) :])


@pytest.mark.parametrize("stopped", [False, True])
def test_unfinished_reasoning_controls_bridge(rollout, stopped):
    tok, renderer, model = rollout
    sampled = tok.encode(
        "\n<think>First</think>Before<think>Unfinished", add_special_tokens=False
    )
    if stopped:
        sampled += renderer.get_stop_token_ids()[:1]
    messages = [{"role": "user", "content": "Think carefully."}]
    prompt, parsed = _sample(renderer, messages, sampled)
    assert parsed.content == "Before"
    assert parsed.reasoning_content == "\nFirstUnfinished"
    assert parsed.reasoning_complete is False
    assert parsed.tool_calls == []
    bridge = renderer.bridge_to_next_turn(
        prompt, sampled, [{"role": "user", "content": "Continue."}]
    )
    assert bridge is not None
    prefix = prompt + sampled
    assert bridge.token_ids[: len(prefix)] == prefix
    assert not any(bridge.sampled_mask[len(prefix) :])
    if stopped:
        assert len(bridge.token_ids) > len(prefix)
    else:
        close = tok.encode("</think>", add_special_tokens=False)
        assert bridge.token_ids[len(prefix) : len(prefix) + len(close)] == close
