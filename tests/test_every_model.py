"""What every renderer does in the same way, on top of ``test_conversations.py``."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from itertools import groupby

import pytest

from renderers import (
    build_training_sample,
    build_trajectory_step,
    create_renderer,
    render_order,
)
from renderers.base import ToolCallParseStatus
from tests.conversations import CONVERSATIONS, assistant, call, result, user
from tests.model_assets import load_test_tokenizer, official_tokenizer
from tests.models import MODELS, option_combinations

pytestmark = [
    pytest.mark.model,
    pytest.mark.parametrize("model", MODELS, ids=lambda m: m.name, scope="module"),
]

MESSAGES, TOOLS, _ = CONVERSATIONS["question after a tool result"]


@pytest.fixture
def tokenizer(model):
    return load_test_tokenizer(model.name)


@pytest.fixture
def renderer(model, tokenizer):
    return create_renderer(tokenizer, model.config_class())


@pytest.mark.parametrize("key", ["reasoning", "thinking"])
def test_other_spellings_of_a_message(renderer, key):
    """OpenAI has arguments as a JSON string, and vLLM calls the reasoning otherwise."""
    messages = deepcopy(MESSAGES)
    for message in messages:
        if "reasoning_content" in message:
            message[key] = message.pop("reasoning_content")
        for tool_call in message.get("tool_calls", ()):
            function = tool_call["function"]
            function["arguments"] = json.dumps(
                function["arguments"], ensure_ascii=False
            )
    expected = renderer.render(MESSAGES, tools=TOOLS)
    assert renderer.render(messages, tools=TOOLS) == expected


def test_missing_content_is_null_content(renderer):
    messages = [user("Go."), {"role": "assistant", "content": None}, result(0, "")]
    messages[1]["tool_calls"] = [call(0, city="Paris")]
    expected = renderer.render(messages, tools=TOOLS)
    expected_order = render_order(renderer, messages)
    del messages[1]["content"]
    assert renderer.render(messages, tools=TOOLS) == expected
    assert render_order(renderer, messages) == expected_order


def test_training_sample(renderer):
    """The loss is on what the model wrote, up to and including its stop token."""
    rendered = renderer.render(MESSAGES, tools=TOOLS)
    sample = build_training_sample(renderer, MESSAGES, tools=TOOLS)
    assert (sample.token_ids, sample.loss_mask) == (
        rendered.token_ids,
        rendered.sampled_mask,
    )

    stopped = build_training_sample(
        renderer, MESSAGES, tools=TOOLS, ensure_final_stop=True
    )
    end = max(i for i, is_trained in enumerate(stopped.loss_mask) if is_trained)
    assert stopped.token_ids[end] in renderer.get_stop_token_ids()
    assert stopped.token_ids[: len(sample.token_ids)] == sample.token_ids

    results = build_training_sample(
        renderer, MESSAGES, tools=TOOLS, content_sft_roles={"tool"}
    )
    tool = MESSAGES.index(next(m for m in MESSAGES if m["role"] == "tool"))
    assert results.loss_mask == [
        is_sampled or (owner == tool and is_content)
        for is_sampled, owner, is_content in zip(
            rendered.sampled_mask, rendered.message_indices, rendered.is_content
        )
    ]


def test_trajectory_step(renderer):
    step = build_trajectory_step(renderer, MESSAGES[:-1], MESSAGES[-1:], tools=TOOLS)
    rendered = renderer.render(MESSAGES, tools=TOOLS)
    assert step["prompt_ids"] + step["completion_ids"] == rendered.token_ids
    assert not any(step["prompt_mask"])
    assert step["completion_mask"] == rendered.sampled_mask[len(step["prompt_ids"]) :]
    assert len(step["completion_logprobs"]) == len(step["completion_ids"])


class WithoutOffsets:
    """A tokenizer that can't be called, which is how one gets character offsets."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    def __getattr__(self, name):
        if name == "__call__":
            raise AttributeError(name)
        return getattr(self._tokenizer, name)


@pytest.mark.parametrize("name", ["unicode", "text parts", "code as an argument"])
def test_tokenizer_without_offsets(tokenizer, renderer, name):
    messages, tools, _ = CONVERSATIONS[name]
    other = create_renderer(WithoutOffsets(tokenizer), renderer.config)
    expected = renderer.render(messages, tools=tools)
    assert other.render(messages, tools=tools) == expected


def test_sampled_mask_of_the_template(model, tokenizer, renderer):
    """Newer templates mark what the model writes. Some also mark the end of the
    prompt before it, or the newline after its stop token. We don't."""
    source = tokenizer.chat_template or ""
    if not re.search(r"{%-? generation -?%}", source):
        pytest.skip("this template doesn't")
    template = official_tokenizer(model.name).apply_chat_template(
        deepcopy(MESSAGES),
        tools=TOOLS,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    rendered = renderer.render(MESSAGES, tools=TOOLS)
    ids = rendered.token_ids
    assert ids == list(template["input_ids"])
    prompt = renderer.render_ids(MESSAGES[:1], tools=TOOLS, add_generation_prompt=True)
    end_of_prompt = tokenizer.decode(prompt[-10:])

    found = [i for i, is_sampled in enumerate(rendered.sampled_mask) if is_sampled]
    marked = groupby(range(len(ids)), key=lambda i: template["assistant_masks"][i])
    for run in [list(run) for is_marked, run in marked if is_marked]:
        ours = [found.pop(0) for _ in range(len(run)) if found and found[0] in run]
        assert ours == list(range(ours[0], ours[-1] + 1))
        assert tokenizer.decode(ids[run[0] : ours[0]]).rstrip() in end_of_prompt
        assert not tokenizer.decode(ids[ours[-1] + 1 : run[-1] + 1]).strip()
    assert not found


@pytest.mark.parametrize("types", [("string", "null"), ("integer", "string")])
def test_argument_of_several_types(model, renderer, types):
    """A string is right if one of the types is a string."""
    schema = {"anyOf": [{"type": t} for t in types]}
    function = {
        "name": "f",
        "description": "Test.",
        "parameters": {"type": "object", "properties": {"x": schema}},
    }
    tools = [{"type": "function", "function": function}]
    messages = [user("Go."), assistant(None, "Why?", call(0, "f", x="abc"))]
    if "tool call" in model.not_played:
        pytest.skip("no tool calls")
    ids = renderer.render_ids(messages, tools=tools)
    start = len(renderer.render_ids(messages[:1], tools=tools))
    [parsed] = renderer.parse_response(ids[start:], tools=tools).tool_calls
    assert (parsed.arguments, parsed.status) == ({"x": "abc"}, ToolCallParseStatus.OK)


def test_results_of_unknown_calls_keep_their_order(renderer):
    """A template that sorts the results can't sort these."""
    calls = [call(i, city=city) for i, city in enumerate(("Paris", "Rome", "Oslo"))]
    messages = [user("Go."), assistant(None, "Why?", *calls[:2])]
    messages += [result(1, "Rome"), result(2, "Oslo")]
    try:
        rendered = renderer.render(messages, tools=TOOLS)
    except ValueError:
        return
    order = render_order(renderer, messages)
    if order is not None:
        content = zip(rendered.message_indices, rendered.is_content)
        owners = dict.fromkeys(i for i, is_content in content if is_content)
        assert list(owners) == [i for i in order if i in owners]


def test_bridge_declines(renderer):
    prompt = renderer.render_ids(MESSAGES[:1], tools=TOOLS, add_generation_prompt=True)
    completion = [*prompt[:1], *renderer.get_stop_token_ids()[:1]]
    answer = [{"role": "assistant", "content": "An answer isn't a new message."}]
    assert renderer.bridge_to_next_turn(prompt, completion, answer) is None
    assert renderer.bridge_to_next_turn(prompt, completion, []) is None
    assert renderer.bridge_to_next_turn([], completion, [user("Hi")]) is None


# They change earlier tokens only in rare cases, such as a reused id of a tool call.
RARELY_CHANGE = {"deepseek-v4", "deepseek-v4.1", "glm-5.1", "kimi-k2.5", "muse-glimmer"}


def test_prefix_stability(model, tokenizer):
    """``is_prefix_stable`` says that later messages don't change earlier tokens."""
    names = "several turns", "several steps", "question after a tool result", "answer"
    question = user("And then?")
    for options in option_combinations(model):
        renderer = create_renderer(
            tokenizer, model.config_class(), chat_template_kwargs=options or None
        )
        changed = set()
        for name in names:
            messages, tools, _ = CONVERSATIONS[name]
            messages = [*messages, question]
            for k, message in enumerate(messages[:-1]):
                if message["role"] == "assistant":
                    before = renderer.render_ids(messages[: k + 1], tools=tools)
                    after = renderer.render_ids(messages, tools=tools)
                    if after[: len(before)] != before:
                        changed.add(name)
        if changed or model.renderer not in RARELY_CHANGE:
            assert renderer.is_prefix_stable == (not changed), (options, changed)


@pytest.mark.parametrize("tools_called", ["one", "two"])
def test_results_without_names_need_the_ids_of_the_calls(
    renderer, tokenizer, tools_called
):
    """If the format has the name of the tool in its result."""
    if not renderer.names_tool_results:
        pytest.skip("this one doesn't")
    messages, tools, _ = CONVERSATIONS["results in another order without names"]
    if tools_called == "one":
        messages = deepcopy(messages)
        for tool_call in messages[1]["tool_calls"]:
            tool_call["function"]["name"] = "search"
    ids = [renderer.render_ids(messages[:n], tools=tools) for n in (1, 2)]
    completion = ids[1][len(ids[0]) :]

    def bridge(calls, results=messages[2:]):
        return renderer.bridge_to_next_turn(
            ids[0], completion, results, tools=tools, previous_tool_call_ids=calls
        )

    assert bridge(["a1", "b2"]) is not None
    assert (bridge(None) is not None) == (tools_called == "one")
    # Ids that don't fit, even if all calls are to the same tool.
    assert bridge(["a1"]) is None
    assert bridge(["x", "y"]) is None
    # Some formats keep an empty name, and others look for the right one.
    results = [{**message, "name": ""} for message in messages[2:]]
    assert bridge(["a1", "b2"], results) is None


@pytest.mark.parametrize("role", ["system", "user", "assistant", "tool"])
def test_text_parts_of_every_kind(model, renderer, role):
    """vLLM reads all of these as text, and drops a text part without a text."""
    if renderer.content_format is None:
        pytest.skip("Reads the messages itself")

    def render(content):
        message = {"role": role, "content": content}
        if role == "tool":
            message["tool_call_id"] = "0"
        call = {"id": "0", "function": {"name": "f", "arguments": {}}}
        answer = {"role": "assistant", "content": "", "tool_calls": [call]}
        before = {"system": [], "user": [], "assistant": [user("Q")]}
        before = before.get(role, [user("Q"), answer])
        after = [user("Q")] if role == "system" else []
        return renderer.render([*before, message, *after])

    kinds = [
        "a",
        {"text": "b"},
        {"type": "text", "text": "c", "image_url": None},
        {"type": "text", "text": None},
        {"type": "input_text", "text": "d"},
        {"type": "output_text", "text": "e"},
        {"type": "refusal", "refusal": "f"},
    ]
    assert render(kinds) == render([{"type": "text", "text": t} for t in "abcdef"])
    for part in (None, 1, {"type": "unknown", "text": "a"}, {"type": "text"}, {}):
        with pytest.raises(ValueError, match="Unexpected content part"):
            render([part])
    if not renderer.media_kinds:
        with pytest.raises(NotImplementedError, match="does not support image parts"):
            render([{"type": "image", "image": "a.png"}])


def test_a_thinking_part_is_reasoning(renderer):
    if renderer.content_format is None:
        pytest.skip("Reads the messages itself")
    text = {"type": "text", "text": "Answer"}
    thinking = {"type": "thinking", "thinking": "Hm."}
    message = {"role": "assistant", "content": [thinking, text]}
    expected = {"role": "assistant", "content": [text], "reasoning_content": "Hm."}
    if renderer.writes_thinking_as_text:
        message["content"] += [{"type": "thinking"}, text, thinking]
        texts = (
            "<think>Hm.</think>Answer",
            "<think></think>Answer",
            "<think>Hm.</think>",
        )
        expected["content"] = [{"type": "text", "text": text} for text in texts]
    question = user("Question?")
    assert renderer.render([question, message]) == renderer.render([question, expected])
    with pytest.raises(ValueError, match="Unexpected content part"):
        renderer.render([{"role": "user", "content": [thinking]}])
