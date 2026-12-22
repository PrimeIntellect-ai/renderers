"""GLM-5.3: the results of several calls in one tool message, and their order."""

from copy import deepcopy

import pytest

from renderers import create_renderer
from tests.model_assets import load_test_tokenizer
from tests.reference import render_reference

pytestmark = [
    pytest.mark.model,
    pytest.mark.parametrize("model", ["zai-org/GLM-5.3", "zai-org/GLM-5.3-Flash"]),
]

TOOLS = [
    {"name": "shot", "description": "Take one.", "parameters": {}},
    {"name": "other", "description": "Unused.", "parameters": {}},
]
IMAGE = {"type": "image_url", "image_url": {"url": "https://example.invalid/a.png"}}
VIDEO = {"type": "video_url", "video_url": {"url": "https://example.invalid/a.mp4"}}


def _call(**ids):
    return {**ids, "type": "function", "function": {"name": "shot", "arguments": {}}}


def _chat(calls, *results):
    return [
        {"role": "user", "content": "Run the tools."},
        {"role": "assistant", "content": "", "tool_calls": calls},
        *({"role": "tool", **result} for result in results),
    ]


def _render(model, messages, tools=TOOLS):
    """The rendered messages, which must be like the template's, and a bridge."""
    tokenizer = load_test_tokenizer(model)
    renderer = create_renderer(tokenizer)
    before = deepcopy(messages)
    full = renderer.render(messages, tools=tools, add_generation_prompt=True)
    assert messages == before
    expected = render_reference(
        tokenizer, messages, tools=tools, add_generation_prompt=True
    )
    assert full.token_ids == expected

    prompt = renderer.render_ids(messages[:1], tools=tools, add_generation_prompt=True)
    stop = tokenizer.convert_tokens_to_ids("<|observation|>")
    end = full.token_ids.index(stop, len(prompt)) + 1
    completion = full.token_ids[len(prompt) : end]
    return full, renderer.bridge_to_next_turn(
        prompt, completion, messages[2:], tools=tools
    )


@pytest.mark.parametrize("bundled", [True, False])
@pytest.mark.parametrize(
    ("calls", "results"),
    [
        ("012", "201"),
        ("x012", "201"),
        ("012", "?01"),
        ("012", "x01"),
        ("012", "001"),
        ("?12", "201"),
        ("112", "201"),
        ("", "201"),
    ],
    ids=[
        "ordered",
        "missing result",
        "result without id",
        "unknown result",
        "two results of a call",
        "call without id",
        "two calls with an id",
        "no calls",
    ],
)
@pytest.mark.parametrize("key", ["id", "tool_call_id"])
def test_results_in_one_message(model, calls, results, bundled, key):
    def ids(name):
        # ``tool_call_id`` wins if there are both.
        other = {"id": "ignored"} if key == "tool_call_id" else {}
        return {**other, key: name} if name != "?" else {}

    outputs = None, "FIRST é", [{"type": "text", "text": "SECOND"}]
    entries = [{**ids(i), "output": o} for i, o in zip(results, outputs)]
    messages = [{"content": entries}]
    if not bundled:  # the last result has a message of its own
        last = {"tool_call_id": results[2], "content": outputs[2]}
        messages = [{"content": entries[:2]}, last]
    full, bridged = _render(model, _chat([_call(**ids(i)) for i in calls], *messages))
    # The bridge doesn't know the calls that the results belong to.
    assert bridged is None

    decode = load_test_tokenizer(model).decode
    owners = zip(full.token_ids, full.message_indices, full.is_content)
    content = [(token, owner) for token, owner, is_content in owners if is_content]
    for owner, text in (2, "FIRST é"), (2 if bundled else 3, "SECOND"):
        assert text in decode([token for token, i in content if i == owner])


@pytest.mark.parametrize("output", ["", None, 0, False, {"key": "value"}, ["a", "b"]])
def test_other_outputs(model, output):
    _render(model, _chat([_call(id="0")], {"content": [{"id": "0", "output": output}]}))


@pytest.mark.parametrize("bundled", [True, False])
@pytest.mark.parametrize("wrapped", [True, False])
def test_a_result_can_refer_to_a_tool(model, bundled, wrapped):
    tools = [{**TOOLS[0], "defer_loading": True, "strict": True}, TOOLS[1]]
    if wrapped:
        tools = [{"type": "function", "function": tool} for tool in tools]
    content = [{"type": "tool_reference", "name": "shot"}]
    if bundled:
        content = [{"id": "0", "output": content}]
    messages = _chat([_call(id="0")], {"tool_call_id": "0", "content": content})
    full, bridged = _render(model, messages, tools)
    # We write the declaration of the tool, so it isn't the caller's text.
    of_result = [c for c, i in zip(full.is_content, full.message_indices) if i == 2]
    assert of_result and not any(of_result)
    if not bundled:
        assert bridged is not None and bridged.token_ids == full.token_ids


def test_only_a_result_can_refer_to_a_tool(model):
    question = {"role": "user", "content": [{"type": "tool_reference", "name": "shot"}]}
    with pytest.raises(ValueError, match="Unexpected content part"):
        create_renderer(load_test_tokenizer(model)).render([question], tools=TOOLS)


def test_parallel_results_need_the_ids_of_the_calls_to_be_bridged(model):
    results = [{"tool_call_id": i, "content": f"result {i}"} for i in "01"]
    _, bridged = _render(model, _chat([_call(id="0"), _call(id="1")], *results))
    assert bridged is None


def test_images_in_one_message(model):
    if "Flash" not in model:
        pytest.skip("this model takes no images")
    other = {**IMAGE, "image_url": {"url": "https://example.invalid/b.png"}}
    entries = [{"id": "1", "output": [other]}, {"id": "0", "output": [IMAGE, IMAGE]}]
    calls = [_call(id="0"), _call(id="1")]
    full, _ = _render(model, _chat(calls, {"content": entries}))
    assert [media.part for media in full.media] == [IMAGE, IMAGE, other]

    messages = _chat(calls, {"content": [{"id": "0", "output": [VIDEO]}]})
    renderer = create_renderer(load_test_tokenizer(model))
    with pytest.raises(NotImplementedError, match="video"):
        renderer.render(messages)
    with pytest.raises(NotImplementedError, match="video"):
        renderer.bridge_to_next_turn([1], [2], messages[2:])
