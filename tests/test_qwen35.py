"""Qwen 3.5: broken tool calls, the thinking default, and images."""

from __future__ import annotations

import re
from unittest.mock import patch

import pytest

from renderers import create_renderer
from renderers.base import ToolCallParseStatus as Status
from renderers.configs import Qwen35RendererConfig
from tests.model_assets import load_test_tokenizer, parse_text

pytestmark = pytest.mark.model

MODEL = "Qwen/Qwen3.5-9B"


@pytest.mark.parametrize(
    ("model", "thinks"), [("Qwen/Qwen3.5-0.8B", False), ("Qwen/Qwen3.5-9B", True)]
)
def test_renamed_checkpoint_keeps_its_thinking_default(model, thinks, monkeypatch):
    tokenizer = load_test_tokenizer(model)
    monkeypatch.setattr(tokenizer, "name_or_path", "/checkpoints/my-finetune")
    renderer = create_renderer(tokenizer, Qwen35RendererConfig())
    messages = [{"role": "user", "content": "q"}]
    prompt = renderer.render_ids(messages, add_generation_prompt=True)
    assert tokenizer.decode(prompt).endswith("</think>\n\n") is not thinks
    assert tokenizer.decode(prompt) == tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


@pytest.mark.parametrize("add_vision_id", [False, True])
def test_content_with_images_is_trimmed_as_a_whole(add_vision_id):
    tokenizer = load_test_tokenizer(MODEL)
    image = {"type": "image", "image": "x.png"}
    content = [
        {"type": "text", "text": "\n "},
        {"type": "text", "text": "\nsee "},
        image,
        {"type": "text", "text": " and"},
        image,
        {"type": "text", "text": " now.\n"},
    ]
    call = {"type": "function", "function": {"name": "f", "arguments": {}}}
    messages = [
        {"role": "user", "content": content},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": content},
    ]
    config = Qwen35RendererConfig(add_vision_id=add_vision_id)
    renderer = create_renderer(tokenizer, config)
    rendered = renderer.render(messages)
    expected = tokenizer.apply_chat_template(
        messages, tokenize=False, add_vision_id=add_vision_id
    )
    assert tokenizer.decode(rendered.token_ids) == expected
    assert rendered.token_ids == tokenizer.encode(expected, add_special_tokens=False)


@pytest.mark.parametrize("role", ["system", "assistant"])
def test_images_outside_user_and_tool_messages_are_rejected(role):
    renderer = create_renderer(load_test_tokenizer(MODEL))
    message = {"role": role, "content": [{"type": "image", "image": "x.png"}]}
    messages = [message, {"role": "user", "content": "q"}]
    with pytest.raises(ValueError, match=f"not supported in {role} messages"):
        renderer.render_ids(messages if role == "system" else messages[::-1])


def test_bridge_refuses_what_render_refuses():
    tokenizer = load_test_tokenizer(MODEL)
    renderer = create_renderer(tokenizer)
    user = {"role": "user", "content": "Hi"}
    prompt = renderer.render_ids([user], add_generation_prompt=True)
    completion = tokenizer.encode("a</think>\n\nb<|im_end|>", add_special_tokens=False)
    late_system = [{"role": "system", "content": "x"}, user]
    assert renderer.bridge_to_next_turn(prompt, completion, late_system) is None


TOOLS = [
    {
        "name": "f",
        "description": "d",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "depth": {"type": "integer"},
                "hidden": {"type": "boolean"},
                "ratio": {"type": "number"},
            },
        },
    }
]


@pytest.mark.parametrize(
    ("body", "arguments", "status"),
    [
        ("<parameter=hidden>True</parameter>\n", {"hidden": True}, Status.OK),
        (
            "<parameter=path>\n  /etc  \n</parameter>\n",
            {"path": "  /etc  "},
            Status.OK,
        ),
        # A parameter without its end stops where the next one starts.
        (
            "<parameter=path>/\n<parameter=depth>2</parameter>\n",
            {"path": "/", "depth": 2},
            Status.OK,
        ),
        ("<parameter=ratio>1e999</parameter>", {"ratio": "1e999"}, Status.INVALID_JSON),
        ("<parameter=ratio>NaN</parameter>", {"ratio": "NaN"}, Status.INVALID_JSON),
        ("<parameter=path>NaN</parameter>", {"path": "NaN"}, Status.OK),
    ],
)
def test_parameters(body, arguments, status):
    text = f"<tool_call>\n<function=f>\n{body}</function>\n</tool_call>"
    [call] = parse_text(MODEL, text, TOOLS).tool_calls
    assert (call.name, call.arguments, call.status) == ("f", arguments, status)


@pytest.mark.parametrize(
    ("text", "name", "status"),
    [
        ("<tool_call>\n<function=f>\n<parameter=path>/</parameter>\n", "f", ...),
        ("<tool_call><function=></function></tool_call>", None, Status.MISSING_NAME),
        (
            "<tool_call><function=f\n<parameter=path>/</parameter></function></tool_call>",
            None,
            Status.MALFORMED_STRUCTURE,
        ),
    ],
)
def test_broken_calls(text, name, status):
    [call] = parse_text(MODEL, text, TOOLS).tool_calls
    status = Status.UNCLOSED_BLOCK if status is ... else status
    assert (call.name, call.status) == (name, status)


def test_a_call_needs_no_opening_tag():
    call = "<function=f>\n<parameter=depth>1</parameter>\n</function>"
    parsed = parse_text(MODEL, f"Calling now.\n{call}", TOOLS)
    assert parsed.content == "Calling now.\n"
    assert [(c.arguments, c.status) for c in parsed.tool_calls] == [
        ({"depth": 1}, Status.OK)
    ]


def test_calls_have_ids_like_those_of_vllm():
    call = "<tool_call>\n<function=f>\n</function>\n</tool_call>"
    first, second = parse_text(MODEL, f"{call}\n{call}", TOOLS).tool_calls
    assert first.id != second.id
    assert re.fullmatch("chatcmpl-tool-[0-9a-f]{16}", first.id)


def test_an_error_in_the_parser_leaves_the_text():
    text = "<tool_call>\n<function=f>\n</function>\n</tool_call>"
    with patch("renderers.parsing._parse_xml_tool_calls", side_effect=RuntimeError):
        parsed = parse_text(MODEL, text, TOOLS)
    assert (parsed.content, parsed.tool_calls) == (text, [])
