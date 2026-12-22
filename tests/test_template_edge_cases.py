"""Conversations where a renderer once differed from the official template."""

import pytest
from openai_harmony import HarmonyEncodingName, load_harmony_encoding

from renderers import create_renderer
from renderers.base import ToolCallParseStatus as Status
from tests.model_assets import load_test_tokenizer
from tests.reference_rendering import render_reference

pytestmark = pytest.mark.model

USER = {"role": "user", "content": "Hi"}


def _assistant(content, **fields):
    return {"role": "assistant", "content": content, **fields}


def _call(arguments, name="f"):
    return {
        "id": "functions.f:0",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


INLINE_THINKING = {
    "one block": [USER, _assistant("<think>\nraw\n</think>\n\nans")],
    "two blocks": [USER, _assistant("<think>a</think>b<think>c</think>d"), USER],
    "only closed": [USER, _assistant("raw</think>ans"), USER, _assistant("z")],
}
TEXT_PARTS = [
    {"role": "user", "content": [{"type": "text", "text": t} for t in ("hi ", "there")]}
]
NEWLINE_RESULT = [
    USER,
    _assistant("", tool_calls=[_call({"a": "x"})]),
    {
        "role": "tool",
        "tool_call_id": "functions.f:0",
        "name": "f",
        "content": "\n\nres",
    },
]


@pytest.mark.parametrize(
    ("model", "messages"),
    [
        *(
            pytest.param(model, messages, id=f"{model.split('/')[1]}-{name}")
            for model in (
                "THUDM/GLM-4.5-Air",
                "zai-org/GLM-5",
                "zai-org/GLM-5.1",
                "zai-org/GLM-5.3",
                "poolside/Laguna-XS.2",
                "poolside/Laguna-M.1",
            )
            for name, messages in INLINE_THINKING.items()
        ),
        pytest.param(
            "zai-org/GLM-5.1",
            [USER, _assistant("4", reasoning_content="\n think \n\n")],
            id="GLM-5.1-reasoning-whitespace",
        ),
        pytest.param(
            "zai-org/GLM-5.1",
            [USER, _assistant("4", reasoning_content="")],
            id="GLM-5.1-empty-reasoning",
        ),
        pytest.param(
            "poolside/Laguna-M.1",
            [{"role": "system", "content": "\n  sys"}, USER],
            id="Laguna-M.1-system-newline",
        ),
        pytest.param("moonshotai/Kimi-K2.5", TEXT_PARTS, id="Kimi-K2.5-text-parts"),
        pytest.param("moonshotai/Kimi-K2.5", NEWLINE_RESULT, id="Kimi-K2.5-result"),
        pytest.param(
            "moonshotai/Kimi-K2-Instruct", NEWLINE_RESULT, id="Kimi-K2-result"
        ),
        pytest.param(
            "moonshotai/Kimi-K2-Instruct",
            [{"role": "user", "name": "bob", "content": "Hi"}],
            id="Kimi-K2-user-name",
        ),
        pytest.param(
            "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
            [{"role": "developer", "content": "dev"}, USER],
            id="Nemotron-developer",
        ),
        pytest.param(
            "thinkingmachines/Inkling",
            [USER, _assistant("", tool_calls=[_call(None)])],
            id="Inkling-no-arguments",
        ),
    ],
)
def test_matches_the_reference(model, messages):
    tokenizer = load_test_tokenizer(model)
    expected = render_reference(tokenizer, messages)
    assert create_renderer(tokenizer).render_ids(messages) == expected


def test_glm51_earlier_turn_with_some_reasoning():
    """A message without any counts as empty reasoning if another one has some."""
    tokenizer = load_test_tokenizer("zai-org/GLM-5.1")
    turn = [USER, _assistant("a"), _assistant("b", reasoning_content="r")]
    messages = [USER, _assistant("c"), *turn, USER]
    expected = render_reference(tokenizer, messages, clear_thinking=False)
    renderer = create_renderer(
        tokenizer, chat_template_kwargs={"clear_thinking": False}
    )
    assert renderer.render_ids(messages) == expected


@pytest.mark.parametrize("arguments", ["[1]", "not json", "null", None])
def test_glm53_renders_a_call_whose_arguments_are_not_an_object(arguments):
    tokenizer = load_test_tokenizer("zai-org/GLM-5.3")
    messages = [USER, _assistant("", tool_calls=[_call(arguments)])]
    text = tokenizer.decode(create_renderer(tokenizer).render_ids(messages))
    assert "<tool_call>f</tool_call>" in text


def test_gpt_oss_tool_call_headers():
    """The header names the JSON type, and text beside a call is commentary."""
    tokenizer = load_test_tokenizer("openai/gpt-oss-20b")
    messages = [USER, _assistant("Let me look.", tool_calls=[_call({"a": "x"})])]
    ids = create_renderer(tokenizer).render_ids(messages)
    text = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS).decode(ids)
    assert text.endswith(
        "<|start|>assistant<|channel|>commentary<|message|>Let me look.<|end|>"
        "<|start|>assistant to=functions.f<|channel|>commentary json"
        '<|message|>{"a": "x"}<|call|>'
    )


def test_kimi_call_without_arguments_does_not_take_those_of_the_next():
    tokenizer = load_test_tokenizer("moonshotai/Kimi-K2-Instruct")
    good = (
        "<|tool_call_begin|>functions.g:1<|tool_call_argument_begin|>"
        '{"a": 1}<|tool_call_end|>'
    )
    text = (
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0<|tool_call_end|>"
        f"{good}<|tool_calls_section_end|>"
    )
    parsed = create_renderer(tokenizer).parse_response(
        tokenizer.encode(text, allowed_special="all"), prompt_ids=[]
    )
    assert [(c.name, c.arguments, c.status) for c in parsed.tool_calls] == [
        (None, None, Status.MALFORMED_STRUCTURE),
        ("g", {"a": 1}, Status.OK),
    ]


def test_qwen4_call_without_a_name():
    tokenizer = load_test_tokenizer("Qwen/Qwen4-35B-A3B")
    text = (
        "</think>\n\n<tool_call>\n<function=>\n<parameter=a>\nx\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    parsed = create_renderer(tokenizer).parse_response(
        tokenizer.encode(text, add_special_tokens=False), prompt_ids=[]
    )
    assert [(c.name, c.status) for c in parsed.tool_calls] == [
        (None, Status.MISSING_NAME)
    ]


def test_qwen35_bridge_refuses_what_render_refuses():
    tokenizer = load_test_tokenizer("Qwen/Qwen3.5-9B")
    renderer = create_renderer(tokenizer)
    prompt = renderer.render_ids([USER], add_generation_prompt=True)
    completion = tokenizer.encode("a</think>\n\nb<|im_end|>", add_special_tokens=False)
    late_system = [{"role": "system", "content": "x"}, USER]
    assert renderer.bridge_to_next_turn(prompt, completion, late_system) is None
