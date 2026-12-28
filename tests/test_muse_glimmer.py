"""Muse Glimmer: one turn is several messages, each to a recipient of its own.

The model thinks in a message to ``self``, calls a tool in a message to the tool, and
answers in one to ``user``. The completions below are parsed like in vLLM.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from renderers import create_renderer
from renderers.base import ToolCallParseStatus as Status
from renderers.configs import MuseGlimmerRendererConfig
from tests.model_assets import load_test_tokenizer
from tests.reference import render_reference

pytestmark = pytest.mark.model

MODEL = "meta-models/Muse-Glimmer-30B"
IMAGE = {"type": "image", "image": "https://example.invalid/a.png"}
QUESTION = {"role": "user", "content": "Weather?"}


def _tool(name: str, **types: str) -> dict:
    properties = {key: {"type": kind} for key, kind in types.items()}
    parameters = {"type": "object", "properties": properties}
    return {"name": name, "description": "d", "parameters": parameters}


TOOLS = [
    _tool("get_weather", city="string", days="integer", units="array", code="string"),
    _tool("maps.route", to="string"),
]


def _call(call_id: str, name: str, **arguments) -> dict:
    function = {"name": name, "arguments": arguments}
    return {"id": call_id, "type": "function", "function": function}


def _invoke(name: str, *params: tuple[str, str]) -> str:
    body = "".join(
        f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in params
    )
    return f'<atem:function_calls>\n<atem:invoke name="{name}">\n{body}</atem:invoke>\n</atem:function_calls>'


@pytest.fixture(scope="module")
def tokenizer():
    return load_test_tokenizer(MODEL)


@pytest.fixture(scope="module")
def renderer(tokenizer):
    return create_renderer(tokenizer)


@pytest.fixture(scope="module")
def prompt(renderer):
    return renderer.render_ids([QUESTION], tools=TOOLS, add_generation_prompt=True)


@pytest.fixture(scope="module")
def ids(tokenizer):
    return lambda text: tokenizer.encode(text, add_special_tokens=False)


@pytest.mark.parametrize(
    "content",
    [
        "Be brief. Reasoning effort: low",
        "Be brief. REASONING EFFORT: high",
        ["Reasoning ", "effort: low. ", IMAGE],
        ["Reasoning ", IMAGE, "strength: low."],
    ],
)
def test_the_system_message_can_set_the_effort(tokenizer, renderer, content):
    if isinstance(content, list):
        content = [
            {"type": "text", "text": part} if isinstance(part, str) else part
            for part in content
        ]
    messages = [{"role": "system", "content": content}, QUESTION]
    assert renderer.render_ids(messages) == render_reference(tokenizer, messages)


def test_the_date_is_that_of_today(tokenizer):
    renderer = create_renderer(tokenizer, MuseGlimmerRendererConfig())
    text = tokenizer.decode(renderer.render_ids([QUESTION]))
    assert f"Current date: {datetime.now():%Y-%m-%d}." in text


def test_two_assistant_messages_are_one_turn(tokenizer, renderer):
    call = _call("a", "maps.route", to="home")
    messages = [
        QUESTION,
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "assistant", "content": "Routing."},
    ]
    rendered = renderer.render(messages, tools=TOOLS)
    assert rendered.token_ids == render_reference(tokenizer, messages, tools=TOOLS)
    # The model writes the start of the second one too.
    owners = zip(rendered.message_indices, rendered.sampled_mask)
    assert all(sampled for owner, sampled in owners if owner == 2)


_COMPLETIONS = {
    "reasoning-then-answer": (
        " to=self<|message|>Let me think.<|eom|><|start|>assistant to=user<|message|>The answer is 4.",
        ("Let me think.", "The answer is 4.", []),
    ),
    "answer-only": (" to=user<|message|>Hello there!", (None, "Hello there!", [])),
    "answer-final-newline": (" to=user<|message|>Hello\n", (None, "Hello", [])),
    "answer-final-two-newlines": (
        " to=user<|message|>Hello\n\n",
        (None, "Hello\n", []),
    ),
    "answer-final-space-newline": (" to=user<|message|>Hello \n", (None, "Hello ", [])),
    "closed-answer-keeps-newline": (
        " to=user<|message|>Hello\n<|eom|>",
        (None, "Hello\n", []),
    ),
    "tool-and-answer-keeps-newline": (
        " to=get_weather<|message|>"
        + _invoke("get_weather", ("city", "Paris"))
        + "<|eom|><|start|>assistant to=user<|message|>Hello\n",
        (None, "Hello\n", [("get_weather", {"city": "Paris"})]),
    ),
    "tool-call": (
        " to=self<|message|>Need weather.<|eom|><|start|>assistant to=get_weather<|message|>"
        + _invoke(
            "get_weather", ("city", "Paris"), ("days", "3"), ("units", '["C", "F"]')
        ),
        (
            "Need weather.",
            "",
            [("get_weather", {"city": "Paris", "days": 3, "units": ["C", "F"]})],
        ),
    ),
    "parallel-calls": (
        " to=self<|message|>Two calls.<|eom|><|start|>assistant to=get_weather<|message|>"
        + _invoke("get_weather", ("city", "Rome"))
        + "<|eom|><|start|>assistant to=maps.route<|message|>"
        + _invoke("maps.route", ("to", "home")),
        (
            "Two calls.",
            "",
            [("get_weather", {"city": "Rome"}), ("maps.route", {"to": "home"})],
        ),
    ),
    "call-echoed-in-reasoning-is-not-executed": (
        " to=self<|message|>I might write "
        + _invoke("get_weather", ("city", "X"))
        + " but no.<|eom|><|start|>assistant to=user<|message|>No call needed.",
        (
            "I might write " + _invoke("get_weather", ("city", "X")) + " but no.",
            "No call needed.",
            [],
        ),
    ),
    "header-without-eom": (
        # Observed vLLM case: the model opens a tool channel without ``<|eom|>``.
        " to=self<|message|>Calling now. to=get_weather<|message|>"
        + _invoke("get_weather", ("city", "Oslo")),
        ("Calling now. ", "", [("get_weather", {"city": "Oslo"})]),
    ),
    "string-schema-keeps-digits": (
        " to=get_weather<|message|>"
        + _invoke("get_weather", ("city", "Paris"), ("code", "007")),
        (None, "", [("get_weather", {"city": "Paris", "code": "007"})]),
    ),
    "several-reasoning-messages": (
        " to=self<|message|>First.<|eom|><|start|>assistant to=self<|message|>Second.<|eom|>"
        "<|start|>assistant to=user<|message|>Done.",
        ("First.\nSecond.", "Done.", []),
    ),
    "doubled-bare-name": (
        " to=get_weather<|message|>"
        + _invoke("get_weather.get_weather", ("city", "Paris")),
        (None, "", [("get_weather", {"city": "Paris"})]),
    ),
    "string-schema-does-not-override-scalar-decoding": (
        " to=get_weather<|message|>"
        + _invoke("get_weather", ("city", "123"), ("code", "false")),
        (None, "", [("get_weather", {"city": 123, "code": False})]),
    ),
}


@pytest.mark.parametrize("case", _COMPLETIONS)
@pytest.mark.parametrize("stopped", [False, True])
def test_completions(renderer, prompt, ids, case, stopped):
    text, (reasoning, content, calls) = _COMPLETIONS[case]
    completion = ids(text + "<|eot|>" * stopped)
    parsed = renderer.parse_response(completion, tools=TOOLS, prompt_ids=prompt)
    assert (parsed.reasoning_content, parsed.content) == (reasoning, content)
    assert [(c.name, c.arguments, c.status) for c in parsed.tool_calls] == [
        (name, arguments, Status.OK) for name, arguments in calls
    ]
    assert parsed.reasoning_complete is True
    assert renderer.parse_response(completion, tools=TOOLS) == parsed


@pytest.mark.parametrize(
    ("body", "status"),
    [
        (
            '<atem:function_calls>\n<atem:invoke name="f">\n<atem:p',
            Status.UNCLOSED_BLOCK,
        ),
        ("Paris please", Status.MALFORMED_STRUCTURE),
    ],
)
def test_broken_calls(renderer, ids, body, status):
    text = f" to=get_weather<|message|>{body}"
    parsed = renderer.parse_response(ids(text))
    assert [(c.name, c.status) for c in parsed.tool_calls] == [(None, status)]
    assert parsed.content == text


def test_reasoning_can_begin_in_the_prompt(renderer, prompt, ids):
    prompt = prompt + ids(" to=self<|message|>Already ")
    parsed = renderer.parse_response(ids("considering"), prompt_ids=prompt)
    assert (parsed.content, parsed.reasoning_content) == ("", "considering")
    assert parsed.reasoning_complete is False


@pytest.mark.parametrize("prefilled", [False, True])
@pytest.mark.parametrize("recipient", ["self", "user", "get_weather"])
def test_markers_that_are_ordinary_tokens_are_text(
    tokenizer, renderer, prompt, ids, recipient, prefilled
):
    markers = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"]
    text = "<|start|>assistant to=user<|message|>x <|eom|> <|eot|> and <|end_of_text|>."
    ordinary = [token for char in text for token in ids(char)]
    assert not set(ordinary) & set(tokenizer.convert_tokens_to_ids(markers))
    header, start, end = ids(f" to={recipient}<|message|>"), [], []
    if recipient == "self":
        end = ids("<|eom|><|start|>assistant to=user<|message|>Done.")
    elif recipient == "get_weather":
        before, after = _invoke("get_weather", ("city", "|")).split("|")
        start, end = ids(before), ids(after)
    if prefilled:
        prompt, header = prompt + header, []
    completion = [*header, *start, *ordinary, *end, *ids("<|eot|>")]
    parsed = renderer.parse_response(completion, tools=TOOLS, prompt_ids=prompt)
    calls = [(c.arguments, c.status) for c in parsed.tool_calls]
    if recipient == "get_weather":
        assert calls == [({"city": text}, Status.OK)]
    elif recipient == "self":
        assert (parsed.reasoning_content, parsed.content, calls) == (text, "Done.", [])
    else:
        assert (parsed.reasoning_content, parsed.content, calls) == (None, text, [])


def test_the_bridge_ends_a_message_that_was_cut_off(renderer, prompt, ids):
    """Reasoning needs an empty answer after it, an answer only its end."""
    new = {"role": "user", "content": "Go on."}
    thought = {"role": "assistant", "reasoning_content": "Half a", "content": ""}
    for text, message in (
        (" to=self<|message|>Half a", thought),
        (" to=user<|message|>Partly", {"role": "assistant", "content": "Partly"}),
    ):
        bridged = renderer.bridge_to_next_turn(prompt, ids(text), [new])
        assert bridged.token_ids == renderer.render_ids(
            [QUESTION, message, new], tools=TOOLS, add_generation_prompt=True
        )
    stopped = ids(" to=self<|message|>Half a<|eot|>")
    assert renderer.bridge_to_next_turn(prompt, stopped, [new]) is None


@pytest.mark.parametrize("role", ["system", "assistant"])
def test_the_bridge_only_takes_questions_and_results(renderer, prompt, ids, role):
    answer = ids(" to=user<|message|>Done<|eot|>")
    new = [{"role": role, "content": "x"}]
    assert renderer.bridge_to_next_turn(prompt, answer, new) is None
