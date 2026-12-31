"""Amazon Ergo renderer tests: config validation, rendering, bridging, and parsing."""

from __future__ import annotations

import pytest
from pydantic import TypeAdapter, ValidationError

from renderers import (
    ErgoRenderer,
    ErgoRendererConfig,
    RendererConfig,
    build_training_sample,
    create_renderer,
)
from renderers.base import ToolCallParseStatus as Status

MODEL = "Amazon-FMR/Ergo-bf16"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Fetch forecast",
            "parameters": {
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Fetch local time",
            "parameters": {"type": "object"},
        },
    },
]


class _FakeErgoTokenizer:
    """Minimal byte-level tokenizer with Ergo's exact control token IDs for offline unit tests."""

    unk_token_id = 0
    eos_token_id = 248

    _SPECIALS = {
        "<unk>": 0,
        "<eos>": 1,
        "<bos>": 2,
        "<ctrl0>": 7,
        "<ctrl1>": 8,
        "<ctrl2>": 9,
        "<ctrl3>": 10,
        "<ctrl4>": 11,
        "<ctrl100>": 248,
    }
    _REV = {v: k for k, v in _SPECIALS.items()}

    def __init__(self, name_or_path: str = MODEL) -> None:
        self.name_or_path = name_or_path

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._SPECIALS.get(token, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [1000 + b for b in text.encode("utf-8")]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        buf = bytearray()
        for tid in ids:
            if tid in self._REV:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                if not skip_special_tokens:
                    out.append(self._REV[tid])
            else:
                buf.append(tid - 1000)
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)


def test_config_and_auto_resolution():
    cfg = TypeAdapter(RendererConfig).validate_python({"name": "ergo"})
    assert isinstance(cfg, ErgoRendererConfig)
    assert cfg.enable_thinking is True

    cfg_off = TypeAdapter(RendererConfig).validate_python(
        {"name": "ergo", "enable_thinking": False}
    )
    assert isinstance(cfg_off, ErgoRendererConfig)
    assert cfg_off.enable_thinking is False

    with pytest.raises(ValidationError):
        TypeAdapter(RendererConfig).validate_python(
            {"name": "ergo", "unknown_knob": True}
        )

    tok = _FakeErgoTokenizer("Amazon-FMR/Ergo-bf16")
    r = create_renderer(tok)
    assert isinstance(r, ErgoRenderer)
    assert r.is_prefix_stable is True
    assert r.effective_thinking_retention == "all"
    assert r.get_stop_token_ids() == [248, 1]


def test_render_tool_ordering_and_default_system():
    tok = _FakeErgoTokenizer()
    r = ErgoRenderer(tok)
    messages = [
        {"role": "user", "content": "Weather and time in NYC?"},
        {
            "role": "assistant",
            "reasoning_content": "Need both tools.",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'},
                },
                {"id": "c2", "function": {"name": "get_time", "arguments": {}}},
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "12:00"},
        {"role": "tool", "tool_call_id": "unmatched", "content": "extra"},
        {"role": "tool", "tool_call_id": "c1", "content": "72F"},
    ]

    assert r.render_order(messages) == [0, 1, 4, 2, 3]
    rendered = r.render(messages, tools=TOOLS, add_generation_prompt=True)
    text = tok.decode(rendered.token_ids, skip_special_tokens=False)

    assert text.startswith("System<ctrl0>You are Ergo, a model built by Amazon.")
    assert (
        '\nThe tool definition is:\n\n```json\n[{"type":"function","function":{"name":"get_weather"'
        in text
    )
    assert (
        '"parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}'
        in text
    )
    assert '"parameters":{"type":"object","properties":{}}' in text
    assert (
        "Assistant<ctrl0><ctrl1>Need both tools.<ctrl2>"
        '<ctrl3>{"name":"get_weather","arguments":{"city":"NYC"}}<ctrl4>'
        '<ctrl3>{"name":"get_time","arguments":{}}<ctrl4><ctrl100>'
    ) in text
    # Tool results sorted by call order: c1 (72F), c2 (12:00), then unmatched (extra).
    assert (
        "\nCodeExecutor<ctrl0>72F<ctrl100>"
        "\nCodeExecutor<ctrl0>12:00<ctrl100>"
        "\nCodeExecutor<ctrl0>extra<ctrl100>"
        "\nAssistant<ctrl0><ctrl1>"
    ) in text


def test_bridge_matches_full_render_and_training_sample_mask():
    tok = _FakeErgoTokenizer()
    r = ErgoRenderer(tok)
    turn1_msgs = [
        {"role": "system", "content": "Be concise.\n"},
        {"role": "user", "content": "Hi"},
    ]
    p1 = r.render_ids(turn1_msgs, tools=TOOLS, add_generation_prompt=True)
    comp1 = [
        *tok.encode("thinking"),
        9,  # <ctrl2>
        *tok.encode("calling"),
        10,  # <ctrl3>
        *tok.encode('{"name":"get_weather","arguments":{"city":"SF"}}'),
        11,  # <ctrl4>
        248,  # <ctrl100>
    ]

    parsed = r.parse_response(comp1, tools=TOOLS, prompt_ids=p1)
    assert parsed.reasoning_content == "thinking"
    assert parsed.content == "calling"
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].status == Status.OK
    assert parsed.tool_calls[0].name == "get_weather"
    assert parsed.tool_calls[0].arguments == {"city": "SF"}

    bridged = r.bridge_to_next_turn(
        p1,
        comp1,
        [{"role": "tool", "tool_call_id": "c1", "content": "65F"}],
        tools=TOOLS,
        previous_tool_call_ids=["c1"],
    )
    assert bridged is not None

    full_msgs = [
        *turn1_msgs,
        {
            "role": "assistant",
            "reasoning_content": "thinking",
            "content": "calling",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {"name": "get_weather", "arguments": '{"city":"SF"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "65F"},
    ]
    assert bridged.token_ids == r.render_ids(
        full_msgs, tools=TOOLS, add_generation_prompt=True
    )

    # Verify SFT training mask trains only sampled assistant tokens (excluding prefilled <ctrl1>).
    sample = build_training_sample(r, full_msgs[:3], tools=TOOLS)
    trained_ids = [tid for tid, m in zip(sample.token_ids, sample.loss_mask) if m]
    assert trained_ids == comp1


def test_parse_response_edge_cases():
    tok = _FakeErgoTokenizer()
    r = ErgoRenderer(tok)
    prompt = r.render_ids(
        [{"role": "user", "content": "Hi"}], add_generation_prompt=True
    )

    # Unclosed reasoning.
    open_r = r.parse_response(tok.encode("still thinking"), prompt_ids=prompt)
    assert open_r.reasoning_complete is False
    assert open_r.reasoning_content == "still thinking"
    assert open_r.content == ""

    # Stray <ctrl3> inside reasoning is dropped; literal "<ctrl3>" text in content is NOT a tool call.
    ids = [
        *tok.encode("r1"),
        10,  # stray <ctrl3> inside reasoning -> dropped
        *tok.encode("r2"),
        9,  # <ctrl2>
        *tok.encode("<ctrl3>not a call<ctrl4>"),
        248,
    ]
    parsed = r.parse_response(ids, prompt_ids=prompt)
    assert parsed.reasoning_content == "r1r2"
    assert parsed.content == "<ctrl3>not a call<ctrl4>"
    assert parsed.tool_calls == []

    # Parallel calls with one invalid JSON and one unclosed.
    bad_ids = [
        9,  # <ctrl2>
        10,
        *tok.encode("not-json"),
        11,
        10,
        *tok.encode('{"name":"f","arguments":{}'),
        248,
    ]
    bad = r.parse_response(bad_ids, prompt_ids=prompt)
    assert [tc.status for tc in bad.tool_calls] == [
        Status.INVALID_JSON,
        Status.UNCLOSED_BLOCK,
    ]

    # Disabled thinking prefills <ctrl2>, so completion starts directly in content.
    r_off = ErgoRenderer(tok, ErgoRendererConfig(enable_thinking=False))
    prompt_off = r_off.render_ids(
        [{"role": "user", "content": "Hi"}], add_generation_prompt=True
    )
    assert prompt_off[-2:] == [8, 9]
    parsed_off = r_off.parse_response(
        [*tok.encode("direct answer"), 248], prompt_ids=prompt_off
    )
    assert parsed_off.reasoning_content is None
    assert parsed_off.content == "direct answer"


def test_reopened_reasoning_and_bridge_decline_edge_cases():
    tok = _FakeErgoTokenizer()
    r = ErgoRenderer(tok)
    prompt = r.render_ids(
        [{"role": "user", "content": "Hi"}], add_generation_prompt=True
    )

    # Reopened unclosed reasoning keeps earlier content and completed tool calls.
    reopened = [
        *tok.encode("r1"),
        9,  # <ctrl2>
        *tok.encode("ans"),
        10,  # <ctrl3>
        *tok.encode('{"name":"get_weather","arguments":{"city":"LA"}}'),
        11,  # <ctrl4>
        8,  # <ctrl1> reopens reasoning without closing
        *tok.encode("r2"),
        248,  # <ctrl100>
    ]
    parsed = r.parse_response(reopened, tools=TOOLS, prompt_ids=prompt)
    assert parsed.reasoning_complete is False
    assert parsed.reasoning_content == "r1r2"
    assert parsed.content == "ans"
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].status == Status.OK
    assert parsed.tool_calls[0].arguments == {"city": "LA"}

    # Stop inside reopened reasoning is declined by bridge.
    assert (
        r.bridge_to_next_turn(prompt, reopened, [{"role": "user", "content": "Next"}])
        is None
    )

    # Empty completion, <eos>-terminated turn, and late system/developer messages decline.
    assert (
        r.bridge_to_next_turn(prompt, [], [{"role": "user", "content": "Next"}]) is None
    )
    eos_comp = [9, *tok.encode("done"), 1]  # ends in <eos>, not <ctrl100>
    assert (
        r.bridge_to_next_turn(prompt, eos_comp, [{"role": "user", "content": "Next"}])
        is None
    )
    ok_comp = [9, *tok.encode("done"), 248]
    assert (
        r.bridge_to_next_turn(
            prompt, ok_comp, [{"role": "system", "content": "New rules"}]
        )
        is None
    )
    assert (
        r.bridge_to_next_turn(
            prompt, ok_comp, [{"role": "developer", "content": "New rules"}]
        )
        is None
    )

    # Explicit id=None tool calls match tool_call_id=None in upstream order.
    msgs_null_id = [
        {"role": "user", "content": "Go"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": None, "function": {"name": "get_time", "arguments": {}}},
                {"id": "b", "function": {"name": "get_weather", "arguments": {}}},
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": "B"},
        {"role": "tool", "tool_call_id": None, "content": "N"},
    ]
    assert r.render_order(msgs_null_id) == [0, 1, 3, 2]
