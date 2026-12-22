"""Kimi K2: broken tool calls."""

import pytest

from renderers.base import ToolCallParseStatus as Status
from tests.model_assets import parse_text

pytestmark = pytest.mark.model


def test_a_call_without_arguments_does_not_take_those_of_the_next():
    good = (
        "<|tool_call_begin|>functions.g:1<|tool_call_argument_begin|>"
        '{"a": 1}<|tool_call_end|>'
    )
    text = (
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0<|tool_call_end|>"
        f"{good}<|tool_calls_section_end|>"
    )
    parsed = parse_text("moonshotai/Kimi-K2-Instruct", text)
    assert [(c.name, c.arguments, c.status) for c in parsed.tool_calls] == [
        (None, None, Status.MALFORMED_STRUCTURE),
        ("g", {"a": 1}, Status.OK),
    ]
