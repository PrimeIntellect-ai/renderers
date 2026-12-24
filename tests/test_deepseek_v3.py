"""DeepSeek V3 and R1: tool calls."""

import pytest

from renderers import create_renderer
from renderers.base import ToolCallParseStatus as Status
from tests.model_assets import load_test_tokenizer, parse_text

pytestmark = pytest.mark.model


def _calls(*cities):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": f"call_{i}",
                "type": "function",
                "function": {"name": "f", "arguments": f'{{"city": "{city}"}}'},
            }
            for i, city in enumerate(cities)
        ],
    }


def test_the_renderer_closes_every_tool_round():
    """V3's own template leaves tool calls unclosed. Write them as R1-0528 does."""
    tok = load_test_tokenizer("deepseek-ai/DeepSeek-V3")
    v3 = create_renderer(tok)
    results = [{"role": "tool", "content": c} for c in "AB"]
    messages = [{"role": "user", "content": "q"}, _calls("Rome", "Oslo"), *results]
    messages += [_calls("Bern"), results[0]]

    def call(city):
        return (
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>f\n```json\n"
            f'{{"city": "{city}"}}\n```<｜tool▁call▁end｜>'
        )

    def result(text):
        return f"<｜tool▁output▁begin｜>{text}<｜tool▁output▁end｜>"

    assert tok.decode(v3.render_ids(messages, add_generation_prompt=True)) == (
        "<｜begin▁of▁sentence｜><｜User｜>q<｜Assistant｜>"
        f"<｜tool▁calls▁begin｜>{call('Rome')}\n{call('Oslo')}<｜tool▁calls▁end｜>"
        "<｜end▁of▁sentence｜>"
        f"<｜tool▁outputs▁begin｜>{result('A')}\n{result('B')}<｜tool▁outputs▁end｜>"
        f"<｜tool▁calls▁begin｜>{call('Bern')}<｜tool▁calls▁end｜><｜end▁of▁sentence｜>"
        f"<｜tool▁outputs▁begin｜>{result('A')}<｜tool▁outputs▁end｜>"
    )


@pytest.mark.parametrize(
    "model", ["deepseek-ai/DeepSeek-V3", "deepseek-ai/DeepSeek-R1"]
)
def test_text_after_the_calls_is_kept(model):
    call = (
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>f\n"
        '```json\n{{\n  "a": "{}"\n}}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
    )
    text = f"Before.{call.format('x')}{call.format('y')} After."
    parsed = parse_text(model, text)
    assert parsed.content == "Before. After."
    assert [(c.arguments, c.status) for c in parsed.tool_calls] == [
        ({"a": "x"}, Status.OK),
        ({"a": "y"}, Status.OK),
    ]
