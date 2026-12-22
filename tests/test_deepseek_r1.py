"""DeepSeek-R1 renderer: the reasoning variant of the DeepSeek format.

General byte parity lives in ``test_parity.py``. These tests pin the behaviors
that distinguish R1 from V3: the ``<think>`` generation prompt and the
stripping of ``</think>`` from historical assistant turns.
"""

from functools import lru_cache

import pytest

from renderers import (
    DeepSeekR10528Renderer,
    DeepSeekR1Renderer,
    DeepSeekR1RendererConfig,
    DeepSeekV3Renderer,
    create_renderer,
)
from tests.model_assets import load_test_tokenizer as load_tokenizer

pytestmark = pytest.mark.model


@lru_cache
def _r1():
    tok = load_tokenizer("deepseek-ai/DeepSeek-R1")
    return tok, create_renderer(tok)


@lru_cache
def _v3():
    tok = load_tokenizer("deepseek-ai/DeepSeek-V3")
    return tok, create_renderer(tok)


def test_auto_detection_picks_the_right_renderer():
    _, r1 = _r1()
    _, v3 = _v3()
    assert isinstance(r1, DeepSeekR1Renderer)
    assert isinstance(v3, DeepSeekV3Renderer)


def test_generation_prompt_differs():
    """R1 prefills ``<think>`` to trigger reasoning; V3 does not."""
    msgs = [{"role": "user", "content": "hi"}]
    tr1, r1 = _r1()
    tv3, v3 = _v3()

    r1_text = tr1.decode(r1.render_ids(msgs, add_generation_prompt=True))
    v3_text = tv3.decode(v3.render_ids(msgs, add_generation_prompt=True))

    # R1 prefills <think> to trigger reasoning; V3 emits a bare assistant
    # turn. (Exact byte parity vs apply_chat_template is the gen_prompt case
    # in the parity matrix above; here we just pin the V3/R1 distinction —
    # decode trims the trailing "\n" so we don't match on it.)
    assert "<think>" in r1_text and r1_text.rstrip().endswith("<think>")
    assert "<think>" not in v3_text


def test_r1_continues_directly_after_tool_output():
    tok, r1 = _r1()
    messages = [
        {"role": "user", "content": "Weather in Tokyo?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Tokyo"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny."},
    ]

    def reference(history, *, generation=False):
        return list(
            tok.apply_chat_template(
                history, add_generation_prompt=generation, return_dict=False
            )
        )

    expected = reference(messages, generation=True)
    assert r1.render_ids(messages, add_generation_prompt=True) == expected

    # R1 drops reasoning from history. Keep the live reasoning in the sampled
    # prefix and compare the bridge extension with the template's tool suffix.
    prompt = reference(messages[:1], generation=True)
    history = reference(messages[:2])
    call_start = history.index(tok.convert_tokens_to_ids("<｜tool▁calls▁begin｜>"))
    completion = tok.encode("Check the weather.</think>", add_special_tokens=False)
    completion += history[call_start:]
    renderer = create_renderer(
        tok, DeepSeekR1RendererConfig(thinking_retention="tool_cycle")
    )
    bridge = renderer.bridge_to_next_turn(prompt, completion, messages[2:])
    assert bridge is not None
    assert bridge.token_ids == prompt + completion + expected[len(history) :]


def test_r1_strips_reasoning_from_history():
    """A historical assistant turn carrying an inline ``<think>…</think>``
    trace renders only the post-``</think>`` answer, byte-identical to the R1
    chat template's ``content.split('</think>')[-1]``.
    """
    tok, r1 = _r1()
    msgs = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "<think>private reasoning</think>The answer."},
        {"role": "user", "content": "q2"},
    ]
    got = r1.render_ids(msgs)
    expected = list(tok.apply_chat_template(msgs, tokenize=True, return_dict=False))

    assert got == expected
    # Reasoning must not survive into the rendered history.
    assert "private reasoning" not in tok.decode(got)


def test_v3_emits_content_verbatim_ignoring_reasoning():
    """V3 (non-reasoning) ignores ``reasoning_content`` — matching its
    template, which only reads ``content``."""
    tok, v3 = _v3()
    msgs = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "reasoning_content": "should be ignored", "content": "4"},
    ]
    got = v3.render_ids(msgs)
    expected = list(tok.apply_chat_template(msgs, tokenize=True, return_dict=False))

    assert got == expected
    assert "should be ignored" not in tok.decode(got)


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


def test_v3_closes_every_tool_round():
    """V3's own template leaves tool calls unclosed. Write them as R1-0528 does."""
    tok, v3 = _v3()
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


@pytest.mark.parametrize("name", ["DeepSeek-V3", "DeepSeek-R1", "DeepSeek-R1-0528"])
def test_late_system_message_moves_to_the_front(name):
    tok = load_tokenizer(f"deepseek-ai/{name}")
    renderer = create_renderer(tok)
    user, late = {"role": "user", "content": "q"}, {"role": "system", "content": "s"}
    answer = {"role": "assistant", "content": "a"}
    messages = [user, late, answer, user]
    rendered = renderer.render(messages, add_generation_prompt=True)
    assert rendered.token_ids == tok.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=False
    )
    assert renderer.render_order(messages) == [1, 0, 2, 3]
    assert rendered.message_indices[1] == 1

    # It changes the start of the prompt, so a bridge cannot append it.
    prompt = renderer.render_ids([user], add_generation_prompt=True)
    completion = tok.encode("a<｜end▁of▁sentence｜>", add_special_tokens=False)
    assert renderer.bridge_to_next_turn(prompt, completion, [late]) is None


@pytest.mark.parametrize("name", ["DeepSeek-V3", "DeepSeek-R1", "DeepSeek-R1-0528"])
def test_every_system_message_owns_its_tokens(name):
    tok = load_tokenizer(f"deepseek-ai/{name}")
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "q"},
        {"role": "system", "content": "Be kind."},
    ]
    rendered = create_renderer(tok).render(messages)
    assert rendered.token_ids == tok.apply_chat_template(messages, return_dict=False)
    for i in (0, 2):
        body = [
            token
            for token, owner, is_content in zip(
                rendered.token_ids, rendered.message_indices, rendered.is_content
            )
            if owner == i and is_content
        ]
        assert tok.decode(body).strip() == messages[i]["content"]


def test_r1_0528_does_not_prefill_reasoning():
    tok = load_tokenizer("deepseek-ai/DeepSeek-R1-0528")
    renderer = create_renderer(tok)
    assert isinstance(renderer, DeepSeekR10528Renderer)
    user = {"role": "user", "content": "q"}
    prompt = renderer.render([user], add_generation_prompt=True)
    assert tok.decode(prompt.token_ids).endswith("q<｜Assistant｜>")

    # The marker opens the assistant turn: it belongs to it and is not sampled.
    rendered = renderer.render([user, {"role": "assistant", "content": "a"}])
    marker = len(prompt.token_ids) - 1
    assert rendered.message_indices[marker] == 1
    assert not rendered.sampled_mask[marker]


def teardown_module():
    """Release model resources when this module finishes, not at process exit."""
    _r1.cache_clear()
    _v3.cache_clear()
