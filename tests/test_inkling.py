"""Inkling: what it refuses. See also ``test_inkling_reference.py``."""

import pytest

from renderers import create_renderer
from renderers.configs import InklingRendererConfig
from tests.model_assets import load_test_tokenizer

pytestmark = pytest.mark.model

USER = {"role": "user", "content": "Hi"}


@pytest.fixture(scope="module")
def renderer():
    return create_renderer(load_test_tokenizer("thinkingmachines/Inkling"))


@pytest.mark.parametrize("arguments", ["not JSON", "[]", ["not", "an", "object"]])
def test_arguments_must_be_an_object(renderer, arguments):
    """As in Thinking Machines' renderer."""
    call = {"function": {"name": "f", "arguments": arguments}}
    answer = {"role": "assistant", "content": "", "tool_calls": [call]}
    with pytest.raises(ValueError, match="arguments must be a JSON object"):
        renderer.render_ids([USER, answer])


def test_unknown_parts(renderer):
    content = [{"type": "file", "file": "notes.txt"}]
    with pytest.raises(ValueError, match="Unsupported Inkling content part type"):
        renderer.render_ids([{"role": "user", "content": content}])


@pytest.mark.parametrize("named", [True, False])
def test_the_bridge_needs_the_name_of_a_result(renderer, named):
    prompt = renderer.render_ids([USER], add_generation_prompt=True)
    result = {"role": "tool", "tool_call_id": "0", "content": "sunny"}
    if named:
        result["name"] = "f"
    bridged = renderer.bridge_to_next_turn(prompt, [renderer._end_sampling], [result])
    assert (bridged is not None) == named


@pytest.mark.parametrize("effort", ["no_think", "bogus", 1.5, -0.1])
def test_efforts_that_do_not_exist(effort):
    with pytest.raises(ValueError):
        InklingRendererConfig(reasoning_effort=effort)
