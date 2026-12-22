"""A turn that stops inside its reasoning must not vanish from the rollout.

Qwen3.6 (and Nemotron 3, INTELLECT-3) open the reasoning region in the
generation prompt, so a model that samples a turn-close stop token before
``</think>``, legal and common for a policy that has not learned the marker
yet, leaves an assistant turn whose reasoning is still open. The bridge
declines that turn, and the documented fallback (a full re-render of the
conversation) does not reproduce it: the sampled reasoning disappears and the
later turns are no longer an extension of what was sampled.
"""

import pytest

from renderers import create_renderer
from tests.model_assets import load_test_tokenizer

pytestmark = pytest.mark.model

PRIOR = [{"role": "user", "content": "What is 2+2?"}]
NEW = [{"role": "user", "content": "And 3+3?"}]
SAMPLED_TEXT = "2+2 is 4."


@pytest.mark.parametrize(
    "model",
    ["Qwen/Qwen3.6-35B-A3B", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"],
)
def test_open_reasoning_stop_keeps_the_sampled_turn(model):
    tokenizer = load_test_tokenizer(model)
    renderer = create_renderer(tokenizer)

    prompt = renderer.render_ids(PRIOR, add_generation_prompt=True)
    completion = [
        *tokenizer.encode(SAMPLED_TEXT, add_special_tokens=False),
        renderer.get_stop_token_ids()[0],
    ]

    bridged = renderer.bridge_to_next_turn(list(prompt), completion, NEW)
    if bridged is not None:
        verbatim = bridged.token_ids[: len(prompt) + len(completion)]
        assert verbatim == prompt + completion
        return

    parsed = renderer.parse_response(completion, prompt_ids=prompt)
    assistant = {"role": "assistant", "content": parsed.content}
    if parsed.reasoning_content is not None:
        assistant["reasoning_content"] = parsed.reasoning_content
    rerendered = renderer.render_ids(
        PRIOR + [assistant, *NEW], add_generation_prompt=True
    )
    sampled = tokenizer.decode(prompt + completion, skip_special_tokens=False)
    kept = tokenizer.decode(rerendered, skip_special_tokens=False)

    assert SAMPLED_TEXT in kept, (
        "the bridge declined the turn and the fallback re-render dropped the "
        f"sampled reasoning; sampled={sampled!r} re-rendered={kept!r}"
    )


@pytest.mark.parametrize(
    "model",
    ["Qwen/Qwen3.6-35B-A3B", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"],
)
def test_open_reasoning_stop_bridges_under_template_retention(model):
    """``thinking_retention="template"`` is documented as always re-rendering.

    A re-render drops the reasoning a stop token closed while it was still
    open, so that policy cannot apply to this turn: the sampled tokens are the
    turn and stay verbatim (issue #190).
    """
    tokenizer = load_test_tokenizer(model)
    base = create_renderer(tokenizer)
    renderer = create_renderer(
        tokenizer,
        base.config.model_copy(update={"thinking_retention": "template"}),
    )
    assert renderer.effective_thinking_retention == "template"

    prompt = renderer.render_ids(PRIOR, add_generation_prompt=True)
    completion = [
        *tokenizer.encode(SAMPLED_TEXT, add_special_tokens=False),
        renderer.get_stop_token_ids()[0],
    ]

    bridged = renderer.bridge_to_next_turn(list(prompt), completion, NEW)
    assert bridged is not None
    prefix = prompt + completion
    assert bridged.token_ids[: len(prefix)] == prefix
    assert len(bridged.token_ids) > len(prefix)
