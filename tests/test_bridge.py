"""Cross-renderer bridge contract tests.

Verifies for every hand-coded renderer that ``bridge_to_next_turn``:

  1. Extends ``prev_prompt_ids + prev_completion_ids`` verbatim.
  2. Refuses assistant-role messages in ``new_messages``.
  3. Synthesises the canonical turn close on truncation.
  4. On clean stop, the extension is compatible with a fresh render:
     decoding the extension should contain the new-message content and a
     generation-prompt-looking tail.

"""

from __future__ import annotations

from functools import lru_cache

import pytest
from parity import models_for

from renderers import create_renderer
from renderers.base import MODEL_RENDERER_MAP
from tests.model_assets import load_test_tokenizer

_BRIDGE_MODELS = [(case.model, case.renderer) for case in models_for("bridge")]


@lru_cache(maxsize=None)
def _load(model_name: str, renderer_name: str):
    from renderers import create_renderer
    from renderers.configs import config_from_name
    from tests.model_assets import load_test_tokenizer as load_tokenizer

    tok = load_tokenizer(model_name)
    return tok, create_renderer(tok, config_from_name(renderer_name))


def pytest_generate_tests(metafunc):
    if "br_model" in metafunc.fixturenames:
        metafunc.parametrize(
            "br_model,br_renderer_name",
            [
                pytest.param(model, renderer, marks=pytest.mark.model)
                for model, renderer in _BRIDGE_MODELS
            ],
            ids=[m for m, _ in _BRIDGE_MODELS],
        )


@pytest.fixture
def br_tokenizer(br_model, br_renderer_name):
    return _load(br_model, br_renderer_name)[0]


@pytest.fixture
def br_renderer(br_model, br_renderer_name):
    return _load(br_model, br_renderer_name)[1]


@pytest.fixture
def br_renderer_all(br_model, br_renderer_name):
    """Renderer forced to ``thinking_retention="all"``.

    The verbatim-extension mechanic tests below cross a user-query
    boundary. For thinking models the template drops a past block's
    thinking there, so the faithful bridge declines (covered by
    ``test_bridge_declines_across_user_query_when_template_drops_thinking``).
    ``"all"`` keeps thinking on every path, isolating the pure extension
    mechanic from the retention policy across all renderers.
    """
    from renderers import create_renderer

    tok, base = _load(br_model, br_renderer_name)
    cfg = base.config.model_copy(update={"thinking_retention": "all"})
    return create_renderer(tok, cfg)


def _simulate_prior_turn(renderer, assistant=None):
    """Build a (prev_prompt, prev_completion) pair that a real rollout
    would produce for a one-turn prior with a clean stop.

    Strategy: render ``[system, user]`` with gen_prompt=True to get
    prev_prompt, then render ``[system, user, assistant]`` without
    gen_prompt, and take the diff as prev_completion. We then trim
    prev_completion to the last close token so it matches what vLLM
    actually hands back (vLLM stops at the close token and excludes the
    trailing template scaffolding). Pass ``assistant`` to override the
    default no-thinking turn (e.g. one carrying ``reasoning_content``).
    """
    prior = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hi."},
    ]
    if assistant is None:
        assistant = [{"role": "assistant", "content": "Hello!"}]

    prev_prompt = renderer.render_ids(prior, add_generation_prompt=True)
    full_with_assistant = renderer.render_ids(
        prior + assistant, add_generation_prompt=False
    )
    # Some templates render a content-only historical turn without the live
    # prompt's reasoning prefill (Harmony also changes analysis to final).
    # Slice only at an actual shared boundary; cutting by length alone silently
    # removes content or a reasoning closer and manufactures a malformed turn.
    if full_with_assistant[: len(prev_prompt)] != prev_prompt:
        prev_prompt = renderer.render_ids(prior, add_generation_prompt=False)
        assert full_with_assistant[: len(prev_prompt)] == prev_prompt
    prev_completion = list(full_with_assistant[len(prev_prompt) :])

    # Trim past any trailing scaffolding the template emits AFTER the
    # close (e.g. chatml's trailing ``\n``). vLLM only returns tokens up
    # to and including the close itself.
    stop_ids = set(renderer.get_stop_token_ids())
    last_close = -1
    for i in range(len(prev_completion) - 1, -1, -1):
        if prev_completion[i] in stop_ids:
            last_close = i
            break
    if last_close >= 0:
        prev_completion = prev_completion[: last_close + 1]

    return prev_prompt, prev_completion


def test_bridge_extends_prev_verbatim_on_clean_stop(br_renderer_all, br_model):
    prev_prompt, prev_completion = _simulate_prior_turn(br_renderer_all)
    new_messages = [{"role": "user", "content": "What's 2+2?"}]

    bridged = br_renderer_all.bridge_to_next_turn(
        prev_prompt, prev_completion, new_messages
    )
    assert bridged is not None, f"{br_model}: bridge returned None on clean stop"
    bridged_ids = bridged.token_ids

    prev = prev_prompt + prev_completion
    assert bridged_ids[: len(prev)] == prev, (
        f"{br_model}: bridged does NOT extend prev_prompt + prev_completion"
    )
    assert len(bridged_ids) > len(prev), (
        f"{br_model}: bridge did not emit any extension tokens"
    )


def test_bridge_rejects_assistant_in_extension(br_renderer):
    prev_prompt, prev_completion = _simulate_prior_turn(br_renderer)
    assert (
        br_renderer.bridge_to_next_turn(
            prev_prompt,
            prev_completion,
            [{"role": "assistant", "content": "forbidden"}],
        )
        is None
    )


def test_bridge_rejects_empty_prev_or_new(br_renderer):
    _, prev_completion = _simulate_prior_turn(br_renderer)
    assert (
        br_renderer.bridge_to_next_turn(
            [], prev_completion, [{"role": "user", "content": "x"}]
        )
        is None
    )
    prev_prompt, _ = _simulate_prior_turn(br_renderer)
    assert br_renderer.bridge_to_next_turn(prev_prompt, prev_completion, []) is None


def test_bridge_synthesises_close_on_truncation(br_renderer_all, br_model):
    prev_prompt, prev_completion = _simulate_prior_turn(br_renderer_all)
    # Drop the final close token to simulate a max_tokens truncation.
    prev_completion_trunc = prev_completion[:-1] if prev_completion else prev_completion
    if len(prev_completion_trunc) == 0:
        pytest.skip(
            f"{br_model}: simulated prior had no completion tokens — can't truncate"
        )

    bridged = br_renderer_all.bridge_to_next_turn(
        prev_prompt,
        prev_completion_trunc,
        [{"role": "user", "content": "What's 2+2?"}],
    )
    if MODEL_RENDERER_MAP.get(br_model) == "inkling-2":
        # Thinking Machines' own renderer declines a truncated turn too.
        assert bridged is None
        return
    assert bridged is not None, (
        f"{br_model}: bridge returned None on truncation; expected synth-close"
    )
    bridged_ids = bridged.token_ids
    prev_trunc = prev_prompt + prev_completion_trunc
    assert bridged_ids[: len(prev_trunc)] == prev_trunc, (
        f"{br_model}: truncated-prior bridge did not keep prev tokens verbatim"
    )
    assert len(bridged_ids) > len(prev_trunc), (
        f"{br_model}: synth-close produced no extra tokens"
    )


def test_bridge_extension_includes_new_message_text(
    br_renderer_all, br_tokenizer, br_model
):
    prev_prompt, prev_completion = _simulate_prior_turn(br_renderer_all)
    new_messages = [{"role": "user", "content": "HELLO_SENTINEL_XYZ"}]

    bridged = br_renderer_all.bridge_to_next_turn(
        prev_prompt, prev_completion, new_messages
    )
    assert bridged is not None
    ext = bridged.token_ids[len(prev_prompt) + len(prev_completion) :]
    decoded = br_tokenizer.decode(ext, skip_special_tokens=False)
    assert "HELLO_SENTINEL_XYZ" in decoded, (
        f"{br_model}: new-message content missing from extension; got {decoded!r}"
    )


def test_qwen3_renders_openai_text_content_parts(br_renderer, br_tokenizer, br_model):
    """Text content lists must not become an empty user turn."""
    if br_model not in {"Qwen/Qwen3-8B", "Qwen/Qwen3-4B"}:
        pytest.skip(f"{br_model}: not a Qwen3 text renderer")

    text = "CONTENT_LIST_SENTINEL_XYZ"
    string_ids = br_renderer.render_ids(
        [{"role": "user", "content": text}], add_generation_prompt=True
    )
    list_ids = br_renderer.render_ids(
        [{"role": "user", "content": [{"type": "text", "text": text}]}],
        add_generation_prompt=True,
    )

    assert list_ids == string_ids
    assert text in br_tokenizer.decode(list_ids, skip_special_tokens=False)


@pytest.mark.model
def test_bridge_declines_across_user_query_when_template_drops_thinking():
    """Qwen3's template drops a past block's thinking once a new user turn
    arrives. The resolved ``tool_cycle`` bridge policy therefore treats a
    new user query as a hard re-render boundary, independent of whether the
    prior token stream happens to contain sampled thinking:

      - new user query + retention="tool_cycle" -> decline,
        and the fallback re-render equals ``apply_chat_template``.
      - thinking_retention="all" keeps thinking on every path -> extend.
      - a tool response (in-flight cycle, no new query) keeps thinking in
        the template too -> extend.
      - no prior thinking + new user query -> decline; no marker lookback.
    """
    from renderers import create_renderer
    from renderers.configs import Qwen3RendererConfig
    from tests.model_assets import load_test_tokenizer as load_tokenizer

    tok = load_tokenizer("Qwen/Qwen3-8B")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")

    u1 = {"role": "user", "content": "What is 2+2?"}
    u2 = {"role": "user", "content": "Multiply that by 3."}
    tool = {"role": "tool", "content": "ok"}
    think = "<think>\n2 plus 2 is 4.\n</think>\n\n4"

    def prior(r, asst_text):
        p = r.render_ids([u1], add_generation_prompt=True)
        completion = tok.encode(asst_text, add_special_tokens=False) + [im_end]
        return p, completion

    # new user query + prior thinking + default retention -> decline
    r = create_renderer(tok, Qwen3RendererConfig())
    p, comp = prior(r, think)
    assert r.bridge_to_next_turn(p, comp, [u2]) is None
    # ...and the caller's faithful re-render matches the chat template
    hist = [u1, {"role": "assistant", "content": think}, u2]
    rendered = tok.decode(r.render_ids(hist, add_generation_prompt=True))
    assert rendered == tok.apply_chat_template(
        hist, tokenize=False, add_generation_prompt=True
    )

    # thinking_retention="all" keeps thinking everywhere -> extend
    r_all = create_renderer(tok, Qwen3RendererConfig(thinking_retention="all"))
    p, comp = prior(r_all, think)
    assert r_all.bridge_to_next_turn(p, comp, [u2]) is not None

    # tool response continues the in-flight cycle (no new query) -> extend
    p, comp = prior(r, think)
    assert r.bridge_to_next_turn(p, comp, [tool]) is not None

    # tool_cycle is a user-query-boundary policy; it does not scan prior tokens.
    p, comp = prior(r, "4")
    assert r.bridge_to_next_turn(p, comp, [u2]) is None


# Renderers whose default/effective bridge policy declines at a new user-query
# boundary. The exact query-boundary predicate can still be renderer-specific
# (for example Qwen's folded ``<tool_response>`` user messages).
# Non-thinking models (llama, deepseek-v3) are out of scope for this check.
_GUARDED_THINKING_MODELS = {
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3.6-35B-A3B",
    "zai-org/GLM-5",
    "zai-org/GLM-5.1",
    "THUDM/GLM-4.5-Air",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    "MiniMaxAI/MiniMax-M2.5",
    "moonshotai/Kimi-K2.5",
    "openai/gpt-oss-20b",
    "tencent/Hy3",
}


def test_bridge_declines_across_user_turn_when_thinking_present(br_renderer, br_model):
    """Across every guarded thinking renderer: a prior turn carrying
    ``reasoning_content`` makes the bridge decline a new *user* query (the
    template would strip that thinking) but still extend a *tool* response
    (in-flight cycle keeps it). Non-guarded models are skipped."""
    if br_model not in _GUARDED_THINKING_MODELS:
        pytest.skip(f"{br_model}: no bridge thinking-guard")

    asst = [
        {
            "role": "assistant",
            "reasoning_content": "Let me think.",
            "content": "",
            "tool_calls": [{"function": {"name": "lookup", "arguments": {"q": "x"}}}],
        }
    ]
    prev_prompt, prev_completion = _simulate_prior_turn(br_renderer, asst)

    declined = br_renderer.bridge_to_next_turn(
        prev_prompt, prev_completion, [{"role": "user", "content": "next"}]
    )
    assert declined is None, f"{br_model}: expected faithful decline across a user turn"

    extended = br_renderer.bridge_to_next_turn(
        prev_prompt, prev_completion, [{"role": "tool", "content": "result"}]
    )
    assert extended is not None, f"{br_model}: should still bridge within a tool cycle"


@pytest.mark.model
def test_bridge_keeps_thinking_when_history_kwarg_disables_truncation():
    """GLM ``clear_thinking=False`` / Nemotron ``truncate_history_thinking=
    False`` keep all past thinking (the template doesn't strip it), so the
    bridge must NOT decline across a user turn — declining would re-render and
    re-tokenize model-sampled thinking bytes."""
    from renderers import create_renderer
    from renderers.configs import GLM5RendererConfig, Nemotron3RendererConfig
    from tests.model_assets import load_test_tokenizer as load_tokenizer

    asst = [
        {"role": "assistant", "reasoning_content": "Let me think.", "content": "Hi"}
    ]
    cases = [
        ("zai-org/GLM-5", GLM5RendererConfig(clear_thinking=False)),
        (
            "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
            Nemotron3RendererConfig(truncate_history_thinking=False),
        ),
    ]
    for model, cfg in cases:
        r = create_renderer(load_tokenizer(model), cfg)
        prev_prompt, prev_completion = _simulate_prior_turn(r, asst)
        bridged = r.bridge_to_next_turn(
            prev_prompt, prev_completion, [{"role": "user", "content": "next"}]
        )
        assert bridged is not None, (
            f"{model}: bridge must keep verbatim when the template keeps all thinking"
        )


def teardown_module():
    """Release model resources when this module finishes, not at process exit."""
    _load.cache_clear()


@pytest.mark.model
@pytest.mark.parametrize("cut_off", [False, True])
@pytest.mark.parametrize(
    "model",
    [
        "poolside/Laguna-XS.2",
        "poolside/Laguna-M.1",
        "THUDM/GLM-4.5-Air",
        "zai-org/GLM-5",
        "zai-org/GLM-5.3",
    ],
)
def test_bridge_matches_full_render(model, cut_off):
    """Also if the model was cut off before the token that ends its turn."""
    from renderers import create_renderer

    tokenizer, _ = _load(model, MODEL_RENDERER_MAP[model])
    # GLM-5.3 always thinks.
    kwargs = None if model == "zai-org/GLM-5.3" else {"enable_thinking": True}
    renderer = create_renderer(tokenizer, chat_template_kwargs=kwargs)
    call = {"name": "get_weather", "arguments": {"city": "Paris"}}
    messages = [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "reasoning_content": "I need the tool.",
            "content": "",
            "tool_calls": [{"id": "call_0", "type": "function", "function": call}],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "20 degrees"},
    ]
    prompt = renderer.render_ids(messages[:1], add_generation_prompt=True)
    turn = renderer.render(messages[:2])
    sampled = [i for i, is_sampled in enumerate(turn.sampled_mask) if is_sampled]
    completion = turn.token_ids[len(prompt) : sampled[-1] + 1]
    if cut_off and completion[-1] in renderer.get_stop_token_ids():
        completion = completion[:-1]

    bridged = renderer.bridge_to_next_turn(prompt, completion, messages[2:])
    assert bridged is not None
    assert bridged.token_ids == renderer.render_ids(
        messages, add_generation_prompt=True
    )


@pytest.mark.model
@pytest.mark.parametrize("effort", [{"low_effort": True}, {"medium_effort": True}])
def test_nemotron_bridges_tool_results_with_an_effort_hint(effort):
    """The hint is in the last user message, which a tool result does not change."""
    size = "Super-120B-A12B" if "low_effort" in effort else "Ultra-550B-A55B"
    tokenizer = load_test_tokenizer(f"nvidia/NVIDIA-Nemotron-3-{size}-BF16")
    renderer = create_renderer(tokenizer, chat_template_kwargs=effort)
    call = {"id": "a", "function": {"name": "f", "arguments": {}}}
    user = {"role": "user", "content": "Go."}
    message = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Hm.",
        "tool_calls": [call],
    }
    result = {"role": "tool", "tool_call_id": "a", "content": "Done."}
    prompt = renderer.render_ids([user], add_generation_prompt=True)
    turn = renderer.render([user, message])
    end = max(i for i, sampled in enumerate(turn.sampled_mask) if sampled) + 1
    completion = turn.token_ids[len(prompt) : end]

    bridged = renderer.bridge_to_next_turn(prompt, completion, [result])
    assert bridged is not None
    assert bridged.token_ids == renderer.render_ids(
        [user, message, result], add_generation_prompt=True
    )
    assert renderer.bridge_to_next_turn(prompt, completion, [result, user]) is None


@pytest.mark.model
def test_qwen3_vl_bridge_drops_a_later_system_message():
    """Like its template."""
    renderer = create_renderer(load_test_tokenizer("Qwen/Qwen3-VL-4B-Instruct"))
    prompt = renderer.render_ids(
        [{"role": "user", "content": "Hi"}], add_generation_prompt=True
    )
    system = {"role": "system", "content": "Be kind."}
    user = {"role": "user", "content": "Bye"}
    completion = renderer.get_stop_token_ids()[:1]
    with_system = renderer.bridge_to_next_turn(prompt, completion, [system, user])
    without = renderer.bridge_to_next_turn(prompt, completion, [user])
    assert with_system is not None and without is not None
    assert with_system.token_ids == without.token_ids


@pytest.mark.model
@pytest.mark.parametrize(
    "model",
    [
        "google/gemma-4-31B-it",
        "meta-models/Muse-Glimmer-30B",
        "openai/gpt-oss-20b",
        "thinkingmachines/Inkling",
        "thinkingmachines/Inkling-2-Mini",
    ],
)
def test_results_without_a_name_are_matched_by_the_id_of_the_call(model):
    """These templates write the name of the tool, which clients often leave out."""
    from renderers import create_renderer

    tokenizer, _ = _load(model, MODEL_RENDERER_MAP[model])
    renderer = create_renderer(tokenizer)
    question = {"role": "user", "content": "Weather in Paris, and news?"}
    calls = [
        {"id": i, "type": "function", "function": {"name": name, "arguments": {}}}
        for i, name in (("a", "weather"), ("b", "news"))
    ]
    answer = {"role": "assistant", "content": "", "tool_calls": calls}
    if "gpt-oss" in model:  # its prompt has begun the reasoning
        answer["reasoning_content"] = "Two calls."
    results = [
        {"role": "tool", "tool_call_id": "b", "content": "No news."},
        {"role": "tool", "tool_call_id": "a", "content": "20 degrees"},
    ]
    prompt = renderer.render_ids([question], add_generation_prompt=True)
    full = renderer.render(
        [question, answer, *results], add_generation_prompt=True
    ).token_ids
    sampled = renderer.render([question, answer, *results]).sampled_mask
    end = max(i for i, is_sampled in enumerate(sampled) if is_sampled) + 1
    completion = full[len(prompt) : end]

    def bridge(ids):
        return renderer.bridge_to_next_turn(
            prompt, completion, results, previous_tool_call_ids=ids
        )

    assert bridge(["a", "b"]).token_ids == full
    # Without the ids, or with those of other calls, nobody knows the tool.
    assert bridge(None) is None
    assert bridge(["a"]) is None
    assert bridge(["x", "y"]) is None
