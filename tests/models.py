"""The models that the renderers are tested with, and where they are unusual."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import product
from typing import Any

from renderers.base import MODEL_RENDERER_MAP
from renderers.configs import _config_class_for

EMPTY_THINKING = "<think>\n\n</think>\n\n"


@dataclass(frozen=True, eq=False)
class Model:
    name: str
    same_files: tuple[str, ...] = ()
    """Checkpoints with the same tokenizer and chat template."""
    reference_options: Mapping[str, Any] = field(default_factory=dict)
    """Given to the reference only, for defaults that change with the date."""

    kept_empty_thinking: str = ""
    """With thinking off, the renderer keeps this in earlier turns, where the
    template removes it. Without it, the tokens of a rollout would change later."""

    dropped_reasoning: str | None = None
    """The template drops the reasoning of some turns. This is what the model writes
    between the reasoning and the part that the template keeps."""

    calls_need_null_content: bool = False
    """The template only writes tool calls next to null content."""

    changed_later: Mapping[str, Any] | None = None
    """With these options the template writes a turn differently later on."""

    rerenders: bool = False
    """The renderer never bridges, as the template drops all reasoning later."""

    rerenders_questions: bool = False
    """It never bridges a new question, even if there is no reasoning to drop."""

    hints: tuple[str, ...] = ()
    """These options add a hint to the last question. The bridge can't move it."""

    guesses_cut_calls: bool = False
    """The bridge can't tell how a tool call without its stop token would have ended."""

    differs: tuple[str, ...] = ()
    """Conversations that the template can't render, or we render differently."""

    not_played: tuple[str, ...] = ()
    """Conversations that render like the template but don't come back the same."""

    not_bridged: tuple[str, ...] = ()
    """Conversations that the bridge declines although no reasoning is dropped."""

    chosen_renderer: str = ""
    """For a checkpoint that doesn't get its renderer by its name."""

    @property
    def renderer(self) -> str:
        return self.chosen_renderer or MODEL_RENDERER_MAP[self.name]

    @property
    def config_class(self):
        return _config_class_for(self.renderer)


OTHER_IDS = "results without names", "results in another order without names"
LATER_SYSTEM = "system message before an answer", "system message after an answer"

MODELS = (
    Model(
        "Qwen/Qwen3-8B",
        kept_empty_thinking=EMPTY_THINKING,
        same_files=(
            "Qwen/Qwen3-0.6B",
            "Qwen/Qwen3-4B",
            "Qwen/Qwen3-1.7B",
            "Qwen/Qwen3-14B",
            "Qwen/Qwen3-32B",
            "Qwen/Qwen3-30B-A3B",
            "Qwen/Qwen3-235B-A22B",
        ),
    ),
    Model(
        "Qwen/Qwen3-4B-Instruct-2507",
        same_files=(
            "Qwen/Qwen3-30B-A3B-Instruct-2507",
            "Qwen/Qwen3-235B-A22B-Instruct-2507",
            "Qwen/Qwen3-Next-80B-A3B-Instruct",
        ),
    ),
    # The template drops the reasoning if there is no question at all.
    Model(
        "Qwen/Qwen3-4B-Thinking-2507",
        same_files=(
            "Qwen/Qwen3-30B-A3B-Thinking-2507",
            "Qwen/Qwen3-235B-A22B-Thinking-2507",
            "Qwen/Qwen3-Next-80B-A3B-Thinking",
        ),
        not_played=("only a system message",),
    ),
    Model("PrimeIntellect/Qwen3-0.6B", same_files=("PrimeIntellect/Qwen3-1.7B",)),
    Model("PrimeIntellect/INTELLECT-3", same_files=("PrimeIntellect/INTELLECT-3-FP8",)),
    Model("PrimeIntellect/INTELLECT-3.1"),
    # The template refuses a conversation without a question. We render it, but
    # without the reasoning, as in any answer before the last question.
    Model(
        "Qwen/Qwen3.5-0.8B",
        kept_empty_thinking=EMPTY_THINKING,
        differs=("only a system message",),
        not_played=("only a system message",),
        same_files=("Qwen/Qwen3.5-2B",),
    ),
    Model(
        "Qwen/Qwen3.5-9B",
        kept_empty_thinking=EMPTY_THINKING,
        differs=("only a system message",),
        not_played=("only a system message",),
        same_files=(
            "Qwen/Qwen3.5-4B",
            "Qwen/Qwen3.5-35B-A3B",
            "Qwen/Qwen3.5-122B-A10B",
            "Qwen/Qwen3.5-397B-A17B",
        ),
    ),
    Model(
        "Qwen/Qwen3.6-35B-A3B",
        kept_empty_thinking=EMPTY_THINKING,
        differs=("only a system message",),
        not_played=("only a system message",),
    ),
    Model(
        "Qwen/Qwen3.8-27B",
        kept_empty_thinking=EMPTY_THINKING,
        same_files=("Qwen/Qwen3.8-Flash-Next",),
    ),
    Model("Qwen/Qwen4-35B-A3B", same_files=("Qwen/Qwen4-35B-A3B-FP8",)),
    # The template drops a developer message. We refuse it.
    Model(
        "Qwen/Qwen3-VL-4B-Instruct",
        differs=("developer message",),
        same_files=("Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen3-VL-30B-A3B-Instruct"),
    ),
    # The template writes the text after the tool results, and the end of the turn too
    # if the user speaks next.
    Model(
        "google/gemma-4-E2B-it",
        same_files=("google/gemma-4-E4B-it",),
        not_played=("text before a tool call",),
        not_bridged=("question after a tool result",),
    ),
    Model(
        "google/gemma-4-31B-it",
        kept_empty_thinking="<|channel>thought\n<channel|>",
        not_played=("text before a tool call",),
        not_bridged=("question after a tool result",),
        same_files=("google/gemma-4-26B-A4B-it",),
    ),
    Model("THUDM/GLM-4.5-Air", same_files=("zai-org/GLM-4.5-Air",)),
    Model("zai-org/GLM-4.7-Flash"),
    Model("zai-org/GLM-5", same_files=("zai-org/GLM-5-FP8",)),
    Model("zai-org/GLM-5.1"),
    Model("zai-org/GLM-5.3", same_files=("zai-org/GLM-5.3-BF16",)),
    Model("zai-org/GLM-5.3-Flash", same_files=("zai-org/GLM-5.3-Flash-BF16",)),
    Model("MiniMaxAI/MiniMax-M2"),
    Model("MiniMaxAI/MiniMax-M2.1"),
    Model("MiniMaxAI/MiniMax-M2.5"),
    # Kimi has the name of a tool in the id of a call.
    Model("moonshotai/Kimi-K2-Instruct", not_played=OTHER_IDS),
    # We read the tags as reasoning.
    Model(
        "moonshotai/Kimi-K2.5",
        dropped_reasoning="",
        differs=("thinking tags in the content", "thinking in the text"),
        not_played=OTHER_IDS,
    ),
    Model(
        "moonshotai/Kimi-K2.6",
        dropped_reasoning="",
        differs=("thinking tags in the content", "thinking in the text"),
        not_played=OTHER_IDS,
    ),
    # The template doesn't close a single call, and drops a call after text.
    # All system messages go first, so the bridge can't add one.
    Model(
        "deepseek-ai/DeepSeek-V3",
        same_files=("deepseek-ai/DeepSeek-V3-Base",),
        calls_need_null_content=True,
        not_bridged=LATER_SYSTEM,
        differs=(
            "tool call",
            "text before a tool call",
            "tool call with null content",
            "several steps",
            "arguments of every type",
            "strings that look like other types",
            "code as an argument",
            "no arguments",
            "results without names",
            "null reasoning",
            "tool result in parts",
            "question after a tool result",
            "empty tool result",
            "broken arguments",
            "reasoning in one step only",
        ),
    ),
    # The template drops the tokens that open the second round of calls, and
    # those that close the results if the user speaks next.
    Model(
        "deepseek-ai/DeepSeek-R1",
        dropped_reasoning="</think>",
        rerenders=True,
        differs=(
            "several steps",
            "strings that look like other types",
            "broken arguments",
            "question after a tool result",
        ),
    ),
    Model(
        "deepseek-ai/DeepSeek-R1-0528",
        rerenders=True,
        differs=("question after a tool result", "only a system message"),
        not_played=("only a system message",),
    ),
    Model("deepseek-ai/DeepSeek-V4-Flash-0731"),
    # It refuses later system messages, and like the encoder of the checkpoint it keeps
    # broken arguments. ``<think>`` in the content of an answer moves to its reasoning.
    # vLLM's version of the encoder takes developer messages, this one doesn't.
    Model(
        "deepseek-ai/DeepSeek-V4.1-Flash",
        chosen_renderer="deepseek-v4.1",
        differs=(
            "later system message",
            *LATER_SYSTEM,
            "two system messages",
            "thinking tags in the content",
            "thinking in the text",
            "broken arguments",
            "developer message",
        ),
        not_played=("only a system message",),  # nothing separates it from an answer
    ),
    Model("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"),
    Model("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16", hints=("low_effort",)),
    Model("nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16", hints=("medium_effort",)),
    Model("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"),
    Model("poolside/Laguna-XS.2"),
    Model("poolside/Laguna-M.1"),
    Model("poolside/Laguna-XS-2.1"),
    Model(
        "poolside/Laguna-S-2.1",
        changed_later={"enable_thinking": False, "preserve_thinking": True},
    ),
    # The template takes a developer message as the first question.
    Model(
        "meta-llama/Llama-3.2-1B-Instruct",
        differs=("developer message",),
        same_files=("meta-llama/Llama-3.2-3B-Instruct",),
        reference_options={"date_string": "26 Jul 2024"},
    ),
    # Without any text, its turn does not end.
    Model(
        "openai/gpt-oss-20b",
        not_played=("empty answer",),
        dropped_reasoning="<|end|><|start|>assistant<|channel|>",
        guesses_cut_calls=True,
        same_files=("openai/gpt-oss-120b",),
    ),
    # All system messages go first, so the bridge can't add one.
    Model(
        "tencent/Hy3",
        same_files=("tencent/Hy3-FP8",),
        rerenders_questions=True,
        not_bridged=LATER_SYSTEM,
    ),
    # vLLM turns a string like "42" into a number for this model, and so do we.
    Model(
        "meta-models/Muse-Glimmer-30B",
        not_played=("strings that look like other types",),
        # It would replace the default system message.
        not_bridged=LATER_SYSTEM,
    ),
    Model("thinkingmachines/Inkling", same_files=("thinkingmachines/Inkling-Small",)),
    Model(
        "thinkingmachines/Inkling-2-Mini",
        not_bridged=LATER_SYSTEM,
        guesses_cut_calls=True,
        same_files=(
            "thinkingmachines/Inkling-2-Small",
            "thinkingmachines/Inkling-2-Small-MXFP8",
        ),
    ),
    Model(
        "Amazon-FMR/Ergo-bf16",
        not_bridged=LATER_SYSTEM,
        same_files=(
            "Amazon-FMR/Ergo",
            "inference-optimization/Ergo-9B-A7B-small",
        ),
    ),
)

# Values to try for each option of a chat template. A renderer's config rejects
# those that are for other models.
OPTION_VALUES: Mapping[str, tuple[Any, ...]] = {
    "add_vision_id": (True, False),
    "clear_thinking": (True, False),
    "conversation_start_date": ("2025-01-15",),
    "current_date": ("2026-10-16",),
    "date_string": ("26 Jul 2024", "01 Jan 2030"),
    "drop_thinking": (True, False),
    "enable_thinking": (True, False),
    "fallback_strategy": ("reasoning_toolcall_retry",),
    "is_training": (True, False),
    "knowledge_cutoff": ("2026-01-04", "2025-06-30"),
    "low_effort": (True, False),
    "medium_effort": (True, False),
    "model_identity": ("You are CustomBot, a research assistant.",),
    "preserve_thinking": (True, False),
    "preserved_thinking": (True, False),
    "raw_last_assistant": (True, False),
    "reasoning_effort": (
        *(
            "no_think",
            "off",
            "none",
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        ),
        *(0.0, 0.37, 0.99),
    ),
    "reasoning_strength": ("low", "medium", "high", "xhigh"),
    "render_assistant_messages_raw": (True, False),
    "thinking": (True, False),
    "tools_in_user_message": (True, False),
    "truncate_history_thinking": (True, False),
}

# Checkpoints that aren't public, and one with tests of its own.
NOT_IN_MODELS = {
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-FP8",
    "nvidia/NVIDIA-Nemotron-3.5-Super-EA-09112026",
    "thinkingmachines/Inkling-2-Small-bf16",
    "PrimeIntellect/INTELLECT-4",
}


def option_combinations(model: Model) -> list[dict[str, Any]]:
    """Every valid combination of the values above, and of leaving options out."""
    fields = sorted(model.config_class.template_field_names())
    values = [[(name, v) for v in OPTION_VALUES[name]] + [None] for name in fields]
    combinations = []
    for chosen in product(*values):
        options = dict(option for option in chosen if option is not None)
        try:
            model.config_class(**options)
        except ValueError:
            continue
        combinations.append(options)
    return sorted(combinations, key=len)
