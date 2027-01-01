try:
    from renderers._version import __version__
except ImportError:
    # Source checkout without a built artifact (e.g. editable install
    # before the first ``uv build`` populates ``_version.py``). Real
    # installs always have it.
    __version__ = "0+unknown"


from renderers.base import (
    MULTIMODAL_MODELS,
    Content,
    ContentPart,
    ImagePart,
    Message,
    MultimodalRenderer,
    OffsetTokenizer,
    ParsedResponse,
    ParsedToolCall,
    RenderedConversation,
    RenderedTokens,
    RenderedTrainingSample,
    Renderer,
    TextPart,
    ThinkingPart,
    Tokenizer,
    ToolCall,
    ToolCallFunction,
    ToolCallParseStatus,
    ToolSpec,
    VideoPart,
    attribute_text_segments,
    build_training_sample,
    build_trajectory_step,
    create_renderer,
    extract_message_tool_names,
    is_multimodal,
    merge_chat_template_kwargs,
    reject_assistant_in_extension,
    render_order,
    template_field_names,
    trim_to_turn_close,
)
from renderers.configs import (
    AutoRendererConfig,
    BaseRendererConfig,
    CustomRendererConfig,
    DeepSeekR10528RendererConfig,
    DeepSeekR1RendererConfig,
    DeepSeekV3RendererConfig,
    DeepSeekV4RendererConfig,
    DeepSeekV41RendererConfig,
    Gemma4RendererConfig,
    GLM5RendererConfig,
    GLM45RendererConfig,
    GLM51RendererConfig,
    GLM53FlashRendererConfig,
    GLM53RendererConfig,
    GptOssRendererConfig,
    Hy3RendererConfig,
    Inkling2RendererConfig,
    InklingRendererConfig,
    Intellect3RendererConfig,
    Intellect4RendererConfig,
    KimiK2RendererConfig,
    KimiK25RendererConfig,
    LagunaM1RendererConfig,
    LagunaS21RendererConfig,
    LagunaXS2RendererConfig,
    LagunaXS21RendererConfig,
    Llama3RendererConfig,
    MiniMaxM2RendererConfig,
    MuseGlimmerRendererConfig,
    Nemotron3RendererConfig,
    Nemotron3UltraRendererConfig,
    Nemotron35RendererConfig,
    PrimeQwen3RendererConfig,
    Qwen3Instruct2507RendererConfig,
    Qwen3RendererConfig,
    Qwen3Thinking2507RendererConfig,
    Qwen3VLRendererConfig,
    Qwen35RendererConfig,
    Qwen36RendererConfig,
    Qwen38RendererConfig,
    Qwen4RendererConfig,
    RendererConfig,
    config_from_name,
)
from renderers.custom import custom_renderer_config, load_custom_renderer, load_target


class OverlongPromptError(Exception):
    """Deprecated compatibility export for verifiers through 0.5.2.

    Older versions import this name even when they only start a tool server.
    The generate client and its exceptions now live in verifiers.v1.clients.generate.
    """

    def __init__(self, *, prompt_len: int, max_prompt_len: int) -> None:
        self.prompt_len = prompt_len
        self.max_prompt_len = max_prompt_len
        super().__init__(
            f"Prompt length ({prompt_len}) exceeds maximum context length ({max_prompt_len})."
        )


class MalformedGenerateResponseError(ValueError):
    """Deprecated compatibility export for callers of the former generate client."""


# Concrete renderer classes are lazy-loaded so that consumers needing only the
# config layer (``RendererConfig`` discriminated union) don't import every
# renderer module. ``__getattr__`` (PEP 562) resolves the names on first
# attribute access, while ``renderers.base._populate_registry`` handles lazy
# registration for ``create_renderer``.
_LAZY_EXPORTS: dict[str, str] = {
    "DeepSeekR10528Renderer": "renderers.deepseek_r1",
    "DeepSeekR1Renderer": "renderers.deepseek_r1",
    "DeepSeekV3Renderer": "renderers.deepseek_v3",
    "DeepSeekV4Renderer": "renderers.deepseek_v4",
    "DeepSeekV41Renderer": "renderers.deepseek_v41",
    "GLM45Renderer": "renderers.glm45",
    "GLM51Renderer": "renderers.glm5",
    "GLM53FlashRenderer": "renderers.glm5",
    "GLM53Renderer": "renderers.glm5",
    "GLM5Renderer": "renderers.glm5",
    "GptOssRenderer": "renderers.gpt_oss",
    "Gemma4Renderer": "renderers.gemma4",
    "Hy3Renderer": "renderers.hy3",
    "Inkling2Renderer": "renderers.inkling2",
    "InklingRenderer": "renderers.inkling",
    "Intellect3Renderer": "renderers.intellect3",
    "Intellect4Renderer": "renderers.intellect4",
    "KimiK25Renderer": "renderers.kimi_k25",
    "KimiK2Renderer": "renderers.kimi_k2",
    "LagunaM1Renderer": "renderers.laguna_xs2",
    "LagunaS21Renderer": "renderers.laguna_s21",
    "LagunaXS21Renderer": "renderers.laguna_xs2",
    "LagunaXS2Renderer": "renderers.laguna_xs2",
    "Llama3Renderer": "renderers.llama_3",
    "MiniMaxM2Renderer": "renderers.minimax_m2",
    "MuseGlimmerRenderer": "renderers.muse_glimmer",
    "Nemotron35Renderer": "renderers.nemotron3",
    "Nemotron3Renderer": "renderers.nemotron3",
    "Nemotron3UltraRenderer": "renderers.nemotron3",
    "PrimeQwen3Renderer": "renderers.prime_qwen3",
    "Qwen35Renderer": "renderers.qwen35",
    "Qwen36Renderer": "renderers.qwen36",
    "Qwen38Renderer": "renderers.qwen38",
    "Qwen4Renderer": "renderers.qwen4",
    "Qwen3Instruct2507Renderer": "renderers.qwen3",
    "Qwen3Renderer": "renderers.qwen3",
    "Qwen3Thinking2507Renderer": "renderers.qwen3",
    "Qwen3VLRenderer": "renderers.qwen3_vl",
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib

        module = importlib.import_module(_LAZY_EXPORTS[name])
        value = getattr(module, name)
        globals()[name] = value  # cache for subsequent lookups
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(_LAZY_EXPORTS))


__all__ = [
    "AutoRendererConfig",
    "BaseRendererConfig",
    "Content",
    "ContentPart",
    "CustomRendererConfig",
    "DeepSeekR10528Renderer",
    "DeepSeekR10528RendererConfig",
    "DeepSeekR1Renderer",
    "DeepSeekR1RendererConfig",
    "DeepSeekV3Renderer",
    "DeepSeekV3RendererConfig",
    "DeepSeekV4Renderer",
    "DeepSeekV4RendererConfig",
    "DeepSeekV41Renderer",
    "DeepSeekV41RendererConfig",
    "GLM45Renderer",
    "GLM45RendererConfig",
    "GLM51Renderer",
    "GLM51RendererConfig",
    "GLM53FlashRenderer",
    "GLM53FlashRendererConfig",
    "GLM53Renderer",
    "GLM53RendererConfig",
    "GLM5Renderer",
    "GLM5RendererConfig",
    "Gemma4Renderer",
    "Gemma4RendererConfig",
    "GptOssRenderer",
    "GptOssRendererConfig",
    "Hy3Renderer",
    "Hy3RendererConfig",
    "ImagePart",
    "Inkling2Renderer",
    "Inkling2RendererConfig",
    "InklingRenderer",
    "InklingRendererConfig",
    "Intellect3Renderer",
    "Intellect3RendererConfig",
    "Intellect4Renderer",
    "Intellect4RendererConfig",
    "KimiK25Renderer",
    "KimiK25RendererConfig",
    "KimiK2Renderer",
    "KimiK2RendererConfig",
    "LagunaM1Renderer",
    "LagunaM1RendererConfig",
    "LagunaS21Renderer",
    "LagunaS21RendererConfig",
    "LagunaXS2Renderer",
    "LagunaXS2RendererConfig",
    "LagunaXS21Renderer",
    "LagunaXS21RendererConfig",
    "Llama3Renderer",
    "Llama3RendererConfig",
    "MULTIMODAL_MODELS",
    "MalformedGenerateResponseError",
    "Message",
    "MiniMaxM2Renderer",
    "MiniMaxM2RendererConfig",
    "MultimodalRenderer",
    "MuseGlimmerRenderer",
    "MuseGlimmerRendererConfig",
    "Nemotron35Renderer",
    "Nemotron35RendererConfig",
    "Nemotron3Renderer",
    "Nemotron3RendererConfig",
    "Nemotron3UltraRenderer",
    "Nemotron3UltraRendererConfig",
    "OffsetTokenizer",
    "OverlongPromptError",
    "ParsedResponse",
    "ParsedToolCall",
    "PrimeQwen3Renderer",
    "PrimeQwen3RendererConfig",
    "Qwen35Renderer",
    "Qwen35RendererConfig",
    "Qwen36Renderer",
    "Qwen36RendererConfig",
    "Qwen38Renderer",
    "Qwen38RendererConfig",
    "Qwen3Instruct2507Renderer",
    "Qwen3Instruct2507RendererConfig",
    "Qwen3Renderer",
    "Qwen3RendererConfig",
    "Qwen3Thinking2507Renderer",
    "Qwen3Thinking2507RendererConfig",
    "Qwen3VLRenderer",
    "Qwen3VLRendererConfig",
    "Qwen4Renderer",
    "Qwen4RendererConfig",
    "RenderedConversation",
    "RenderedTokens",
    "RenderedTrainingSample",
    "Renderer",
    "RendererConfig",
    "TextPart",
    "ThinkingPart",
    "Tokenizer",
    "ToolCall",
    "ToolCallFunction",
    "ToolCallParseStatus",
    "ToolSpec",
    "VideoPart",
    "__version__",
    "attribute_text_segments",
    "build_training_sample",
    "build_trajectory_step",
    "config_from_name",
    "create_renderer",
    "custom_renderer_config",
    "extract_message_tool_names",
    "is_multimodal",
    "load_custom_renderer",
    "load_target",
    "merge_chat_template_kwargs",
    "reject_assistant_in_extension",
    "render_order",
    "template_field_names",
    "trim_to_turn_close",
]
