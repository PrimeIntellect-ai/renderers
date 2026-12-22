"""Renderer for INTELLECT-3 and INTELLECT-3.1.

Their chat template is the one of PrimeIntellect's Qwen3 models, except that the prompt opens the
think block, that reasoning stays in front of tool calls, and that empty content in front of tool
calls still writes its blank lines.
"""

from renderers.base import Message, Tokenizer, message_reasoning
from renderers.configs import Intellect3RendererConfig
from renderers.prime_qwen3 import PrimeQwen3Renderer, _TokenBuilder

_TOOL_SYSTEM = "You are {name}, a helpful assistant developed by Prime Intellect, that can interact with a computer to solve tasks."


class Intellect3Renderer(PrimeQwen3Renderer):
    """Renderer for PrimeIntellect/INTELLECT-3 and INTELLECT-3.1."""

    _prompt_opens_think = True

    def __init__(
        self, tokenizer: Tokenizer, config: Intellect3RendererConfig | None = None
    ):
        super().__init__(tokenizer, config or Intellect3RendererConfig())
        # INTELLECT-3.1's template calls the model INTELLECT-4.
        template = str(getattr(tokenizer, "chat_template", None))
        name = "INTELLECT-4" if "You are INTELLECT-4," in template else "INTELLECT-3"
        self._default_tool_system = _TOOL_SYSTEM.format(name=name)

    def _render_before_tool_calls(
        self, message: Message, message_index: int, builder: _TokenBuilder
    ) -> None:
        content = message.get("content")
        reasoning = message_reasoning(message)
        if reasoning is None and "reasoning_content" not in message:
            segments = [("assistant\n", False)]
            if isinstance(content, str):
                segments.append((content.strip() + "\n\n", True))
            builder.emit_assistant_segments(segments, message_index)
            return
        # Without content, the template drops the reasoning too. The model did write it, so it stays.
        text = content.strip() if isinstance(content, str) else ""
        builder.emit_text("assistant\n", message_index, sampled=False, content=False)
        self._render_reasoning(reasoning, message_index, builder)
        builder.emit_text(f"\n{text}\n\n", message_index, sampled=True, content=True)


__all__ = ["Intellect3Renderer"]
