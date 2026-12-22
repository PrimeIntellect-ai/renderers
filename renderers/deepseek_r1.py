"""DeepSeek-R1 renderers — the reasoning variants of the DeepSeek format.

R1 and R1-0528 share DeepSeek-V3's special tokens, message structure and
tool-call format, so they subclass
:class:`renderers.deepseek_v3.DeepSeekV3Renderer` and override only what their
chat templates do differently:

- R1 opens a new assistant turn with ``<｜Assistant｜><think>\\n``. R1-0528
  prefills nothing; that model opens the think block itself.
- Both drop the reasoning from earlier turns
  (``content.split('</think>')[-1]``). R1 keeps it in turns that call tools or
  answer a tool result.
- R1-0528 puts ``<｜Assistant｜>`` after every user message, also when no
  assistant message follows it.

The R1-Distill models (``DeepSeek-R1-Distill-Qwen/Llama``) use their base
models' tokenizers and are not covered here.
"""

from __future__ import annotations

from renderers.base import Message
from renderers.configs import DeepSeekR1RendererConfig, DeepSeekR10528RendererConfig
from renderers.deepseek_v3 import DeepSeekV3Renderer


class DeepSeekR1Renderer(DeepSeekV3Renderer):
    """Deterministic message → token renderer for DeepSeek-R1 models."""

    _config_cls: type = DeepSeekR1RendererConfig
    _implied_thinking_retention = "template"
    _GEN_THINK_PREFILL: str = "<think>\n"
    _OUTPUT_SEPARATOR = ""

    def _keeps_reasoning(self, msg: Message, *, after_tool: bool) -> bool:
        return after_tool or bool(msg.get("tool_calls"))

    def _prepare_assistant_content(self, msg: Message, *, after_tool: bool) -> str:
        """Assistant content without the reasoning that the template drops.

        Structured ``thinking``/``text`` parts are reconstructed inline first
        so the same ``</think>`` split applies. The separate
        ``reasoning_content`` field is ignored — the R1 chat template never
        reads it, and history reasoning is dropped regardless.
        """
        content = msg.get("content") or ""
        if isinstance(content, list):
            parts: list[str] = []
            for p in content:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "thinking":
                    parts.append(f"<think>{p.get('thinking', '')}</think>")
                elif p.get("type") == "text":
                    parts.append(p.get("text", ""))
            content = "".join(parts)
        if self._keeps_reasoning(msg, after_tool=after_tool):
            return content
        return content.split("</think>")[-1]


class DeepSeekR10528Renderer(DeepSeekR1Renderer):
    """Deterministic message → token renderer for DeepSeek-R1-0528."""

    _config_cls: type = DeepSeekR10528RendererConfig
    _GEN_THINK_PREFILL = ""
    _OUTPUT_SEPARATOR = "\n"
    _USER_OPENS_ASSISTANT = True

    def _keeps_reasoning(self, msg: Message, *, after_tool: bool) -> bool:
        return False
