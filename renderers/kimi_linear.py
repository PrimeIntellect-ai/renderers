"""Kimi Linear Renderer — Kimi K2's format without the default system prompt.

Kimi Linear (``moonshotai/Kimi-Linear-48B-A3B-Instruct`` / ``-Base``) ships the
Kimi K2 tokenizer and chat template with one behavioural change: when the
conversation has no system message, the template does not inject Kimi K2's
``You are Kimi, an AI assistant created by Moonshot AI.`` system turn. This is
a thin subclass of :class:`renderers.kimi_k2.KimiK2Renderer`; see that module
for the shared format.
"""

from __future__ import annotations

from renderers.base import Message, Tokenizer
from renderers.configs import KimiLinearRendererConfig
from renderers.kimi_k2 import KimiK2Renderer


class KimiLinearRenderer(KimiK2Renderer):
    """Mirrors the ``moonshotai/Kimi-Linear-48B-A3B-Instruct`` chat template."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        config: KimiLinearRendererConfig | None = None,
    ):
        super().__init__(tokenizer, config or KimiLinearRendererConfig())

    def _ensure_system_message(
        self, messages: list[Message]
    ) -> tuple[list[Message], int]:
        return messages, -1
