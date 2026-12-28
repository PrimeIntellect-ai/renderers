"""GptOssRenderer — OpenAI's harmony format (channel-based, no BOS).

The reference is OpenAI's ``openai-harmony`` package, and vLLM for how a chat
request becomes harmony messages. The package renders the system and developer
messages at the start, with the tools as TypeScript. This module writes all
other messages itself, one ``<|start|>…<|message|>…<|end|>`` block each::

    system or developer   developer, ``# Instructions`` and the text
    user                  user
    reasoning             assistant, analysis channel
    assistant text        assistant, final channel (commentary before a call)
    tool call             assistant to=functions.<name>, commentary channel
    tool result           functions.<name> to=assistant, commentary channel

Writing the headers here also makes them independent of the installed package:
vLLM's fork, ``oss-harmony``, replaces the module ``openai_harmony`` and puts
the recipient of a tool call after the channel.

Special tokens
--------------
<|start|>      message start
<|end|>        message end (non-terminal)
<|return|>     message end (terminal — last assistant turn)
<|call|>       tool call end (terminal)
<|channel|>    followed by channel name
<|message|>    content start
<|constrain|>  followed by constraint (e.g. "json")
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from functools import partial
from typing import Any

from openai_harmony import (
    Conversation,
    DeveloperContent,
    HarmonyEncoding,
    HarmonyEncodingName,
    Message as HarmonyMessage,
    ReasoningEffort,
    Role,
    SystemContent,
    ToolDescription,
    load_harmony_encoding,
)
from renderers.base import (
    Message,
    ParsedResponse,
    RenderedTokens,
    ToolSpec,
    Tokenizer,
    extract_message_tool_names,
    message_reasoning,
    resolve_thinking_retention,
    should_rerender_for_thinking_retention,
    trim_to_turn_close,
    unmark_prefill,
)
from renderers.configs import GptOssRendererConfig
from renderers.parsing import harmony_blocks, parse_gpt_oss
from renderers.stream import TokenRenderer, TokenStream

_INSTRUCTIONS = "# Instructions\n\n"


def _reasoning_effort(effort: str | None) -> ReasoningEffort:
    if effort is None:
        return ReasoningEffort.MEDIUM
    e = effort.lower()
    if e == "low":
        return ReasoningEffort.LOW
    if e == "medium":
        return ReasoningEffort.MEDIUM
    if e == "high":
        return ReasoningEffort.HIGH
    raise ValueError(f"Unknown reasoning_effort: {effort!r}")


def _content_text(content: Any) -> str:
    """The text of a message. Reasoning parts are not part of it."""
    if isinstance(content, list):
        return "".join(
            part.get("text") or ""
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return "" if content is None else str(content)


def _is_final(msg: Message) -> bool:
    """Whether this is an answer to the user, on the final channel."""
    return (
        msg.get("role") == "assistant"
        and not msg.get("tool_calls")
        and (bool(_content_text(msg.get("content"))) or not message_reasoning(msg))
    )


def _function_name(name: str) -> str:
    return name if name.startswith("functions.") else f"functions.{name}"


def _tool_to_description(tool: ToolSpec) -> ToolDescription:
    """Convert an OpenAI-format tool spec to a harmony ToolDescription."""
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        fn = tool["function"]
    else:
        fn = tool
    return ToolDescription.new(
        name=fn.get("name", ""),
        description=fn.get("description", ""),
        parameters=fn.get("parameters") or {},
    )


def _arguments_to_str(arguments: Any) -> str:
    if isinstance(arguments, str):
        return arguments
    return json.dumps(arguments, ensure_ascii=False)


class GptOssRenderer(TokenRenderer):
    """Deterministic message → token renderer for OpenAI gpt-oss (harmony)."""

    content_format = None

    @property
    def is_prefix_stable(self) -> bool:
        """Whether full renders preserve completed conversation prefixes."""
        # The final assistant terminator changes even when auto_drop_analysis=False.
        return False

    def __init__(
        self,
        tokenizer: Tokenizer,
        config: GptOssRendererConfig | None = None,
    ):
        """Initialise the renderer.

        Args:
            tokenizer: HuggingFace tokenizer.
            config: Typed renderer config (see
                :class:`renderers.GptOssRendererConfig`).
        """
        self._tokenizer = tokenizer
        self.config = config or GptOssRendererConfig()
        self.effective_thinking_retention = resolve_thinking_retention(
            self.config,
            "tool_cycle" if self.config.auto_drop_analysis else "all",
        )
        self._enc: HarmonyEncoding = load_harmony_encoding(
            HarmonyEncodingName.HARMONY_GPT_OSS
        )
        # Materialised harmony-enum form of reasoning_effort.
        self._reasoning_effort_enum = _reasoning_effort(self.config.reasoning_effort)
        # ``conversation_start_date=None`` defers to today's date —
        # materialise once at construction so renders within the same
        # instance use a stable date.
        self._conversation_start_date_resolved = (
            self.config.conversation_start_date or datetime.now().strftime("%Y-%m-%d")
        )

        # Cache special-token IDs for the bridge / generation-prompt path.
        self._start = self._token_id("<|start|>")
        self._end = self._token_id("<|end|>")
        self._return = self._token_id("<|return|>")
        self._call = self._token_id("<|call|>")
        self._channel = self._token_id("<|channel|>")
        self._message = self._token_id("<|message|>")
        self._constrain = self._token_id("<|constrain|>")

    # ── render ───────────────────────────────────────────────────────────────

    def _render_messages(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> RenderedTokens:
        out = self._stream()
        first = 1 if messages[0].get("role") in ("system", "developer") else 0
        instructions = _content_text(messages[0].get("content")) if first else ""
        self._add_preamble(out, instructions, tools, index=first - 1)

        # A final answer makes the reasoning before it, and its own, obsolete.
        keep_from = 0
        if self.config.auto_drop_analysis:
            for i, msg in enumerate(messages):
                if _is_final(msg):
                    keep_from = i + 1
        names = extract_message_tool_names(messages)
        called = None  # names a result without an ID, as the chat template does
        for i, msg in enumerate(messages[first:], start=first):
            name = names[i] or called
            self._add_message(out, msg, i, name, keep_reasoning=i >= keep_from)
            for call in msg.get("tool_calls") or []:
                called = (call.get("function") or call).get("name")

        if add_generation_prompt:
            out.ids(self._generation_prompt_ids())
        elif _is_final(messages[-1]):
            # ``render_conversation_for_training`` marks the end like this.
            out.token_ids[-1] = self._return
        return out.rendered(messages)

    def _stream(self, previous_ids: list[int] | None = None) -> TokenStream:
        encode = partial(self._enc.encode, disallowed_special=())
        return TokenStream(self._tokenizer, previous_ids or (), encode=encode)

    def _add_preamble(
        self,
        out: TokenStream,
        instructions: str,
        tools: list[ToolSpec] | None,
        index: int,
    ) -> None:
        """Add the system message, and the first developer message if there is one."""
        ids = self._preamble_ids(instructions, tools)
        start = len(out.token_ids)
        out.ids(ids, index)
        if instructions:
            # The caller's text is between our heading and what a message without
            # instructions has too.
            message = len(ids) - ids[::-1].index(self._message)
            before = message + len(self._encode(_INSTRUCTIONS))
            empty = self._preamble_ids("", tools, developer=True)
            after = len(
                os.path.commonprefix([ids[before:][::-1], empty[message:][::-1]])
            )
            for k in range(start + before, start + len(ids) - after):
                out.is_content[k] = True

    def _preamble_ids(
        self,
        instructions: str,
        tools: list[ToolSpec] | None,
        *,
        developer: bool = False,
    ) -> list[int]:
        messages: list[HarmonyMessage] = []
        if self.config.use_system_prompt:
            system = (
                SystemContent.new()
                .with_reasoning_effort(self._reasoning_effort_enum)
                .with_conversation_start_date(self._conversation_start_date_resolved)
            )
            if self.config.knowledge_cutoff is not None:
                system = system.with_knowledge_cutoff(self.config.knowledge_cutoff)
            if self.config.model_identity is not None:
                system = system.with_model_identity(self.config.model_identity)
            messages.append(HarmonyMessage.from_role_and_content(Role.SYSTEM, system))
        if instructions or tools or developer:
            content = DeveloperContent.new()
            if instructions:
                content = content.with_instructions(instructions)
            if tools:
                content = content.with_function_tools(
                    [_tool_to_description(t) for t in tools]
                )
            messages.append(
                HarmonyMessage.from_role_and_content(Role.DEVELOPER, content)
            )
        if not messages:
            return []
        # Rendered together: the system message has a line that depends on the tools.
        return self._enc.render_conversation(Conversation.from_messages(messages))

    def _add_message(
        self,
        out: TokenStream,
        msg: Message,
        index: int,
        tool_name: str | None,
        *,
        keep_reasoning: bool = False,
    ) -> None:
        role = msg.get("role")
        text = _content_text(msg.get("content"))
        if role == "assistant":
            self._add_assistant(out, msg, index, keep_reasoning=keep_reasoning)
        elif role == "user":
            self._add_block(out, "user", text, index)
        elif role in ("system", "developer"):
            if text or isinstance(msg.get("content"), str):
                self._add_block(out, "developer", text, index, heading=_INSTRUCTIONS)
        elif role == "tool":
            author = _function_name(tool_name or "unknown")
            header = f"{author} to=assistant"
            self._add_block(out, header, text, index, channel="commentary")
        else:
            raise ValueError(f"Unknown message role: {role!r}")

    def _add_assistant(
        self, out: TokenStream, msg: Message, index: int, *, keep_reasoning: bool
    ) -> None:
        start = len(out.token_ids)
        reasoning = message_reasoning(msg)
        calls = msg.get("tool_calls") or []
        text = _content_text(msg.get("content"))
        add = partial(self._add_block, out, index=index, sampled=True)
        if reasoning and keep_reasoning:
            add("assistant", reasoning, channel="analysis")
        if text or not (reasoning or calls):
            add("assistant", text, channel="commentary" if calls else "final")
        for call in calls:
            function = call.get("function") or call
            add(
                f"assistant to={_function_name(function.get('name', ''))}",
                _arguments_to_str(function.get("arguments", {})),
                channel="commentary json",
                end=self._call,
            )
        unmark_prefill(
            self._tokenizer,
            self._generation_prompt_ids(),
            out.token_ids,
            start,
            out.sampled_mask,
            out.is_content,
        )

    def _add_block(
        self,
        out: TokenStream,
        header: str,
        body: str,
        index: int,
        *,
        channel: str = "",
        heading: str = "",
        end: int | None = None,
        sampled: bool = False,
    ) -> None:
        # The model writes a whole assistant message, so its markers are content.
        out.special(self._start, index, is_sampled=sampled, is_content=sampled)
        out.text(header, index, is_sampled=sampled, is_content=sampled)
        if channel:
            out.special(self._channel, index, is_sampled=sampled, is_content=sampled)
            out.text(channel, index, is_sampled=sampled, is_content=sampled)
        out.special(self._message, index, is_sampled=sampled, is_content=sampled)
        start = len(out.token_ids)
        out.text(heading + body, index, is_sampled=sampled, is_content=True)
        for k in range(start, start + len(self._encode(heading))):
            out.is_content[k] = False
        end = self._end if end is None else end
        out.special(end, index, is_sampled=sampled, is_content=sampled)

    def _generation_prompt_ids(self) -> list[int]:
        return [
            self._start,
            *self._encode("assistant"),
            self._channel,
            *self._encode("analysis"),
            self._message,
        ]

    # ── parse ────────────────────────────────────────────────────────────────

    def _response_prefix(
        self, token_ids: list[int], prompt_ids: list[int] | None
    ) -> list[int]:
        """Recover the Harmony header supplied by the generation prompt."""
        if prompt_ids and (not token_ids or token_ids[0] != self._start):
            if self._start in prompt_ids:
                start = len(prompt_ids) - 1 - prompt_ids[::-1].index(self._start)
                tail = prompt_ids[start:]
                if self._message in tail:
                    return tail[: tail.index(self._message) + 1]
        return []

    def parse_response(
        self,
        token_ids: list[int],
        *,
        tools: list[ToolSpec] | None = None,  # noqa: ARG002 — harmony args land in a JSON object, schema not needed
        prompt_ids: list[int] | None = None,
    ) -> ParsedResponse:
        prefix = self._response_prefix(token_ids, prompt_ids)
        if not prefix and (not token_ids or token_ids[0] != self._start):
            end = next(
                (i for i, t in enumerate(token_ids) if t in self.get_stop_token_ids()),
                len(token_ids),
            )
            return ParsedResponse(
                content=self._tokenizer.decode(
                    token_ids[:end], skip_special_tokens=False
                )
            )
        parsed = parse_gpt_oss(
            self._tokenizer,
            [*prefix, *token_ids],
            return_id=self._return,
            call_id=self._call,
            start_id=self._start,
            end_id=self._end,
            channel_id=self._channel,
            message_id=self._message,
            constrain_id=self._constrain,
        )

        for tc in parsed.tool_calls:
            if tc.token_span is not None:
                start, end = tc.token_span
                tc.token_span = (max(0, start - len(prefix)), end - len(prefix))
        return parsed

    def get_stop_token_ids(self) -> list[int]:
        return [self._return, self._call]

    def _bridge(
        self,
        previous_prompt_ids: list[int],
        previous_completion_ids: list[int],
        new_messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
    ) -> RenderedTokens | None:
        """Append the new messages as :meth:`render` writes them."""
        if any(
            m.get("role") not in ("tool", "user", "system", "developer")
            for m in new_messages
        ):
            return None

        # Harmony closes analysis with <|end|> or <|call|>, not <|return|>.
        # Inspect framing only; the bridge never needs tool arguments.
        if any(t in self.get_stop_token_ids() for t in previous_completion_ids):
            end = (
                previous_completion_ids.index(self._return)
                if self._return in previous_completion_ids
                else len(previous_completion_ids)
            )
            ids = [
                *self._response_prefix(previous_completion_ids, previous_prompt_ids),
                *previous_completion_ids[:end],
            ]
            for start, header_end, body_end, closed in harmony_blocks(
                ids,
                start_id=self._start,
                message_id=self._message,
                end_id=self._end,
                call_id=self._call,
            ):
                header = ids[start + 1 : header_end]
                if not closed and body_end == len(ids) and self._channel in header:
                    channel = self._tokenizer.decode(
                        header[header.index(self._channel) + 1 :],
                        skip_special_tokens=False,
                    ).split()
                    if channel and channel[0] == "analysis":
                        return None

        if should_rerender_for_thinking_retention(
            self.effective_thinking_retention,
            new_messages,
        ):
            return None

        previous_ids = trim_to_turn_close(
            previous_prompt_ids,
            previous_completion_ids,
            {self._return, self._call},
            synthesize_close=self._end,
        )
        if previous_ids is None:
            return None

        names = extract_message_tool_names(new_messages)
        if any(
            m["role"] == "tool" and not name for m, name in zip(new_messages, names)
        ):
            # Only the sampled call can name these results.
            parsed = self.parse_response(
                previous_completion_ids, prompt_ids=previous_prompt_ids
            )
            called = {call.name for call in parsed.tool_calls}
            if len(called) != 1:
                return None
            names = [name or next(iter(called)) for name in names]

        out = self._stream(previous_ids)
        for i, msg in enumerate(new_messages):
            self._add_message(out, msg, i, names[i])
        out.ids(self._generation_prompt_ids())
        return out.rendered(new_messages)
