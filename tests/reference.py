"""The official rendering of a conversation, which ours is compared with.

Most models have a Jinja chat template. DeepSeek V4 ships a Python encoder with the
checkpoint, gpt-oss has OpenAI's ``harmony``, and Inkling has Thinking Machines'
``tml-renderers``. The messages reach a template or encoder as vLLM 0.35 passes them.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping
from datetime import datetime
from functools import cache, lru_cache, partial
from importlib import import_module
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from types import ModuleType
from typing import Any

import pytest
from huggingface_hub import hf_hub_download

from renderers.base import MODEL_RENDERER_MAP
from renderers.configs import INKLING2_EFFORT_MAP
from tests.model_assets import model_revision, official_tokenizer

Messages = list[dict[str, Any]]
Tools = list[dict[str, Any]] | None


def render_reference(
    tokenizer: Any,
    messages: Messages,
    *,
    tools: Tools = None,
    add_generation_prompt: bool = False,
    **options: Any,
) -> list[int]:
    """The tokens of a conversation. ``options`` are those of the chat template."""
    renderer = MODEL_RENDERER_MAP.get(tokenizer.name_or_path, tokenizer.name_or_path)
    render = _REFERENCES.get(renderer, _chat_template)
    messages = copy.deepcopy(messages)
    return render(tokenizer, messages, tools, add_generation_prompt, **options)


@lru_cache(maxsize=1)
def _takes_text_parts(tokenizer: Any) -> bool:
    """Whether the chat template renders ``[{"type": "text", …}]`` like the text."""

    def render(content: Any) -> Any:
        messages = [{"role": "user", "content": content}]
        return tokenizer.apply_chat_template(messages, tokenize=False)

    try:
        return render([{"type": "text", "text": "some text"}]) == render("some text")
    except Exception:
        return False


def _object(arguments: Any) -> dict:
    """Tool arguments as an object, which is empty if they aren't one."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return {}
    return arguments if isinstance(arguments, dict) else {}


def _as_vllm_does(
    messages: Messages, *, takes_text_parts: bool, keeps_null: bool = False
) -> None:
    """Change the messages as vLLM does before it renders them.

    Null content is empty. The text parts of a tool result, and those of any
    message if the template doesn't know parts, are joined with newlines.

    ``keeps_null`` is a deliberate difference for DeepSeek V3. Its template
    writes tool calls only next to null content, so with vLLM they are lost.
    """
    for message in messages:
        for call in message.get("tool_calls") or ():
            call["function"]["arguments"] = _object(call["function"]["arguments"])
        content = message.get("content")
        if content is None:
            message["content"] = None if keeps_null else ""
        elif isinstance(content, list) and all(
            p.get("type") == "text" for p in content
        ):
            if message["role"] == "tool" or not takes_text_parts:
                texts = [part["text"] for part in content]
                if not takes_text_parts:
                    texts = [text for text in texts if text]
                message["content"] = "\n".join(texts)


def _arguments_as_json(messages: Messages) -> None:
    for message in messages:
        for call in message.get("tool_calls") or []:
            arguments = call["function"]["arguments"]
            call["function"]["arguments"] = json.dumps(arguments, ensure_ascii=False)


def _chat_template(
    tokenizer,
    messages,
    tools,
    add_generation_prompt,
    adds_arguments_to_a_string=False,
    **options,
):
    tokenizer = official_tokenizer(tokenizer.name_or_path)
    _as_vllm_does(
        messages,
        takes_text_parts=_takes_text_parts(tokenizer),
        keeps_null="message['content'] is none" in str(tokenizer.chat_template),
    )
    if adds_arguments_to_a_string:
        _arguments_as_json(messages)
    ids = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        tokenize=True,
        return_dict=False,
        **options,
    )
    return list(ids)


@cache
def shipped_encoder(model: str, path: str) -> ModuleType:
    """The Python encoder that is part of a checkpoint."""
    file = hf_hub_download(model, path, revision=model_revision(model))
    spec = spec_from_file_location("encoder_of_" + re.sub(r"\W", "_", model), file)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def _deepseek_v4_encoder(model: str) -> ModuleType:
    """The encoder of the checkpoint, and vLLM's opening of answers to the system."""
    encoder = shipped_encoder(model, "encoding/encoding_dsv4.py")
    render_message = encoder.render_message

    def render(index, messages, thinking_mode, drop_thinking=True, **options):
        text = render_message(index, messages, thinking_mode, drop_thinking, **options)
        following = messages[index + 1 :][:1]
        if messages[index]["role"] == "system" and (
            not following or following[0]["role"] == "assistant"
        ):
            thinks = thinking_mode == "thinking" and (
                not drop_thinking or index >= encoder.find_last_user_index(messages)
            )
            text += "<｜Assistant｜>" + ("<think>" if thinks else "</think>")
        return text

    encoder.render_message = render
    return encoder


def _deepseek_v4(
    tokenizer,
    messages,
    tools,
    add_generation_prompt,
    enable_thinking=False,
    drop_thinking=True,
    reasoning_effort="low",
):
    for message in messages:  # vLLM's version of the encoder joins the parts itself
        if isinstance(message.get("content"), list) and message["role"] != "tool":
            texts = [part["text"] for part in message["content"]]
            message["content"] = "\n\n".join(texts)
    _as_vllm_does(messages, takes_text_parts=True)
    _arguments_as_json(messages)
    if tools:
        system = next((m for m in messages if m["role"] == "system"), None)
        if system is None:
            system = {"role": "system"}
            messages.insert(0, system)
        system["tools"] = tools
    encoder = _deepseek_v4_encoder(tokenizer.name_or_path)
    text = encoder.encode_messages(
        messages,
        thinking_mode="thinking" if enable_thinking else "chat",
        drop_thinking=drop_thinking,
        reasoning_effort=reasoning_effort,
    )
    if not add_generation_prompt:  # it always adds one
        text = re.sub(r"<｜Assistant｜></?think>$", "", text)
    return tokenizer.encode(text, add_special_tokens=False)


def _deepseek_v41(
    tokenizer,
    messages,
    tools,
    add_generation_prompt,
    enable_thinking=True,
    drop_thinking=True,
    reasoning_effort="high",
):
    _as_vllm_does(messages, takes_text_parts=True)
    if tools:
        if messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": ""})
        messages[0]["tools"] = tools
    encoder = shipped_encoder(tokenizer.name_or_path, "encoding/encoding.py")
    text = encoder.encode_messages(
        messages,
        thinking_mode="thinking" if enable_thinking else "chat",
        drop_thinking=drop_thinking,
        reasoning_effort=reasoning_effort,
    )
    if not add_generation_prompt:  # it always adds one
        text = re.sub(r"<｜Assistant｜></?think>$", "", text)
    return tokenizer.encode(text, add_special_tokens=False)


@lru_cache(maxsize=1)
def _harmony_encoding():
    from openai_harmony import HarmonyEncodingName, load_harmony_encoding

    return load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)


def _harmony_tool_description(tool: Mapping[str, Any]):
    from openai_harmony import ToolDescription

    fn = tool.get("function", tool)
    return ToolDescription.new(
        name=fn.get("name", ""),
        description=fn.get("description", ""),
        parameters=fn.get("parameters") or {},
    )


def _harmony_messages(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    reasoning_effort: str,
    conversation_start_date: str | None,
):
    from openai_harmony import (
        Author,
        DeveloperContent,
        Message,
        ReasoningEffort,
        Role,
        SystemContent,
    )

    # vLLM passes each part on as a text of its own. Harmony puts them side by side.
    messages = [
        {**m, "content": "".join(part["text"] for part in m["content"])}
        if isinstance(m.get("content"), list)
        else m
        for m in messages
    ]
    effort = {
        "low": ReasoningEffort.LOW,
        "medium": ReasoningEffort.MEDIUM,
        "high": ReasoningEffort.HIGH,
    }[reasoning_effort]
    system = (
        SystemContent.new()
        .with_reasoning_effort(effort)
        .with_conversation_start_date(
            conversation_start_date or datetime.now().strftime("%Y-%m-%d")
        )
    )
    # Only a leading system or developer message joins the tools.
    first = 1 if messages[0]["role"] in {"system", "developer"} else 0
    instructions = messages[0].get("content") if first else None
    out = [Message.from_role_and_content(Role.SYSTEM, system)]
    if instructions or tools:
        developer = DeveloperContent.new()
        if instructions:
            developer = developer.with_instructions(instructions)
        if tools:
            developer = developer.with_function_tools(
                [_harmony_tool_description(tool) for tool in tools]
            )
        out.append(Message.from_role_and_content(Role.DEVELOPER, developer))

    called: dict[str, str] = {}
    for message in messages[first:]:
        role = message["role"]
        content = message.get("content") or ""
        if role == "user":
            out.append(Message.from_role_and_content(Role.USER, content))
        elif role in {"system", "developer"}:
            if message.get("content") is not None:
                developer = DeveloperContent.new().with_instructions(content)
                out.append(Message.from_role_and_content(Role.DEVELOPER, developer))
        elif role == "tool":
            name = message.get("name") or called.get(message.get("tool_call_id") or "")
            name = name or called.get("", "unknown")
            if not name.startswith("functions."):
                name = f"functions.{name}"
            out.append(
                Message.from_author_and_content(Author.new(Role.TOOL, name), content)
                .with_recipient("assistant")
                .with_channel("commentary")
            )
        elif role != "assistant":
            raise AssertionError(f"Harmony oracle does not support role={role!r}")
        else:
            tool_calls = message.get("tool_calls") or []
            reasoning = next(
                (
                    message[key]
                    for key in ("reasoning_content", "thinking", "reasoning")
                    if message.get(key) is not None
                ),
                None,
            )
            if reasoning:
                out.append(
                    Message.from_role_and_content(
                        Role.ASSISTANT, reasoning
                    ).with_channel("analysis")
                )
            if content or not (reasoning or tool_calls):
                out.append(
                    Message.from_role_and_content(Role.ASSISTANT, content).with_channel(
                        "commentary" if tool_calls else "final"
                    )
                )
            for tool_call in tool_calls:
                fn = tool_call.get("function", tool_call)
                arguments = fn.get("arguments", {})
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments, ensure_ascii=False)
                name = fn.get("name", "")
                called[tool_call.get("id") or ""] = called[""] = name
                if not name.startswith("functions."):
                    name = f"functions.{name}"
                out.append(
                    Message.from_role_and_content(Role.ASSISTANT, arguments)
                    .with_channel("commentary")
                    .with_recipient(name)
                    .with_content_type("json")
                )

    # vLLM's auto_drop_analysis_messages: an answer ends the need for reasoning.
    # The library does so only up to the first answer.
    answers = [i for i, message in enumerate(out) if message.channel == "final"]
    return [
        message
        for i, message in enumerate(out)
        if message.channel != "analysis" or not answers or i > answers[-1]
    ]


def _harmony(
    tokenizer,
    messages,
    tools,
    add_generation_prompt,
    reasoning_effort="medium",
    conversation_start_date=None,
):
    from openai_harmony import Conversation, Role

    encoder = _harmony_encoding()
    conversation = Conversation.from_messages(
        _harmony_messages(
            messages,
            tools=tools,
            reasoning_effort=reasoning_effort,
            conversation_start_date=conversation_start_date,
        )
    )
    if not add_generation_prompt:
        return encoder.render_conversation_for_training(conversation)
    prompt = encoder.render_conversation_for_completion(
        conversation, next_turn_role=Role.ASSISTANT
    )
    opening = "<|channel|>analysis<|message|>"
    return prompt + encoder.encode(opening, allowed_special="all")


def import_tml_renderers() -> ModuleType:
    """Skip the test if it isn't installed, but fail if it can't be imported."""
    if find_spec("tml_renderers") is None:
        pytest.skip("Install tml-renderers==0.4.2 to compare with it")
    return import_module("tml_renderers")


def _tml(tokenizer, messages, tools, add_generation_prompt, reasoning_effort=0.9):
    tml = import_tml_renderers()
    first_generation = "Inkling-2" not in tokenizer.name_or_path
    renderer = tml.renderers.Inkling if first_generation else tml.renderers.Inkling2
    if isinstance(reasoning_effort, str):
        reasoning_effort = INKLING2_EFFORT_MAP[reasoning_effort]
    spans, _ = renderer(effort=reasoning_effort).render_for_completion(
        tml.chat.MessageList.from_openai_chat_dicts(messages, tools=tools or None)
    )
    ids = [token for span in spans for token in span.span.int_tokens]
    # It leaves the first token of the turn to the model. Our prompt for the
    # first generation contains it, as the chat template's does.
    if add_generation_prompt and first_generation:
        ids.append(tokenizer.convert_tokens_to_ids("<|message_model|>"))
    return ids


# The renderers whose reference is not simply the chat template.
_deepseek_v3 = partial(_chat_template, adds_arguments_to_a_string=True)
_REFERENCES = {
    "deepseek-v3": _deepseek_v3,
    "deepseek-r1": _deepseek_v3,
    "deepseek-r1-0528": _deepseek_v3,
    "deepseek-v4": _deepseek_v4,
    "deepseek-ai/DeepSeek-V4.1-Flash": _deepseek_v41,
    "gpt-oss": _harmony,
    "inkling": _tml,
    "inkling-2": _tml,
}
