"""Every model renders and plays the shared conversations like its reference.

``tests/conversations.py`` has the conversations and ``tests/models.py`` the
models. A new model needs one line there, and its reference.
"""

from __future__ import annotations

import json
import re
from functools import cached_property, lru_cache
from itertools import groupby

import pytest
from jinja2 import TemplateError

from renderers import create_renderer, render_order
from renderers.base import (
    RenderedTokens,
    ToolCallParseStatus,
    extract_message_tool_names,
)
from tests.conversations import CONVERSATIONS, user, without_reasoning
from tests.model_assets import load_test_tokenizer, official_tokenizer
from tests.models import MODELS, Model, option_combinations
from tests.reference import render_reference

pytestmark = pytest.mark.model

REFUSED = ValueError, NotImplementedError
THINKING_IS_OFF = re.compile(r"(</think>|</think:opensource>|<channel\|>)\s*$")
# With these options, content is text that the model wrote earlier, markup included.
RAW = {"render_assistant_messages_raw", "raw_last_assistant", "fallback_strategy"}


@lru_cache(maxsize=1)
def _players(model: Model) -> list[Player]:
    return [Player(model, options) for options in option_combinations(model)]


def _text(content) -> str:
    if isinstance(content, list):
        return "\n".join(part["text"] for part in content)
    return content or ""


def _calls(parsed) -> list:
    return [
        (
            c.name,
            json.loads(c.arguments) if isinstance(c.arguments, str) else c.arguments,
        )
        for c in parsed.tool_calls
        if c.status == ToolCallParseStatus.OK
    ]


class Player:
    """A model with one set of options."""

    def __init__(self, model: Model, options: dict):
        self.model, self.options = model, options
        self.tokenizer = load_test_tokenizer(model.name)
        self.renderer = create_renderer(
            self.tokenizer, model.config_class(), chat_template_kwargs=options or None
        )
        self.stops = set(self.renderer.get_stop_token_ids())
        self.differs = False
        """Whether we don't render the current conversation like the reference."""

    def reference(self, messages, tools, prompt=False) -> list[int]:
        return render_reference(
            self.tokenizer,
            messages,
            tools=tools,
            add_generation_prompt=prompt,
            **{**self.model.reference_options, **self.options},
        )

    @cached_property
    def keeps_thinking(self):
        config = self.renderer.config.model_copy(update={"thinking_retention": "all"})
        return create_renderer(self.tokenizer, config)

    @cached_property
    def thinking_is_off(self) -> bool:
        prompt = self.reference([user("Hi")], None, prompt=True)
        return bool(THINKING_IS_OFF.search(self.tokenizer.decode(prompt[-8:])))

    def equal(self, what: str, got, want) -> None:
        if got == want:
            return
        if want and isinstance(want, list) and isinstance(want[0], int):
            pairs = enumerate(zip(got, want))
            at = next((i for i, (a, b) in pairs if a != b), min(len(got), len(want)))
            part = slice(max(0, at - 8), at + 8)
            got, want = (
                self.tokenizer.decode(got[part]),
                self.tokenizer.decode(want[part]),
            )
        message = f"{what} with {self.options}\n  got:  {got!r}\n  want: {want!r}"
        pytest.fail(message, pytrace=False)

    def render(self, messages, tools, prompt=False) -> RenderedTokens | None:
        """Our render. It must be the same as the reference, or fail like it."""
        if self.differs:
            try:
                got = self.renderer.render(
                    messages, tools=tools, add_generation_prompt=prompt
                )
            except REFUSED:
                return None
            self.attribution(got, messages, tools)
            return got
        try:
            want = self.reference(messages, tools, prompt)
        except (TemplateError, *REFUSED):
            with pytest.raises(REFUSED):
                self.renderer.render(
                    messages, tools=tools, add_generation_prompt=prompt
                )
            return None
        got = self.renderer.render(messages, tools=tools, add_generation_prompt=prompt)
        kept = self.model.kept_empty_thinking
        if kept and self.thinking_is_off and got.token_ids != want:
            ours, theirs = (
                self.tokenizer.decode(got.token_ids),
                self.tokenizer.decode(want),
            )
            self.equal("TEXT", ours.replace(kept, ""), theirs.replace(kept, ""))
        else:
            self.equal("RENDER", got.token_ids, want)
        self.attribution(got, messages, tools)
        return got

    def attribution(self, rendered: RenderedTokens, messages, tools) -> None:
        """Every token knows its message, and the text of a message is marked."""
        owners, sampled = rendered.message_indices, rendered.sampled_mask
        roles = [message["role"] for message in messages]
        assert rendered.message_roles == roles
        assert rendered.message_tool_names == extract_message_tool_names(messages)
        assert len(owners) == len(sampled) == len(rendered.token_ids)
        for owner, is_sampled, is_content in zip(owners, sampled, rendered.is_content):
            if owner < 0 or roles[owner] != "assistant":
                assert not is_sampled
            assert owner >= 0 or (owner == -1 and not is_content)

        order = render_order(self.renderer, messages)
        if order is None:
            # No order gives this, because a message is split around another one.
            runs = [i for i, _ in groupby(i for i in owners if i >= 0)]
            assert len(runs) > len(set(runs))
        else:
            in_order = rendered
            if order != sorted(order):
                in_order = self.renderer.render(
                    [messages[i] for i in order], tools=tools
                )
                start = in_order.token_ids
                self.equal("ORDER", rendered.token_ids[: len(start)], start)
            in_order = [i for i in in_order.message_indices if i >= 0]
            assert in_order == sorted(in_order)
        for i, message in enumerate(messages):
            mine = [t for t, owner in enumerate(owners) if owner == i]
            content = [t for t in mine if rendered.is_content[t]]
            if message["role"] == "assistant":
                self.equal("CONTENT", content, [t for t in mine if sampled[t]])
            else:
                body = _text(message["content"])
                own = self.tokenizer.decode([rendered.token_ids[t] for t in mine])
                if message["role"] not in ("user", "tool") and not content:
                    assert not body.strip() or body.strip() not in own
                    continue  # some templates leave out a system message
                # Only the words: a token can hold the text and a part of the markup.
                text = self.tokenizer.decode([rendered.token_ids[t] for t in content])
                if content and rendered.is_content[content[-1] + 1 :][:1] == [True]:
                    # Without markup between them, a token can be of two messages.
                    last = self.tokenizer.decode([rendered.token_ids[content[-1]]])
                    text = text if last in body else text.removesuffix(last)
                words = [re.findall(r"\w+", t) for t in (text, body, json.dumps(body))]
                assert words[0] in words[1:], (self.options, text, body)
                # Every token has a part of the message, so none is only markup.
                if not content or isinstance(message["content"], list):
                    continue  # templates join several parts in their own ways
                ends = [rendered.token_ids[t] for t in (content[0], content[-1])]
                starts, stops = (range(len(self.tokenizer.decode([t]))) for t in ends)
                bodies = body, json.dumps(body), json.dumps(body, ensure_ascii=False)
                assert any(
                    text[a : len(text) - b] in body
                    for body in bodies
                    for a in starts
                    for b in stops
                ), (self.options, text, body)

    def play(self, messages, tools, declined=False) -> None:
        """Let the model write each assistant message, and go on from there."""
        turns = [k for k, m in enumerate(messages) if k and m["role"] == "assistant"]
        prompt = (
            self.render(messages[: turns[0]], tools, prompt=True) if turns else None
        )
        for k, end in zip(turns, [*turns[1:], len(messages)]):
            turn = self.render(messages[: k + 1], tools)
            if prompt is None or turn is None:
                return
            completion = self.completion(prompt, turn, k, messages[k])
            self.parse(prompt.token_ids, completion, messages[k], tools)
            if end > k + 1:
                following = self.render(messages[:end], tools, prompt=True)
                if following is not None:
                    self.bridge(
                        prompt.token_ids,
                        completion,
                        messages[:end],
                        k,
                        tools,
                        following,
                        declined,
                    )
                prompt = following

    def completion(self, prompt, turn, k, message) -> list[int]:
        """The tokens that the model writes for message ``k``."""
        start = len(prompt.token_ids)
        if turn.token_ids[:start] == prompt.token_ids:
            sampled = [i for i, s in enumerate(turn.sampled_mask) if s and i >= start]
            self.equal("MASK", sampled, list(range(start, start + len(sampled))))
            return turn.token_ids[start : start + len(sampled)]
        if self.model.dropped_reasoning is None:
            self.equal("PREFIX", turn.token_ids[:start], prompt.token_ids)
        # What the prompt begins and the template keeps comes after the reasoning.
        begun = [t for t, i in zip(prompt.token_ids, prompt.message_indices) if i < 0]
        kept = [t for t, i in zip(turn.token_ids, turn.message_indices) if i == k]
        while kept[0] in begun:
            kept.pop(0)
        text = message["reasoning_content"] + (self.model.dropped_reasoning or "")
        text += self.tokenizer.decode(kept)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def parse(self, prompt, completion, message, tools) -> None:
        def parse(ids):
            parsed = self.renderer.parse_response(ids, tools=tools, prompt_ids=prompt)
            return (
                (parsed.reasoning_content or "").strip(),
                parsed.content.strip(),
                parsed,
            )

        # A template may leave out the reasoning, or the text before a tool call.
        written = self.tokenizer.decode(completion)
        reasoning = (message.get("reasoning_content") or "").strip()
        reasoning = reasoning if reasoning in written else ""
        content = _text(message["content"]).strip()
        content = content if content in written else ""
        functions = [call["function"] for call in message.get("tool_calls", ())]
        calls = [(f["name"], f["arguments"]) for f in functions]

        got_reasoning, got_content, parsed = parse(completion)
        got = (got_reasoning, got_content, _calls(parsed))
        self.equal("PARSE", got, (reasoning, content, calls))
        for n in range(len(completion)):  # cut off after each token
            got_reasoning, _, parsed = parse(completion[:n])
            self.equal("CUT CALLS", _calls(parsed), calls[: len(_calls(parsed))])
            if not reasoning.startswith(got_reasoning):
                self.equal(f"CUT REASONING {n}", got_reasoning, reasoning)

    def bridge(self, prompt, completion, messages, k, tools, full, declined) -> None:
        """Add the messages after ``k``. The result must be the ``full`` render."""
        new, calls = messages[k + 1 :], messages[k].get("tool_calls", ())
        if not completion or completion[-1] not in self.stops:
            # The stop token is the last one before the next message, or its marker.
            own = full.message_indices.index(k)
            after = enumerate(full.message_indices[own:], own)
            following = min(t for t, i in after if i > k)
            before = reversed(full.token_ids[: following + 1])
            completion.append(next(t for t in before if t in self.stops))
        options = {}
        if self.renderer.supports_previous_tool_call_ids:
            options["previous_tool_call_ids"] = [call["id"] for call in calls]

        def bridge(ids, renderer=self.renderer):
            return renderer.bridge_to_next_turn(
                prompt, ids, new, tools=tools, **options
            )

        had = prompt + completion
        bridged = bridge(completion)
        if bridged is None:
            # A new question may need the reasoning before it removed, unless the
            # full render still has it.
            only_results = all(message["role"] == "tool" for message in new)
            text = self.tokenizer.decode(had)
            thoughts = [m.get("reasoning_content") or "" for m in messages[: k + 1]]
            kept = any(t.strip() and t.strip() in text for t in thoughts)
            nothing_to_drop = (self.thinking_is_off or kept) and not (
                declined or self.model.rerenders_questions
            )
            unchanged = full.token_ids[: len(had)] == had
            if unchanged and (only_results or nothing_to_drop):
                if not self.model.rerenders:
                    self.equal("BRIDGE", None, "a bridge")
            bridged = bridge(completion, self.keeps_thinking)
            if bridged is None:
                hinted = any(self.options.get(hint) for hint in self.model.hints)
                if not (self.model.rerenders or hinted or declined):
                    self.equal("BRIDGE WITH ALL THINKING", None, "a bridge")
                return
        if full.token_ids[: len(had)] == had:
            self.equal("BRIDGE", bridged.token_ids, full.token_ids)
        else:
            self.equal("BRIDGE START", bridged.token_ids[: len(had)], had)
            tail = bridged.token_ids[len(had) :]
            self.equal("BRIDGE END", tail, full.token_ids[-len(tail) :])
        # New tokens belong to the new messages or to none, and older ones to none.
        owners = bridged.message_indices
        assert owners[: len(had)] == [-1] * len(had)
        assert set(owners) <= {*range(len(new)), -1}
        # The words of the new messages are marked, and nothing before them.
        added = slice(len(had) - len(bridged.token_ids), None)
        expected = [i - k - 1 if i is not None and i > k else None for i in words(full)]
        assert words(bridged) == [None] * len(had) + expected[added]
        assert not any(bridged.sampled_mask)
        assert len(bridged.sampled_mask) == len(bridged.token_ids)
        assert bridged.message_roles == [message["role"] for message in new]
        if not (calls and self.model.guesses_cut_calls):
            cut = bridge(completion[:-1])
            # A stop token that begins another message than the next one stays.
            stays = [*had[:-1], *bridged.token_ids[len(had) :]]
            if cut is not None and cut.token_ids != stays:
                self.equal("CUT BRIDGE", cut.token_ids, bridged.token_ids)


def words(rendered: RenderedTokens) -> list[int | None]:
    """The message of every token that is content."""
    tokens = zip(rendered.message_indices, rendered.is_content)
    return [owner if is_content else None for owner, is_content in tokens]


@pytest.mark.parametrize(
    "model, conversation",
    [
        pytest.param(model, name, id=f"{model.name}-{name}")
        for model in MODELS
        for name in CONVERSATIONS
    ],
)
def test_conversation(model, conversation):
    messages, tools, played = CONVERSATIONS[conversation]
    if model.calls_need_null_content:
        messages = [
            {**m, "content": m["content"] or None} if "tool_calls" in m else m
            for m in messages
        ]
    plain = without_reasoning(messages)
    played = played and conversation not in model.not_played
    for player in _players(model):
        player.differs = conversation in model.differs
        raw = bool(RAW & player.options.keys())
        if raw and conversation == "whitespace":
            continue  # text that ends with a newline keeps the tokens it came with
        player.render(messages, tools)
        player.render(messages, tools, prompt=True)
        player.render(plain, tools)
        if played and not raw and player.options != model.changed_later:
            declined = conversation in model.not_bridged
            player.play(plain if player.thinking_is_off else messages, tools, declined)


@pytest.mark.parametrize(
    "model, name",
    [pytest.param(m, name, id=name) for m in MODELS for name in m.same_files],
)
def test_same_files(model, name):
    """These checkpoints need no test of their own."""
    a, b = load_test_tokenizer(model.name), load_test_tokenizer(name)
    text = json.dumps(CONVERSATIONS, ensure_ascii=False)
    assert a.chat_template == b.chat_template
    assert a.encode(text) == b.encode(text)
    a, b = official_tokenizer(model.name), official_tokenizer(name)
    assert a.get_vocab() == b.get_vocab()
