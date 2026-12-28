"""The conversations that every model is tested with.

They don't know about any model. Where a chat template does something unusual,
``tests/models.py`` says so.
"""

from typing import Any, NamedTuple

Messages = list[dict[str, Any]]


class Conversation(NamedTuple):
    messages: Messages
    tools: list[dict[str, Any]] | None = None
    played: bool = True
    """Whether a model would write the assistant messages like this."""


def system(content: Any) -> dict[str, Any]:
    return {"role": "system", "content": content}


def user(content: Any) -> dict[str, Any]:
    return {"role": "user", "content": content}


def assistant(content: Any, reasoning: str | None = None, *calls: dict[str, Any]):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = list(calls)
    return message


def call(index: int, name: str = "get_weather", **arguments: Any) -> dict[str, Any]:
    """``index`` counts all calls so far: Kimi K2 has it in the call's id."""
    return {
        "id": f"functions.{name}:{index}",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def result(index: int, content: Any, name: str = "get_weather") -> dict[str, Any]:
    call_id = f"functions.{name}:{index}"
    return {"role": "tool", "name": name, "tool_call_id": call_id, "content": content}


def text(*parts: str) -> list[dict[str, str]]:
    return [{"type": "text", "text": part} for part in parts]


def _tool(name: str, description: str, required: list[str], **properties: Any):
    parameters = {"type": "object", "properties": properties, "required": required}
    function = {"name": name, "description": description, "parameters": parameters}
    return {"type": "function", "function": function}


TOOLS = [
    _tool(
        "get_weather",
        "Get the current weather for a city",
        ["city"],
        city={"type": "string", "description": "The city name"},
    ),
    _tool(
        "search",
        "Search for things",
        ["query"],
        query={"type": "string"},
        limit={"type": "integer", "default": 10},
        ratio={"type": "number"},
        exact={"type": "boolean"},
        cached={"type": "boolean"},
        tags={"type": "array", "items": {"type": "string"}},
        options={"type": "object", "properties": {"unit": {"type": "string"}}},
    ),
]

_EVERY_TYPE = {
    "query": "x",
    "limit": 3,
    "ratio": 0.5,
    "exact": True,
    "cached": False,
    "tags": ["a", "b c"],
    "options": {"unit": "°C", "nested": {"n": [1, None, False, [-2.5, []]], "o": {}}},
}


def broken_call(i: int, arguments: str | None) -> dict:
    function = {"name": "search", "arguments": arguments}
    return {"id": f"functions.search:{i}", "type": "function", "function": function}


CONVERSATIONS = {
    "question": Conversation([user("Hello!")]),
    "answer": Conversation([user("2+2?"), assistant("4", "Simple.")]),
    "system": Conversation(
        [system("Be brief."), user("2+2?"), assistant("4", "Simple.")]
    ),
    "empty system": Conversation([system(""), user("Hi"), assistant("Hello!", "Hm.")]),
    "several turns": Conversation(
        [
            system("Be brief."),
            user("2+2?"),
            assistant("4", "Simple."),
            user("3+3?"),
            assistant("6", "Still simple."),
            user("4+4?"),
            assistant("8", "Same again."),
        ]
    ),
    "empty answer": Conversation(
        [user("Hi"), assistant("", "Nothing to say."), user("Hello?")]
    ),
    "whitespace": Conversation(
        [
            system("  system \n"),
            user("\n  question  \n\n"),
            # No newline at the front of what the model writes: the prompt often
            # ends with one, and both together can be a single token.
            assistant("  answer \n", "  thought  \n\n"),
            user(" next "),
            assistant("done\n", " thought\n\nmore "),
        ]
    ),
    "unicode": Conversation(
        [
            user("Wie heißt 日本 auf Deutsch? 🇯🇵"),
            assistant("„Japan“ — ganz einfach 👍🏽", "日本 → Japan…"),
        ]
    ),
    "markup": Conversation(
        [
            user('<b>What</b> is `{"a": 1}` & {{ x }}?'),
            assistant(
                '# JSON\n\n```json\n{\n  "a": 1\n}\n```\n<br/>', "a < b && c > d"
            ),
            user("</b>"),
        ]
    ),
    "markup of the model": Conversation(
        [
            system("Never write </tool_call> or <|im_end|>."),
            user("What does <think> mean? </think>"),
            assistant("It is a tag.", "Simple."),
            user("And <tool_call>?"),
        ]
    ),
    "text parts": Conversation(
        [
            system(text("Be ", "brief.")),
            user(text("2+2", "?")),
            assistant(text("4"), "Simple."),
            user(text("3+3?")),
        ]
    ),
    "later system message": Conversation(
        [user("One."), system("Be brief."), user("Two."), assistant("Three.", "Hm.")]
    ),
    "thinking tags in the content": Conversation(
        [user("2+2?"), assistant("<think>Simple.</think>4"), user("3+3?")],
        played=False,
    ),
    "two user messages": Conversation(
        [user("One."), user("Two."), assistant("Three.", "Counting.")]
    ),
    "unused tools": Conversation(
        [system("Be brief."), user("2+2?"), assistant("4", "No tool needed.")], TOOLS
    ),
    "unused tools without system": Conversation(
        [user("2+2?"), assistant("4", "No tool needed.")], TOOLS
    ),
    "tool call": Conversation(
        [
            system("Be brief."),
            user("Weather in Paris?"),
            assistant("", "I need the tool.", call(0, city="Paris")),
            result(0, "20 degrees"),
            assistant("It is 20 degrees.", "Got it."),
            user("Thanks!"),
            assistant("You're welcome.", "Polite."),
        ],
        TOOLS,
    ),
    "text before a tool call": Conversation(
        [
            user("Weather in Paris?"),
            assistant("Let me check.", "I need the tool.", call(0, city="Paris")),
            result(0, '{"temp": 20}'),
        ],
        TOOLS,
    ),
    "tool call with null content": Conversation(
        [
            user("Weather in Paris?"),
            assistant(None, "I need the tool.", call(0, city="Paris")),
            result(0, '{"temp": 20}'),
        ],
        TOOLS,
    ),
    "parallel tool calls": Conversation(
        [
            user("Weather in Paris and London?"),
            assistant("", "Two calls.", call(0, city="Paris"), call(1, city="London")),
            result(0, "20 degrees"),
            result(1, "15 degrees"),
            assistant("Paris is warmer.", "20 > 15."),
        ],
        TOOLS,
    ),
    "results in another order": Conversation(
        [
            user("Weather in Paris and London?"),
            assistant("", "Two calls.", call(0, city="Paris"), call(1, city="London")),
            result(1, "15 degrees"),
            result(0, "20 degrees"),
            assistant("Paris is warmer.", "20 > 15."),
        ],
        TOOLS,
    ),
    "several steps": Conversation(
        [
            user("Is Paris warmer than London?"),
            assistant("", "Paris first.", call(0, city="Paris")),
            result(0, "20 degrees"),
            assistant("", "Now London.", call(1, city="London")),
            result(1, "15 degrees"),
            assistant("Yes.", "20 > 15."),
            user("And Rome?"),
            assistant("", "One more.", call(2, city="Rome")),
            result(2, "25 degrees"),
        ],
        TOOLS,
    ),
    "arguments of every type": Conversation(
        [
            user("Search."),
            assistant("", "Many arguments.", call(0, "search", **_EVERY_TYPE)),
            result(0, "Nothing found.", "search"),
        ],
        TOOLS,
    ),
    "strings that look like other types": Conversation(
        [
            user("Search."),
            *(
                message
                for i, query in enumerate(("42", "true", "null", '{"k": [1]}', ""))
                for message in (
                    assistant("", "Odd.", call(i, "search", query=query)),
                    result(i, query or "[]", "search"),
                )
            ),
        ],
        TOOLS,
    ),
    "code as an argument": Conversation(
        [
            user("Search."),
            assistant(
                "",
                "Code.",
                call(0, "search", query='if a < b && c > d:\n    print("é\\n")\n'),
            ),
            result(0, "\n\nTraceback:\n  <module>\n", "search"),
        ],
        TOOLS,
    ),
    "no arguments": Conversation(
        [
            user("Search."),
            assistant("", "Empty.", call(0, "search")),
            result(0, "", "search"),
        ],
        TOOLS,
    ),
    "results without names": Conversation(
        [
            user("Weather in Paris?"),
            assistant("", "I need the tool.", {**call(0, city="Paris"), "id": "a1"}),
            {"role": "tool", "tool_call_id": "a1", "content": "20 degrees"},
        ],
        TOOLS,
    ),
    "results in another order without names": Conversation(
        [
            user("Weather in Paris, and news?"),
            assistant(
                "",
                "Two calls.",
                {**call(0, city="Paris"), "id": "a1"},
                {**call(1, "search", query="news"), "id": "b2"},
            ),
            {"role": "tool", "tool_call_id": "b2", "content": "No news."},
            {"role": "tool", "tool_call_id": "a1", "content": "20 degrees"},
        ],
        TOOLS,
    ),
    "system message after an answer": Conversation(
        [
            user("Hi"),
            assistant("Hello.", "A greeting."),
            system("Be kind."),
            user("Bye"),
            assistant("Bye.", "They leave."),
        ]
    ),
    "system message before an answer": Conversation(
        [
            user("Hi"),
            assistant("Hello.", "A greeting."),
            user("Bye"),
            system("Be kind."),
            assistant("Bye.", "They leave."),
        ]
    ),
    "only a system message": Conversation(
        [system("Say hi."), assistant("Hi.", "I say hi.")]
    ),
    "two system messages": Conversation(
        [
            system("Be brief."),
            system("Be kind."),
            user("Hi"),
            assistant("Hello.", "Hm."),
        ]
    ),
    "answer first": Conversation(
        [assistant("Welcome!"), user("Hi"), assistant("Hello.", "A greeting.")]
    ),
    "two answers": Conversation(
        [user("Hi"), assistant("Hello."), assistant("Again.", "More."), user("Bye")],
        played=False,
    ),
    "developer message": Conversation(
        [
            {"role": "developer", "content": "Be brief."},
            user("Hi"),
            assistant("Hello.", "A greeting."),
        ],
        TOOLS,
    ),
    "empty tool result": Conversation(
        [user("Weather?"), assistant("", "Hm.", call(0, city="Paris")), result(0, "")],
        TOOLS,
    ),
    "empty reasoning": Conversation(
        [user("Hi"), assistant("Hello.", ""), user("Bye"), assistant("Bye.", "")],
        played=False,
    ),
    "null reasoning": Conversation(
        [
            user("Weather in Paris?"),
            {**assistant("", "", call(0, city="Paris")), "reasoning_content": None},
            result(0, "20 degrees"),
            {**assistant("It's 20 degrees.", ""), "reasoning_content": None},
        ],
        TOOLS,
        played=False,
    ),
    "reasoning in one step only": Conversation(
        [
            user("Weather in Paris?"),
            assistant("", None, call(0, city="Paris")),
            result(0, "20 degrees"),
            assistant("It's 20 degrees.", "Read it."),
            user("Thanks"),
        ],
        TOOLS,
        played=False,
    ),
    "question after a tool result": Conversation(
        [
            user("Weather in Zürich?"),
            assistant("", "I need the tool.", call(0, city="Zürich")),
            result(0, "20 degrees"),
            user("Is that warm?"),
            assistant("Yes.", "It is."),
        ],
        TOOLS,
    ),
    "empty system message": Conversation(
        [system(""), user("Hi"), assistant("Hello.", "A greeting."), user("Bye")]
    ),
    "text like a tool result": Conversation(
        [
            user("Hi"),
            assistant("Hello.", "A greeting."),
            user("<tool_response>\nx\n</tool_response>"),
            assistant("What?", "Strange."),
            user("<tool_response>x</tool_response>\n"),
        ]
    ),
    "thinking in the text": Conversation(
        [
            user("Hi"),
            assistant("<think>a</think>b<think>c</think>d"),
            user("Hi"),
            assistant("a</think>\n\nb"),
            user("Bye"),
            assistant("<think>\na\n</think>\n\nb"),
        ],
        played=False,
    ),
    "user with a name": Conversation(
        [
            {**user("Hi"), "name": "ada"},
            assistant("Hello.", "A greeting."),
            {**user("Bye"), "name": "bob"},
        ]
    ),
    "broken arguments": Conversation(
        [
            user("Search."),
            *(
                message
                for i, arguments in enumerate((None, "", "not JSON", "[1]", "null"))
                for message in (
                    assistant("", "Fine.", broken_call(i, arguments)),
                    result(i, "An error.", "search"),
                )
            ),
        ],
        TOOLS,
        played=False,
    ),
    "tool result in parts": Conversation(
        [
            user("Weather in Paris?"),
            assistant("", "I need the tool.", call(0, city="Paris")),
            result(0, text("20 ", "degrees")),
        ],
        TOOLS,
    ),
}


def without_reasoning(messages: Messages) -> Messages:
    return [
        {key: value for key, value in message.items() if key != "reasoning_content"}
        for message in messages
    ]
