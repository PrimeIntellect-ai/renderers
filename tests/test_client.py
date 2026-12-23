import asyncio
import itertools
import base64
import copy
import json

import httpx
import numpy as np
import pytest
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)

from renderers import MalformedGenerateResponseError
from renderers.base import (
    ParsedResponse,
    ParsedToolCall,
    RenderedTokens,
    ToolCallParseStatus,
)
from renderers.client import (
    _content_parts,
    _resolve_max_prompt_len,
    _parse_compact_logprobs,
    _parse_completion_top_logprobs,
    _parse_replayed_support,
    generate,
    parse_generate_response,
)


def _compact_choice(choice):
    entries = choice["logprobs"]["content"]
    ids, values, offsets = [], [], [0]
    for entry in entries:
        # Flat vLLM storage retains the sampled token even when it repeats in top-k.
        for candidate in [entry, *entry.get("top_logprobs", [])]:
            ids.append(
                candidate["token_id"]
                if "token_id" in candidate
                else int(candidate["token"].removeprefix("token_id:"))
            )
            values.append(candidate["logprob"])
        offsets.append(len(ids))
    raw = (
        np.asarray(ids, dtype="<u4").tobytes()
        + np.asarray(values, dtype="<f4").tobytes()
    )
    return {
        **choice,
        "logprobs": None,
        "compact_logprobs": {
            "data": base64.b64encode(raw).decode("ascii"),
            "format": "u32-f32-le-v1",
            "offsets": offsets,
            "num_top_logprobs": max(
                (len(e.get("top_logprobs", [])) for e in entries), default=0
            ),
        },
    }


def _parse_test_head(choice, sampled, k, compact):
    if compact:
        _, ids, logprobs = _parse_compact_logprobs(_compact_choice(choice), sampled, k)
        return ids, logprobs
    return _parse_completion_top_logprobs(choice, sampled, k)


def _replayed_choice(rows, sampled):
    """A paired replay response: each row's kept ids and their sampler probabilities."""
    ids = np.asarray([i for row in rows for i, _ in row], dtype=np.int32)
    counts = np.asarray([len(row) for row in rows], dtype=np.int32)
    values = np.log(np.asarray([p for row in rows for _, p in row], dtype=np.float32))
    return {
        "token_ids": sampled,
        "compact_logprobs": {
            "data": base64.b64encode(
                ids.astype("<u4").tobytes() + values.astype("<f4").tobytes()
            ).decode("ascii"),
            "format": "u32-f32-le-v1",
            "offsets": [0, *np.cumsum(counts).tolist()],
            "num_top_logprobs": int(counts.max(initial=0)),
        },
        "sampling_mask": {
            name: {
                "data": base64.b64encode(array.tobytes()).decode(),
                "shape": [len(array)],
                "dtype": "int32",
            }
            for name, array in (("ids", ids), ("counts", counts))
        },
    }


@pytest.mark.parametrize(
    "error", [None, "mass", "unsampled", "duplicate", "mask", "empty"]
)
def test_replayed_support_keeps_the_recorded_mask_with_its_probabilities(error):
    rows = [[(3, 0.2), (1, 0.6), (2, 0.2)], [(9, 1.0)]]
    sampled = [3, 9]
    if error == "mass":
        rows[0][1] = (1, 0.5)
    elif error == "unsampled":
        sampled = [4, 9]
    elif error == "duplicate":
        rows[0] = [(3, 0.2), (1, 0.6), (3, 0.2)]
    choice = _replayed_choice(rows, sampled)
    if error == "mask":
        choice["sampling_mask"] = _replayed_choice(
            [[(3, 0.2), (1, 0.6), (5, 0.2)], [(9, 1.0)]], sampled
        )["sampling_mask"]
    elif error == "empty":
        choice = _replayed_choice([], [])
    if error not in (None, "empty"):
        with pytest.raises(MalformedGenerateResponseError):
            _parse_replayed_support(choice, sampled)
        return
    logprobs, support = _parse_replayed_support(choice, choice["token_ids"])
    expected = [] if error == "empty" else [0.2, 1.0]
    np.testing.assert_allclose(np.exp(logprobs), expected, rtol=1e-6)
    assert support["replayed"]
    assert support["ids"].tolist() == [i for row in rows for i, _ in row] * (not error)
    assert support["counts"].tolist() == [len(row) for row in rows] * (not error)
    assert len(support["logprobs"]) == len(support["ids"])


@pytest.mark.parametrize(
    "update",
    [
        {"format": "unknown"},
        {"offsets": None},
        {"offsets": []},
        {"offsets": [1, 2]},
        {"offsets": [0, 0]},
        {"offsets": [0, -1]},
        {"offsets": [False, 1]},
        {"offsets": [0, 1.5]},
        {"offsets": [0, 100]},
        {"num_top_logprobs": True},
        {"num_top_logprobs": -2},
        {"data": "?"},
        {"data": None},
        {"data": ""},
    ],
)
def test_compact_logprobs_reject_malformed_payload(update):
    choice = _compact_choice(
        {"logprobs": {"content": [{"token": "token_id:7", "logprob": -0.1}]}}
    )
    choice["compact_logprobs"].update(update)
    with pytest.raises(MalformedGenerateResponseError):
        _parse_compact_logprobs(choice, [7], None)


@pytest.mark.parametrize(
    "logprob", [float("nan"), float("inf"), float("-inf"), 0.1, -9999.0]
)
def test_compact_logprobs_require_valid_sampled_evidence(logprob):
    choice = _compact_choice(
        {"logprobs": {"content": [{"token": "token_id:7", "logprob": logprob}]}}
    )
    with pytest.raises(MalformedGenerateResponseError):
        _parse_compact_logprobs(choice, [7], None)
    choice = _compact_choice(
        {"logprobs": {"content": [{"token": "token_id:7", "logprob": -0.1}]}}
    )
    with pytest.raises(MalformedGenerateResponseError, match="Missing compact sampled"):
        _parse_compact_logprobs(choice, [8], None)


def test_parse_generate_response_routed_experts_survive_deepcopy():
    # verifiers deep-copies each response before its response interceptors and stops;
    # a memoryview in routed_experts made every call fail with "cannot pickle".
    payload = parse_generate_response(
        json.dumps(
            {
                "choices": [
                    {
                        "routed_experts": {
                            "data": base64.b64encode(b"\x01\x02").decode("ascii"),
                            "shape": [2, 1, 1],
                        }
                    }
                ]
            },
            separators=(",", ":"),
        ).encode()
    )
    assert isinstance(payload["choices"][0]["routed_experts"]["data"], bytes)
    copied = copy.deepcopy(payload)
    data = copied["choices"][0]["routed_experts"]["data"]
    assert base64.b64decode(data) == b"\x01\x02"


@pytest.mark.parametrize("separators", [(",", ":"), (", ", ": ")])
def test_parse_generate_response_preserves_multiple_compact_choices(separators):
    choices = [
        _compact_choice(
            {
                "logprobs": {"content": [{"token": f"token_id:{i}", "logprob": -0.5}]},
                "routed_experts": {
                    "data": base64.b64encode(bytes([i])).decode("ascii"),
                    "shape": [1, 1, 1],
                },
            }
        )
        for i in (7, 8)
    ]
    choices.append(_compact_choice({"logprobs": {"content": []}}))
    payload = parse_generate_response(
        json.dumps({"choices": choices}, separators=separators).encode(),
    )
    for i, choice in zip((7, 8), payload["choices"]):
        sampled, top_ids, top_logprobs = _parse_compact_logprobs(choice, [i], None)
        assert sampled.dtype == np.float32 and sampled.tolist() == [-0.5]
        assert top_ids is None and top_logprobs is None
        assert base64.b64decode(choice["routed_experts"]["data"]) == bytes([i])
    sampled, top_ids, top_logprobs = _parse_compact_logprobs(
        payload["choices"][2], [], 2
    )
    assert sampled.tolist() == [] and top_ids == [] and top_logprobs == []


def test_compact_sampler_draws_keep_repeats():
    choice = _compact_choice(
        {
            "logprobs": {
                "content": [
                    {
                        "token": "token_id:7",
                        "logprob": -2.0,
                        "top_logprobs": [
                            {"token": f"token_id:{i}", "logprob": p}
                            for i, p in [(1, -0.1), (1, -0.1), (7, -2.0)]
                        ],
                    }
                ]
            }
        }
    )
    choice["compact_logprobs"]["samples"] = True
    sampled, ids, logprobs = _parse_compact_logprobs(choice, [7], 3)
    assert sampled.tolist() == [-2.0]
    assert ids == [[1, 1, 7]]
    assert np.allclose(logprobs, [[-0.1, -0.1, -2.0]])


@pytest.mark.parametrize("sampled", [1, 3, 5])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize(
    "probabilities, expected_ids",
    [
        ({1: 0.6, 2: 0.25, 3: 0.1, 4: 0.04, 5: 0.01}, [1, 2]),
        ({1: 0.4, 2: 0.2, 3: 0.2, 4: 0.1, 5: 0.1}, [1]),
    ],
)
def test_top_logprobs_head_is_independent_of_sampled_action(
    sampled, probabilities, expected_ids, compact
):
    import math

    order = [sampled, *[i for i in probabilities if i != sampled]][:4]
    entry = {
        "token": f"token_id:{sampled}",
        "logprob": math.log(probabilities[sampled]),
        "top_logprobs": [
            {"token": f"token_id:{i}", "logprob": math.log(probabilities[i])}
            for i in order
        ],
    }
    ids, logprobs = _parse_test_head(
        {"logprobs": {"content": [entry]}}, [sampled], 2, compact
    )
    assert ids == [expected_ids]
    np.testing.assert_allclose(
        np.exp(logprobs), [[probabilities[i] for i in expected_ids]]
    )

    entry["top_logprobs"] = entry["top_logprobs"][:2]
    with pytest.raises(MalformedGenerateResponseError, match="fewer top logprobs"):
        _parse_test_head({"logprobs": {"content": [entry]}}, [sampled], 2, compact)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("error", [None, "missing", "mass", "mask"])
def test_top_logprobs_preserve_complete_replay_support(packed, error):
    import math

    probabilities = {1: 0.6, 2: 0.2, 3: 0.2}
    if error == "mass":
        probabilities[1] = 0.5
    entry = {
        "token": "token_id:3",
        "logprob": math.log(probabilities[3]),
        "top_logprobs": [
            {"token": f"token_id:{i}", "logprob": math.log(p)}
            for i, p in probabilities.items()
            if error != "missing" or i != 2
        ],
    }
    support = [1, 2] if error == "mask" else [3, 1, 2]
    mask = [support]
    if packed:
        mask = {
            name: {
                "data": base64.b64encode(np.asarray(values, dtype=np.int32)).decode(),
                "shape": [len(values)],
                "dtype": "int32",
            }
            for name, values in (("ids", support), ("counts", [len(support)]))
        }
    choice = {"logprobs": {"content": [entry]}, "sampling_mask": mask}
    if error is not None:
        with pytest.raises(MalformedGenerateResponseError):
            _parse_completion_top_logprobs(choice, [3], 2)
    else:
        ids, logprobs = _parse_completion_top_logprobs(choice, [3], 2)
        assert ids == [[1, 2, 3]]
        np.testing.assert_allclose(np.exp(logprobs), [[0.6, 0.2, 0.2]])


@pytest.mark.parametrize("compact", [False, True])
def test_top_logprobs_preserve_filtered_candidates(compact):
    entry = {
        "token": "token_id:1",
        "logprob": -0.5,
        "top_logprobs": [
            {"token": f"token_id:{i}", "logprob": p}
            for i, p in [(1, -0.5), (2, -2.0), (3, -9999.0)]
        ],
    }
    choice = {"logprobs": {"content": [entry]}}
    assert _parse_test_head(choice, [1], 1, compact) == ([[1]], [[-0.5]])
    entry["top_logprobs"][0]["logprob"] = -0.6
    with pytest.raises(MalformedGenerateResponseError, match="disagree"):
        _parse_test_head(choice, [1], 1, compact)


class _FakeRenderer:
    def render(self, messages, *, tools=None, add_generation_prompt=False):
        assert messages == [{"role": "user", "content": "hi"}]
        assert tools == [{"type": "function", "function": {"name": "echo"}}]
        assert add_generation_prompt is True
        # Populate the full attribution surface so the test can verify
        # ``generate`` threads it through to the result dict unchanged.
        return RenderedTokens(
            token_ids=[1, 2, 3],
            message_indices=[0, 0, -1],
            sampled_mask=[False, False, False],
            is_content=[False, True, False],
            message_roles=["user"],
        )

    def render_ids(self, messages, *, tools=None, add_generation_prompt=False):
        return self.render(
            messages, tools=tools, add_generation_prompt=add_generation_prompt
        ).token_ids

    def get_stop_token_ids(self):
        return [99]

    def parse_response(
        self, completion_ids: list[int], *, tools=None, prompt_ids=None
    ) -> ParsedResponse:
        assert completion_ids == [7, 8]
        # Stores tools so tests can assert the client plumbed them through.
        self._last_parse_tools = tools
        return ParsedResponse(
            content="done",
            reasoning_content="think",
            tool_calls=[
                ParsedToolCall(
                    raw='{"name": "echo", "arguments": {"text": "hello"}}',
                    name="echo",
                    arguments={"text": "hello"},
                    status=ToolCallParseStatus.OK,
                )
            ],
        )


class _FakeClient:
    """Mocks AsyncOpenAI's `.post()`. The renderer client builds an absolute
    URL off ``client.base_url``, so we expose one that includes the /v1 suffix
    the OpenAI SDK normally appends."""

    def __init__(self):
        self.calls = []
        self.base_url = "http://fake-host:8000/v1"
        self.usage = None
        routed_experts = np.array([[[1]], [[2]]], dtype=np.uint8)
        self.choice = {
            "index": 0,
            "token_ids": [7, 8],
            "logprobs": {
                "content": [
                    {"token": "token_id:7", "logprob": -0.1},
                    {"token": "token_id:8", "logprob": -0.2},
                ]
            },
            "finish_reason": "stop",
            "routed_experts": {
                "data": base64.b64encode(routed_experts.tobytes()).decode("ascii"),
                "shape": list(routed_experts.shape),
            },
        }

    async def post(self, path, *, cast_to=dict, body=None, options=None):
        self.calls.append(
            {"path": path, "cast_to": cast_to, "body": body, "options": options}
        )
        payload = {
            "request_id": "gen-test",
            "choices": [self.choice],
        }
        if self.usage is not None:
            payload["usage"] = self.usage
        if body and body.get("content_parts"):
            payload["prompt_token_ids"] = [1, 2, 2, 3]
            payload["mm_placeholders"] = {"image": [{"offset": 1, "length": 2}]}
        return httpx.Response(
            200,
            content=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        )


def _run_generate(client, renderer=None):
    return asyncio.run(
        generate(
            client=client,
            renderer=renderer or _FakeRenderer(),
            messages=[{"role": "user", "content": "hi"}],
            model="test-model",
            tools=[{"type": "function", "function": {"name": "echo"}}],
        )
    )


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 2},
            "completion_tokens_details": {"reasoning_tokens": 1},
        },
    ],
)
@pytest.mark.parametrize("head_size", [None, 2])
@pytest.mark.parametrize("transport", ["native", "compact", "opt_out"])
@pytest.mark.parametrize("numeric_ids", [False, True])
def test_generate_builds_request_body_and_parses_response(
    usage, head_size, transport, numeric_ids
):
    client = _FakeClient()
    client.usage = usage
    renderer = _FakeRenderer()
    sampling_params = {"temperature": 0.3, "max_tokens": 7, "min_tokens": 2}
    if head_size is not None:
        sampling_params["logprobs"] = head_size
        for entry in client.choice["logprobs"]["content"]:
            entry["top_logprobs"] = [
                {"token": entry["token"], "logprob": entry["logprob"]},
                {"token": "token_id:20", "logprob": -4.0},
                {"token": "token_id:21", "logprob": -5.0},
                {"token": "token_id:22", "logprob": -6.0},
            ]
    if numeric_ids:
        for entry in client.choice["logprobs"]["content"]:
            for candidate in [entry, *entry.get("top_logprobs", [])]:
                candidate["token_id"] = int(candidate.pop("token")[9:])
    extra_args = (
        {"prl_compact_logprobs": False, "custom_arg": 7}
        if transport == "opt_out"
        else None
    )
    if extra_args is not None:
        sampling_params["extra_args"] = extra_args
    if head_size is not None and transport == "compact":
        client.choice = _compact_choice(client.choice)

    result = asyncio.run(
        generate(
            client=client,
            renderer=renderer,
            messages=[{"role": "user", "content": "hi"}],
            model="test-model",
            tools=[{"type": "function", "function": {"name": "echo"}}],
            sampling_params=sampling_params,
            cache_salt="ckpt-42",
        )
    )

    # The client must plumb `tools` through to parse_response so XML-style
    # parsers can preserve declared-string args verbatim.
    assert renderer._last_parse_tools == [
        {"type": "function", "function": {"name": "echo"}}
    ]

    assert len(client.calls) == 1
    # /inference/v1/generate is mounted at the server root, so we post to
    # an absolute URL stripped of the OpenAI SDK's automatic /v1 prefix.
    assert client.calls[0]["path"] == "http://fake-host:8000/inference/v1/generate"
    assert client.calls[0]["cast_to"] is httpx.Response
    assert client.calls[0]["body"] == {
        "model": "test-model",
        "token_ids": [1, 2, 3],
        "cache_salt": "ckpt-42",
        "sampling_params": {
            "temperature": 0.3,
            "max_tokens": 7,
            "min_tokens": 2,
            "stop_token_ids": [99],
            "logprobs": head_size + 2 if head_size is not None else 1,
            **(
                {
                    "extra_args": {"prl_compact_logprobs": True},
                }
                if head_size
                else {}
            ),
            **({"extra_args": extra_args} if extra_args is not None else {}),
            "skip_special_tokens": False,
        },
    }
    # finish_reason promoted from "stop" → "tool_calls" because the renderer
    # extracted at least one well-formed tool call client-side.
    assert result["finish_reason"] == "tool_calls"
    assert result["content"] == "done"
    assert result["reasoning_content"] == "think"
    assert result["prompt_ids"] == [1, 2, 3]
    assert result["completion_ids"] == [7, 8]
    np.testing.assert_allclose(result["completion_logprobs"], [-0.1, -0.2])
    if head_size is not None:
        support = result["sampler_support"]
        assert not support["replayed"]
        assert support["ids"].tolist() == [7, 20, 8, 20]
        assert support["counts"].tolist() == [2, 2]
        np.testing.assert_allclose(support["logprobs"], [-0.1, -4.0, -0.2, -4.0])
    else:
        assert result["sampler_support"] is None
    if extra_args is not None:
        assert extra_args == {"prl_compact_logprobs": False, "custom_arg": 7}
    assert result["routed_experts"]["shape"] == [2, 1, 1]
    assert isinstance(result["routed_experts"]["data"], bytes)
    assert result["routed_experts"]["data"] == base64.b64encode(b"\x01\x02")
    assert result["multi_modal_data"] is None
    assert result["request_id"] == "gen-test"
    # Without engine usage, the counts come from the token ids.
    token_usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    assert result["usage"] == (usage or token_usage)
    # Per-token attribution from the renderer surfaces on the result so
    # downstream consumers (verifiers RendererClient → prime-rl) can
    # build selective loss masks without a second render pass.
    attr = result["prompt_attribution"]
    assert attr is not None
    assert isinstance(attr, RenderedTokens)
    assert attr.token_ids == [1, 2, 3]
    assert attr.is_content == [False, True, False]
    assert attr.sampled_mask == [False, False, False]
    assert attr.message_indices == [0, 0, -1]
    assert attr.message_roles == ["user"]
    assert len(result["tool_calls"]) == 1
    tc = result["tool_calls"][0]
    assert tc.name == "echo"
    assert tc.arguments == {"text": "hello"}
    assert tc.status == ToolCallParseStatus.OK


def test_generate_process_multimodal_false_sends_content_parts():
    class DeferredMultimodalRenderer(_FakeRenderer):
        supports_process_multimodal = True

        def render(
            self,
            messages,
            *,
            tools=None,
            add_generation_prompt=False,
            process_multimodal=True,
        ):
            assert process_multimodal is False
            return RenderedTokens(token_ids=[1, 2, 3])

    client = _FakeClient()
    image_url = "data:image/png;base64,aW1hZ2U="
    result = asyncio.run(
        generate(
            client=client,
            renderer=DeferredMultimodalRenderer(),
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "look"},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
            model="test-model",
            process_multimodal=False,
        )
    )

    body = client.calls[0]["body"]
    assert body["content_parts"] == [{"type": "image_url", "url": image_url}]
    assert body["return_token_ids"] is True
    assert "features" not in body
    assert result["renderer_prompt_ids"] == [1, 2, 3]
    assert result["prompt_ids"] == [1, 2, 2, 3]
    assert result["mm_placeholders"] == {"image": [{"offset": 1, "length": 2}]}


def test_content_parts_of_every_spelling():
    url = "https://example.invalid/a.png"
    parts = [
        {"type": "text", "text": "look"},
        {"type": "image", "image": url},
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "input_image", "image_url": url},
        {"type": "input_image", "input_image": {"url": url}},
        {"type": "audio_url", "audio_url": {"url": "https://example.invalid/a.wav"}},
        {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "mp3"}},
    ]
    messages = [{"role": "user", "content": parts}]
    assert _content_parts(messages, renderer=_FakeRenderer()) == [
        *[{"type": "image_url", "url": url}] * 4,
        {"type": "audio_url", "url": "https://example.invalid/a.wav"},
        {"type": "audio_url", "url": "data:audio/mp3;base64,UklGRg=="},
    ]


def test_generate_rejects_missing_completion_logprobs_before_parsing():
    client = _FakeClient()
    client.choice.pop("logprobs")
    renderer = _FakeRenderer()

    with pytest.raises(
        MalformedGenerateResponseError,
        match=r"choice\.logprobs must be an object",
    ):
        _run_generate(client, renderer)

    assert not hasattr(renderer, "_last_parse_tools")


@pytest.mark.parametrize(
    "entry",
    [
        {"token": "token_id:7"},
        {"token": "token_id:7", "logprob": None},
        {"token": "token_id:7", "logprob": "-0.1"},
        {"token": "token_id:7", "logprob": True},
    ],
    ids=["missing", "null", "string", "boolean"],
)
def test_generate_rejects_non_numeric_completion_logprobs(entry):
    client = _FakeClient()
    client.choice["logprobs"]["content"][0] = entry

    with pytest.raises(
        MalformedGenerateResponseError,
        match=r"content\[0\]\.logprob must be a number",
    ):
        _run_generate(client)


def test_generate_rejects_completion_logprob_count_mismatch():
    client = _FakeClient()
    client.choice["logprobs"]["content"] = [{"token": "token_id:7", "logprob": -0.1}]

    with pytest.raises(
        MalformedGenerateResponseError,
        match=r"completion token count \(2\) does not match logprob count \(1\)",
    ):
        _run_generate(client)


@pytest.mark.parametrize("logprob", [float("nan"), float("inf"), float("-inf")])
def test_generate_rejects_non_finite_completion_logprobs(logprob):
    client = _FakeClient()
    client.choice["logprobs"]["content"][0]["logprob"] = logprob

    with pytest.raises(
        MalformedGenerateResponseError,
        match=r"content\[0\]\.logprob must be finite",
    ):
        _run_generate(client)


def test_generate_rejects_vllm_missing_logprob_sentinel():
    client = _FakeClient()
    client.choice["logprobs"]["content"][0]["logprob"] = -9999.0

    with pytest.raises(
        MalformedGenerateResponseError,
        match=r"does not contain sampling evidence",
    ):
        _run_generate(client)


@pytest.mark.parametrize(
    "identity",
    [
        {"token": "token_id:8"},
        {"token_id": 8},
        {"token_id": True},
        {"token_id": -1},
        {"token_id": "7"},
        {"token_id": None},
    ],
)
def test_generate_rejects_logprob_token_id_mismatch(identity):
    client = _FakeClient()
    client.choice["logprobs"]["content"][0].update(identity)

    with pytest.raises(
        MalformedGenerateResponseError,
        match=r"content\[0\]\.token must be 'token_id:7'",
    ):
        _run_generate(client)


def test_generate_preserves_zero_completion_logprob():
    client = _FakeClient()
    client.choice["logprobs"]["content"][0]["logprob"] = 0.0

    result = _run_generate(client)

    assert result["completion_logprobs"] == pytest.approx([0.0, -0.2])


def test_generate_reads_packed_completion_logprobs():
    client = _FakeClient()
    client.choice.pop("logprobs")
    values = np.array([-0.1, 0.0], dtype=np.float32)
    client.choice["completion_logprobs"] = {
        "data": base64.b64encode(values.tobytes()).decode(),
        "shape": [2],
        "dtype": "float32",
    }

    result = _run_generate(client)

    assert result["completion_logprobs"].dtype == np.float32
    assert result["completion_logprobs"].tolist() == values.tolist()

    client.choice["completion_logprobs"]["data"] = base64.b64encode(
        np.array([-0.1, -9999.0], dtype=np.float32).tobytes()
    ).decode()
    with pytest.raises(MalformedGenerateResponseError, match="missing"):
        _run_generate(client)

    client.choice["completion_logprobs"]["data"] = base64.b64encode(
        np.array([-0.1, np.inf], dtype=np.float32).tobytes()
    ).decode()
    with pytest.raises(MalformedGenerateResponseError, match="non-finite"):
        _run_generate(client)


class _MalformedToolRenderer(_FakeRenderer):
    """Returns only a malformed tool-call attempt — finish_reason must stay "stop"."""

    def parse_response(
        self, completion_ids: list[int], *, tools=None, prompt_ids=None
    ) -> ParsedResponse:
        return ParsedResponse(
            content="",
            reasoning_content=None,
            tool_calls=[
                ParsedToolCall(
                    raw='{"name": "echo", broken',
                    status=ToolCallParseStatus.INVALID_JSON,
                )
            ],
        )


def test_generate_does_not_promote_finish_reason_for_malformed_tool_calls():
    """A malformed tool-call attempt must NOT promote finish_reason to
    "tool_calls" — only well-formed (status=OK) calls qualify. The
    malformed attempt is still preserved in ``tool_calls`` for verifier
    inspection, but the agent loop should not treat the turn as a
    successful tool invocation.
    """
    client = _FakeClient()
    result = asyncio.run(
        generate(
            client=client,
            renderer=_MalformedToolRenderer(),
            messages=[{"role": "user", "content": "hi"}],
            model="test-model",
            tools=[{"type": "function", "function": {"name": "echo"}}],
        )
    )
    assert result["finish_reason"] == "stop"
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0].status == ToolCallParseStatus.INVALID_JSON


class _NoRenderRenderer(_FakeRenderer):
    def render(self, messages, *, tools=None, add_generation_prompt=False):
        raise AssertionError("prebuilt prompt ids should skip render")

    def render_ids(self, messages, *, tools=None, add_generation_prompt=False):
        raise AssertionError("prebuilt prompt ids should skip render_ids")


def test_generate_uses_prebuilt_prompt_ids_without_rendering():
    client = _FakeClient()

    result = asyncio.run(
        generate(
            client=client,
            renderer=_NoRenderRenderer(),
            messages=[{"role": "user", "content": "hi"}],
            model="test-model",
            prompt_ids=[11, 12, 13],
        )
    )

    assert client.calls[0]["body"]["token_ids"] == [11, 12, 13]
    assert result["prompt_ids"] == [11, 12, 13]
    # Pre-built prompt without explicit attribution → ``None`` carried
    # through. Consumers fall back to whatever attribution-free path
    # they have (e.g. uniform completion mask).
    assert result["prompt_attribution"] is None


def test_generate_threads_prompt_attribution_through_prebuilt_prompt_path():
    """When the caller passes both ``prompt_ids`` and ``prompt_attribution``
    (the multi-turn bridge path in verifiers), ``generate`` must thread
    the attribution through to the result dict unchanged — no re-rendering,
    no per-token reshuffling. Lets downstream consumers carry the
    renderer's body/scaffold cut into the trajectory step without an
    extra render pass."""
    client = _FakeClient()
    # Caller-supplied attribution; mirrors what
    # ``RendererClient._get_incremental_prompt_ids`` returns from the
    # bridge_to_next_turn output.
    supplied = RenderedTokens(
        token_ids=[11, 12, 13],
        message_indices=[-1, 0, 0],
        sampled_mask=[False, False, False],
        is_content=[False, True, True],
        message_roles=["tool"],
    )

    result = asyncio.run(
        generate(
            client=client,
            renderer=_NoRenderRenderer(),
            messages=[{"role": "user", "content": "hi"}],
            model="test-model",
            prompt_ids=[11, 12, 13],
            prompt_attribution=supplied,
        )
    )

    # Exact passthrough — same object, no copy / no transform.
    assert result["prompt_attribution"] is supplied


# ---------------------------------------------------------------------------
# Multimodal features payload.
# ---------------------------------------------------------------------------


@pytest.mark.model
@pytest.mark.multimodal
@pytest.mark.parametrize(
    "model_id,renderer_class_path",
    [
        ("Qwen/Qwen3-VL-4B-Instruct", "renderers.qwen3_vl:Qwen3VLRenderer"),
        ("Qwen/Qwen3.5-2B", "renderers.qwen35:Qwen35Renderer"),
        ("Qwen/Qwen3.8-27B", "renderers.qwen38:Qwen38Renderer"),
        ("Qwen/Qwen3.8-Flash-Next", "renderers.qwen38:Qwen38Renderer"),
    ],
    ids=["qwen3_vl", "qwen35", "qwen38", "qwen38_flash_next"],
)
def test_generate_serializes_multimodal_features_for_qwen_vl_family(
    model_id, renderer_class_path
):
    """When the renderer emits ``MultiModalData``, ``generate`` translates
    it into vLLM's ``features`` payload (mm_hashes + mm_placeholders +
    base64-encoded kwargs_data) and sticks it in the request body. Covers
    every renderer routed through ``_build_qwen_vl_features``."""
    import importlib

    pytest.importorskip("torch")
    pytest.importorskip("vllm", reason="vllm needed for features serialization")

    import torch as _torch

    from renderers.base import MultiModalData, PlaceholderRange
    from tests.model_assets import load_test_tokenizer as load_tokenizer

    mod_name, cls_name = renderer_class_path.split(":")
    renderer_cls = getattr(importlib.import_module(mod_name), cls_name)

    # Build a minimal real renderer so type dispatch in
    # _build_mm_features hits the qwen branch. The tokenizer is only
    # touched in __init__ to grab special-token ids; render() / etc.
    # aren't called here because we pre-supply prompt_ids + mm_data.
    tokenizer = load_tokenizer(model_id)
    renderer = renderer_cls(tokenizer)

    # Two synthetic 1×2×2 images. Field factory expects pixel_values
    # shape ``(sum_HW, embed_dim)`` and grid_thw shape ``(N, 3)``; the
    # values themselves don't matter for the encoding round-trip.
    mm_data = MultiModalData(
        mm_hashes={"image": ["aaa", "bbb"]},
        mm_placeholders={
            "image": [
                PlaceholderRange(offset=5, length=1),
                PlaceholderRange(offset=10, length=1),
            ]
        },
        mm_items={
            "image": [
                {
                    "pixel_values": _torch.zeros(4, 8, dtype=_torch.float32),
                    "image_grid_thw": _torch.tensor([[1, 2, 2]], dtype=_torch.int64),
                },
                {
                    "pixel_values": _torch.zeros(4, 8, dtype=_torch.float32),
                    "image_grid_thw": _torch.tensor([[1, 2, 2]], dtype=_torch.int64),
                },
            ],
        },
    )

    client = _FakeClient()
    asyncio.run(
        generate(
            client=client,
            renderer=renderer,
            messages=[],
            model="qwen3-vl",
            prompt_ids=list(range(20)),
            multi_modal_data=mm_data,
            sampling_params={"max_tokens": 4},
        )
    )

    body = client.calls[0]["body"]
    assert "features" in body, "multimodal call should attach features"
    features = body["features"]
    assert features["mm_hashes"] == {"image": ["aaa", "bbb"]}
    assert features["mm_placeholders"] == {
        "image": [{"offset": 5, "length": 1}, {"offset": 10, "length": 1}],
    }
    assert "kwargs_data" in features
    assert features["kwargs_data"] is not None
    assert "image" in features["kwargs_data"]
    assert len(features["kwargs_data"]["image"]) == 2
    # Items are base64 strings (encode_mm_kwargs_item output).
    for item in features["kwargs_data"]["image"]:
        assert isinstance(item, str) and len(item) > 0


@pytest.mark.model
@pytest.mark.multimodal
def test_generate_serializes_multimodal_features_for_gemma4():
    """Gemma 4's HF image positions are translated to vLLM's field name."""
    pytest.importorskip("torch")
    pytest.importorskip("vllm", reason="vllm needed for features serialization")

    import torch as _torch

    from renderers.base import MultiModalData, PlaceholderRange
    from renderers.gemma4 import Gemma4Renderer
    from tests.model_assets import load_test_tokenizer as load_tokenizer

    renderer = Gemma4Renderer(load_tokenizer("google/gemma-4-31B-it"))
    mm_data = MultiModalData(
        mm_hashes={"image": ["aaa", "bbb"]},
        mm_placeholders={
            "image": [
                PlaceholderRange(offset=5, length=2),
                PlaceholderRange(offset=12, length=2),
            ]
        },
        mm_items={
            "image": [
                {
                    "pixel_values": _torch.zeros(1, 4, 8),
                    "image_position_ids": _torch.zeros(1, 4, 2, dtype=_torch.int64),
                },
                {
                    "pixel_values": _torch.zeros(1, 4, 8),
                    "image_position_ids": _torch.zeros(1, 4, 2, dtype=_torch.int64),
                },
            ]
        },
    )

    client = _FakeClient()
    asyncio.run(
        generate(
            client=client,
            renderer=renderer,
            messages=[],
            model="gemma4",
            prompt_ids=list(range(20)),
            multi_modal_data=mm_data,
            sampling_params={"max_tokens": 4},
        )
    )

    features = client.calls[0]["body"]["features"]
    assert features["mm_hashes"] == {"image": ["aaa", "bbb"]}
    assert features["mm_placeholders"] == {
        "image": [
            {"offset": 5, "length": 2},
            {"offset": 12, "length": 2},
        ]
    }
    assert len(features["kwargs_data"]["image"]) == 2
    assert all(
        isinstance(item, str) and item for item in features["kwargs_data"]["image"]
    )


def test_generate_serializes_nemotron_dynamic_image_features():
    pytest.importorskip("torch")
    pytest.importorskip("vllm", reason="vllm needed for features serialization")

    from vllm.entrypoints.scale_out.token_in_token_out.mm_serde import (
        decode_mm_kwargs_item,
    )
    from vllm.model_executor.models.nano_nemotron_vl import NemotronH_Nano_VL_V2
    from vllm.multimodal.inputs import MultiModalKwargsItems

    from renderers.base import MultiModalData, PlaceholderRange
    from renderers.nemotron3 import Nemotron35Renderer

    class _FakeNemotronRenderer(Nemotron35Renderer):
        def get_stop_token_ids(self):
            return [99]

        def parse_response(self, completion_ids, *, tools=None, prompt_ids=None):
            return ParsedResponse(content="done")

    renderer = object.__new__(_FakeNemotronRenderer)
    mm_data = MultiModalData(
        mm_hashes={"image": ["wide", "tall"]},
        mm_placeholders={
            "image": [
                PlaceholderRange(offset=2, length=6),
                PlaceholderRange(offset=10, length=6),
            ]
        },
        mm_items={
            "image": [
                {
                    "pixel_values": np.zeros((1, 3, 32, 48), dtype=np.float32),
                    "imgs_sizes": np.array([[32, 48]], dtype=np.int64),
                    "num_tokens": [6],
                    "num_patches": [1],
                },
                {
                    "pixel_values": np.ones((1, 3, 48, 32), dtype=np.float32),
                    "imgs_sizes": np.array([[48, 32]], dtype=np.int64),
                    "num_tokens": [6],
                    "num_patches": [1],
                },
            ]
        },
    )
    client = _FakeClient()

    asyncio.run(
        generate(
            client=client,
            renderer=renderer,
            messages=[],
            model="nemotron35-super",
            prompt_ids=list(range(20)),
            multi_modal_data=mm_data,
            sampling_params={"max_tokens": 4},
        )
    )

    features = client.calls[0]["body"]["features"]
    assert features["mm_hashes"] == {"image": ["wide", "tall"]}
    assert features["mm_placeholders"] == {
        "image": [{"offset": 2, "length": 6}, {"offset": 10, "length": 6}]
    }
    decoded_items = [
        decode_mm_kwargs_item(item) for item in features["kwargs_data"]["image"]
    ]
    decoded = [item.get_data() for item in decoded_items]
    assert [tuple(item["pixel_values_flat"].shape) for item in decoded] == [
        (3, 32, 48),
        (3, 48, 32),
    ]
    assert [tuple(item["imgs_sizes"]) for item in decoded] == [
        (32, 48),
        (48, 32),
    ]
    assert [int(item["num_tokens_per_image"]) for item in decoded] == [6, 6]
    assert all("image_num_patches" not in item for item in decoded)

    kwargs = MultiModalKwargsItems({"image": decoded_items}).get_data()
    model = object.__new__(NemotronH_Nano_VL_V2)
    model.dynamic_resolution = True
    model.patch_size = 16
    image_input = model._parse_and_validate_image_input(**kwargs)

    assert image_input is not None
    assert tuple(image_input["pixel_values_flat"].shape) == (
        1,
        12,
        3 * 16 * 16,
    )
    assert [tuple(size) for size in image_input["imgs_sizes"]] == [
        (32, 48),
        (48, 32),
    ]
    assert image_input["num_tokens_per_image"] == [6, 6]


# ---------------------------------------------------------------------------
# Prompt overflow handling.
# ---------------------------------------------------------------------------


class _LongRenderer(_FakeRenderer):
    """Renders a 10-token prompt regardless of input — enough to overflow a
    small ``max_prompt_len``."""

    def render(self, messages, *, tools=None, add_generation_prompt=False):
        from renderers.base import RenderedTokens

        return RenderedTokens(token_ids=list(range(10)))


def test_generate_raises_overlong_prompt_when_explicit_cap_exceeded():
    """Pre-flight overflow check: when an explicit ``max_prompt_len`` is set
    and the rendered prompt is longer, ``generate`` raises
    ``OverlongPromptError`` without dispatching the request to the engine."""
    from renderers.client import OverlongPromptError

    client = _FakeClient()
    renderer = _LongRenderer()

    with pytest.raises(OverlongPromptError) as excinfo:
        asyncio.run(
            generate(
                client=client,
                renderer=renderer,
                messages=[{"role": "user", "content": "hi"}],
                model="test-model",
                max_prompt_len=4,
            )
        )

    assert excinfo.value.prompt_len == 10
    assert excinfo.value.max_prompt_len == 4
    assert client.calls == [], "request must not be dispatched on pre-flight fail"


def test_generate_allows_prompt_at_max_prompt_len():
    """A prompt exactly equal to ``max_prompt_len`` is allowed (the check is
    strict ``>``); only longer prompts trip the pre-flight."""
    client = _FakeClient()
    renderer = _LongRenderer()

    result = asyncio.run(
        generate(
            client=client,
            renderer=renderer,
            messages=[{"role": "user", "content": "hi"}],
            model="test-model",
            max_prompt_len=10,
        )
    )

    assert len(client.calls) == 1
    assert result["prompt_ids"] == list(range(10))


def test_generate_auto_discovers_max_prompt_len_from_models_endpoint():
    """When ``max_prompt_len`` is ``None`` (default), ``generate`` discovers
    the cap via ``GET /v1/models`` and reads ``ModelCard.max_model_len``.
    The result is cached per ``(base_url, model)`` so subsequent calls
    don't re-query."""
    from renderers.client import OverlongPromptError, _max_prompt_len_cache

    class _ClientWithModels(_FakeClient):
        def __init__(self):
            super().__init__()
            self.base_url = "http://disco-host:8000/v1"
            self.models_calls = 0

        async def get(self, path, *, cast_to):
            self.models_calls += 1
            assert path == "/models"
            return {
                "object": "list",
                "data": [
                    {"id": "test-model", "max_model_len": 4},
                    {"id": "other", "max_model_len": 999},
                ],
            }

    # Clear cache so this test isn't affected by earlier ones.
    _max_prompt_len_cache.clear()

    client = _ClientWithModels()
    renderer = _LongRenderer()

    with pytest.raises(OverlongPromptError) as excinfo:
        asyncio.run(
            generate(
                client=client,
                renderer=renderer,
                messages=[{"role": "user", "content": "hi"}],
                model="test-model",
            )
        )

    assert excinfo.value.max_prompt_len == 4
    assert excinfo.value.prompt_len == 10
    assert client.models_calls == 1, "lookup must hit /models once"
    assert client.calls == [], "pre-flight must short-circuit the request"


def test_generate_caches_max_prompt_len_lookup_failure():
    """When ``GET /v1/models`` fails (e.g. mock client without ``.get``),
    the lookup result is cached as ``None`` and the pre-flight quietly
    disables — the request still goes through, callers fall back to
    whatever reactive overflow handling they have."""
    from renderers.client import _max_prompt_len_cache

    # _FakeClient has no .get method → AttributeError → cached None.
    _max_prompt_len_cache.clear()
    client = _FakeClient()
    client.base_url = "http://no-models:8000/v1"

    result = asyncio.run(
        generate(
            client=client,
            renderer=_LongRenderer(),
            messages=[{"role": "user", "content": "hi"}],
            model="test-model",
        )
    )

    # Request was dispatched (no pre-flight rejection) and round-tripped.
    assert len(client.calls) == 1
    assert result["prompt_ids"] == list(range(10))
    assert _max_prompt_len_cache[("http://no-models:8000/v1", "test-model")] is None


@pytest.mark.parametrize(
    "finish,reasoning_complete", [("stop", False), ("length", True), ("stop", None)]
)
def test_generate_forwards_reasoning_state_without_classifying_acceptance(
    finish,
    reasoning_complete,
):
    class ContextRenderer(_FakeRenderer):
        def parse_response(self, completion_ids, *, tools=None, prompt_ids=None):
            assert prompt_ids == [1, 2, 3]
            assert completion_ids == [7, 8]
            return ParsedResponse(
                content="",
                reasoning_content="reasoning",
                reasoning_complete=reasoning_complete,
            )

    client = _FakeClient()
    client.choice["finish_reason"] = finish
    result = _run_generate(client, ContextRenderer())
    assert result["reasoning_complete"] is reasoning_complete
    assert result["finish_reason"] == finish
    assert result["completion_ids"] == [7, 8]
    assert result["completion_logprobs"] == pytest.approx([-0.1, -0.2])
    assert result["content"] == ""


class _ModelsClient:
    _count = itertools.count()

    def __init__(self, *failures):
        # Results are cached by URL, so every client needs its own.
        self.base_url = f"http://models-{next(self._count)}:8000/v1"
        self.failures = list(failures)
        self.calls = 0

    async def get(self, path, *, cast_to):
        self.calls += 1
        await asyncio.sleep(0)
        if self.failures:
            raise self.failures.pop(0)
        return {"data": [{"id": "m", "max_model_len": 4}]}


_REQUEST = httpx.Request("GET", "http://models/v1/models")


@pytest.mark.parametrize(
    "failure",
    [
        APITimeoutError(_REQUEST),
        APIConnectionError(request=_REQUEST),
        InternalServerError(
            "", response=httpx.Response(503, request=_REQUEST), body=None
        ),
        RateLimitError("", response=httpx.Response(429, request=_REQUEST), body=None),
        APIStatusError("", response=httpx.Response(408, request=_REQUEST), body=None),
    ],
    ids=["timeout", "connection", "503", "429", "408"],
)
def test_max_prompt_len_lookup_is_repeated_after_a_temporary_failure(failure):
    client = _ModelsClient(failure)
    assert asyncio.run(_resolve_max_prompt_len(client, "m")) is None
    assert asyncio.run(_resolve_max_prompt_len(client, "m")) == 4


def test_concurrent_callers_share_a_failed_max_prompt_len_lookup():
    async def race():
        client = _ModelsClient(*[APITimeoutError(_REQUEST)] * 3)
        caps = await asyncio.gather(
            *(_resolve_max_prompt_len(client, "m") for _ in range(3))
        )
        return caps, client.calls

    assert asyncio.run(race()) == ([None] * 3, 1)


def test_cancelled_caller_does_not_cancel_the_max_prompt_len_lookup():
    async def race():
        client = _ModelsClient()
        first, second = (
            asyncio.create_task(_resolve_max_prompt_len(client, "m")) for _ in range(2)
        )
        await asyncio.sleep(0)
        first.cancel()
        return await second, client.calls

    assert asyncio.run(race()) == (4, 1)


def test_max_prompt_len_lookup_works_in_several_event_loops():
    async def race():
        client = _ModelsClient()
        caps = await asyncio.gather(
            *(_resolve_max_prompt_len(client, "m") for _ in range(3))
        )
        return caps, client.calls

    for _ in range(2):
        assert asyncio.run(race()) == ([4, 4, 4], 1)
