<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/banner-dark.png">
    <img src="docs/images/banner-light.png" alt="Prime Intellect" width="312">
  </picture>
</p>

---

<h3 align="center">
renderers: Messages to Tokens and Back
</h3>

---

<p align="center">
  <a href="https://github.com/PrimeIntellect-ai/renderers/actions/workflows/style.yml">
    <img src="https://github.com/PrimeIntellect-ai/renderers/actions/workflows/style.yml/badge.svg" alt="Style">
  </a>
  <a href="https://github.com/PrimeIntellect-ai/renderers/actions/workflows/test.yml">
    <img src="https://github.com/PrimeIntellect-ai/renderers/actions/workflows/test.yml/badge.svg" alt="Test">
  </a>
</p>

`renderers` turns chat messages into the token IDs a model expects, and the tokens it samples back into messages. It covers text, images, audio, reasoning and tool calls for the models [listed below](#supported-models).

It is made for training on what a model sampled. A chat template only turns messages into text. To continue a conversation with one, you have to parse the sampled turn into a message and render it again, and the result often isn't what the model sampled:

- The model writes `false`, the parser returns Python's `False`, and the template prints `False`.
- The model samples `json` and `p`, but the tokenizer turns the text `jsonp` into a single token.
- The template leaves out an empty tag that the model wrote.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/rerender-dark.svg">
  <img alt="The model samples false, and the chat template prints False. The sequence breaks at that token, and everything after it is computed again. With a renderer, all sampled tokens stay the same and the next turn is added." src="docs/images/rerender-light.svg">
</picture>

A renderer adds each new turn to the tokens so far, so sampled tokens never change. With Qwen3.5-35B-A3B on mini-swe-agent-plus, rendering everything again broke the sequence 32 times in 64 rollouts. With renderers it never broke.

## Install

```bash
uv add renderers                   # with your own tokenizer object
uv add 'renderers[transformers]'   # also loads tokenizers from Hugging Face
```

## Usage

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/turn-dark.svg">
  <img alt="The renderer turns messages into a prompt for the inference engine, parses its completion into tool calls for your loop, and adds the results to the same token ids for the next prompt." src="docs/images/turn-light.svg">
</picture>

```python
from renderers import create_renderer
from renderers.base import load_tokenizer

tokenizer = load_tokenizer("Qwen/Qwen3-8B")
renderer = create_renderer(tokenizer)  # chosen by the model's name

messages = [{"role": "user", "content": "What is 1234 + 4321?"}]
prompt_ids = renderer.render_ids(messages, tools=tools, add_generation_prompt=True)

# Any engine that takes and returns token IDs.
completion_ids = sample(prompt_ids, stop_token_ids=renderer.get_stop_token_ids())

parsed = renderer.parse_response(completion_ids, tools=tools, prompt_ids=prompt_ids)
parsed.content, parsed.reasoning_content, parsed.tool_calls

# Add the next turn. The result starts with exactly prompt_ids + completion_ids.
new_messages = [{"role": "tool", "content": "5555"}]
bridged = renderer.bridge_to_next_turn(
    prompt_ids, completion_ids, new_messages, tools=tools
)
```

`bridge_to_next_turn` returns `None` when it can't extend the tokens safely. Render the whole conversation again in that case.

A tool call that the model wrote incorrectly is still listed in `tool_calls`. Only execute calls with the status `ToolCallParseStatus.OK`.

- [Rollouts](docs/rollouts.md): the rules for parsing and for extending a conversation
- [Examples](examples/README.md): complete loops for vLLM, SGLang, Transformers and Tinker
- [verifiers](https://github.com/PrimeIntellect-ai/verifiers) has the client that does this for RL against a vLLM server: `TrainClient`

## Training data

`build_training_sample` renders a finished conversation with a loss mask. By default, the mask covers the tokens that the model would sample itself:

```python
from renderers import build_training_sample

sample = build_training_sample(renderer, messages, tools=tools)
sample.token_ids, sample.loss_mask
```

`renderer.render` returns the details behind it, with one entry for each token:

| Field | Meaning |
| --- | --- |
| `token_ids` | The tokens |
| `message_indices` | The message a token belongs to, or `-1` |
| `sampled_mask` | Whether the model samples this token, or the template adds it |
| `is_content` | Whether the token comes from a message, or from the template around it |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/tokens-dark.svg">
  <img alt="A GLM-5 conversation as tokens: ten rendered tokens, nine sampled by the model and eight added by the bridge. Each one is marked as sampled, message content or template." src="docs/images/tokens-light.svg">
</picture>

A short conversation with GLM-5. `sampled_mask` is true for the blue tokens, `is_content` for the blue and white ones.

`is_content` is empty for a custom tokenizer that reports no character offsets and changes the text it encodes.

## Options

Each renderer has a config with the options of its chat template:

```python
from renderers import GLM5RendererConfig, create_renderer

renderer = create_renderer(tokenizer, GLM5RendererConfig(clear_thinking=False))
renderer = create_renderer(tokenizer, chat_template_kwargs={"clear_thinking": False})
```

[Renderer config](docs/renderer-config.md) lists all of them.

## Supported models

| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Provider&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Models | Renderer | Media |
| --- | --- | --- | --- |
| <img src="docs/images/logos/qwen.png" width="16" height="16" alt="" align="absmiddle">&nbsp;&nbsp;Qwen | Qwen3 | `qwen3` | |
| | Qwen3 2507, Qwen3-Next | `qwen3-instruct-2507`, `qwen3-thinking-2507` | |
| | Qwen3-VL | `qwen3-vl` | images |
| | Qwen3.5, 3.6, 3.8 | `qwen3.5`, `qwen3.6`, `qwen3.8` | images |
| | Qwen4 | `qwen4` | images |
| <img src="docs/images/logos/zai.png" width="16" height="16" alt="" align="absmiddle">&nbsp;&nbsp;Z.ai | GLM-4.5-Air | `glm-4.5` | |
| | GLM-4.7-Flash, GLM-5, 5.1, 5.3 | `glm-5`, `glm-5.1`, `glm-5.3` | |
| | GLM-5.3-Flash | `glm-5.3-flash` | images |
| <img src="docs/images/logos/deepseek.png" width="16" height="16" alt="" align="absmiddle">&nbsp;&nbsp;DeepSeek | DeepSeek V3, R1, R1-0528 | `deepseek-v3`, `deepseek-r1`, `deepseek-r1-0528` | |
| | DeepSeek V4 Flash 0731, V4.1 Flash\* | `deepseek-v4`, `deepseek-v4.1` | |
| <img src="docs/images/logos/moonshotai.png" width="16" height="16" alt="" align="absmiddle">&nbsp;&nbsp;Moonshot&nbsp;AI | Kimi K2 | `kimi-k2` | |
| | Kimi K2.5, K2.6 | `kimi-k2.5` | images |
| <img src="docs/images/logos/minimax.png" width="16" height="16" alt="" align="absmiddle">&nbsp;&nbsp;MiniMax | MiniMax M2, M2.1, M2.5 | `minimax-m2` | |
| <img src="docs/images/logos/google.png" width="16" height="16" alt="" align="absmiddle">&nbsp;&nbsp;Google | Gemma 4 | `gemma4` | images |
| <img src="docs/images/logos/openai.png" width="16" height="16" alt="" align="absmiddle">&nbsp;&nbsp;OpenAI | gpt-oss | `gpt-oss` | |
| <img src="docs/images/logos/meta.png" width="16" height="16" alt="" align="absmiddle">&nbsp;&nbsp;Meta | Llama 3.2 | `llama-3` | |
| | Muse Glimmer | `muse-glimmer` | images |
| <img src="docs/images/logos/nvidia.png" width="16" height="16" alt="" align="absmiddle">&nbsp;&nbsp;NVIDIA | Nemotron 3 Nano, Super, Ultra | `nemotron-3`, `nemotron-3-ultra` | |
| | Nemotron 3.5 Lightning, Super EA | `nemotron-3.5` | images (Super EA) |
| <img src="docs/images/logos/poolside.png" width="16" height="16" alt="" align="absmiddle">&nbsp;&nbsp;Poolside | Laguna XS.2, M.1, XS-2.1, S-2.1 | `laguna-xs.2`, `laguna-m.1`, `laguna-xs-2.1`, `laguna-s-2.1` | |
| <img src="docs/images/logos/tencent.png" width="16" height="16" alt="" align="absmiddle">&nbsp;&nbsp;Tencent | Hy3 | `hy3` | |
| Amazon | Ergo | `ergo` | |
| <img src="docs/images/logos/tml.png" width="16" height="16" alt="" align="absmiddle">&nbsp;&nbsp;TML | Inkling, Inkling Small | `inkling` | images, audio |
| | Inkling 2 Small, Mini | `inkling-2` | |
| <img src="docs/images/logos/prime-intellect.png" width="16" height="16" alt="" align="absmiddle">&nbsp;&nbsp;Prime&nbsp;Intellect | INTELLECT-4 | `intellect-4` | |
| | INTELLECT-3, 3.1 | `intellect-3` | |
| | Qwen3 0.6B, 1.7B\*\* | `prime-qwen3` | |

The renderers write one token per image or audio clip. The inference engine [processes them](docs/rollouts.md#images-and-audio).

\* Not chosen by name: pass `DeepSeekV41RendererConfig()`.

\*\* Our own versions of Qwen3 with a different chat template, which prime-rl uses in its CI. Qwen's own models use `qwen3`.

`create_renderer` raises an error for an unknown model, since a wrong template would corrupt prompts without any other sign. If your fine-tune uses the template of a supported model, pass that renderer's config. Otherwise, [write your own renderer](docs/custom-renderers.md).

## Tests

```bash
uv sync
uv run pytest -m "not model"         # needs no downloads
uv run pytest -n auto                # with the real tokenizers
uv run pytest --changed-since main   # only what your changes can affect
```

The tests compare the renderers token for token with the official implementations: the model's chat template, or OpenAI's `harmony` for gpt-oss, `tml-renderers` for Inkling and DeepSeek's encoders for V4 and V4.1. For INTELLECT-4, the renderer itself is the reference.

Every model plays the conversations in [`tests/conversations.py`](tests/conversations.py) with every combination of its options: we render them, parse what the model would have written, and bridge to the next turn. A new model needs one line in [`tests/models.py`](tests/models.py).

## License

[Apache 2.0](LICENSE)
