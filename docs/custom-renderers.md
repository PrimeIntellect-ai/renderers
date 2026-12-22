# Custom renderers

A renderer can live in your own code. Point a config at the class with `import_path`, written as `my_module.Class` or `path/to/file.py:Class`:

```python
from renderers import CustomRendererConfig, create_renderer

config = CustomRendererConfig(
    import_path="my_renderers.glm53_no_thinking.NoThinkingGLM53Renderer",
    clear_thinking=True,
)
renderer = create_renderer(tokenizer, config)
```

In a TOML config, set `name = "custom"` and `import_path`. Relative file paths start at the working directory.

The class names its own config in `config_class`, which checks all other fields. This renderer makes GLM-5.3 start with the answer, by putting an empty think block into the prompt:

```python
from typing import Literal

from renderers.configs import GLM53RendererConfig
from renderers.glm5 import GLM53Renderer


class NoThinkingGLM53Config(GLM53RendererConfig):
    name: Literal["glm-5.3-no-thinking"] = "glm-5.3-no-thinking"


class NoThinkingGLM53Renderer(GLM53Renderer):
    config_class = NoThinkingGLM53Config

    def _emit_generation_prompt(self, emit_special) -> None:
        emit_special(self._assistant)
        emit_special(self._think)
        emit_special(self._think_end)
```

To write one from scratch, implement the `Renderer` protocol in `renderers/base.py`. `TokenRenderer` in `renderers/stream.py` helps with it, and `renderers/llama_3.py` is a short example.
