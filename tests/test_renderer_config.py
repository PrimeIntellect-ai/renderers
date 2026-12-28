"""Configs, and how ``create_renderer`` finds the renderer and its config."""

from types import SimpleNamespace
from typing import Literal

import pytest
from pydantic import TypeAdapter, ValidationError

from renderers import (
    AutoRendererConfig,
    BaseRendererConfig,
    GLM5RendererConfig,
    GLM53RendererConfig,
    GptOssRendererConfig,
    KimiK2RendererConfig,
    Nemotron3RendererConfig,
    Qwen3RendererConfig,
    Qwen35RendererConfig,
    Qwen36RendererConfig,
    RendererConfig,
    base,
    create_renderer,
)

QWEN3 = "Qwen/Qwen3-8B"
UNKNOWN = "unknown/model"


@pytest.fixture
def config_of(monkeypatch):
    """The config that ``create_renderer`` gives to the renderer of a model."""
    base._populate_registry()
    for name in base.RENDERER_REGISTRY:
        monkeypatch.setitem(
            base.RENDERER_REGISTRY, name, lambda tokenizer, config: config
        )
    return lambda model, *args, **kwargs: create_renderer(
        SimpleNamespace(name_or_path=model), *args, **kwargs
    )


def test_every_field_says_who_reads_it():
    with pytest.raises(TypeError, match="missing=\\['unclassified'\\]"):

        class _InvalidRendererConfig(BaseRendererConfig):
            name: Literal["invalid-test"] = "invalid-test"
            unclassified: bool = False


def test_the_name_chooses_the_config():
    adapter = TypeAdapter(RendererConfig)
    config = adapter.validate_python({"name": "glm-5", "clear_thinking": False})
    assert config == GLM5RendererConfig(clear_thinking=False)
    # Qwen3 reads no images.
    with pytest.raises(ValidationError, match="add_vision_id"):
        adapter.validate_python({"name": "qwen3", "add_vision_id": True})


def test_glm53_defaults():
    config = GLM53RendererConfig()
    assert (config.clear_thinking, config.reasoning_effort) == (False, "max")


def test_the_model_chooses_the_renderer(config_of):
    assert config_of(QWEN3) == Qwen3RendererConfig()
    auto = AutoRendererConfig(thinking_retention="all")
    expected = Qwen35RendererConfig(thinking_retention="all")
    assert config_of("Qwen/Qwen3.5-9B", auto) == expected


def test_a_config_chooses_the_renderer(config_of):
    config = Qwen3RendererConfig(enable_thinking=False)
    assert config_of(UNKNOWN, config) == config


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"config": AutoRendererConfig(thinking_retention="all")},
        {"chat_template_kwargs": {"enable_thinking": False}},
    ],
)
def test_no_fallback_for_an_unknown_model(kwargs):
    """A guessed template corrupts prompts without an error."""
    with pytest.raises(ValueError, match="unknown/model.*CustomRendererConfig"):
        create_renderer(SimpleNamespace(name_or_path=UNKNOWN), **kwargs)


def test_chat_template_kwargs(config_of):
    off = {"enable_thinking": False}
    config = config_of(QWEN3, chat_template_kwargs=off)
    assert config == Qwen3RendererConfig(enable_thinking=False)

    config = GLM5RendererConfig(thinking_retention="all")
    config = config_of(UNKNOWN, config, chat_template_kwargs=off)
    assert (config.thinking_retention, config.enable_thinking) == ("all", False)


def test_chat_template_kwargs_that_the_template_does_not_read(config_of):
    with pytest.raises(ValueError, match="Allowed: enable_thinking"):
        config_of(QWEN3, chat_template_kwargs={"enable_thinkng": False})

    # Only our renderer has this option for Kimi K2, the template doesn't.
    off = {"enable_thinking": False}
    assert config_of(UNKNOWN, KimiK2RendererConfig(**off)).enable_thinking is False
    with pytest.raises(ValueError, match="enable_thinking"):
        config_of(UNKNOWN, KimiK2RendererConfig(), chat_template_kwargs=off)


@pytest.mark.parametrize(
    ("config_class", "field", "keeps_all"),
    [
        (GLM5RendererConfig, "clear_thinking", False),
        (Nemotron3RendererConfig, "truncate_history_thinking", False),
        (Qwen36RendererConfig, "preserve_thinking", True),
        (GptOssRendererConfig, "auto_drop_analysis", False),
    ],
)
def test_thinking_retention_agrees_with_the_option_of_the_template(
    config_class, field, keeps_all
):
    for value, retention, other in (
        (keeps_all, "all", "tool_cycle"),
        (not keeps_all, "tool_cycle", "all"),
    ):
        config_class(**{field: value})
        config_class(thinking_retention=retention)
        config_class(**{field: value}, thinking_retention=retention)
        with pytest.raises(ValidationError, match="thinking_retention"):
            config_class(**{field: value}, thinking_retention=other)
    with pytest.raises(ValidationError, match="thinking_retention"):
        config_class(thinking_retention="template")


def test_chat_template_kwargs_that_contradict_the_config():
    with pytest.raises(ValidationError, match="thinking_retention"):
        create_renderer(
            SimpleNamespace(name_or_path=UNKNOWN),
            GLM5RendererConfig(thinking_retention="tool_cycle"),
            chat_template_kwargs={"clear_thinking": False},
        )


def test_message_required_keys():
    assert base.Message.__required_keys__ == {"role", "content"}
    assert {"tool_calls", "reasoning_content"} <= base.Message.__optional_keys__
