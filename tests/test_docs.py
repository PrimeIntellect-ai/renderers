"""The tables in the documentation list every renderer and option."""

import re
from pathlib import Path

from renderers.base import MODEL_RENDERER_MAP, MULTIMODAL_MODELS
from renderers.configs import config_from_name

_ROOT = Path(__file__).parent.parent
_NAMES = {*MODEL_RENDERER_MAP.values(), "deepseek-v4.1"}


def _rows(path: str, heading: str) -> list[list[str]]:
    text = (_ROOT / path).read_text().split(f"## {heading}\n", 1)[1].split("\n## ")[0]
    rows = [line.strip("|").split(" | ") for line in text.splitlines() if "|" in line]
    return rows[2:]


def _code(cell: str) -> set[str]:
    return set(re.findall(r"`([^`]+)`", cell))


def test_readme_lists_every_renderer():
    rows = _rows("README.md", "Supported models")
    assert set().union(*(_code(row[1]) for row in rows)) == _NAMES

    with_media = set().union(*(_code(row[1]) for row in rows if row[2].strip(" |")))
    # These two leave the images to the inference engine.
    assert with_media - {"glm-5.3-flash", "muse-glimmer"} == {
        MODEL_RENDERER_MAP[model] for model in MULTIMODAL_MODELS
    }


def test_config_docs_list_every_option():
    documented = {
        config: (_code(row[2]), _code(row[3]))
        for row in _rows("docs/renderer-config.md", "Per-renderer configs")
        for config in _code(row[1])
    }
    expected = {}
    for name in _NAMES:
        config = type(config_from_name(name))
        template = set(config.template_field_names())
        other = set(config.model_fields) - template - {"name", "thinking_retention"}
        expected[config.__name__] = (template, other)
    assert documented == expected
