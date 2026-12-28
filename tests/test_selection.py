"""Every checkpoint has tests, and a change runs those that it can affect."""

import pytest

from renderers.base import MODEL_RENDERER_MAP
from tests.models import MODELS, NOT_IN_MODELS
from tests.selection import MODULES, affected_modules, imports, renderer_modules

RENDERERS = set(renderer_modules().values())
# These look up the renderers when they are used.
LAZY = {"__init__", "base", "configs", "custom"}


@pytest.mark.parametrize(
    ("changed", "affected"),
    [
        ("renderers/qwen3.py", {"qwen3"}),
        ("renderers/qwen35.py", {"qwen35", "qwen36", "qwen38"}),
        ("renderers/inkling_messages.py", {"inkling", "inkling2"}),
        ("renderers/client.py", set()),
        ("renderers/stream.py", RENDERERS),
        ("renderers/base.py", RENDERERS),
        ("tests/test_client.py", set()),
        ("README.md", set()),
    ],
)
def test_affected_renderers(changed, affected):
    modules = affected_modules({changed})
    assert modules is not None
    assert modules & RENDERERS == affected


@pytest.mark.parametrize(
    "changed", ["uv.lock", "renderers/__init__.py", "tests/conversations.py"]
)
def test_other_changes_affect_everything(changed):
    assert affected_modules({"renderers/qwen3.py", changed}) is None


@pytest.mark.parametrize("module", sorted(MODULES.keys() - LAZY))
def test_modules_import_each_other_at_the_top(module):
    """The selection only follows those imports."""
    assert imports(module, nested=True) == imports(module)


def test_every_checkpoint_is_tested():
    named = [model for model in MODELS if not model.chosen_renderer]
    tested = {name for model in named for name in (model.name, *model.same_files)}
    assert tested | NOT_IN_MODELS == MODEL_RENDERER_MAP.keys()
    assert not tested & NOT_IN_MODELS
