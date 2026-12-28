"""``pytest --changed-since COMMIT`` runs only the tests that a change can affect.

A change to a module of ``renderers`` affects the renderers in it and in the modules
that import it. The tests of the other renderers don't run. A test belongs to a
renderer if it is parametrized with ``model``, or if its file is named like the module:
``tests/test_qwen4.py`` tests ``renderers/qwen4.py``. All other tests always run.
"""

from __future__ import annotations

import ast
import subprocess
from functools import cache
from pathlib import Path

from renderers.base import MODEL_RENDERER_MAP, RENDERER_REGISTRY, _populate_registry

ROOT = Path(__file__).parent.parent
MODULES = {path.stem: path for path in (ROOT / "renderers").glob("*.py")}
# These can't change the result of a test. The test of the docs always runs.
IGNORED = (".md", ".svg", ".png", "LICENSE", ".gitignore")


def changed_files(commit: str) -> set[str]:
    """Files that differ from where this branch left ``commit``, and new ones."""

    def git(*args: str) -> list[str]:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).splitlines()

    changed = git("diff", "--name-only", "--no-renames", "--merge-base", commit)
    return {*changed, *git("ls-files", "--others", "--exclude-standard")}


def imports(module: str, *, nested: bool = False) -> set[str]:
    """Modules of ``renderers`` that a module imports, by default at its top."""
    tree = ast.parse(MODULES[module].read_text())
    found = set()
    for node in ast.walk(tree) if nested else tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "renderers":
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.removeprefix("renderers."))
        elif isinstance(node, ast.Import):
            found.update(alias.name.removeprefix("renderers.") for alias in node.names)
    return found & MODULES.keys()


def affected_modules(changed: set[str]) -> set[str] | None:
    """The modules whose code or imports changed, or None for everything."""
    affected = set()
    for path in map(Path, changed):
        if path.match("tests/test_*.py") or path.name.endswith(IGNORED):
            continue
        if path.parent != Path("renderers") or path.stem == "__init__":
            return None
        affected.add(path.stem)
    imported = {module: imports(module) for module in MODULES}
    while more := {m for m in MODULES if imported[m] & affected} - affected:
        affected |= more
    return affected


@cache
def renderer_modules() -> dict[str, str]:
    """The module of each renderer."""
    _populate_registry()
    return {
        name: cls.__module__.removeprefix("renderers.")
        for name, cls in RENDERER_REGISTRY.items()
    }


@cache
def _chosen_renderers() -> dict[str, str]:
    from tests.models import MODELS

    return {model.name: model.chosen_renderer for model in MODELS}


def model_of(item) -> str | None:
    """The checkpoint that a test is parametrized with."""
    model = getattr(item, "callspec", None) and item.callspec.params.get("model")
    return getattr(model, "name", model)


def module_of(item) -> str | None:
    """The module of the renderer that a test belongs to."""
    if name := model_of(item):
        renderer = MODEL_RENDERER_MAP.get(name) or _chosen_renderers().get(name)
        if renderer:
            return renderer_modules()[renderer]
    module = item.path.stem.removeprefix("test_")
    return module if module in renderer_modules().values() else None


def affected_tests(items: list, changed: set[str]) -> list:
    affected = affected_modules(changed)
    if affected is None:
        return items
    return [
        item
        for item in items
        if item.path.relative_to(ROOT).as_posix() in changed
        or module_of(item) in (None, *affected)
    ]
