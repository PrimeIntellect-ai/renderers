"""Kimi K2.5 declares tools as Moonshot's own ``tool_declaration_ts.py`` does.

That includes its Python spelling of booleans and ``None`` in enums and
defaults, and its JSON fallback for schemas it can't convert.
"""

from __future__ import annotations

from renderers.kimi_k25 import _declare_tools


def _declare(properties: dict) -> str:
    parameters = {"type": "object", "properties": properties}
    return _declare_tools(
        [{"type": "function", "function": {"name": "f", "parameters": parameters}}]
    )


def test_defaults_are_spelled_as_in_the_reference():
    out = _declare(
        {
            "verbose": {"type": "boolean", "default": True},
            "count": {"type": "integer", "default": 0},
            "names": {"type": "array", "items": {"type": "string"}, "default": ["é"]},
        }
    )
    assert "// Default: True\n" in out
    assert "// Default: 0\n" in out
    assert '// Default: ["é"]\n' in out


def test_enum_members_are_spelled_as_in_the_reference():
    out = _declare({"mode": {"type": "string", "enum": ["auto", "off"]}})
    assert '"auto" | "off"' in out


def test_unsupported_schemas_fall_back_to_sorted_json():
    out = _declare({"mode": {"const": "x"}})
    assert '"properties":{"mode":{"const":"x"}},"type":"object"' in out
