"""JSON types that a tool's parameter schema admits.

Formats that write arguments as plain text need the schema to tell the string
``"5"`` from the number ``5``. The rules are vLLM's:
https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/tool_parsers/schema_types.py
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

#: The types of each declared parameter, and of any other one. ``None`` admits
#: every type.
ParameterTypes = tuple[dict[str, set[str] | None], set[str] | None]


def json_type(value: Any) -> str:
    """The JSON Schema name for the type of a decoded value."""
    if value is None:
        return "null"
    for kind, name in (
        (bool, "boolean"),  # A bool is an int, too.
        (int, "integer"),
        (float, "number"),
        (list, "array"),
        (dict, "object"),
    ):
        if isinstance(value, kind):
            return name
    return "string"


def parameter_types(parameters: Any) -> ParameterTypes:
    """The types that a tool's ``parameters`` schema admits for each of them."""
    if not isinstance(parameters, Mapping):
        return {}, None
    properties = parameters.get("properties")
    refs: dict[str, set[str] | None] = {}
    return (
        {
            name: _admitted_types(schema, parameters, refs)
            for name, schema in (
                properties.items() if isinstance(properties, Mapping) else ()
            )
        },
        _admitted_types(parameters.get("additionalProperties"), parameters, refs),
    )


def admits(value: Any, types: set[str] | None) -> bool:
    """Whether a value decoded from text is what the text means.

    If the schema admits strings, only text that spells another admitted type is
    not a string.
    """
    if types is None or "string" not in types:
        return True
    return json_type(value) in types - {"string"}


def _admitted_types(
    schema: Any, root: Mapping[str, Any], refs: dict[str, set[str] | None]
) -> set[str] | None:
    """Intersect everything in ``schema`` that restricts the type.

    ``refs`` keeps the types of each ``$ref``, which also ends cycles.
    """
    if not isinstance(schema, Mapping):
        return None
    found: list[set[str] | None] = []

    declared = schema.get("type")
    if isinstance(declared, str):
        found.append({declared})
    elif isinstance(declared, list):
        found.append({kind for kind in declared if isinstance(kind, str)})
    if "const" in schema:
        found.append({json_type(schema["const"])})
    if isinstance(schema.get("enum"), list):
        found.append({json_type(value) for value in schema["enum"]})

    ref = schema.get("$ref")
    if isinstance(ref, str):
        if ref not in refs:
            refs[ref] = None
            refs[ref] = _admitted_types(_resolve(ref, root), root, refs)
        found.append(refs[ref])

    for key in ("anyOf", "oneOf"):
        if isinstance(schema.get(key), list) and schema[key]:
            choices = [_admitted_types(choice, root, refs) for choice in schema[key]]
            found.append(None if None in choices else set().union(*choices))
    if isinstance(schema.get("allOf"), list):
        found.extend(_admitted_types(part, root, refs) for part in schema["allOf"])

    # An integer is a number, too.
    known = [
        kinds | {"integer"} if "number" in kinds else kinds
        for kinds in found
        if kinds is not None
    ]
    return set.intersection(*known) if known else None


def _resolve(ref: str, root: Mapping[str, Any]) -> Any:
    """Follow a local reference such as ``#/$defs/Name``."""
    if not ref.startswith("#/"):
        return None
    node: Any = root
    for part in ref[2:].split("/"):
        if not isinstance(node, Mapping):
            return None
        node = node.get(part.replace("~1", "/").replace("~0", "~"))
    return node
