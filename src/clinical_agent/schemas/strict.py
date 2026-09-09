from __future__ import annotations

import json
from typing import Annotated, Any

from pydantic import BeforeValidator, WithJsonSchema


def _parse_json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("Expected a JSON-encoded object string.") from exc
    if not isinstance(value, dict):
        raise ValueError("Expected an object or a JSON-encoded object string.")
    return value


def _parse_json_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _parse_json_object_or_text(value: Any) -> str | dict[str, Any]:
    if not isinstance(value, str):
        if isinstance(value, dict):
            return value
        raise ValueError("Expected text, an object, or a JSON-encoded object string.")
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        return value
    if isinstance(decoded, dict):
        return decoded
    return value


JsonEncodedObject = Annotated[
    dict[str, Any],
    BeforeValidator(_parse_json_object),
    WithJsonSchema(
        {
            "type": "string",
            "description": "A JSON-encoded object string.",
        }
    ),
]

JsonEncodedValue = Annotated[
    Any,
    BeforeValidator(_parse_json_value),
    WithJsonSchema(
        {
            "type": "string",
            "description": "A JSON-encoded value string when structured content is needed.",
        }
    ),
]

JsonEncodedObjectOrText = Annotated[
    str | dict[str, Any],
    BeforeValidator(_parse_json_object_or_text),
    WithJsonSchema(
        {
            "type": "string",
            "description": "Plain text or a JSON-encoded object string.",
        }
    ),
]
