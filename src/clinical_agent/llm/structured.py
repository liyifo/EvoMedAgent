from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel


class StrictSchemaCompatibilityError(ValueError):
    """Raised when an LLM output model cannot be sent with strict JSON Schema."""


def pydantic_to_json_schema(output_schema: type[BaseModel]) -> dict[str, Any]:
    """Return an OpenAI strict-compatible JSON schema for a Pydantic output model."""

    schema = output_schema.model_json_schema()
    _normalize_strict_object_requirements(schema)
    _assert_strict_object_closure(schema, path="$")
    return schema


def _normalize_strict_object_requirements(value: Any) -> None:
    if isinstance(value, dict):
        if "$ref" in value:
            for key in tuple(value):
                if key != "$ref":
                    value.pop(key)
            return
        properties = value.get("properties")
        if value.get("type") == "object" and isinstance(properties, dict):
            value["additionalProperties"] = False
            value["required"] = list(properties)
        for child in value.values():
            _normalize_strict_object_requirements(child)
    elif isinstance(value, list):
        for child in value:
            _normalize_strict_object_requirements(child)


def _assert_strict_object_closure(value: Any, *, path: str) -> None:
    if isinstance(value, dict):
        if value.get("type") == "object" and value.get("additionalProperties") is not False:
            raise StrictSchemaCompatibilityError(
                f"Strict JSON Schema requires additionalProperties=false at {path}."
            )
        for key, child in value.items():
            _assert_strict_object_closure(child, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_strict_object_closure(child, path=f"{path}[{index}]")


def response_json_schema(output_schema: type[BaseModel]) -> dict[str, Any]:
    """Build the JSON schema response format used by the Responses API."""

    return {
        "type": "json_schema",
        "name": output_schema.__name__,
        "schema": pydantic_to_json_schema(output_schema),
        "strict": True,
    }


def chat_json_schema_response_format(output_schema: type[BaseModel]) -> dict[str, Any]:
    """Build the JSON schema response format used by Chat Completions."""

    return {
        "type": "json_schema",
        "json_schema": {
            "name": output_schema.__name__,
            "schema": pydantic_to_json_schema(output_schema),
            "strict": True,
        },
    }


def extract_json_text(raw_text: str) -> str:
    """Return the first JSON object or array embedded in an LLM text response."""

    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            _, end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        return text[index : index + end]

    return text


def parse_structured_response(raw_text: str, output_schema: type[BaseModel]) -> BaseModel:
    """Parse a JSON string returned by an LLM into a Pydantic model."""

    return output_schema.model_validate_json(extract_json_text(raw_text))
