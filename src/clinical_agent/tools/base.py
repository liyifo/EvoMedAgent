from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel


class BaseTool(ABC):
    """Base class for controlled tools with Pydantic input and output schemas."""

    name: str
    description: str
    input_schema: type[BaseModel]
    output_schema: type[BaseModel]

    def prompt_input_schema(self) -> dict[str, Any]:
        """Return the input schema exposed to the LLM backbone."""
        return self.input_schema.model_json_schema()

    def prompt_arguments(self) -> list[dict[str, Any]]:
        """Return a compact argument list exposed to the LLM backbone."""
        schema = self.prompt_input_schema()
        required = set(schema.get("required", []))
        arguments: list[dict[str, Any]] = []
        for name, property_schema in schema.get("properties", {}).items():
            argument: dict[str, Any] = {
                "name": name,
                "type": _prompt_type(property_schema),
                "required": name in required,
            }
            description = property_schema.get("description")
            if description:
                argument["description"] = description
            arguments.append(argument)
        return arguments

    def metadata(self) -> dict[str, Any]:
        """Return prompt-safe tool metadata for LLM tool planning."""
        return {
            "name": self.name,
            "description": self.description,
            "arguments": self.prompt_arguments(),
        }

    def run(self, input_data: BaseModel | dict[str, Any]) -> BaseModel:
        parsed_input = self._validate_input(input_data)
        raw_output = self._run(parsed_input)
        return self._validate_output(raw_output)

    def _validate_input(self, input_data: BaseModel | dict[str, Any]) -> BaseModel:
        if isinstance(input_data, self.input_schema):
            return input_data
        return self.input_schema.model_validate(input_data)

    def _validate_output(self, output_data: BaseModel | dict[str, Any]) -> BaseModel:
        if isinstance(output_data, self.output_schema):
            return output_data
        return self.output_schema.model_validate(output_data)

    @abstractmethod
    def _run(self, input_data: BaseModel) -> BaseModel | dict[str, Any]:
        """Run the tool with validated input data."""


def _prompt_type(schema: dict[str, Any]) -> str:
    schema_type = schema.get("type")
    if schema_type == "array":
        items = schema.get("items", {})
        enum_values = items.get("enum")
        if enum_values:
            return "array[" + "|".join(str(value) for value in enum_values) + "]"
        item_type = items.get("type", "value")
        return f"array[{item_type}]"
    enum_values = schema.get("enum")
    if enum_values:
        return "|".join(str(value) for value in enum_values)
    return str(schema_type or "value")
