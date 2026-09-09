from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from clinical_agent.tools.base import BaseTool


class ToolRegistryError(RuntimeError):
    """Raised for tool registry failures."""


class DuplicateToolError(ToolRegistryError):
    """Raised when registering a duplicate tool name."""


class ToolNotFoundError(ToolRegistryError):
    """Raised when a tool cannot be found."""


class ToolRegistry:
    """Registry for controlled, schema-validated tools."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        if tool.name in self._tools:
            raise DuplicateToolError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolNotFoundError(f"Tool not registered: {name}") from exc

    def run_tool(self, name: str, input_data: BaseModel | dict[str, Any]) -> BaseModel:
        return self.get(name).run(input_data)

    def tool_metadata(self, names: list[str] | tuple[str, ...] | None = None) -> list[dict[str, Any]]:
        selected_names = self.tool_names if names is None else tuple(names)
        return [self.get(name).metadata() for name in selected_names]

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(self._tools.keys())
