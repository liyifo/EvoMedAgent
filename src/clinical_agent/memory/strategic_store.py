from __future__ import annotations

from typing import Any

from clinical_agent.schemas.memory import StrategicTemplate


class StrategicStore:
    """JSON-backed strategic template lookup by memory key type."""

    def __init__(self, entries_by_key_type: dict[str, dict[str, list[dict[str, Any]]]] | None = None) -> None:
        self.entries_by_key_type = entries_by_key_type or {}
        self._cache: dict[tuple[str, str], tuple[StrategicTemplate, ...]] = {}

    def retrieve(self, key_type: str, key: str) -> list[StrategicTemplate]:
        cache_key = (key_type, key)
        if cache_key not in self._cache:
            self._cache[cache_key] = self._retrieve_uncached(key_type, key)
        return list(self._cache[cache_key])

    def _retrieve_uncached(self, key_type: str, key: str) -> tuple[StrategicTemplate, ...]:
        return tuple(
            StrategicTemplate.model_validate(entry)
            for entry in self.entries_by_key_type.get(key_type, {}).get(key, [])
        )
