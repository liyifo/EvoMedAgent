from __future__ import annotations

import json

from typing import Any

from clinical_agent.schemas.memory import ExperientialRule, RuleStatus


class ExperientialStore:
    """JSON-backed experiential rule lookup by memory key type."""

    def __init__(self, entries_by_key_type: dict[str, dict[str, list[dict[str, Any]]]] | None = None) -> None:
        self.entries_by_key_type = entries_by_key_type or {}
        self._cache: dict[tuple[str, str], tuple[ExperientialRule, ...]] = {}

    def retrieve(self, key_type: str, key: str) -> list[ExperientialRule]:
        cache_key = (key_type, key)
        if cache_key not in self._cache:
            self._cache[cache_key] = self._retrieve_uncached(key_type, key)
        return list(self._cache[cache_key])

    def _retrieve_uncached(self, key_type: str, key: str) -> tuple[ExperientialRule, ...]:
        rules = (
            ExperientialRule.model_validate(entry)
            for entry in self.entries_by_key_type.get(key_type, {}).get(key, [])
        )
        return tuple(rule for rule in rules if rule.status == RuleStatus.ACTIVE)



def experiential_rule_signature(value: ExperientialRule | dict[str, Any]) -> str:
    rule = value if isinstance(value, ExperientialRule) else ExperientialRule.model_validate(value)
    payload = {
        "conditions": rule.conditions.model_dump(mode="json"),
        "preference_action": rule.preference_action.value,
        "source_regimen": list(rule.source_regimen),
        "target_regimen": list(rule.target_regimen),
    }
    return json.dumps(_canonicalize(payload), ensure_ascii=True, sort_keys=True)


def _canonicalize(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _canonicalize(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, list):
        items = [_canonicalize(item) for item in value]
        return sorted(
            items,
            key=lambda item: json.dumps(item, ensure_ascii=True, sort_keys=True),
        )
    if isinstance(value, str):
        return " ".join(value.strip().casefold().split())
    return value
