from __future__ import annotations

import re
from typing import Any


_COMPLETE_ENDINGS = (".", "!", "?", "。", "！", "？")


def heuristic_is_usable(scope: str, text: str) -> bool:
    value = " ".join(str(text).strip().split())
    if len(value) < 12 or len(value) > 300 or not value.endswith(_COMPLETE_ENDINGS):
        return False
    if value.endswith(("-", "/", ":", ";")) or re.search(r"%3a|[a-z]3a\b", value, re.I):
        return False
    normalized = value.casefold()
    weakens_boundary = (
        scope.startswith("subplan")
        and "candidate" in normalized
        and any(phrase in normalized for phrase in ("not hard", "bypass", "override"))
    )
    return not weakens_boundary


def _usable_heuristics(scope: str, values: list[Any]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in values:
        text = " ".join(str(item).strip().split())
        key = text.casefold()
        if heuristic_is_usable(scope, text) and key not in seen:
            seen.add(key)
            result.append(text)
    return result


class GeneralHeuristicStore:
    """Small store for cross-task heuristic reminders."""

    def __init__(self, heuristics: list[str] | dict[str, list[str]] | None = None) -> None:
        if isinstance(heuristics, dict):
            self.heuristics_by_scope = {
                str(scope): _usable_heuristics(str(scope), items)
                for scope, items in heuristics.items()
                if isinstance(items, list)
            }
        else:
            self.heuristics_by_scope = {
                "all": _usable_heuristics("all", heuristics or [])
            }

    def retrieve_for_scope(self, scope: str) -> list[str]:
        return self.retrieve_for_scopes([scope])

    def retrieve_for_scopes(self, scopes: list[str]) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for scope in scopes:
            for item in self.heuristics_by_scope.get(scope, []):
                if item not in seen:
                    seen.add(item)
                    result.append(item)
        return result
