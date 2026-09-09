from __future__ import annotations

from typing import Any

from clinical_agent.schemas.memory import CandidateMedication


_SOURCE_ORDER = ("source_a_data", "source_b_knowledge")


class CandidateStore:
    """JSON-backed candidate medication lookup by source and memory key type."""

    def __init__(self, payload: dict[str, Any] | None = None) -> None:
        self.payload = payload or {}
        self._cache: dict[tuple[str, str], tuple[CandidateMedication, ...]] = {}
        self._prevalence_cache: dict[tuple[str, str, float], dict[str, float]] = {}

    def retrieve(self, key_type: str, key: str) -> list[CandidateMedication]:
        cache_key = (key_type, key)
        if cache_key not in self._cache:
            self._cache[cache_key] = self._retrieve_uncached(key_type, key)
        return list(self._cache[cache_key])

    def _retrieve_uncached(self, key_type: str, key: str) -> tuple[CandidateMedication, ...]:
        entries: list[CandidateMedication] = []
        if _has_source_layer(self.payload):
            for source in _ordered_sources(self.payload):
                values = self.payload.get(source, {}).get(key_type, {}).get(key, [])
                entries.extend(_coerce_candidates(values))
            return tuple(entries)
        return tuple(_coerce_candidates(self.payload.get(key_type, {}).get(key, [])))

    def retrieve_prevalence(
        self,
        key_type: str,
        key: str,
        *,
        denominator_smoothing: float = 0.0,
    ) -> dict[str, float]:
        """Return smoothed candidate prevalence without exposing raw counts."""

        cache_key = (key_type, key, float(denominator_smoothing))
        if cache_key not in self._prevalence_cache:
            raw = (
                self.payload.get("metadata", {})
                .get("source_a_data", {})
                .get(key_type, {})
                .get(key, {})
            )
            prevalence: dict[str, float] = {}
            if isinstance(raw, dict):
                for drug_name, statistics in raw.items():
                    if not isinstance(statistics, dict):
                        continue
                    denominator = int(statistics.get("denominator", 0) or 0)
                    support = int(statistics.get("support", 0) or 0)
                    if denominator > 0:
                        prevalence[str(drug_name)] = min(
                            1.0,
                            max(
                                0.0,
                                support / (denominator + denominator_smoothing),
                            ),
                        )
            self._prevalence_cache[cache_key] = prevalence
        return dict(self._prevalence_cache[cache_key])


def _has_source_layer(payload: dict[str, Any]) -> bool:
    return any(source in payload for source in _SOURCE_ORDER)


def _ordered_sources(payload: dict[str, Any]) -> list[str]:
    ignored_keys = {"metadata"}
    ordered = [source for source in _SOURCE_ORDER if source in payload]
    ordered_set = set(ordered)
    ordered.extend(
        source
        for source in payload
        if source not in ordered_set and source not in ignored_keys
    )
    return ordered


def _coerce_candidates(values: Any) -> list[CandidateMedication]:
    if not isinstance(values, list):
        return []
    candidates: list[CandidateMedication] = []
    for value in values:
        if isinstance(value, str):
            drug_name = value.strip()
        elif isinstance(value, dict):
            drug_name = str(value.get("drug_name") or "").strip()
        else:
            drug_name = str(value).strip()
        if drug_name:
            candidates.append(CandidateMedication(drug_name=drug_name))
    return candidates
