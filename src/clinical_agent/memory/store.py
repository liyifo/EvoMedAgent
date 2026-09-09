from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from clinical_agent.memory.candidate_store import CandidateStore
from clinical_agent.memory.experiential_store import ExperientialStore
from clinical_agent.memory.general_heuristic_store import GeneralHeuristicStore
from clinical_agent.memory.strategic_store import StrategicStore
from clinical_agent.schemas.memory import CandidateMedication, ExperientialRule, StrategicTemplate


class MemoryStore:
    """Aggregate JSON-backed memory store for candidate, experiential, and strategic layers."""

    def __init__(
        self,
        *,
        candidate_store: CandidateStore | None = None,
        experiential_store: ExperientialStore | None = None,
        strategic_store: StrategicStore | None = None,
        general_heuristic_store: GeneralHeuristicStore | None = None,
    ) -> None:
        self.candidate_store = candidate_store or CandidateStore()
        self.experiential_store = experiential_store or ExperientialStore()
        self.strategic_store = strategic_store or StrategicStore()
        self.general_heuristic_store = general_heuristic_store or GeneralHeuristicStore()

    @classmethod
    def from_json(cls, path: str | Path) -> "MemoryStore":
        memory_path = Path(path).resolve()
        stat = memory_path.stat()
        return _memory_store_from_json(
            str(memory_path),
            stat.st_mtime_ns,
            stat.st_size,
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MemoryStore":
        return cls(
            candidate_store=CandidateStore(payload.get("candidate_store", {})),
            experiential_store=ExperientialStore(payload.get("experiential_store", {})),
            strategic_store=StrategicStore(payload.get("strategic_store", {})),
            general_heuristic_store=GeneralHeuristicStore(payload.get("general_heuristics", [])),
        )

    def retrieve_candidates(self, key_type: str, key: str) -> list[CandidateMedication]:
        return self.candidate_store.retrieve(key_type, key)

    def retrieve_candidate_prevalence(
        self,
        key_type: str,
        key: str,
        *,
        denominator_smoothing: float = 0.0,
    ) -> dict[str, float]:
        return self.candidate_store.retrieve_prevalence(
            key_type,
            key,
            denominator_smoothing=denominator_smoothing,
        )

    def retrieve_experiential_rules(self, key_type: str, key: str) -> list[ExperientialRule]:
        return self.experiential_store.retrieve(key_type, key)

    def retrieve_strategic_templates(self, key_type: str, key: str) -> list[StrategicTemplate]:
        return self.strategic_store.retrieve(key_type, key)

    def retrieve_module_heuristics(
        self,
        module: str,
        specialization: str | None = None,
    ) -> list[str]:
        scopes = [module]
        if specialization:
            scopes.append(f"{module}:{specialization}")
        return self.general_heuristic_store.retrieve_for_scopes(scopes)

    def retrieve_planner_heuristics(
        self,
        diagnosis_names: list[str],
        procedure_names: list[str],
    ) -> list[str]:
        """Return global Planner guidance plus reminders for current-visit entities only."""

        scopes = [
            "planner",
            *(f"planner:diagnosis:{name}" for name in diagnosis_names),
            *(f"planner:procedure:{name}" for name in procedure_names),
        ]
        return self.general_heuristic_store.retrieve_for_scopes(scopes)


@lru_cache(maxsize=8)
def _memory_store_from_json(
    path: str,
    _mtime_ns: int,
    _size: int,
) -> MemoryStore:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return MemoryStore.from_dict(payload)
