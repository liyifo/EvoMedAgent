from __future__ import annotations

from pathlib import Path

from clinical_agent.schemas.evolve import BootstrapCaseAnalysis
from clinical_agent.schemas.memory import PatientConditionedMedicationReference
from clinical_agent.schemas.planning import ProblemUnit, problem_unit_entity_names


_CONFIDENCE_ORDER = {"low": 0, "medium": 1, "high": 2}


def load_bootstrap_replay_references(
    *,
    case_output_dir: str | Path,
    record_index: int,
    dataset_name: str,
    problem_units: list[ProblemUnit],
) -> dict[str, list[PatientConditionedMedicationReference]]:
    """Map one known-label bootstrap analysis back to matching Planner units."""

    path = Path(case_output_dir) / f"case_{record_index:06d}.json"
    if not path.exists():
        raise FileNotFoundError(f"Bootstrap replay case output does not exist: {path}")
    analysis = BootstrapCaseAnalysis.model_validate_json(path.read_text(encoding="utf-8"))
    if analysis.dataset_name != dataset_name:
        raise ValueError(
            "Bootstrap replay dataset mismatch: "
            f"expected={dataset_name}, actual={analysis.dataset_name}"
        )

    unit_entities = {
        unit.unit_id: _unit_entity_keys(unit)
        for unit in problem_units
    }
    references: dict[str, list[PatientConditionedMedicationReference]] = {
        unit.unit_id: [] for unit in problem_units
    }
    for drug in analysis.drug_attributions:
        for unit in problem_units:
            matching = [
                attribution
                for attribution in drug.attributions
                if (
                    attribution.entity_type,
                    _normalize(attribution.entity_name),
                ) in unit_entities[unit.unit_id]
            ]
            if not matching:
                continue
            confidence = max(
                (item.attribution_confidence for item in matching),
                key=lambda value: _CONFIDENCE_ORDER[value],
            )
            references[unit.unit_id].append(
                PatientConditionedMedicationReference(
                    drug_name=drug.drug_name,
                    supporting_entities=_dedupe(
                        [
                            f"{item.entity_type}:{item.entity_name}"
                            for item in matching
                        ]
                    ),
                    attribution_confidence=confidence,
                )
            )
    return references


def _unit_entity_keys(unit: ProblemUnit) -> set[tuple[str, str]]:
    return {
        *(
            ("diagnosis", _normalize(name))
            for name in problem_unit_entity_names(unit, "diagnosis")
        ),
        *(
            ("procedure", _normalize(name))
            for name in problem_unit_entity_names(unit, "procedure")
        ),
    }


def _normalize(value: str) -> str:
    return " ".join(value.strip().casefold().split())


def _dedupe(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))
