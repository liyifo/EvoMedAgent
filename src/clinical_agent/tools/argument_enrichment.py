from __future__ import annotations

from typing import Any

from clinical_agent.schemas.decision import MergedDecision
from clinical_agent.schemas.patient import PatientState


def enrich_tool_arguments(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    patient_state: PatientState | None = None,
    workspace: dict[str, Any] | None = None,
    merged_decision: MergedDecision | None = None,
) -> dict[str, Any]:
    """Normalize LLM-friendly tool arguments before Pydantic tool execution."""

    enriched = dict(arguments)
    workspace = workspace or {}

    if tool_name == "ddi_conflict_checker" and merged_decision is not None:
        enriched.setdefault("drug_names", merged_decision.final_candidate_drugs)
        return enriched

    if tool_name == "similar_case_retriever":
        if patient_state is not None:
            enriched.setdefault("dataset_name", patient_state.dataset_name)
        if workspace.get("record_index") is not None:
            enriched.setdefault("patient_index", int(workspace["record_index"]))
        enriched.setdefault("top_k", 3)
        return enriched

    if tool_name == "medical_entity_resolver":
        return _enrich_medical_entity_arguments(enriched, patient_state)

    return enriched


def _enrich_medical_entity_arguments(
    arguments: dict[str, Any],
    patient_state: PatientState | None,
) -> dict[str, Any]:
    if "entities" in arguments:
        entities = [
            _fill_entity_code(entity, patient_state)
            for entity in arguments.get("entities", [])
            if isinstance(entity, dict)
        ]
        return {"entities": entities}

    entities: list[dict[str, Any]] = []
    for drug_name in _as_string_list(arguments.get("drug_names"))[:8]:
        entities.append({"entity_type": "drug", "name": drug_name})

    remaining_slots = max(0, 8 - len(entities))
    for diagnosis_name in _as_string_list(arguments.get("diagnosis_names"))[:remaining_slots]:
        entities.append(
            _fill_entity_code(
                {"entity_type": "diagnosis", "name": diagnosis_name},
                patient_state,
            )
        )
    return {"entities": entities}


def _fill_entity_code(
    entity: dict[str, Any],
    patient_state: PatientState | None,
) -> dict[str, Any]:
    filled = dict(entity)
    if patient_state is None or filled.get("entity_type") != "diagnosis" or filled.get("code"):
        return filled

    name = filled.get("name")
    if not isinstance(name, str):
        return filled

    coded = _diagnosis_index(patient_state).get(_normalize_text(name))
    if coded is None:
        return filled

    code, coding_version = _code_fields(coded)
    if code:
        filled.setdefault("code", code)
    if coding_version:
        filled.setdefault("coding_version", coding_version)
    return filled


def _diagnosis_index(patient_state: PatientState) -> dict[str, Any]:
    diagnoses: list[Any] = list(patient_state.diagnoses)
    for visit in patient_state.medication_history:
        if isinstance(visit, dict):
            diagnoses.extend(visit.get("diagnoses", []))

    index: dict[str, Any] = {}
    for entity in diagnoses:
        if isinstance(entity, dict):
            description = entity.get("description") or entity.get("name")
        else:
            description = getattr(entity, "description", None) or getattr(entity, "name", None)
        if description:
            index[_normalize_text(str(description))] = entity
    return index


def _code_fields(entity: Any) -> tuple[Any, Any]:
    if isinstance(entity, dict):
        return entity.get("code"), entity.get("coding_version")
    return getattr(entity, "code", None), getattr(entity, "coding_version", None)


def _as_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value if item not in (None, "")]
    return [str(value)]


def _normalize_text(value: str) -> str:
    return " ".join(value.casefold().strip().split())
