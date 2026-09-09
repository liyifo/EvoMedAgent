from __future__ import annotations

import json
import re
from typing import Any, cast

from clinical_agent.llm.client import LLMClient
from clinical_agent.llm.prompt_catalog import load_prompt
from clinical_agent.schemas.patient import PatientState
from clinical_agent.schemas.planning import (
    PlanOutput,
    ProblemUnit,
    ProblemUnitRole,
    parse_problem_unit_anchor,
)


# Applies independently to each retained note-summary field in the Planner prompt.
PLANNER_NOTE_FIELD_MAX_CHARS = 2400


PLANNER_SYSTEM_PROMPT = load_prompt("pipeline/planner.md")


class PlanValidationError(ValueError):
    """Raised when a PlanOutput violates the planner contract."""


class Planner:
    """Planner that extracts problem units and assigns their functional roles."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client

    def plan(
        self,
        patient_state: PatientState,
        *,
        advisory_heuristics: list[str] | None = None,
    ) -> PlanOutput:
        llm_client = self.llm_client or LLMClient(
            structured_mock_factory=lambda system_prompt, user_prompt, schema: _mock_plan_output(
                patient_state
            )
        )
        base_prompt = build_planner_user_prompt(
            patient_state,
            advisory_heuristics=advisory_heuristics,
        )
        effective_prompt = base_prompt
        for semantic_attempt in range(2):
            result = llm_client.generate_structured(
                PLANNER_SYSTEM_PROMPT,
                effective_prompt,
                PlanOutput,
            )
            plan_output = _canonicalize_plan_entities(
                cast(PlanOutput, result),
                patient_state,
            )
            try:
                validate_plan_output(plan_output, patient_state=patient_state)
                return plan_output
            except PlanValidationError as exc:
                if semantic_attempt >= 1:
                    if not patient_state.diagnosis_names and patient_state.procedure_names:
                        repaired = _repair_procedure_only_plan(
                            plan_output,
                            patient_state,
                            validation_error=str(exc),
                        )
                        if repaired is not None:
                            try:
                                validate_plan_output(repaired, patient_state=patient_state)
                            except PlanValidationError:
                                pass
                            else:
                                return repaired
                        fallback = _procedure_only_fallback_plan(
                            patient_state,
                            validation_error=str(exc),
                        )
                        validate_plan_output(fallback, patient_state=patient_state)
                        return fallback
                    raise
                effective_prompt = (
                    f"{base_prompt}\nSemantic repair:\n"
                    + json.dumps(
                        {
                            "error": str(exc),
                            "previous_plan": plan_output.model_dump(mode="json"),
                            "allowed_diagnoses_exact": patient_state.diagnosis_names,
                            "allowed_procedures_exact": patient_state.procedure_names,
                            "procedure_anchor_encoding": "procedure:<exact allowed procedure>",
                            "procedure_only_rule": (
                                "When allowed_diagnoses_exact is empty, every unit must use "
                                "a procedure anchor; never create a diagnosis from narrative context."
                            ),
                            "instruction": (
                                "Repair entity assignment and coverage only. Copy every "
                                "diagnosis and procedure character-for-character from the "
                                "allowed lists; preserve clinically valid grouping and roles."
                            ),
                        },
                        ensure_ascii=True,
                        default=str,
                    )
                )
        raise AssertionError("unreachable planner semantic retry state")


def validate_plan_output(
    plan_output: PlanOutput,
    *,
    patient_state: PatientState | None = None,
) -> None:
    """Validate hard planner contract constraints."""

    if not plan_output.problem_units:
        raise PlanValidationError("PlanOutput must contain at least one problem unit.")

    primary_units = [
        unit for unit in plan_output.problem_units if unit.role == ProblemUnitRole.PRIMARY
    ]
    if not primary_units:
        raise PlanValidationError("PlanOutput must contain at least one primary problem unit.")
    if len(primary_units) > 2:
        raise PlanValidationError("PlanOutput must not contain more than two primary units.")

    unit_ids = [unit.unit_id for unit in plan_output.problem_units]
    if len(unit_ids) != len(set(unit_ids)):
        raise PlanValidationError("ProblemUnit unit_id values must be unique.")

    if patient_state is not None:
        _validate_patient_context_coverage(plan_output, patient_state)


def _canonicalize_plan_entities(
    plan_output: PlanOutput,
    patient_state: PatientState,
) -> PlanOutput:
    diagnosis_lookup = _unique_entity_lookup(patient_state.diagnosis_names)
    procedure_lookup = _unique_entity_lookup(patient_state.procedure_names)
    units = []
    for unit in plan_output.problem_units:
        anchor = _canonicalize_unit_anchor(
            unit.anchor_diagnosis,
            diagnosis_lookup=diagnosis_lookup,
            procedure_lookup=procedure_lookup,
        )
        units.append(
            unit.model_copy(
                update={
                    "anchor_diagnosis": anchor,
                    "related_diagnoses": [
                        _canonicalize_entity(diagnosis, diagnosis_lookup)
                        for diagnosis in unit.related_diagnoses
                    ],
                    "related_procedures": [
                        _canonicalize_entity(
                            _strip_procedure_anchor_prefix(procedure),
                            procedure_lookup,
                        )
                        for procedure in unit.related_procedures
                    ],
                }
            )
        )
    return plan_output.model_copy(update={"problem_units": units})


def _canonicalize_unit_anchor(
    anchor: str,
    *,
    diagnosis_lookup: dict[str, str],
    procedure_lookup: dict[str, str],
) -> str:
    if anchor.startswith("procedure:"):
        procedure = anchor.split(":", 1)[1]
        return f"procedure:{_canonicalize_entity(procedure, procedure_lookup)}"

    key = _entity_match_key(anchor)
    diagnosis = diagnosis_lookup.get(key)
    procedure = procedure_lookup.get(key)
    if diagnosis is not None and procedure is None:
        return diagnosis
    if procedure is not None and diagnosis is None:
        return f"procedure:{procedure}"

    anchor_type, anchor_name = parse_problem_unit_anchor(anchor)
    return f"procedure:{anchor_name}" if anchor_type == "procedure" else anchor_name


def _canonicalize_entity(value: str, lookup: dict[str, str]) -> str:
    return lookup.get(_entity_match_key(value), value)


def _unique_entity_lookup(values: list[str]) -> dict[str, str]:
    grouped: dict[str, list[str]] = {}
    for value in values:
        grouped.setdefault(_entity_match_key(value), []).append(value)
    return {
        key: candidates[0]
        for key, candidates in grouped.items()
        if len(set(candidates)) == 1
    }


def _entity_match_key(value: str) -> str:
    return " ".join(re.sub(r"[\W_]+", " ", value.casefold()).split())


def build_planner_user_prompt(
    patient_state: PatientState,
    *,
    advisory_heuristics: list[str] | None = None,
) -> str:
    """Build the user prompt for problem decomposition without medication recommendation fields."""

    context = {
        "demographics": patient_state.demographics,
        "current_visit": {
            "diagnoses": _entity_prompt_list(patient_state.diagnoses),
            "procedures": _entity_prompt_list(patient_state.procedures),
            "labs": patient_state.labs[:50],
            "clinical_summary": _planner_clinical_summary(patient_state.notes_summary),
        },
        "history": _planner_history(patient_state.medication_history),
    }
    heuristics = list(dict.fromkeys(advisory_heuristics or []))
    if heuristics:
        context["planner_memory"] = {
            "advisory_heuristics": heuristics,
            "usage": (
                "These are scoped reminders from prior cases, not mandatory assignments. "
                "Apply each reminder only when it is clinically appropriate for this patient."
            ),
        }
    return (
        "Decompose the patient context into clinical problem units and assign each unit one role: "
        "primary, comorbidity_coupled, constraint, or background.\n"
        "Use an exact diagnosis as a diagnosis anchor or procedure:<exact procedure> as a "
        "procedure anchor. Create a procedure-centered unit only for a distinct medication "
        "decision that no diagnosis-centered unit can adequately own; keep routine access, "
        "feeding-device, and purely diagnostic procedures related to the relevant unit.\n"
        "Do not recommend medications. Do not call tools. Use history only to identify continuity, "
        "recurrence, or clinically coupled problems.\n"
        "Patient context:\n"
        f"{json.dumps(context, ensure_ascii=True, default=str)}"
    )


def _validate_patient_context_coverage(
    plan_output: PlanOutput,
    patient_state: PatientState,
) -> None:
    expected_diagnoses = set(patient_state.diagnosis_names)
    expected_procedures = set(patient_state.procedure_names)
    used_diagnoses: set[str] = set()
    used_procedures: set[str] = set()

    for unit in plan_output.problem_units:
        anchor = _strip_procedure_anchor_prefix(unit.anchor_diagnosis)
        if unit.anchor_diagnosis in expected_diagnoses:
            used_diagnoses.add(unit.anchor_diagnosis)
        elif anchor in expected_procedures:
            used_procedures.add(anchor)
        elif unit.anchor_diagnosis == "current_visit_problem":
            if expected_diagnoses or expected_procedures:
                raise PlanValidationError(
                    "ProblemUnit anchor_diagnosis 'current_visit_problem' is allowed only "
                    "when the patient context has no diagnosis or procedure."
                )
        else:
            raise PlanValidationError(
                "ProblemUnit anchor_diagnosis is not present in patient context: "
                f"{unit.anchor_diagnosis!r}."
            )

        for diagnosis in unit.related_diagnoses:
            if diagnosis not in expected_diagnoses:
                raise PlanValidationError(
                    f"ProblemUnit related_diagnoses contains unknown diagnosis: {diagnosis!r}."
                )
            used_diagnoses.add(diagnosis)

        for procedure in unit.related_procedures:
            normalized_procedure = _strip_procedure_anchor_prefix(procedure)
            if normalized_procedure not in expected_procedures:
                raise PlanValidationError(
                    f"ProblemUnit related_procedures contains unknown procedure: {procedure!r}."
                )
            used_procedures.add(normalized_procedure)

    missing_diagnoses = expected_diagnoses - used_diagnoses
    missing_procedures = expected_procedures - used_procedures
    if missing_diagnoses or missing_procedures:
        details = {
            "missing_diagnoses": sorted(missing_diagnoses),
            "missing_procedures": sorted(missing_procedures),
        }
        raise PlanValidationError(
            "PlanOutput must assign every patient diagnosis and procedure to at least one "
            f"problem unit: {details}."
        )


def _strip_procedure_anchor_prefix(value: str) -> str:
    return value.removeprefix("procedure:")


def _mock_plan_output(patient_state: PatientState) -> PlanOutput:
    diagnoses = patient_state.diagnosis_names
    procedures = patient_state.procedure_names
    notes_summary = patient_state.notes_summary
    historical_context: dict[str, Any] = {
        "prior_visit_count": len(patient_state.medication_history),
    }

    if diagnoses:
        units = [
            ProblemUnit(
                unit_id=f"unit-{index + 1}",
                anchor_diagnosis=diagnosis,
                related_diagnoses=[],
                related_procedures=procedures if index == 0 else [],
                relevant_labs=patient_state.labs,
                relevant_notes=notes_summary,
                historical_context=historical_context,
                role=ProblemUnitRole.PRIMARY if index == 0 else ProblemUnitRole.BACKGROUND,
            )
            for index, diagnosis in enumerate(diagnoses)
        ]
    elif procedures:
        units = [
            ProblemUnit(
                unit_id="unit-1",
                anchor_diagnosis=f"procedure:{procedures[0]}",
                related_diagnoses=[],
                related_procedures=procedures,
                relevant_labs=patient_state.labs,
                relevant_notes=notes_summary,
                historical_context=historical_context,
                role=ProblemUnitRole.PRIMARY,
            )
        ]
    else:
        units = [
            ProblemUnit(
                unit_id="unit-1",
                anchor_diagnosis="current_visit_problem",
                related_diagnoses=[],
                related_procedures=[],
                relevant_labs=patient_state.labs,
                relevant_notes=notes_summary,
                historical_context=historical_context,
                role=ProblemUnitRole.PRIMARY,
            )
        ]

    return PlanOutput(
        problem_units=units,
        planning_rationale_summary=(
            "Mock planner deterministically creates one unit per diagnosis, with the first unit "
            "assigned primary and remaining units assigned background."
        ),
        warnings=["Mock planner output is deterministic and does not use clinical reasoning."],
    )


def _procedure_only_fallback_plan(
    patient_state: PatientState,
    *,
    validation_error: str,
) -> PlanOutput:
    """Return a valid plan when repeated LLM outputs invent an absent diagnosis."""

    procedures = patient_state.procedure_names
    return PlanOutput(
        problem_units=[
            ProblemUnit(
                unit_id="procedure-only-unit",
                anchor_diagnosis=f"procedure:{procedures[0]}",
                related_diagnoses=[],
                related_procedures=procedures,
                relevant_labs=patient_state.labs,
                relevant_notes=patient_state.notes_summary,
                historical_context={
                    "prior_visit_count": len(patient_state.medication_history),
                },
                role=ProblemUnitRole.PRIMARY,
            )
        ],
        planning_rationale_summary=(
            "The current visit has no coded diagnosis. All current-visit procedures are "
            "retained in one primary medication-decision unit after repeated generated "
            "plans used an entity outside the allowed current-visit lists."
        ),
        warnings=[
            "Procedure-only deterministic fallback used after semantic repair failed: "
            f"{validation_error}"
        ],
    )


def _repair_procedure_only_plan(
    plan_output: PlanOutput,
    patient_state: PatientState,
    *,
    validation_error: str,
) -> PlanOutput | None:
    """Project invalid narrative anchors onto each unit's exact procedures."""

    expected = patient_state.procedure_names
    expected_set = set(expected)
    if not plan_output.problem_units or not expected:
        return None

    repaired_units: list[ProblemUnit] = []
    used_procedures: set[str] = set()
    for unit in plan_output.problem_units:
        related = list(
            dict.fromkeys(
                normalized
                for value in unit.related_procedures
                if (normalized := _strip_procedure_anchor_prefix(value)) in expected_set
            )
        )
        anchor = _strip_procedure_anchor_prefix(unit.anchor_diagnosis)
        if anchor not in expected_set:
            anchor = next(
                (procedure for procedure in related if procedure not in used_procedures),
                related[0] if related else "",
            )
        if not anchor:
            return None
        used_procedures.add(anchor)
        used_procedures.update(related)
        repaired_units.append(
            unit.model_copy(
                update={
                    "anchor_diagnosis": f"procedure:{anchor}",
                    "related_diagnoses": [],
                    "related_procedures": related,
                }
            )
        )

    if used_procedures != expected_set:
        return None
    return plan_output.model_copy(
        update={
            "problem_units": repaired_units,
            "warnings": [
                *plan_output.warnings,
                "Procedure-only anchors were projected onto exact current-visit "
                f"procedures after semantic repair failed: {validation_error}",
            ],
        }
    )


def _entity_prompt_list(entities: list[Any]) -> list[str]:
    names: list[str] = []
    for entity in entities:
        name = _entity_prompt_name(entity)
        if name:
            names.append(name)
    return names


def _entity_prompt_name(entity: Any) -> str | None:
    data = entity.model_dump(mode="json", exclude_none=True) if hasattr(entity, "model_dump") else entity
    if isinstance(data, dict):
        value = data.get("description") or data.get("name")
        return str(value).strip() if value is not None and str(value).strip() else None
    if data is None:
        return None
    value = str(data).strip()
    return value or None


def _planner_history(medication_history: list[dict[str, Any]]) -> dict[str, Any]:
    recent_visits = [
        _compact_history_visit(visit)
        for visit in medication_history[-2:]
    ]
    return {
        "prior_visit_count": len(medication_history),
        "recent_visits": recent_visits,
    }


def _compact_history_visit(visit: dict[str, Any]) -> dict[str, Any]:
    return {
        "visit_index": visit.get("visit_index"),
        "diagnoses": _compact_history_entity_names(visit.get("diagnoses", []), limit=12),
        "procedures": _compact_history_entity_names(visit.get("procedures", []), limit=8),
        "medications": [str(drug) for drug in visit.get("medications", [])[:20]],
    }


def _compact_history_entity_names(values: Any, *, limit: int) -> list[str]:
    if not isinstance(values, list):
        return []
    compacted: list[str] = []
    for item in values[:limit]:
        if hasattr(item, "model_dump"):
            data = item.model_dump(mode="json", exclude_none=True)
        elif isinstance(item, dict):
            data = item
        else:
            compacted.append(str(item))
            continue

        name = data.get("description") or data.get("name")
        if name is not None:
            compacted.append(str(name))
    return compacted


def _planner_clinical_summary(notes_summary: str | dict[str, Any] | None) -> str | dict[str, Any] | None:
    if not isinstance(notes_summary, dict):
        return (
            _truncate(notes_summary, PLANNER_NOTE_FIELD_MAX_CHARS)
            if isinstance(notes_summary, str)
            else notes_summary
        )

    preferred_keys = [
        "chief complaint",
        "history of present illness",
        "past medical history",
        "family history",
        "allergies",
    ]
    compact: dict[str, Any] = {}
    for key in preferred_keys:
        if key in notes_summary and notes_summary[key] not in (None, "", [], {}):
            compact[key] = _truncate(notes_summary[key], PLANNER_NOTE_FIELD_MAX_CHARS)
    return compact


def _truncate(value: Any, limit: int) -> Any:
    if not isinstance(value, str):
        return value
    return value if len(value) <= limit else value[:limit] + "..."
