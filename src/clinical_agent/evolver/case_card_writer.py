from __future__ import annotations

from pathlib import Path

from clinical_agent.schemas.audit import (
    AuditCritique,
    PatchAction,
    scope_audit_critique_ids,
)
from clinical_agent.schemas.evolve import BootstrapCaseAnalysis, CaseCard
from clinical_agent.modules.auditor import validate_audit_result
from clinical_agent.workflow.state import WorkflowState


class CaseCardWriter:
    """Write a CaseCard from completed workflow state without updating memory."""

    def write(self, state: WorkflowState) -> CaseCard:
        if state.patient_state is None:
            raise ValueError("WorkflowState.patient_state is required to write CaseCard.")
        if not state.patient_state.current_medications:
            raise ValueError(
                "PatientState.current_medications is empty; a labeled CaseCard "
                "cannot be written."
            )

        predicted_medications = (
            state.final_recommendation.final_medication_set
            if state.final_recommendation is not None
            else (
                state.merged_decision.final_candidate_drugs
                if state.merged_decision is not None
                else []
            )
        )
        true_medications = list(state.patient_state.current_medications)
        predicted_keyed = {_normalize(drug): drug for drug in predicted_medications}
        true_keyed = {_normalize(drug): drug for drug in true_medications}
        label_drug_attributions = _load_bootstrap_drug_attributions(state)
        audit_critiques, patch_actions = _case_card_audit_artifacts(state)

        case_card = CaseCard(
            case_id=f"case-{state.run_id}",
            patient_id=state.patient_state.patient_id,
            visit_id=state.patient_state.visit_id,
            dataset_name=state.patient_state.dataset_name,
            input_summary={
                "diagnosis_count": len(state.patient_state.diagnoses),
                "patient_context": {
                    "demographics": state.patient_state.demographics,
                    "diagnoses": state.patient_state.diagnosis_names,
                    "procedures": state.patient_state.procedure_names,
                    "labs": state.patient_state.labs,
                    "notes_summary": state.patient_state.notes_summary,
                    "visit_history": state.patient_state.medication_history,
                },
                "procedure_count": len(state.patient_state.procedures),
                "has_notes_summary": state.patient_state.notes_summary is not None,
                "raw_source_refs": state.patient_state.raw_source_refs,
                "label_drug_attributions": label_drug_attributions,
                "final_recommendation": (
                    state.final_recommendation.model_dump(mode="json")
                    if state.final_recommendation is not None
                    else None
                ),
            },
            problem_units=state.plan_output.problem_units if state.plan_output else [],
            candidate_sets={
                unit_id: [candidate.drug_name for candidate in bundle.candidate_entries]
                for unit_id, bundle in state.memory_bundles_by_unit.items()
            },
            entity_candidate_sets={
                unit_id: {
                    f"{memory.entity_type}:{memory.entity_name}": [
                        candidate.drug_name for candidate in memory.candidate_entries
                    ]
                    for memory in bundle.entity_memories
                }
                for unit_id, bundle in state.memory_bundles_by_unit.items()
            },
            unit_decisions=state.unit_decisions,
            predicted_medications=predicted_medications,
            true_medications=true_medications,
            missing_true_drugs=[
                drug for key, drug in true_keyed.items() if key not in predicted_keyed
            ],
            extra_predicted_drugs=[
                drug for key, drug in predicted_keyed.items() if key not in true_keyed
            ],
            audit_critiques=audit_critiques,
            patch_actions=patch_actions,
        )
        state.case_card = case_card
        validate_case_card_consistency(state)
        return case_card


def validate_case_card_consistency(state: WorkflowState) -> None:
    if state.case_card is None:
        raise ValueError("runner state has no CaseCard")
    if state.patient_state is None:
        raise ValueError("CaseCard runner state has no PatientState")
    card = state.case_card
    if card.case_id != f"case-{state.run_id}":
        raise ValueError("CaseCard case_id does not match runner state")
    if (
        card.patient_id != state.patient_state.patient_id
        or card.visit_id != state.patient_state.visit_id
        or card.dataset_name != state.patient_state.dataset_name
    ):
        raise ValueError("CaseCard patient identity does not match runner state")
    if state.plan_output is None or card.problem_units != state.plan_output.problem_units:
        raise ValueError("CaseCard problem_units do not match runner state")
    if card.unit_decisions != state.unit_decisions:
        raise ValueError("CaseCard unit_decisions do not match runner state")
    for audit in state.audit_history:
        validate_audit_result(audit, plan_output=state.plan_output)

    expected_summary = {
        "diagnosis_count": len(state.patient_state.diagnoses),
        "patient_context": {
            "demographics": state.patient_state.demographics,
            "diagnoses": state.patient_state.diagnosis_names,
            "procedures": state.patient_state.procedure_names,
            "labs": state.patient_state.labs,
            "notes_summary": state.patient_state.notes_summary,
            "visit_history": state.patient_state.medication_history,
        },
        "procedure_count": len(state.patient_state.procedures),
        "has_notes_summary": state.patient_state.notes_summary is not None,
        "raw_source_refs": state.patient_state.raw_source_refs,
        "label_drug_attributions": _load_bootstrap_drug_attributions(state),
        "final_recommendation": (
            state.final_recommendation.model_dump(mode="json")
            if state.final_recommendation is not None
            else None
        ),
    }
    for key, expected in expected_summary.items():
        if card.input_summary.get(key) != expected:
            raise ValueError(f"CaseCard input_summary.{key} does not match runner state")

    expected_candidates = {
        unit_id: [candidate.drug_name for candidate in bundle.candidate_entries]
        for unit_id, bundle in state.memory_bundles_by_unit.items()
    }
    if card.candidate_sets != expected_candidates:
        raise ValueError("CaseCard candidate_sets do not match retrieved memory")
    expected_entity_candidates = {
        unit_id: {
            f"{memory.entity_type}:{memory.entity_name}": [
                candidate.drug_name for candidate in memory.candidate_entries
            ]
            for memory in bundle.entity_memories
        }
        for unit_id, bundle in state.memory_bundles_by_unit.items()
    }
    if card.entity_candidate_sets != expected_entity_candidates:
        raise ValueError("CaseCard entity_candidate_sets do not match retrieved memory")

    expected_prediction = (
        state.final_recommendation.final_medication_set
        if state.final_recommendation is not None
        else state.merged_decision.final_candidate_drugs
        if state.merged_decision is not None
        else []
    )
    if card.predicted_medications != expected_prediction:
        raise ValueError("CaseCard prediction does not match runner state")
    if card.true_medications != state.patient_state.current_medications:
        raise ValueError("CaseCard labels do not match runner state")
    predicted = {_normalize(value) for value in card.predicted_medications}
    truth = {_normalize(value) for value in card.true_medications}
    if {_normalize(value) for value in card.missing_true_drugs} != truth - predicted:
        raise ValueError("CaseCard missing_true_drugs is inconsistent")
    if {_normalize(value) for value in card.extra_predicted_drugs} != predicted - truth:
        raise ValueError("CaseCard extra_predicted_drugs is inconsistent")

    expected_critiques, expected_actions = _case_card_audit_artifacts(state)
    if card.audit_critiques != expected_critiques:
        raise ValueError("CaseCard audit_critiques do not match runner state")
    if card.patch_actions != expected_actions:
        raise ValueError("CaseCard patch_actions do not match runner state")
    unit_ids = {unit.unit_id for unit in card.problem_units}
    critique_ids = {critique.critique_id for critique in card.audit_critiques}
    for action in card.patch_actions:
        if action.target_unit_id not in unit_ids:
            raise ValueError("CaseCard patch action targets an unknown unit")
        if not action.source_critique_ids or any(
            critique_id not in critique_ids
            for critique_id in action.source_critique_ids
        ):
            raise ValueError("CaseCard patch action has unknown source critiques")


def _case_card_audit_artifacts(
    state: WorkflowState,
) -> tuple[list[AuditCritique], list[PatchAction]]:
    critiques: list[AuditCritique] = []
    id_candidates: dict[tuple[str, str | None], list[str]] = {}
    for loop_index, audit in enumerate(state.audit_history):
        scoped = scope_audit_critique_ids(audit, loop_index=loop_index)
        critiques.extend(scoped.critiques)
        for original, normalized in zip(audit.critiques, scoped.critiques):
            key = (original.critique_id, original.target_unit_id)
            id_candidates.setdefault(key, []).append(normalized.critique_id)

    used: dict[tuple[str, str | None], int] = {}
    actions: list[PatchAction] = []
    for action in state.patch_history:
        remapped: list[str] = []
        for source_id in action.source_critique_ids:
            exact_key = (source_id, action.target_unit_id)
            fallback_key = next(
                (key for key in id_candidates if key[0] == source_id),
                exact_key,
            )
            key = exact_key if exact_key in id_candidates else fallback_key
            candidates = id_candidates.get(key, [])
            index = used.get(key, 0)
            if candidates:
                remapped.append(candidates[min(index, len(candidates) - 1)])
                used[key] = index + 1
            else:
                remapped.append(source_id)
        actions.append(
            action.model_copy(
                update={"source_critique_ids": list(dict.fromkeys(remapped))}
            )
        )
    return critiques, actions


def _normalize(drug_name: str) -> str:
    return " ".join(drug_name.strip().casefold().split())


def _load_bootstrap_drug_attributions(state: WorkflowState) -> list[dict]:
    record_index = state.workspace.get("record_index")
    output_dir = state.workspace.get("bootstrap_case_output_dir")
    if output_dir is None:
        memory_path = state.workspace.get("memory_path")
        if memory_path:
            output_dir = Path(str(memory_path)).parent / "case_outputs"
    if record_index is None or output_dir is None:
        return []

    path = Path(str(output_dir)) / f"case_{int(record_index):06d}.json"
    if not path.exists():
        state.workspace.setdefault("case_card_writer", {})[
            "bootstrap_attribution_status"
        ] = f"missing:{path}"
        return []
    try:
        analysis = BootstrapCaseAnalysis.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        state.workspace.setdefault("case_card_writer", {})[
            "bootstrap_attribution_status"
        ] = f"invalid:{type(exc).__name__}:{exc}"
        return []

    patient = state.patient_state
    if (
        patient is None
        or analysis.patient_id != patient.patient_id
        or analysis.visit_id != patient.visit_id
        or analysis.dataset_name != patient.dataset_name
    ):
        state.workspace.setdefault("case_card_writer", {})[
            "bootstrap_attribution_status"
        ] = "identity_mismatch"
        return []

    state.workspace.setdefault("case_card_writer", {})[
        "bootstrap_attribution_status"
    ] = f"loaded:{path}"
    return [
        attribution.model_dump(mode="json")
        for attribution in analysis.drug_attributions
    ]
