from __future__ import annotations

import json
from typing import Any, cast

from clinical_agent.llm.client import LLMClient
from clinical_agent.llm.prompt_catalog import load_prompt
from clinical_agent.schemas.audit import AuditResult, PatchAction
from clinical_agent.schemas.decision import MergedDecision, UnitDecision
from clinical_agent.schemas.evidence import EvidenceItem
from clinical_agent.modules.prompt_context import build_patient_prompt_context
from clinical_agent.schemas.patient import PatientState
from clinical_agent.schemas.planning import PlanOutput
from clinical_agent.schemas.summarize import (
    DrugLevelRationale,
    FinalRecommendation,
    SummaryDraft,
)


class Summarizer:
    """Write a bounded final explanation without altering clinical decisions."""

    def summarize(
        self,
        *,
        patient_state: PatientState,
        plan_output: PlanOutput,
        merged_decision: MergedDecision,
        unit_decisions: list[UnitDecision],
        audit_history: list[AuditResult] | None = None,
        patch_history: list[PatchAction] | None = None,
        workspace: dict[str, Any] | None = None,
    ) -> FinalRecommendation:
        audit_history = audit_history or []
        workspace = workspace if workspace is not None else {}
        final_medication_set = _canonical_drugs(merged_decision.final_candidate_drugs)
        evidence = _build_summary_evidence(
            unit_decisions,
            final_medication_set,
        )
        known_warnings = _known_warnings(
            final_medication_set=final_medication_set,
            evidence=evidence,
            audit_history=audit_history,
            merged_decision=merged_decision,
        )
        prompt = _build_summary_prompt(
            patient_state=patient_state,
            plan_output=plan_output,
            final_medication_set=final_medication_set,
            unit_decisions=unit_decisions,
            audit_history=audit_history,
            known_warnings=known_warnings,
        )
        system_prompt = load_prompt("pipeline/summary.md")
        mock_factory = lambda system, user, schema: _mock_summary_draft(
            final_medication_set=final_medication_set,
            unit_decisions=unit_decisions,
            evidence=evidence,
            known_warnings=known_warnings,
        )
        raw_draft = cast(
            SummaryDraft,
            LLMClient(structured_mock_factory=mock_factory).generate_structured(
                system_prompt,
                json.dumps(prompt, ensure_ascii=True, default=str),
                SummaryDraft,
            ),
        )
        draft = normalize_summary_draft(
            raw_draft,
            final_medication_set=final_medication_set,
            unit_decisions=unit_decisions,
        )

        recommendation = FinalRecommendation(
            final_medication_set=final_medication_set,
            decision_rationale=draft.decision_rationale,
            drug_level_rationale=draft.drug_level_rationale,
            evidence=draft.evidence,
            warnings=_dedupe_strings([*draft.warnings, *known_warnings]),
        )
        validate_final_recommendation(
            recommendation,
            merged_decision=merged_decision,
            unit_decisions=unit_decisions,
        )
        workspace.setdefault("summarizer", {}).update(
            {
                "system_prompt": system_prompt,
                "user_prompt": prompt,
                "llm_output": draft.model_dump(mode="json"),
                "final_recommendation": recommendation.model_dump(mode="json"),
            }
        )
        return recommendation


def normalize_summary_draft(
    draft: SummaryDraft,
    *,
    final_medication_set: list[str],
    unit_decisions: list[UnitDecision],
) -> SummaryDraft:
    """Enforce the summary's echo-only contract without another LLM call."""

    canonical = _canonical_drugs(final_medication_set)
    canonical_by_key = {_drug_key(drug): drug for drug in canonical}
    rationale_by_key: dict[str, DrugLevelRationale] = {}
    for item in draft.drug_level_rationale:
        key = _drug_key(item.drug_name)
        if key in canonical_by_key and key not in rationale_by_key:
            rationale_by_key[key] = item.model_copy(
                update={"drug_name": canonical_by_key[key]}
            )

    fallback_by_drug: dict[str, str] = {}
    for decision in unit_decisions:
        for drug in decision.recommended_drugs:
            fallback_by_drug.setdefault(_drug_key(drug), decision.unit_rationale)
    rationales = [
        rationale_by_key.get(key)
        or DrugLevelRationale(
            drug_name=drug,
            rationale=(
                fallback_by_drug.get(key)
                or "Retained from the patch-adjusted unit decision."
            ),
        )
        for drug in canonical
        for key in [_drug_key(drug)]
    ]

    allowed_evidence = {
        (item.source, item.summary): item
        for decision in unit_decisions
        for item in decision.evidence
    }
    evidence = _dedupe_evidence(
        [
            allowed_evidence[(item.source, item.summary)]
            for item in draft.evidence
            if (item.source, item.summary) in allowed_evidence
        ]
    )
    return draft.model_copy(
        update={
            "final_medication_set": canonical,
            "drug_level_rationale": rationales,
            "evidence": evidence,
        }
    )


def validate_final_recommendation(
    recommendation: FinalRecommendation,
    *,
    merged_decision: MergedDecision,
    unit_decisions: list[UnitDecision],
) -> None:
    expected = _canonical_drugs(merged_decision.final_candidate_drugs)
    if recommendation.final_medication_set != expected:
        raise ValueError("final recommendation changed the merged medication set")
    expected_keys = [_drug_key(drug) for drug in expected]
    actual_keys = [
        _drug_key(item.drug_name) for item in recommendation.drug_level_rationale
    ]
    if actual_keys != expected_keys or len(set(actual_keys)) != len(actual_keys):
        raise ValueError(
            "final recommendation must contain exactly one rationale per medication"
        )
    allowed_evidence = {
        (item.source, item.summary)
        for decision in unit_decisions
        for item in decision.evidence
    }
    if any(
        (item.source, item.summary) not in allowed_evidence
        for item in recommendation.evidence
    ):
        raise ValueError("final recommendation contains unsupported evidence")


def summarize_recommendation(
    *,
    patient_state: PatientState,
    plan_output: PlanOutput,
    merged_decision: MergedDecision,
    unit_decisions: list[UnitDecision],
    audit_history: list[AuditResult] | None = None,
    patch_history: list[PatchAction] | None = None,
    workspace: dict[str, Any] | None = None,
) -> FinalRecommendation:
    return Summarizer().summarize(
        patient_state=patient_state,
        plan_output=plan_output,
        merged_decision=merged_decision,
        unit_decisions=unit_decisions,
        audit_history=audit_history,
        patch_history=patch_history,
        workspace=workspace,
    )


def _build_summary_evidence(
    unit_decisions: list[UnitDecision],
    final_medication_set: list[str],
) -> list[EvidenceItem]:
    final_drug_keys = {_drug_key(drug) for drug in final_medication_set}
    items: list[EvidenceItem] = []
    for decision in unit_decisions:
        if not final_drug_keys or final_drug_keys & set(_drug_keys(decision.recommended_drugs)):
            items.extend(decision.evidence)
    return _dedupe_evidence(items)


def _build_summary_prompt(
    *,
    patient_state: PatientState,
    plan_output: PlanOutput,
    final_medication_set: list[str],
    unit_decisions: list[UnitDecision],
    audit_history: list[AuditResult],
    known_warnings: list[str],
) -> dict[str, Any]:
    return {
        "agent": "clinical_summarizer",
        "task": (
            "Write an integrated explanation of the patch-adjusted final medication decision from "
            "the supplied final unit decisions. Summarize their conclusions and evidence; do not "
            "perform a new treatment evaluation."
        ),
        "output_rules": {
            "final_medication_set": "Echo final_medication_set exactly; never add, remove, rename, or reorder medications.",
            "decision_rationale": "Integrate the final unit conclusions into one explanation without citation markers or new clinical reasoning.",
            "drug_level_rationale": "Return one concise, medication-specific rationale for each final medication.",
            "warnings": "State only unresolved uncertainty, residual audit risk, or evidence limitations already present in the input.",
            "evidence": "Copy only source/summary items already present in unit evidence that directly support the rationale; do not invent or rewrite evidence.",
        },
        "patient_context": build_patient_prompt_context(
            patient_state,
            include_current_clinical_facts=True,
        ),
        "final_medication_set": final_medication_set,
        "units": _summary_units(
            plan_output=plan_output,
            unit_decisions=unit_decisions,
        ),
        "unresolved_issues": _unresolved_issue_projection(audit_history[-1])
        if audit_history and not audit_history[-1].passed
        else [],
        "known_warnings": known_warnings,
    }


def _summary_units(
    *,
    plan_output: PlanOutput,
    unit_decisions: list[UnitDecision],
) -> list[dict[str, Any]]:
    decisions_by_id = {decision.unit_id: decision for decision in unit_decisions}
    return [
        _unit_projection(unit, decision)
        for unit in plan_output.problem_units
        if (decision := decisions_by_id.get(unit.unit_id)) is not None
    ]


def _unit_projection(
    unit: Any,
    decision: UnitDecision,
) -> dict[str, Any]:
    return {
        "unit_id": decision.unit_id,
        "anchor_diagnosis": unit.anchor_diagnosis,
        "role": unit.role.value,
        "related_diagnoses": unit.related_diagnoses,
        "related_procedures": unit.related_procedures,
        "relevant_labs": unit.relevant_labs,
        "relevant_notes": unit.relevant_notes,
        "historical_context": unit.historical_context,
        "recommended_drugs": decision.recommended_drugs,
        "avoided_drugs": decision.avoided_drugs,
        "certainty_level": decision.certainty_level,
        "uncertainty_reasons": decision.uncertainty_reasons,
        "unit_rationale": decision.unit_rationale,
        "evidence": [item.model_dump(mode="json") for item in decision.evidence],
    }


def _unresolved_issue_projection(audit: AuditResult) -> list[dict[str, Any]]:
    return [
        {
            "target_unit_id": critique.target_unit_id,
            "severity": critique.severity.value,
            "issue_type": critique.issue_type,
            "message": critique.message,
            "suggested_resolution": critique.suggested_resolution,
        }
        for critique in audit.critiques
    ]


def _dedupe_evidence(items: list[EvidenceItem]) -> list[EvidenceItem]:
    seen: set[tuple[str, str]] = set()
    deduped: list[EvidenceItem] = []
    for item in items:
        source = item.source.strip()
        summary = item.summary.strip()
        key = (source, summary)
        if not source or not summary or key in seen:
            continue
        seen.add(key)
        deduped.append(EvidenceItem(source=source, summary=summary))
    return deduped


def _known_warnings(
    *,
    final_medication_set: list[str],
    evidence: list[EvidenceItem],
    audit_history: list[AuditResult],
    merged_decision: MergedDecision,
) -> list[str]:
    warnings: list[str] = []
    if final_medication_set and not evidence:
        warnings.append("No structured decision evidence was available for the final medication set.")
    if audit_history and not audit_history[-1].passed:
        warnings.append("The latest audit retained unresolved critiques.")
    if merged_decision.conflicts:
        warnings.append("The merged decision retains unresolved medication conflicts.")
    return warnings




def _mock_summary_draft(
    *,
    final_medication_set: list[str],
    unit_decisions: list[UnitDecision],
    evidence: list[EvidenceItem],
    known_warnings: list[str],
) -> SummaryDraft:
    decision_rationale = (
        f"The patch-adjusted final medication set contains {', '.join(final_medication_set) or 'no medications'}."
    )
    return SummaryDraft(
        final_medication_set=final_medication_set,
        decision_rationale=decision_rationale,
        drug_level_rationale=[
            DrugLevelRationale(drug_name=drug, rationale=_fallback_drug_rationale(drug, unit_decisions))
            for drug in final_medication_set
        ],
        warnings=known_warnings,
        evidence=evidence,
    )


def _fallback_drug_rationale(drug: str, unit_decisions: list[UnitDecision]) -> str:
    for decision in unit_decisions:
        if _drug_key(drug) in _drug_keys(decision.recommended_drugs):
            return decision.unit_rationale or f"Retained from the {decision.unit_id} medication decision."
    return "Retained in the patch-adjusted final medication set."


def _canonical_drugs(drugs: list[str]) -> list[str]:
    seen: set[str] = set()
    canonical: list[str] = []
    for drug in drugs:
        normalized = _normalize_drug_name(drug)
        key = _drug_key(normalized)
        if normalized and key not in seen:
            seen.add(key)
            canonical.append(normalized)
    return canonical


def _drug_keys(drugs: list[str]) -> list[str]:
    return sorted(_drug_key(drug) for drug in drugs)


def _drug_key(drug: str) -> str:
    return _normalize_drug_name(drug).casefold()


def _normalize_drug_name(drug_name: str) -> str:
    return " ".join(drug_name.strip().split())


def _dedupe_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        normalized = value.strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return result
