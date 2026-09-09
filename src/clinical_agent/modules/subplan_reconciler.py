from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from typing import Any, Callable

from clinical_agent.llm.client import LLMClient
from clinical_agent.llm.prompt_catalog import load_prompt
from clinical_agent.config.settings import get_settings
from clinical_agent.modules.medication_prior import (
    patient_expected_medication_count,
    patient_medication_prior,
    patient_medication_prior_signature,
    patient_training_neighbor_votes,
)
from clinical_agent.modules.medication_aliases import medication_alias_rows
from clinical_agent.modules.memory_prompt import project_memory_bundle
from clinical_agent.modules.prompt_context import build_patient_prompt_context
from clinical_agent.modules.subplan_executor import (
    _decision_selection_context,
    _normalize_text,
    _with_tool_supported_decision_hints,
)
from clinical_agent.schemas.decision import (
    AuditPatchSuggestionReview,
    CaseMedicationSelectionDraft,
    CaseUnitReconciliation,
    MedicationSuggestionDeviation,
    UnitDecision,
)
from clinical_agent.schemas.evidence import EvidenceItem
from clinical_agent.schemas.memory import MemoryBundle
from clinical_agent.schemas.patient import (
    PatientState,
    allergy_name_matches,
    explicit_allergy_text,
)
from clinical_agent.schemas.planning import PlanOutput, ProblemUnit
from clinical_agent.schemas.tools import ToolResult
from clinical_agent.tools.clinical_tools import default_clinical_tool_registry
from clinical_agent.tools.mock_tools import default_mock_tool_registry
from clinical_agent.tools.registry import ToolRegistry


SUBPLAN_RECONCILIATION_POLICY_VERSION = 60
SUBPLAN_RECONCILIATION_SUGGESTION_POLICY_VERSION = 6
_MAX_SUPPORTING_UNITS_PER_OPTION = 3
_MAX_CONTEXT_LINKS_PER_OPTION = 2
_MAX_COLLECTED_CONTEXT_LINKS_PER_OPTION = 8
_MAX_RULE_GUIDANCE_PER_OPTION = 2
_MAX_COLLECTED_RULE_GUIDANCE_PER_OPTION = 12
_MAX_RULE_RATIONALE_CHARS = 80
_MAX_UNIT_GUIDANCE_CHARS = 1600
_MAX_STRATEGY_STEP_CHARS = 200
_MAX_RECOVERY_REVIEW_OPTIONS = 6
_ALLOW_WEAK_RECOVERY_REVIEW = True
_MIN_RECOVERY_ENTITY_PREVALENCE = 0.05
_MAX_RECOVERY_COHORT_RANK = 20
_TRAIN_NEIGHBOR_COUNT = 10
_MIN_TRAIN_NEIGHBOR_CONSENSUS_VOTES = 9
# Diagnostic switch. The default keeps the existing LLM-calibrated policy; the
# recall-oriented policies are enabled only by bounded replay experiments.
_RETAIN_ALL_REVIEW_OPTIONS = False
_RETAIN_SUPPORTED_REVIEW_OPTIONS = False
_SUGGESTION_ADDITION_POLICY = "direct_or_home_or_rule"
_SUGGESTION_REMOVAL_POLICY = "clinical_judgment"
_MAX_PRESELECTION_LOOKUP_DRUGS = 8
_MAX_LOOKUP_FIELD_CHARS = 420


def reconcile_subplan_decisions(
    *,
    patient_state: PatientState,
    plan_output: PlanOutput,
    memory_bundles_by_unit: dict[str, MemoryBundle],
    unit_decisions: list[UnitDecision],
    history_priority_names: list[str],
    suggested_medications: set[str] | None = None,
    suggestion_source: str | None = None,
    suggestion_confidences: dict[str, float] | None = None,
    audit_review_context: dict[str, Any] | None = None,
    audit_patch_review_only: bool = False,
    suggestion_resolver: Callable[[list[dict[str, Any]]], set[str]] | None = None,
    tool_registry: ToolRegistry | None = None,
) -> tuple[list[UnitDecision], dict[str, Any]]:
    precomputed_options: list[dict[str, Any]] | None = None
    suggestion_requested = (
        suggested_medications is not None or suggestion_resolver is not None
    )
    if suggested_medications is None and suggestion_resolver is not None:
        precomputed_options, _ = _global_medication_options(
            patient_state=patient_state,
            plan_output=plan_output,
            memory_bundles_by_unit=memory_bundles_by_unit,
            unit_decisions=unit_decisions,
            history_priority_names=history_priority_names,
        )
        suggested_medications = suggestion_resolver(precomputed_options)
    prompt, options = _build_reconciliation_prompt(
        patient_state=patient_state,
        plan_output=plan_output,
        memory_bundles_by_unit=memory_bundles_by_unit,
        unit_decisions=unit_decisions,
        history_priority_names=history_priority_names,
        suggested_medications=suggested_medications,
        suggestion_source=suggestion_source,
        suggestion_confidences=suggestion_confidences,
        audit_review_context=audit_review_context,
        audit_patch_review_only=audit_patch_review_only,
        precomputed_options=precomputed_options,
    )
    permitted_suggestion_additions = (
        set(_suggestion_addition_permissions(options))
        if suggested_medications is not None
        else None
    )
    audit_patch_suggestions = _audit_patch_suggestions(audit_review_context)
    if audit_patch_review_only and (
        suggested_medications is None or not audit_patch_suggestions
    ):
        raise ValueError(
            "audit_patch_review_only requires suggested_medications and patch suggestions"
        )
    permitted_suggestion_removals = (
        set(_suggestion_removal_permissions(patient_state, options))
        if suggested_medications is not None
        and _SUGGESTION_REMOVAL_POLICY == "hospitalization_evidence_only"
        else None
    )
    lookup_result = _lookup_added_medication_context(
        options,
        suggested_medications=suggested_medications,
        local_decisions=unit_decisions,
        tool_registry=tool_registry,
    )
    if lookup_result is not None:
        prompt["candidate_medication_lookup"] = lookup_result.content
        prompt["candidate_medication_lookup_policy"] = {
            "status": "background_only",
            "instruction": (
                "Resolver output is background knowledge only. It does not prove that a "
                "medication was used during this hospitalization and cannot override "
                "patient evidence, memory, or the supplied candidate boundary. Use it "
                "only to avoid inventing indications, mechanisms, or evidence."
            ),
        }
    priority_names = [item["drug_name"] for item in options if item["priority"]]
    review_options = _select_review_options(options)
    review_names = [item["drug_name"] for item in review_options]
    # A calibrated set may contain a valid long-tail candidate outside the bounded
    # LLM review table. Keep the full option boundary for canonicalization, while
    # requiring explicit accounting only for the options shown to the model.
    allowed_names = [item["drug_name"] for item in options]
    mock_selected_names = (
        sorted(suggested_medications or set())
        if suggestion_requested
        else priority_names
    )
    mock_owner_by_drug = {
        _normalize_text(option["drug_name"]): str(option["supports"][0]["unit_id"])
        for option in options
        if option.get("supports")
    }
    mock_unit_reconciliations = [
        CaseUnitReconciliation(
            unit_id=unit.unit_id,
            recommended_drugs=(
                [
                    name
                    for name in mock_selected_names
                    if mock_owner_by_drug.get(_normalize_text(name)) == unit.unit_id
                ]
            ),
            certainty_level="medium",
            evidence=[
                EvidenceItem(
                    source="mock_reconciler",
                    summary="Mock final reconciliation output.",
                )
            ],
            unit_rationale="Mock final unit reconciliation.",
            uncertainty_reasons=[],
        )
        for unit in plan_output.problem_units
    ]
    mock_factory = lambda _system, _user, _schema: CaseMedicationSelectionDraft(
        recommended_drugs=mock_selected_names,
        excluded_priority_drugs=[
            name
            for name in review_names
            if _normalize_text(name) not in {
                _normalize_text(selected) for selected in mock_selected_names
            }
        ],
        selection_rationale="Mock reconciliation retained global priority options.",
        unit_reconciliations=mock_unit_reconciliations,
        suggestion_deviations=_suggestion_deviations(
            suggested_medications,
            mock_selected_names,
            reason="Mock final reconciliation differed from the supplied suggestion.",
        ),
        audit_patch_reviews=[
            AuditPatchSuggestionReview(
                suggestion_id=str(item["suggestion_id"]),
                disposition="reject",
                rationale="Mock reconciliation rejected the non-binding audit suggestion.",
            )
            for item in audit_patch_suggestions
        ],
    )
    client = LLMClient(structured_mock_factory=mock_factory)
    effective_prompt = prompt
    draft: CaseMedicationSelectionDraft | None = None
    model_draft: CaseMedicationSelectionDraft | None = None
    for semantic_attempt in range(3):
        raw = client.generate_structured(
            load_prompt("pipeline/reconciler.md"),
            json.dumps(effective_prompt, ensure_ascii=True, default=str),
            CaseMedicationSelectionDraft,
        )
        try:
            draft = _validated_selection_draft(
                raw,
                allowed_names=allowed_names,
                required_names=review_names,
                required_unit_ids=[unit.unit_id for unit in plan_output.problem_units],
                suggested_medications=suggested_medications,
                permitted_suggestion_additions=permitted_suggestion_additions,
                permitted_suggestion_removals=permitted_suggestion_removals,
                audit_patch_suggestions=audit_patch_suggestions,
                audit_patch_review_only=audit_patch_review_only,
            )
            model_draft = draft
            break
        except ValueError as exc:
            if semantic_attempt >= 2:
                raise
            repair_details = _selection_repair_details(
                raw,
                allowed_names=allowed_names,
                suggested_medications=suggested_medications,
                permitted_suggestion_additions=permitted_suggestion_additions,
                permitted_suggestion_removals=permitted_suggestion_removals,
                audit_patch_suggestions=audit_patch_suggestions,
                audit_patch_review_only=audit_patch_review_only,
            )
            effective_prompt = {
                **prompt,
                "semantic_repair": {
                    "error": str(exc),
                    "repair_details": repair_details,
                    "previous_draft": raw.model_dump(mode="json"),
                    "instruction": (
                        "Keep the previous top-level recommended_drugs unless the error "
                        "itself requires changing the clinical selection. Correct the "
                        "unit medication union, unique ownership, exact-name accounting, "
                        "final unit evidence, and suggestion deviations using the explicit "
                        "repair_details. Return the complete draft again."
                    ),
                },
            }
    assert draft is not None and model_draft is not None
    reconciled = _apply_case_selection(
        unit_decisions,
        draft=draft,
        unit_reconciliations=draft.unit_reconciliations,
    )
    selected = _dedupe_names(
        [
            name
            for decision in reconciled
            for name in decision.recommended_drugs
        ]
    )
    if {_normalize_text(name) for name in selected} != {
        _normalize_text(name) for name in draft.recommended_drugs
    }:
        raise ValueError("Reconciled UnitDecisions do not reproduce the selected set")
    signature = reconciliation_input_signature(
        patient_state=patient_state,
        plan_output=plan_output,
        memory_bundles_by_unit=memory_bundles_by_unit,
        unit_decisions=unit_decisions,
        history_priority_names=history_priority_names,
        suggested_medications=suggested_medications,
        suggestion_source=suggestion_source,
        audit_review_context=audit_review_context,
        audit_patch_review_only=audit_patch_review_only,
    )
    return reconciled, {
        "policy_version": SUBPLAN_RECONCILIATION_POLICY_VERSION,
        "retention_policy": (
            "retain_review"
            if _RETAIN_ALL_REVIEW_OPTIONS
            else "retain_supported_review"
            if _RETAIN_SUPPORTED_REVIEW_OPTIONS
            else "llm_calibrated"
        ),
        "input_signature": signature,
        "option_count": len(options),
        "priority_count": len(priority_names),
        "review_option_count": len(review_names),
        "review_expansion_count": sum(
            1
            for item in review_options
            if item.get("recovery_review")
        ),
        "local_selection_count": sum(
            1
            for item in review_options
            if item.get("selected_locally") and not item.get("priority")
        ),
        "local_recommendation_count": len(
            {
                _normalize_text(name)
                for decision in unit_decisions
                for name in decision.recommended_drugs
            }
        ),
        "prompt_character_count": len(
            json.dumps(prompt, ensure_ascii=True, default=str)
        ),
        "model_draft": model_draft.model_dump(mode="json"),
        "draft": draft.model_dump(mode="json"),
        "recommended_drugs": [
            decision_drug
            for decision_drug in _dedupe_names(
                [
                    name
                    for decision in reconciled
                    for name in decision.recommended_drugs
                ]
            )
        ],
        "suggested_medications": (
            sorted(suggested_medications)
            if suggested_medications is not None
            else None
        ),
        "suggestion_source": suggestion_source,
        "audit_patch_review_only": audit_patch_review_only,
        "suggestion_confidences": (
            {
                _normalize_text(name): float(value)
                for name, value in (suggestion_confidences or {}).items()
            }
            if suggestion_confidences is not None
            else None
        ),
        "audit_patch_reviews": [
            item.model_dump(mode="json") for item in draft.audit_patch_reviews
        ],
        "suggestion_addition_policy": _SUGGESTION_ADDITION_POLICY,
        "suggestion_removal_policy": _SUGGESTION_REMOVAL_POLICY,
        "suggestion_deviations": [
            item.model_dump(mode="json") for item in draft.suggestion_deviations
        ],
        "permitted_suggestion_additions": (
            _suggestion_addition_permissions(options)
            if suggested_medications is not None
            else {}
        ),
        "permitted_suggestion_removals": (
            _suggestion_removal_permissions(patient_state, options)
            if suggested_medications is not None
            and _SUGGESTION_REMOVAL_POLICY == "hospitalization_evidence_only"
            else None
        ),
        "candidate_medication_lookup": (
            lookup_result.model_dump(mode="json") if lookup_result is not None else None
        ),
        "option_ownership": [
            {
                "drug_name": option["drug_name"],
                "unit_ids": [
                    support["unit_id"]
                    for support in option.get("supports", [])
                    if support.get("unit_id")
                ],
            }
            for option in options
        ],
    }


def _lookup_added_medication_context(
    options: list[dict[str, Any]],
    *,
    suggested_medications: set[str] | None,
    local_decisions: list[UnitDecision],
    tool_registry: ToolRegistry | None,
) -> ToolResult | None:
    """Resolve a small set of plausible additions before final reconciliation."""

    if suggested_medications is None:
        return None
    protected = {_normalize_text(name) for name in suggested_medications}
    local = {
        _normalize_text(name)
        for decision in local_decisions
        for name in decision.recommended_drugs
    }
    additions = protected.difference(local)
    candidates = [
        option
        for option in options
        if _normalize_text(option["drug_name"]) in additions
    ]
    candidates.sort(
        key=lambda option: (
            not bool(option.get("priority")),
            not bool(option.get("selected_locally")),
            _evidence_grade(option) == "weak",
            option["drug_name"],
        )
    )
    names = [option["drug_name"] for option in candidates[:_MAX_PRESELECTION_LOOKUP_DRUGS]]
    if not names:
        return None
    if tool_registry is None:
        registry = (
            default_mock_tool_registry()
            if get_settings().use_mock_tools
            else default_clinical_tool_registry()
        )
    else:
        registry = tool_registry
    if "medical_entity_resolver" not in registry.tool_names:
        if get_settings().use_mock_tools:
            return ToolResult(
                tool_name="medical_entity_resolver",
                success=True,
                content={
                    "results": [
                        {
                            "entity_type": "drug",
                            "name": name,
                            "found": False,
                            "description": "Mock lookup; no clinical background asserted.",
                        }
                        for name in names
                    ],
                    "interpretation_note": (
                        "Mock background lookup only; it is not patient evidence and "
                        "does not establish hospitalization exposure."
                    ),
                },
                references=["mock"],
            )
        return ToolResult(
            tool_name="medical_entity_resolver",
            success=False,
            content={"results": [], "requested_names": names},
            warnings=["Medical entity resolver is unavailable in the supplied tool registry."],
            error="medical_entity_resolver is not registered",
        )
    result = registry.run_tool(
        "medical_entity_resolver",
        {"entities": [{"entity_type": "drug", "name": name} for name in names]},
    )
    if not isinstance(result, ToolResult):
        return ToolResult(
            tool_name="medical_entity_resolver",
            success=False,
            error="Medication resolver returned an invalid result.",
        )
    return _compact_medication_lookup_result(result)


def _audit_patch_suggestions(
    audit_review_context: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Normalize non-binding patch proposals before they enter the prompt."""

    if not isinstance(audit_review_context, dict):
        return []
    raw = audit_review_context.get("patch_suggestions", [])
    if not isinstance(raw, list):
        return []
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            continue
        suggestion_id = str(item.get("suggestion_id") or f"audit-patch-{index}")
        if suggestion_id in seen:
            raise ValueError(f"duplicate audit patch suggestion_id: {suggestion_id}")
        seen.add(suggestion_id)
        action_type = str(item.get("action_type") or "").strip()
        if action_type not in {"add_drug", "remove_drug", "replace_drug"}:
            raise ValueError(
                f"unsupported audit patch suggestion action_type: {action_type!r}"
            )
        normalized.append(
            {
                "suggestion_id": suggestion_id,
                "action_type": action_type,
                "target_unit_id": item.get("target_unit_id"),
                "drug_name": item.get("drug_name"),
                "replacement_drug_name": item.get("replacement_drug_name"),
                "reason": str(item.get("reason") or ""),
                "source_critique_ids": [
                    str(value) for value in item.get("source_critique_ids", [])
                ],
            }
        )
    return normalized


def _validate_audit_patch_reviews(
    reviews: list[AuditPatchSuggestionReview],
    suggestions: list[dict[str, Any]],
    *,
    selected_keys: set[str],
    suggested_medications: set[str] | None,
) -> None:
    """Ensure every proposed action is explicitly adjudicated by Reconciler."""

    suggestion_by_id = {
        str(item["suggestion_id"]): item for item in suggestions
    }
    review_by_id = {item.suggestion_id: item for item in reviews}
    if len(review_by_id) != len(reviews):
        raise ValueError("audit_patch_reviews contains duplicate suggestion_id values")
    if set(review_by_id) != set(suggestion_by_id):
        raise ValueError(
            "audit_patch_reviews must contain exactly one row for every audit patch suggestion"
        )
    supervised_keys = {
        _normalize_text(name) for name in (suggested_medications or set())
    }
    for suggestion_id, review in review_by_id.items():
        suggestion = suggestion_by_id[suggestion_id]
        action = suggestion["action_type"]
        source = _normalize_text(str(suggestion.get("drug_name") or ""))
        replacement = _normalize_text(
            str(suggestion.get("replacement_drug_name") or "")
        )
        if suggested_medications is not None:
            if action == "add_drug" and source in supervised_keys:
                raise ValueError(
                    f"audit patch review {suggestion_id} adds a drug already in the supervised baseline"
                )
            if action == "remove_drug" and source not in supervised_keys:
                raise ValueError(
                    f"audit patch review {suggestion_id} removes a drug absent from the supervised baseline"
                )
            if action == "replace_drug" and (
                source not in supervised_keys or replacement in supervised_keys
            ):
                raise ValueError(
                    f"audit patch review {suggestion_id} has an invalid supervised replacement boundary"
                )
        if review.disposition != "apply":
            if action == "add_drug" and source in selected_keys:
                raise ValueError(
                    f"audit patch review {suggestion_id} rejects/defer an add while selecting its drug"
                )
            if action == "remove_drug" and source not in selected_keys:
                raise ValueError(
                    f"audit patch review {suggestion_id} rejects/defer a removal while excluding its drug"
                )
            if action == "replace_drug" and (
                source not in selected_keys or replacement in selected_keys
            ):
                raise ValueError(
                    f"audit patch review {suggestion_id} rejects/defer a replacement inconsistently"
                )
            continue
        if action == "add_drug" and source not in selected_keys:
            raise ValueError(
                f"audit patch review {suggestion_id} applies an add action without selecting its drug"
            )
        if action == "remove_drug" and source in selected_keys:
            raise ValueError(
                f"audit patch review {suggestion_id} applies a remove action while retaining its drug"
            )
        if action == "replace_drug" and (
            source in selected_keys or replacement not in selected_keys
        ):
            raise ValueError(
                f"audit patch review {suggestion_id} applies a replacement inconsistently"
            )
        if action == "add_drug" and source not in supervised_keys:
            # Non-supervised additions are allowed only when the caller has already
            # placed them in the candidate-constrained permitted-addition set.
            continue


def _compact_medication_lookup_result(result: ToolResult) -> ToolResult:
    """Keep resolver facts useful for rationale without crowding patient context."""

    raw_results = result.content.get("results", [])
    compact_results: list[dict[str, Any]] = []
    if isinstance(raw_results, list):
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            compact = {
                key: item[key]
                for key in (
                    "entity_type", "query", "name", "found", "match_type", "drugbank_id"
                )
                if key in item
            }
            for key in ("indication", "mechanism_of_action", "description"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    compact[key] = _truncate_text(value, _MAX_LOOKUP_FIELD_CHARS)
            compact_results.append(compact)
    return result.model_copy(
        update={
            "content": {
                "results": compact_results,
                "interpretation_note": (
                    "Concise background knowledge only. It does not establish that the "
                    "medication was used during this hospitalization or justify adding it."
                ),
            }
        }
    )


def _build_reconciliation_prompt(
    *,
    patient_state: PatientState,
    plan_output: PlanOutput,
    memory_bundles_by_unit: dict[str, MemoryBundle],
    unit_decisions: list[UnitDecision],
    history_priority_names: list[str],
    suggested_medications: set[str] | None = None,
    suggestion_source: str | None = None,
    suggestion_confidences: dict[str, float] | None = None,
    audit_review_context: dict[str, Any] | None = None,
    audit_patch_review_only: bool = False,
    precomputed_options: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if precomputed_options is None:
        options, unit_guidance = _global_medication_options(
            patient_state=patient_state,
            plan_output=plan_output,
            memory_bundles_by_unit=memory_bundles_by_unit,
            unit_decisions=unit_decisions,
            history_priority_names=history_priority_names,
        )
    else:
        options = precomputed_options
        unit_guidance = []
    _annotate_explicit_current_exposure(patient_state, options)
    if suggested_medications is not None:
        option_names = {
            _normalize_text(option["drug_name"]): option["drug_name"]
            for option in options
        }
        unknown = sorted(
            _normalize_text(name)
            for name in suggested_medications
            if _normalize_text(name) not in option_names
        )
        if unknown:
            raise ValueError(
                "Supervised suggestion contains medication(s) outside "
                f"global options: {unknown}"
            )
        selected_keys = {
            _normalize_text(name) for name in suggested_medications
        }
        for option in options:
            if _normalize_text(option["drug_name"]) in selected_keys:
                option["supervised_suggestion"] = True
                option["signals"] = _dedupe_names(
                    [*option.get("signals", []), "supervised_suggestion"]
                )
    expected_medication_count = patient_expected_medication_count(patient_state)
    patient_context = build_patient_prompt_context(
        patient_state,
        include_current_clinical_facts=True,
    )
    prompt = {
        "agent": "subplan_reconciler",
        "output_contract": {
            "unit_order": [
                {
                    "position": position,
                    "unit_id": unit.unit_id,
                    "anchor": unit.anchor_diagnosis,
                }
                for position, unit in enumerate(plan_output.problem_units)
            ],
            "unit_reconciliations": (
                "Return exactly one final item for every problem unit, using the exact "
                "unit_id from output_contract.unit_order and in that same order. Never "
                "translate, abbreviate, normalize, or invent a unit_id. Each item must contain "
                "the final recommended_drugs owned by that unit, "
                "certainty_level, at least one decision-relevant evidence item, a non-empty "
                "unit_rationale, and uncertainty_reasons. The union of unit medications "
                "must exactly equal the top-level recommended_drugs, and each medication "
                "must appear in exactly one unit."
            ),
            "suggestion_deviations": (
                "When suggestion_context is present, return exactly one deviation row for "
                "each medication removed from or added to suggested_medications. When it is "
                "absent, return an empty list."
            ),
        },
        "task": (
            "Predict the observed medication exposure set recorded at any time during the "
            "complete target hospitalization by reconciling all local problem-unit decisions."
        ),
        "decision_policy": {
            "objective": (
                "Maximize Jaccard medication-set accuracy by balancing precision and recall. "
                "This is observed-set prediction, not design of a minimal ideal prescription. "
                "DDI is secondary and must not remove supported sequential therapy."
            ),
            "exposure_scope": (
                "Include likely recorded chronic continuations, acute treatment, procedural or "
                "anesthetic drugs, ICU prophylaxis and supportive care, electrolyte replacement, "
                "analgesic, antiemetic, bowel-regimen, topical, rescue, and PRN exposure when the "
                "case and training memory support them. A drug need not be disease-modifying or "
                "explicitly documented as administered in the compact note to belong to the set."
            ),
            "local_decisions": (
                "Local recommendations are evidence, not automatic final selections. "
                "Resolve duplicate, weak, or contradictory local judgments globally. "
                "Retain or remove each local selection according to the complete case, "
                "not merely because one unit selected it."
            ),
            "evidence_independence": (
                "The same admission medication, history item, cohort prior, or matched rule may "
                "be projected into several problem units. That repetition is one signal, not "
                "independent corroboration. Multiple local judgments may increase confidence only "
                "when their supplied anchors or hospitalization roles are genuinely distinct; do "
                "not count duplicated evidence or unit count by itself as corroboration."
            ),
            "entity_support": (
                "entity_supports retain up to two distinct diagnosis or procedure associations "
                "for an option. Their compact fields are type, name, and prevalence. Use them "
                "to identify distinct hospitalization roles, not as repeated votes. A procedure "
                "listed in current_problem_context is an observed "
                "hospitalization event; do not demand a separate administration sentence before "
                "considering a coherent peri-procedural role. Prevalence remains "
                "probabilistic evidence, not proof."
            ),
            "rule_provenance": (
                "Each rule_guidance item identifies its owner entity, general or joint memory "
                "scope, matched conditions, and whether this drug is a source, target, or retained "
                "member of the regimen. mean_jaccard_gain and mean_f1_gain are aggregate set-level "
                "changes recomputed over eligible labeled memory cases; use them with support_count "
                "and confidence, rather than treating a small or unrelated rule as decisive. Judge "
                "the rule against its exact provenance; do not treat rules from unrelated entities "
                "as interchangeable votes."
            ),
            "option_boundary": (
                "Every row in global_medication_options is marked core, local_selection, or "
                "recovery_review and must be adjudicated. Core rows passed the deterministic "
                "priority boundary. Local-selection rows were recommended by at least one "
                "problem-unit decision. Recovery-review rows are a bounded "
                "train-calibrated recall set with "
                "history, rule, or current-procedure support plus entity/cohort evidence. The "
                "latter two tiers are evidence to review, not automatic final selections. Do "
                "not infer or add medications omitted from the table."
            ),
            "calibration": (
                "Use evidence_grade as the starting calibration. High options usually merit "
                "retention unless contradicted or clearly substitutable; moderate options require "
                "a concrete role consistent with this patient's hospitalization; weak options "
                "should normally be excluded unless a distinct current clinical fact strongly "
                "supports them. Retain moderate-or-stronger admission options repeated in "
                "history and strong-rule options with current "
                "procedure prevalence of at least 0.30. locally_selected is one earlier model "
                "vote, not corroboration; without documentation, a strong rule, or strong entity "
                "prevalence it is insufficient by itself. A recovery_review row should be "
                "retained only when its supplied history, rule, or procedure association is "
                "coherent with this patient's current hospitalization; its inclusion in the "
                "review set alone is not evidence of exposure."
            ),
            "admission": (
                "An exact medication-on-admission or home-medication match is the strongest direct "
                "pre-visit continuation signal and should generally be retained for observed-set "
                "prediction. Exclude it only for a concrete current contradiction, an avoid rule, "
                "or when it is the source of a supported replacement."
            ),
            "supportive_exposure": (
                "Retain a supportive or exposure-only medication when the complete current "
                "context supports likely recorded use; disease-modifying intent is not required."
            ),
            "alternatives": (
                "Do not complete a drug class or select several mutually substitutable drugs just "
                "because each is individually plausible. Retain multiple alternatives only when "
                "the case supports combination, sequential, route-transition, or distinct-role "
                "exposure during this hospitalization."
            ),
            "unit_negative_evidence": (
                "unit_decision_boundaries preserves information from each local subplan that was "
                "previously easy to lose during global reconciliation. A scope_warning means the "
                "drug was not attributed to that particular unit because the rationale described "
                "history-only, another-unit, background, or otherwise insufficient unit-specific "
                "support. It is not a hospitalization-wide veto: retain the drug when another unit, "
                "admission context, explicit current exposure, or a coherent sequential/procedural "
                "role supports it. A hard_veto is narrower and only represents explicit allergy, "
                "contraindication, withholding, reversal, discontinuation, or an equivalent current "
                "impossibility stated in the local decision. A hard_veto should block global recovery "
                "unless another unit contains stronger direct evidence that the drug was actually "
                "exposed before the contradiction. Do not infer a veto merely because a drug is absent "
                "from recommended_drugs or appears in a scope_warning."
            ),
            "cohort_model": (
                "cohort_rank and cohort_probability come from a medication model "
                "that uses only current diagnoses/procedures and prior visits, with the target "
                "medication set masked. Use them as case-level ranking evidence: a high rank can "
                "recover a plausible weak candidate and a low rank can challenge a weak selection, "
                "but the model does not override direct current context or a reliable matched rule. "
                "cohort_expected_medication_count is the full-vocabulary probability sum from the "
                "same label-free model. Treat it only as a soft warning about marked under- or "
                "over-selection, never as a quota; direct case evidence may justify a very different "
                "set size."
            ),
            "training_neighbor_consensus": (
                "train_neighbor_votes counts medication exposure among the ten closest "
                "training-split patients under the same target-medication-masked cohort "
                "representation. Nine or ten votes are useful case-level recall evidence, "
                "not proof: retain the option only when its supplied role is coherent with "
                "the current hospitalization, and do not copy a neighbor regimen wholesale."
            ),
            "source": (
                "Use exact global_medication_options[].drug_name values only. Never put "
                "route, dose, indication, timing, or explanatory text in a drug name."
            ),
            "accounting": (
                "Every drug listed in global_medication_options must appear exactly once in "
                "recommended_drugs or excluded_priority_drugs."
            ),
            "temporal": (
                "The target is a hospitalization-wide set, not simultaneous use. Preserve "
                "plausible loading-maintenance, IV-oral, bridge, or sequential drugs."
            ),
            "supervised_suggestion": (
                "When supplied, suggested_medications is a candidate-constrained supervised "
                "recall prior, not ground truth and not a mechanically fixed answer. Use it as "
                "the default hospitalization-wide set because it was selected by a supervised "
                "candidate-constrained model. Preserve every suggested medication unless there "
                "is affirmative current-case evidence of allergy or contraindication, explicit "
                "withholding/discontinuation/reversal, a supported replacement where the source "
                "would not plausibly appear earlier in the same hospitalization, or another "
                "concrete impossibility of target-visit exposure. Absence from the compact context, "
                "lack of a stated indication or administration sentence, low cohort rank, weak "
                "evidence grade, historical-only wording, redundancy, class alternatives, or DDI "
                "concern is not sufficient by itself to remove a suggestion. Remember that the "
                "target is the complete hospitalization exposure set, so alternatives, chronic "
                "continuations, PRN/supportive drugs, and loading-maintenance, IV-oral, bridge, or "
                "other sequential medications may all coexist. A non-suggested option may be added "
                "only when it appears in permitted_additions, which is computed from direct current "
                "exposure wording, medication-on-admission/home-medication evidence, or a strong "
                "matched positive rule. Cohort rank, entity prevalence, generic plausibility, an "
                "observed procedure, or a local recommendation cannot authorize an addition alone. "
                "Every deviation must have a patient-specific rationale in suggestion_deviations. "
                "The same Reconciler decision must assign every final drug to exactly one unit and "
                "produce final rationale, evidence, certainty, and uncertainty for every unit."
            ),
        },
        "patient": {
            "demographics": patient_context["demographics"],
            "current_context": {
                "labs": patient_context["labs"],
                "notes_summary": patient_context["notes_summary"],
            },
            "history": _compact_reconciliation_history(
                patient_state.medication_history
            ),
        },
        "current_problem_context": {
            "diagnoses": patient_state.diagnosis_names,
            "procedures": patient_state.procedure_names,
            "problem_units": _compact_problem_unit_context(
                plan_output.problem_units
            ),
        },
        "unit_decision_boundaries": _compact_unit_decision_boundaries(
            unit_decisions,
            option_names=[item["drug_name"] for item in options],
        ),
        "strategy_guidance": [
            item["strategy_step"] for item in unit_guidance[:5]
        ],
        "global_medication_options": _prompt_medication_options(
            _select_review_options(options),
        ),
    }
    if suggested_medications is not None:
        local_names = {
            _normalize_text(name)
            for decision in unit_decisions
            for name in decision.recommended_drugs
        }
        suggested_names = {
            _normalize_text(name) for name in suggested_medications
        }
        canonical = {
            _normalize_text(option["drug_name"]): option["drug_name"]
            for option in options
        }
        removal_permissions = (
            _suggestion_removal_permissions(patient_state, options)
            if _SUGGESTION_REMOVAL_POLICY == "hospitalization_evidence_only"
            else None
        )
        prompt["suggestion_context"] = {
            "source": suggestion_source,
            "suggested_medications": sorted(suggested_medications),
            "suggestion_confidence": [
                {
                    "drug_name": canonical[key],
                    "confidence": round(float(value), 4),
                    "review_tier": (
                        "high"
                        if float(value) >= 0.70
                        else "moderate"
                        if float(value) >= 0.40
                        else "borderline"
                    ),
                }
                for key, value in sorted((suggestion_confidences or {}).items())
                if key in suggested_names and key in canonical
            ],
            "suggested_additions_vs_local": [
                canonical[key] for key in sorted(suggested_names - local_names)
            ],
            "suggested_removals_vs_local": [
                canonical[key] for key in sorted(local_names - suggested_names)
                if key in canonical
            ],
            "required_unit_ids": [
                unit.unit_id for unit in plan_output.problem_units
            ],
            "permitted_additions": [
                {
                    "drug_name": option["drug_name"],
                    "evidence_basis": bases,
                }
                for option in options
                if (
                    bases := _suggestion_addition_permissions([option]).get(
                        _normalize_text(option["drug_name"])
                    )
                )
                and _normalize_text(option["drug_name"]) not in suggested_names
            ],
            "permitted_removals": (
                [
                    {
                        "drug_name": canonical[key],
                        "evidence_basis": bases,
                    }
                    for key, bases in removal_permissions.items()
                    if key in suggested_names and key in canonical
                ]
                if removal_permissions is not None
                else None
            ),
            "instruction": (
                "Start from this supervised recall set. Default to retaining all suggestions. "
                + (
                    "Remove a suggestion only when it is explicitly listed in permitted_removals. "
                    "A point-in-time decision to withhold, reverse, or avoid a medication does not "
                    "prove absence from the complete hospitalization exposure set and cannot authorize "
                    "removal by itself. "
                    if removal_permissions is not None
                    else (
                        "Remove one only for affirmative current evidence of contraindication, explicit "
                        "withholding/discontinuation/reversal, exclusive replacement, or impossible "
                        "target-visit exposure; missing documentation or weak probabilistic support alone "
                        "does not qualify. "
                    )
                )
                + (
                    "Use suggestion_confidence only as a review-priority signal: a borderline "
                    "suggestion may be checked more carefully, but confidence is not a label "
                    "and is never sufficient by itself to remove a medication. High-confidence "
                    "suggestions should be preserved unless the case provides stronger evidence "
                    "that the medication could not appear at any point in this hospitalization. "
                    if suggestion_confidences is not None
                    else ""
                )
                + "Add a non-suggested option only when it is explicitly listed in "
                "permitted_additions; all other options must remain excluded even when plausible. "
                "For every final difference, return one exact "
                "suggestion_deviations row. Assign every selected drug to exactly one unit."
            ),
        }
    audit_patch_suggestions = _audit_patch_suggestions(audit_review_context)
    if audit_patch_suggestions:
        prompt["audit_review_context"] = {
            "status": "non_binding_review",
            "critiques": list((audit_review_context or {}).get("critiques", [])),
            "patch_suggestions": audit_patch_suggestions,
            "instruction": (
                "Audit critiques and patch suggestions are hypotheses, not patient evidence and "
                "not commands. Return exactly one audit_patch_reviews row per suggestion_id. "
                "Use apply only when independent patient context, option evidence, memory, or the "
                "supervised confidence supports the encounter-level set change. Use reject when "
                "the proposed change is unsupported or would confuse clinical plausibility with "
                "observed exposure. Use defer when the concern is clinically valid but timing or "
                "missing evidence cannot determine hospitalization-wide exposure. A DDI concern "
                "alone cannot remove a supported sequential, bridge, loading-maintenance, IV-oral, "
                "procedural, temporary, or PRN exposure. Prefer a DDI-reducing change only after "
                "the exposure decision is independently supported. The final recommended_drugs, "
                "unit ownership, evidence, rationales, certainty, uncertainty, suggestion_deviations, "
                "and audit_patch_reviews must all describe the same final decision."
                + (
                    " STRICT REVIEW-ONLY MODE: suggested_medications is the immutable baseline. "
                    "Do not add, remove, or replace any medication except the exact medication "
                    "change represented by a patch suggestion whose disposition is apply. An "
                    "apply add adds only that suggestion drug; an apply remove removes only its "
                    "source drug; an apply replace performs only that exact source-to-replacement "
                    "swap. A reject or defer leaves the baseline medication set unchanged. "
                    "Do not use global options, local plausibility, DDI, cohort priors, or other "
                    "independent reasoning to make unrelated set changes. You may rewrite unit "
                    "ownership, evidence, rationale, and uncertainty while preserving this exact "
                    "set boundary."
                    if audit_patch_review_only
                    else ""
                )
            ),
        }
    if expected_medication_count is not None:
        prompt["patient"]["cohort_expected_medication_count"] = (
            expected_medication_count
        )
    return prompt, options


def reconciliation_input_signature(
    *,
    patient_state: PatientState,
    plan_output: PlanOutput,
    memory_bundles_by_unit: dict[str, MemoryBundle],
    unit_decisions: list[UnitDecision],
    history_priority_names: list[str],
    suggested_medications: set[str] | None = None,
    suggestion_source: str | None = None,
    suggestion_confidences: dict[str, float] | None = None,
    audit_review_context: dict[str, Any] | None = None,
    audit_patch_review_only: bool = False,
) -> str:
    payload = {
        "policy_version": SUBPLAN_RECONCILIATION_POLICY_VERSION,
        "patient_state": patient_state.model_dump(
            mode="json",
            exclude={"current_medications"},
        ),
        "plan_output": plan_output.model_dump(mode="json"),
        "memory_bundles_by_unit": {
            key: value.model_dump(mode="json")
            for key, value in memory_bundles_by_unit.items()
        },
        "unit_decisions": [
            decision.model_dump(mode="json") for decision in unit_decisions
        ],
        "history_priority_names": history_priority_names,
        "medication_prior_signature": patient_medication_prior_signature(
            patient_state
        ),
    }
    if suggested_medications is not None:
        payload["suggested_medications"] = sorted(
            _normalize_text(name) for name in suggested_medications
        )
        payload["suggestion_source"] = suggestion_source
        payload["suggestion_addition_policy"] = _SUGGESTION_ADDITION_POLICY
        payload["suggestion_removal_policy"] = _SUGGESTION_REMOVAL_POLICY
        payload["suggestion_confidences"] = {
            _normalize_text(name): round(float(value), 6)
            for name, value in (suggestion_confidences or {}).items()
        }
    if audit_review_context is not None:
        payload["audit_review_context"] = audit_review_context
    payload["audit_patch_review_only"] = audit_patch_review_only
    serialized = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _global_medication_options(
    *,
    patient_state: PatientState,
    plan_output: PlanOutput,
    memory_bundles_by_unit: dict[str, MemoryBundle],
    unit_decisions: list[UnitDecision],
    history_priority_names: list[str],
    include_training_neighbor_votes: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    decisions = {decision.unit_id: decision for decision in unit_decisions}
    aggregated: OrderedDict[str, dict[str, Any]] = OrderedDict()
    unit_guidance: list[dict[str, Any]] = []
    for unit in plan_output.problem_units:
        bundle = memory_bundles_by_unit.get(unit.unit_id, MemoryBundle())
        memory = project_memory_bundle(bundle, unit)
        if bundle.general_heuristics:
            memory["general_heuristics"] = list(bundle.general_heuristics)
        projected = _with_tool_supported_decision_hints(
            memory,
            [],
            patient_state=patient_state,
            case_history_priority_names=history_priority_names,
        )
        selection = _decision_selection_context(projected, [])
        strategy_steps = list(selection.get("strategy_steps", []))
        if strategy_steps:
            selected_step = _select_global_strategy_step(strategy_steps)
            unit_guidance.append(
                {
                    "unit_id": unit.unit_id,
                    "anchor_diagnosis": unit.anchor_diagnosis,
                    "strategy_step": selected_step,
                }
            )
        local_selected = {
            _normalize_text(name)
            for name in decisions.get(
                unit.unit_id,
                UnitDecision(unit_id=unit.unit_id),
            ).recommended_drugs
        }
        local_decision = decisions.get(
            unit.unit_id,
            UnitDecision(unit_id=unit.unit_id),
        )
        entity_catalog = {
            item["entity_id"]: item
            for item in selection.get("entity_catalog", [])
        }
        for row in selection.get("medication_options", []):
            name = str(row["drug_name"])
            key = _normalize_text(name)
            option = aggregated.setdefault(
                key,
                _empty_global_option(name),
            )
            option["priority"] = option["priority"] or bool(row.get("priority"))
            selected_here = key in local_selected
            option["selected_locally"] = (
                option["selected_locally"] or selected_here
            )
            option["signals"] = _dedupe_names(
                [*option["signals"], *row.get("signals", [])]
            )
            support = {
                "unit_id": unit.unit_id,
                "unit_role": unit.role.value,
                "unit_anchor": unit.anchor_diagnosis,
                "selected_locally": selected_here,
                "certainty": local_decision.certainty_level,
                "strength": _support_strength(row),
            }
            for item in row.get("entity_support", [])[:3]:
                entity = entity_catalog.get(item.get("entity_id"), {})
                entity_support = {
                    "entity_type": entity.get("entity_type"),
                    "entity_name": entity.get("entity_name"),
                    "role": entity.get("role"),
                    "candidate_rank": item.get("candidate_rank"),
                    "prevalence_tier": item.get("prevalence_tier"),
                }
                if "candidate_prevalence" in item:
                    entity_support["candidate_prevalence"] = item[
                        "candidate_prevalence"
                    ]
                if _is_stronger_entity_support(
                    entity_support,
                    option["strongest_entity_support"],
                ):
                    option["strongest_entity_support"] = entity_support
                    option["best_candidate_rank"] = item.get("candidate_rank")
                    option["prevalence_tier"] = item.get("prevalence_tier")
                context_link = {
                    "unit_id": unit.unit_id,
                    "unit_role": unit.role.value,
                    **entity_support,
                }
                context_key = (
                    str(context_link.get("entity_type") or ""),
                    _normalize_text(str(context_link.get("entity_name") or "")),
                )
                existing_context_keys = {
                    (
                        str(value.get("entity_type") or ""),
                        _normalize_text(str(value.get("entity_name") or "")),
                    )
                    for value in option["context_links"]
                }
                if (
                    context_key not in existing_context_keys
                    and len(option["context_links"])
                    < _MAX_COLLECTED_CONTEXT_LINKS_PER_OPTION
                ):
                    option["context_links"].append(context_link)
            if support not in option["supports"]:
                option["supports"].append(support)
            for guidance in row.get("matched_rule_guidance", []):
                compact = _compact_rule_guidance(guidance)
                if compact not in option["matched_rule_guidance"]:
                    option["matched_rule_guidance"].append(compact)
                    option["matched_rule_guidance"] = sorted(
                        option["matched_rule_guidance"],
                        key=_global_rule_guidance_sort_key,
                    )[:_MAX_COLLECTED_RULE_GUIDANCE_PER_OPTION]
        _merge_global_candidate_pool(
            aggregated,
            bundle=bundle,
            unit=unit,
            local_decision=local_decision,
        )

    options = list(aggregated.values())
    neighbor_votes = (
        patient_training_neighbor_votes(
            patient_state,
            [item["drug_name"] for item in options],
            top_k=_TRAIN_NEIGHBOR_COUNT,
        )
        if include_training_neighbor_votes
        else {}
    )
    cohort_prior = patient_medication_prior(
        patient_state,
        [item["drug_name"] for item in options],
    )
    for option in options:
        neighbor = neighbor_votes.get(_normalize_text(option["drug_name"]))
        if (
            neighbor is not None
            and int(neighbor["votes"]) >= _MIN_TRAIN_NEIGHBOR_CONSENSUS_VOTES
        ):
            option["train_neighbor_votes"] = int(neighbor["votes"])
            option["train_neighbor_count"] = int(neighbor["neighbor_count"])
            option["signals"] = _dedupe_names(
                [*option["signals"], "train_neighbor_consensus"]
            )
        prior = cohort_prior.get(_normalize_text(option["drug_name"]))
        if prior is not None:
            option["cohort_rank"] = int(prior["rank"])
            option["cohort_probability"] = float(prior["probability"])
            if option["cohort_rank"] <= 20:
                option["signals"] = _dedupe_names(
                    [*option["signals"], "cohort_model_top_20"]
                )
        option["supports"] = sorted(
            option["supports"],
            key=lambda item: (
                not item["selected_locally"],
                -item.get("strength", 0),
                item["unit_id"],
            ),
        )[:_MAX_SUPPORTING_UNITS_PER_OPTION]
        option["context_links"] = sorted(
            option["context_links"],
            key=_context_link_sort_key,
        )[:_MAX_CONTEXT_LINKS_PER_OPTION]
        option["matched_rule_guidance"] = sorted(
            option["matched_rule_guidance"],
            key=_global_rule_guidance_sort_key,
        )[:_MAX_RULE_GUIDANCE_PER_OPTION]
        if option["best_candidate_rank"] is None:
            option.pop("best_candidate_rank")
        if option["prevalence_tier"] is None:
            option.pop("prevalence_tier")
        if option["strongest_entity_support"] is None:
            option.pop("strongest_entity_support")
        if not option["matched_rule_guidance"]:
            option.pop("matched_rule_guidance")
        if not option["context_links"]:
            option.pop("context_links")
    options.sort(
        key=lambda item: (
            not item["priority"],
            not item["selected_locally"],
            -len(item["signals"]),
            item["drug_name"],
        )
    )
    return options, _bounded_unit_guidance(unit_guidance)


def _merge_global_candidate_pool(
    aggregated: OrderedDict[str, dict[str, Any]],
    *,
    bundle: MemoryBundle,
    unit: ProblemUnit,
    local_decision: UnitDecision,
) -> None:
    """Expose complete retrieved candidates to bounded case-level recovery."""

    for entity in bundle.entity_memories:
        prevalence = {
            _normalize_text(name): float(value)
            for name, value in entity.candidate_prevalence.items()
        }
        tiers = {
            _normalize_text(name): str(value)
            for name, value in entity.candidate_prevalence_tiers.items()
        }
        for rank, candidate in enumerate(entity.candidate_entries, start=1):
            name = candidate.drug_name
            key = _normalize_text(name)
            if not key:
                continue
            existed = key in aggregated
            option = aggregated.setdefault(key, _empty_global_option(name))
            if not existed:
                option["signals"] = ["entity_candidate_fallback"]
            entity_support = {
                "entity_type": entity.entity_type,
                "entity_name": entity.entity_name,
                "role": entity.role_in_unit,
                "candidate_rank": rank,
                "prevalence_tier": tiers.get(key, "long_tail"),
                "candidate_prevalence": round(prevalence.get(key, 0.0), 4),
            }
            if _is_stronger_entity_support(
                entity_support,
                option["strongest_entity_support"],
            ):
                option["strongest_entity_support"] = entity_support
                option["best_candidate_rank"] = rank
                option["prevalence_tier"] = entity_support["prevalence_tier"]
            context_link = {
                "unit_id": unit.unit_id,
                "unit_role": unit.role.value,
                **entity_support,
            }
            context_key = (
                entity.entity_type,
                _normalize_text(entity.entity_name),
            )
            existing_context_keys = {
                (
                    str(value.get("entity_type") or ""),
                    _normalize_text(str(value.get("entity_name") or "")),
                )
                for value in option["context_links"]
            }
            if (
                context_key not in existing_context_keys
                and len(option["context_links"])
                < _MAX_COLLECTED_CONTEXT_LINKS_PER_OPTION
            ):
                option["context_links"].append(context_link)
            support = {
                "unit_id": unit.unit_id,
                "unit_role": unit.role.value,
                "unit_anchor": unit.anchor_diagnosis,
                "selected_locally": False,
                "certainty": local_decision.certainty_level,
                "strength": 1,
            }
            if support not in option["supports"]:
                option["supports"].append(support)


def _empty_global_option(name: str) -> dict[str, Any]:
    return {
        "drug_name": name,
        "priority": False,
        "selected_locally": False,
        "signals": [],
        "supports": [],
        "best_candidate_rank": None,
        "prevalence_tier": None,
        "strongest_entity_support": None,
        "context_links": [],
        "matched_rule_guidance": [],
    }


_CURRENT_EXPOSURE_TRIGGER = re.compile(
    r"\b(?:given|received|administered|started|treated\s+with|"
    r"empiric(?:ally)?|placed\s+on|continued|currently\s+on)\b",
    flags=re.IGNORECASE,
)
_CURRENT_EXPOSURE_NEGATION = re.compile(
    r"\b(?:not|never|without)\s+(?:given|received|administered|started|continued)\b",
    flags=re.IGNORECASE,
)


def _annotate_explicit_current_exposure(
    patient_state: PatientState,
    options: list[dict[str, Any]],
) -> None:
    """Mark medications directly described as used in leakage-safe current notes."""

    notes = patient_state.notes_summary
    if isinstance(notes, dict):
        # Past medical history is deliberately excluded: it describes prior
        # exposure, not direct use during the target hospitalization.
        current_keys = {
            "chief complaint",
            "history of present illness",
            "history of the present illness",
        }
        text = " ".join(
            str(value)
            for key, value in notes.items()
            if " ".join(str(key).casefold().replace("_", " ").split())
            in current_keys
            and value
        )
    elif isinstance(notes, str):
        text = notes
    else:
        text = ""
    text = " ".join(text.split())
    if not text:
        return

    aliases_by_key: dict[str, list[str]] = {}
    for aliases, canonical_names in medication_alias_rows(patient_state.dataset_name):
        for canonical_name in canonical_names:
            aliases_by_key.setdefault(_normalize_text(canonical_name), []).extend(
                alias for alias in aliases if len(alias.strip()) >= 4
            )

    for option in options:
        key = _normalize_text(option["drug_name"])
        phrases = _dedupe_names(
            [str(option["drug_name"]), *aliases_by_key.get(key, [])]
        )
        evidence = _explicit_current_exposure_evidence(text, phrases)
        if evidence is None:
            continue
        option["signals"] = _dedupe_names(
            [*option.get("signals", []), "explicit_current_exposure"]
        )
        option["explicit_current_exposure"] = evidence


def _explicit_current_exposure_evidence(
    text: str,
    phrases: list[str],
) -> str | None:
    for phrase in sorted(phrases, key=len, reverse=True):
        normalized = phrase.strip()
        if len(normalized) < 4:
            continue
        for match in re.finditer(
            rf"(?<!\w){re.escape(normalized)}(?!\w)",
            text,
            flags=re.IGNORECASE,
        ):
            sentence_start = max(
                text.rfind(".", 0, match.start()),
                text.rfind("!", 0, match.start()),
                text.rfind("?", 0, match.start()),
            ) + 1
            sentence_stops = [
                value
                for marker in ".!?"
                if (value := text.find(marker, match.end())) >= 0
            ]
            sentence_stop = min(sentence_stops) + 1 if sentence_stops else len(text)
            window = text[sentence_start:sentence_stop]
            if (
                _CURRENT_EXPOSURE_TRIGGER.search(window)
                and not _CURRENT_EXPOSURE_NEGATION.search(window)
            ):
                return _truncate_text(window.strip(), 240)
    return None


def _suggestion_addition_permissions(
    options: list[dict[str, Any]],
) -> dict[str, list[str]]:
    permissions: dict[str, list[str]] = {}
    for option in options:
        bases: list[str] = []
        signals = {str(value) for value in option.get("signals", [])}
        if (
            _SUGGESTION_ADDITION_POLICY != "home_only"
            and "explicit_current_exposure" in signals
        ):
            bases.append("explicit_current_exposure")
        if "admission_or_home_medication" in signals:
            bases.append("medication_on_admission_or_home")
        if (
            _SUGGESTION_ADDITION_POLICY != "home_only"
            and _has_strong_positive_rule(option)
        ):
            bases.append("strong_matched_positive_rule")
        if bases:
            permissions[_normalize_text(option["drug_name"])] = bases
    return permissions


_PREVISIT_NONEXPOSURE = re.compile(
    r"\b(?:refused|declined|had\s+not\s+been\s+taking|was\s+not\s+taking|"
    r"no\s+longer\s+taking|stopped\s+by\s+(?:the\s+)?(?:pcp|family|patient)|"
    r"discontinued\s+(?:before|prior\s+to)|off\s+(?:since|before|prior\s+to))\b",
    flags=re.IGNORECASE,
)


def _suggestion_removal_permissions(
    patient_state: PatientState,
    options: list[dict[str, Any]],
) -> dict[str, list[str]]:
    """Find evidence that negates exposure across the complete hospitalization."""

    allergy_text = explicit_allergy_text(patient_state.notes_summary)
    current_text = _current_note_text(patient_state)
    aliases_by_key: dict[str, list[str]] = {}
    for aliases, canonical_names in medication_alias_rows(patient_state.dataset_name):
        for canonical_name in canonical_names:
            aliases_by_key.setdefault(_normalize_text(canonical_name), []).extend(
                alias for alias in aliases if len(alias.strip()) >= 4
            )

    permissions: dict[str, list[str]] = {}
    for option in options:
        name = str(option["drug_name"])
        key = _normalize_text(name)
        signals = {str(value) for value in option.get("signals", [])}
        phrases = _dedupe_names([name, *aliases_by_key.get(key, [])])
        bases: list[str] = []
        if (
            "explicit_current_exposure" not in signals
            and any(allergy_name_matches(phrase, allergy_text) for phrase in phrases)
        ):
            bases.append("explicit_allergy_without_current_exposure")
        if _previsit_nonexposure_evidence(current_text, phrases) is not None:
            bases.append("explicit_previsit_nonexposure")
        if bases:
            permissions[key] = bases
    return permissions


def _current_note_text(patient_state: PatientState) -> str:
    notes = patient_state.notes_summary
    if isinstance(notes, dict):
        allowed = {
            "chief complaint",
            "history of present illness",
            "history of the present illness",
        }
        values = [
            str(value)
            for key, value in notes.items()
            if _normalize_text(str(key).replace("_", " ")) in allowed and value
        ]
    elif isinstance(notes, str):
        values = [notes]
    else:
        values = []
    if patient_state.admission_medication_text:
        values.append(patient_state.admission_medication_text)
    return " ".join(" ".join(values).split())


def _previsit_nonexposure_evidence(text: str, phrases: list[str]) -> str | None:
    if not text:
        return None
    for phrase in sorted(phrases, key=len, reverse=True):
        value = phrase.strip()
        if len(value) < 4:
            continue
        for match in re.finditer(
            rf"(?<!\w){re.escape(value)}(?!\w)",
            text,
            flags=re.IGNORECASE,
        ):
            sentence_start = max(
                text.rfind(".", 0, match.start()),
                text.rfind("!", 0, match.start()),
                text.rfind("?", 0, match.start()),
            ) + 1
            sentence_stops = [
                position
                for marker in ".!?"
                if (position := text.find(marker, match.end())) >= 0
            ]
            sentence_stop = (
                min(sentence_stops) + 1 if sentence_stops else len(text)
            )
            sentence = text[sentence_start:sentence_stop]
            if _PREVISIT_NONEXPOSURE.search(sentence):
                return _truncate_text(sentence.strip(), 240)
    return None


def _support_strength(row: dict[str, Any]) -> int:
    weights = {
        "explicit_current_exposure": 9,
        "admission_or_home_medication": 8,
        "strong_matched_rule": 7,
        "recent_history_priority": 6,
        "strong_entity_prevalence": 5,
        "conditional_matched_rule": 4,
        "moderate_entity_prevalence_with_similar_case": 3,
        "recent_history_context": 2,
        "entity_candidate_fallback": 1,
    }
    return sum(weights.get(str(signal), 0) for signal in row.get("signals", []))


def _is_review_option(option: dict[str, Any]) -> bool:
    signals = {str(value) for value in option.get("signals", [])}
    return bool(
        option.get("priority")
        or option.get("selected_locally")
        or option.get("recovery_review")
        or option.get("supervised_suggestion")
        or "explicit_current_exposure" in signals
    )


def _select_review_options(
    options: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    for option in options:
        option.pop("recovery_review", None)
    core = [option for option in options if _is_review_option(option)]
    core_keys = {_normalize_text(option["drug_name"]) for option in core}
    eligible = [
        option
        for option in options
        if _normalize_text(option["drug_name"]) not in core_keys
        and _is_recovery_review_candidate(option)
    ]
    eligible.sort(key=_recovery_review_sort_key)
    for option in eligible[:_MAX_RECOVERY_REVIEW_OPTIONS]:
        option["recovery_review"] = True
    return [option for option in options if _is_review_option(option)]


def _is_recovery_review_candidate(option: dict[str, Any]) -> bool:
    cohort_rank = option.get("cohort_rank")
    if not isinstance(cohort_rank, int) or cohort_rank > _MAX_RECOVERY_COHORT_RANK:
        return False
    if _has_train_neighbor_consensus(option):
        return True
    if _maximum_entity_prevalence(option) < _MIN_RECOVERY_ENTITY_PREVALENCE:
        return False
    signals = {str(value) for value in option.get("signals", [])}
    has_history = bool(
        signals & {"recent_history_priority", "recent_history_context"}
    )
    has_procedure = any(
        isinstance(link, dict) and link.get("entity_type") == "procedure"
        for link in option.get("context_links", [])
    )
    return bool(
        has_history
        or _has_strong_positive_rule(option)
        or has_procedure
        or cohort_rank <= 20
    )


def _recovery_review_sort_key(option: dict[str, Any]) -> tuple[Any, ...]:
    signals = {str(value) for value in option.get("signals", [])}
    has_history = bool(
        signals & {"recent_history_priority", "recent_history_context"}
    )
    has_procedure = any(
        isinstance(link, dict) and link.get("entity_type") == "procedure"
        for link in option.get("context_links", [])
    )
    cohort_rank = option.get("cohort_rank")
    return (
        -int(option.get("train_neighbor_votes", 0)),
        not has_history,
        not _has_strong_positive_rule(option),
        not has_procedure,
        cohort_rank if isinstance(cohort_rank, int) else 10**9,
        -_maximum_entity_prevalence(option),
        str(option.get("drug_name") or ""),
    )


def _maximum_entity_prevalence(option: dict[str, Any]) -> float:
    return max(
        (
            float(link.get("candidate_prevalence", 0.0))
            for link in option.get("context_links", [])
            if isinstance(link, dict)
            and isinstance(link.get("candidate_prevalence"), (int, float))
        ),
        default=0.0,
    )


def _has_train_neighbor_consensus(option: dict[str, Any]) -> bool:
    votes = option.get("train_neighbor_votes")
    neighbor_count = option.get("train_neighbor_count")
    return bool(
        isinstance(votes, int)
        and isinstance(neighbor_count, int)
        and neighbor_count >= _MIN_TRAIN_NEIGHBOR_CONSENSUS_VOTES
        and votes >= _MIN_TRAIN_NEIGHBOR_CONSENSUS_VOTES
    )


def _is_stronger_entity_support(
    candidate: dict[str, Any],
    current: dict[str, Any] | None,
) -> bool:
    if current is None:
        return True
    tier_rank = {"strong": 0, "moderate": 1, "long_tail": 2}
    candidate_rank = candidate.get("candidate_rank")
    current_rank = current.get("candidate_rank")
    return (
        tier_rank.get(str(candidate.get("prevalence_tier")), 3),
        candidate_rank if isinstance(candidate_rank, int) else 10**9,
    ) < (
        tier_rank.get(str(current.get("prevalence_tier")), 3),
        current_rank if isinstance(current_rank, int) else 10**9,
    )


def _context_link_sort_key(value: dict[str, Any]) -> tuple[Any, ...]:
    tier_rank = {"strong": 0, "moderate": 1, "long_tail": 2}
    candidate_rank = value.get("candidate_rank")
    return (
        tier_rank.get(str(value.get("prevalence_tier")), 3),
        candidate_rank if isinstance(candidate_rank, int) else 10**9,
        value.get("role") != "anchor_diagnosis",
        value.get("entity_type") != "procedure",
        str(value.get("entity_name") or ""),
    )


def _compact_rule_guidance(value: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"action": value.get("action")}
    if value.get("rule_id"):
        result["rule_id"] = str(value["rule_id"])
    if value.get("reliability"):
        result["reliability"] = value["reliability"]
    if isinstance(value.get("confidence"), (int, float)):
        result["confidence"] = round(float(value["confidence"]), 4)
    for key in ("support_count", "eligible_count"):
        if isinstance(value.get(key), int):
            result[key] = value[key]
    for key in ("mean_jaccard_gain", "mean_f1_gain"):
        if isinstance(value.get(key), (int, float)):
            result[key] = round(float(value[key]), 6)
    entity = value.get("entity")
    if isinstance(entity, dict):
        result["entity"] = {
            key: entity[key]
            for key in ("entity_type", "entity_name", "role")
            if entity.get(key) is not None
        }
    if isinstance(value.get("conditions"), dict):
        result["conditions"] = value["conditions"]
    for key in ("memory_scope", "drug_role"):
        if value.get(key):
            result[key] = value[key]
    for key in ("source_regimen", "target_regimen"):
        if value.get(key):
            result[key] = list(value[key])
    rationale = str(value.get("rationale") or "").strip()
    if rationale:
        result["rationale"] = _truncate_text(
            rationale,
            _MAX_RULE_RATIONALE_CHARS,
        )
    return result


def _global_rule_guidance_sort_key(value: dict[str, Any]) -> tuple[Any, ...]:
    jaccard_gain = value.get("mean_jaccard_gain")
    f1_gain = value.get("mean_f1_gain")
    confidence = value.get("confidence")
    support = value.get("support_count")
    eligible = value.get("eligible_count")
    return (
        _global_rule_guidance_conflict_priority(value),
        -float(jaccard_gain) if isinstance(jaccard_gain, (int, float)) else 0.0,
        -float(f1_gain) if isinstance(f1_gain, (int, float)) else 0.0,
        -float(confidence) if isinstance(confidence, (int, float)) else 0.0,
        -int(support) if isinstance(support, int) else 0,
        -int(eligible) if isinstance(eligible, int) else 0,
        str(value.get("memory_scope") or ""),
        str(value.get("action") or ""),
    )


def _global_rule_guidance_conflict_priority(value: dict[str, Any]) -> int:
    action = str(value.get("action") or "")
    drug_role = str(value.get("drug_role") or "")
    if action in {"avoid", "rank_down"} or (
        action == "replace" and drug_role == "source"
    ):
        return 0
    if action == "replace" and drug_role == "retained":
        return 1
    return 2


def _select_global_strategy_step(values: list[str]) -> str:
    keywords = (
        "hospitalization",
        "medication set",
        "candidate",
        "regimen",
        "reconcile",
        "select",
    )
    ranked = sorted(
        enumerate(values),
        key=lambda item: (
            -sum(keyword in item[1].casefold() for keyword in keywords),
            item[0],
        ),
    )
    return _truncate_text(ranked[0][1], _MAX_STRATEGY_STEP_CHARS)


def _bounded_unit_guidance(values: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    used = 0
    seen_steps: set[str] = set()
    for item in values:
        step = str(item.get("strategy_step") or "").strip()
        key = _normalize_text(step)
        if not key or key in seen_steps:
            continue
        if selected and used + len(step) > _MAX_UNIT_GUIDANCE_CHARS:
            continue
        selected.append(item)
        seen_steps.add(key)
        used += len(step)
    return selected




def _prompt_medication_options(
    options: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    projected: list[dict[str, Any]] = []
    for option in options:
        item: dict[str, Any] = {
            "drug_name": option["drug_name"],
            "candidate_tier": (
                "supervised_suggestion"
                if option.get("supervised_suggestion")
                else
                "recovery_review"
                if option.get("recovery_review")
                else "core"
                if option.get("priority")
                else "local_selection"
            ),
            "signals": list(option.get("signals", [])),
            "locally_selected": bool(option.get("selected_locally")),
            "evidence_grade": _evidence_grade(option),
        }
        local_judgments = [
            {
                "anchor": value.get("unit_anchor"),
                "role": value.get("unit_role"),
                "judgment": (
                    "recommended"
                    if value.get("selected_locally")
                    else "review"
                ),
                "certainty": value.get("certainty"),
            }
            for value in option.get("supports", [])
            if value.get("selected_locally")
        ]
        if local_judgments:
            item["local_judgments"] = local_judgments
        if "cohort_rank" in option:
            item["cohort_rank"] = option["cohort_rank"]
            if option["cohort_rank"] <= 20:
                item["cohort_probability"] = option["cohort_probability"]
        if isinstance(option.get("train_neighbor_votes"), int):
            item["train_neighbor_votes"] = option["train_neighbor_votes"]
            item["train_neighbor_count"] = option["train_neighbor_count"]
        if option.get("context_links"):
            item["entity_supports"] = [
                {
                    **{
                        compact_key: value[source_key]
                        for compact_key, source_key in (
                            ("type", "entity_type"),
                            ("name", "entity_name"),
                            ("prevalence", "candidate_prevalence"),
                        )
                        if value.get(source_key) is not None
                    },
                }
                for value in option["context_links"][:_MAX_CONTEXT_LINKS_PER_OPTION]
            ]
        if option.get("matched_rule_guidance"):
            item["rule_guidance"] = [
                _prompt_rule_guidance(
                    value,
                    option_drug_name=str(option["drug_name"]),
                )
                for value in sorted(
                    option["matched_rule_guidance"],
                    key=lambda value: (
                        -float(value.get("mean_jaccard_gain", 0.0) or 0.0),
                        -float(value.get("mean_f1_gain", 0.0) or 0.0),
                        -float(value.get("confidence", 0.0) or 0.0),
                        str(value.get("action") or ""),
                    ),
                )[:_MAX_RULE_GUIDANCE_PER_OPTION]
            ]
        if option.get("explicit_current_exposure"):
            item["explicit_current_exposure"] = option[
                "explicit_current_exposure"
            ]
        projected.append(item)
    return projected


def _prompt_rule_guidance(
    value: dict[str, Any],
    *,
    option_drug_name: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {"action": value.get("action")}
    if value.get("reliability"):
        result["reliability"] = value["reliability"]
    if isinstance(value.get("confidence"), (int, float)):
        result["confidence"] = round(float(value["confidence"]), 4)
    if isinstance(value.get("support_count"), int):
        result["support_count"] = value["support_count"]
    for key in ("mean_jaccard_gain", "mean_f1_gain"):
        if isinstance(value.get(key), (int, float)):
            result[key] = round(float(value[key]), 6)
    entity = value.get("entity")
    if isinstance(entity, dict):
        result["entity"] = {
            key: entity[key]
            for key in ("entity_type", "entity_name", "role")
            if entity.get(key) is not None
        }
    if isinstance(value.get("conditions"), dict):
        result["conditions"] = value["conditions"]
    for key in ("memory_scope", "drug_role"):
        if value.get(key):
            result[key] = value[key]
    action = str(value.get("action") or "")
    source_regimen = list(value.get("source_regimen") or [])
    target_regimen = list(value.get("target_regimen") or [])
    normalized_option = _normalize_text(option_drug_name)
    if source_regimen and not (
        len(source_regimen) == 1
        and _normalize_text(source_regimen[0]) == normalized_option
    ):
        result["source_regimen"] = source_regimen
    if target_regimen and not (
        len(target_regimen) == 1
        and _normalize_text(target_regimen[0]) == normalized_option
    ):
        result["target_regimen"] = target_regimen
    if (
        result.get("drug_role") == "target"
        and action in {"prefer", "rank_up"}
    ) or (
        result.get("drug_role") == "source"
        and action in {"avoid", "rank_down"}
    ):
        result.pop("drug_role", None)
    return result


def _compact_reconciliation_history(
    history: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "visit_index": visit.get("visit_index"),
            "diagnoses": _history_entity_names(visit.get("diagnoses"), limit=8),
            "procedures": _history_entity_names(visit.get("procedures"), limit=5),
            "medications": [
                str(value) for value in visit.get("medications", [])[:20]
            ],
        }
        for visit in history[-2:]
    ]


def _compact_problem_unit_context(
    problem_units: list[Any],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for unit in problem_units:
        item: dict[str, Any] = {
            "unit_id": unit.unit_id,
            "anchor": unit.anchor_diagnosis,
            "role": unit.role.value,
        }
        if unit.related_procedures:
            item["related_procedures"] = list(unit.related_procedures[:4])
        if unit.relevant_labs:
            item["relevant_labs"] = [
                _compact_value(value, 160) for value in unit.relevant_labs[:3]
            ]
        if unit.relevant_notes not in (None, "", {}, []):
            item["current_clinical_context"] = _compact_value(
                unit.relevant_notes,
                320,
            )
        if unit.historical_context not in (None, "", {}, []):
            item["historical_context"] = _compact_value(
                unit.historical_context,
                180,
            )
        result.append(item)
    return result


def _compact_unit_decision_boundaries(
    decisions: list[UnitDecision],
    *,
    option_names: list[str],
) -> list[dict[str, Any]]:
    """Expose local attribution boundaries without turning rationale into global vetoes."""

    candidate_names = _dedupe_names(
        [
            *option_names,
            *[
                name
                for decision in decisions
                for name in decision.recommended_drugs
            ],
            *[
                name
                for decision in decisions
                for name in decision.avoided_drugs
            ],
        ]
    )
    if not candidate_names:
        return []
    scope_markers = (
        "historical",
        "home",
        "admission",
        "background",
        "not attributable",
        "other unit",
        "belongs to",
        "unrelated",
        "without current",
        "no current",
        "no documented",
        "lack",
        "unsupported",
        "not established",
        "only context",
        "fallback",
    )
    hard_markers = (
        "allerg",
        "contraindicat",
        "withhold",
        "withheld",
        "reversal",
        "discontinu",
        "stopped",
        "must not",
        "cannot be given",
        "should not be given",
    )
    boundaries: list[dict[str, Any]] = []
    for decision in decisions:
        rationale = (
            decision.original_subplan_rationale or decision.unit_rationale or ""
        ).strip()
        sentences = [
            value.strip()
            for value in re.split(r"(?<=[.!?])\s+", rationale)
            if value.strip()
        ]
        scope: list[dict[str, str]] = []
        hard: list[dict[str, str]] = []
        for name in candidate_names:
            key = _normalize_text(name)
            if not key:
                continue
            for sentence in sentences:
                if key not in _normalize_text(sentence):
                    continue
                lowered = sentence.casefold()
                if any(marker in lowered for marker in hard_markers):
                    hard.append(
                        {
                            "drug_name": name,
                            "reason": _truncate_text(sentence, 220),
                        }
                    )
                    break
                if any(marker in lowered for marker in scope_markers):
                    scope.append(
                        {
                            "drug_name": name,
                            "reason": _truncate_text(sentence, 220),
                        }
                    )
                    break
        for name in decision.avoided_drugs:
            if not any(item["drug_name"] == name for item in hard):
                hard.append(
                    {
                        "drug_name": name,
                        "reason": "Structured local avoided_drugs entry.",
                    }
                )
        if not scope and not hard and not decision.recommended_drugs:
            continue
        item: dict[str, Any] = {
            "unit_id": decision.unit_id,
            "local_recommended_drugs": list(decision.recommended_drugs),
        }
        if scope:
            item["scope_warnings"] = scope[:12]
        if hard:
            item["hard_vetoes"] = hard[:12]
        boundaries.append(item)
    return boundaries


def _history_entity_names(value: Any, *, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    names: list[str] = []
    for item in value[:limit]:
        data = item.model_dump(mode="json") if hasattr(item, "model_dump") else item
        if isinstance(data, dict):
            name = data.get("description") or data.get("name")
            if name is not None:
                names.append(str(name))
        elif item is not None:
            names.append(str(item))
    return names




def _evidence_grade(option: dict[str, Any]) -> str:
    signals = {str(value) for value in option.get("signals", [])}
    rank = option.get("cohort_rank")
    cohort_rank = rank if isinstance(rank, int) else 10**9
    positive_guidance = [
        value
        for value in option.get("matched_rule_guidance", [])
        if value.get("action") in {"prefer", "rank_up"}
    ]
    high_rule = any(
        value.get("reliability") in {"high", "case_specific"}
        and isinstance(value.get("confidence"), (int, float))
        and float(value["confidence"]) >= 0.75
        for value in positive_guidance
    )
    admission = "admission_or_home_medication" in signals
    strong_rule = "strong_matched_rule" in signals
    if (
        cohort_rank <= 5
        or high_rule
        or (admission and cohort_rank <= 20)
        or (strong_rule and cohort_rank <= 20)
    ):
        return "high"
    supported_rule = any(
        isinstance(value.get("confidence"), (int, float))
        and float(value["confidence"]) >= 0.6
        for value in positive_guidance
    )
    if (
        cohort_rank <= 10
        or strong_rule
        or supported_rule
        or _has_train_neighbor_consensus(option)
        or (
            "strong_entity_prevalence" in signals
            and option.get("prevalence_tier") == "strong"
        )
        or (admission and len(signals) > 1)
    ):
        return "moderate"
    return "weak"


def _validated_selection_draft(
    raw: CaseMedicationSelectionDraft,
    *,
    allowed_names: list[str],
    required_names: list[str],
    required_unit_ids: list[str] | None = None,
    suggested_medications: set[str] | None = None,
    permitted_suggestion_additions: set[str] | None = None,
    permitted_suggestion_removals: set[str] | None = None,
    audit_patch_suggestions: list[dict[str, Any]] | None = None,
    audit_patch_review_only: bool = False,
) -> CaseMedicationSelectionDraft:
    canonical = {_normalize_text(name): name for name in allowed_names}
    selected = _canonical_names(raw.recommended_drugs, canonical)
    excluded = _canonical_names(raw.excluded_priority_drugs, canonical)
    selected_keys = {_normalize_text(name) for name in selected}
    excluded_keys = {_normalize_text(name) for name in excluded}
    required_keys = {_normalize_text(name) for name in required_names}
    overlap = selected_keys & excluded_keys
    if overlap:
        raise ValueError(f"Drugs are both selected and excluded: {sorted(overlap)}")
    extra_exclusions = excluded_keys - required_keys
    if extra_exclusions:
        raise ValueError(
            "Unreviewed drugs appear in excluded_priority_drugs: "
            f"{sorted(extra_exclusions)}"
        )
    # excluded_priority_drugs is redundant accounting derived from the
    # Reconciler's top-level selection. Complete omissions mechanically rather
    # than spending another LLM call or failing an otherwise valid decision.
    excluded = [
        canonical[key]
        for key in required_keys
        if key not in selected_keys
    ]
    excluded_keys = {_normalize_text(name) for name in excluded}
    if required_unit_ids is not None:
        expected_ids = list(dict.fromkeys(required_unit_ids))
        actual_ids = [item.unit_id for item in raw.unit_reconciliations]
        if actual_ids != expected_ids:
            raise ValueError(
                "unit_reconciliations must contain exactly one item for every "
                f"problem unit in order: expected={expected_ids}, actual={actual_ids}"
            )
        if any(
            not item.unit_rationale.strip()
            or not item.evidence
            or not item.certainty_level
            for item in raw.unit_reconciliations
        ):
            raise ValueError(
                "unit_reconciliations must contain final rationale, certainty, and evidence"
            )
        unit_names: dict[str, list[str]] = {}
        for item in raw.unit_reconciliations:
            unit_names[item.unit_id] = _canonical_names(
                item.recommended_drugs,
                canonical,
            )
        union = {
            _normalize_text(name)
            for names in unit_names.values()
            for name in names
        }
        if union != selected_keys:
            raise ValueError(
                "unit_reconciliations medication union must equal recommended_drugs"
            )
        owners: dict[str, str] = {}
        for unit_id, names in unit_names.items():
            for name in names:
                key = _normalize_text(name)
                if key in owners:
                    raise ValueError(
                        f"Medication is assigned to multiple final units: {name}"
                    )
                owners[key] = unit_id
    if suggested_medications is not None:
        suggested_keys = {_normalize_text(name) for name in suggested_medications}
        permitted_addition_keys = {
            _normalize_text(name)
            for name in (permitted_suggestion_additions or set())
        }
        if audit_patch_review_only:
            permitted_addition_keys.update(
                _applied_audit_patch_additions(
                    suggestions=audit_patch_suggestions or [],
                    reviews=raw.audit_patch_reviews,
                )
            )
        unsupported_additions = selected_keys - suggested_keys - permitted_addition_keys
        if unsupported_additions:
            raise ValueError(
                "Non-suggested medications lack permitted direct evidence: "
                f"{sorted(unsupported_additions)}"
            )
        if permitted_suggestion_removals is not None:
            permitted_removal_keys = {
                _normalize_text(name) for name in permitted_suggestion_removals
            }
            if audit_patch_review_only:
                permitted_removal_keys.update(
                    _applied_audit_patch_removals(
                        suggestions=audit_patch_suggestions or [],
                        reviews=raw.audit_patch_reviews,
                    )
                )
            unsupported_removals = suggested_keys - selected_keys - permitted_removal_keys
            if unsupported_removals:
                raise ValueError(
                    "Suggested medications lack hospitalization-wide removal evidence: "
                    f"{sorted(unsupported_removals)}"
                )
        actual_differences = (
            [
                (name, "remove")
                for name in suggested_medications
                if _normalize_text(name) not in selected_keys
            ]
            + [
                (name, "add")
                for name in selected
                if _normalize_text(name) not in suggested_keys
            ]
        )
        deviations = {
            (_normalize_text(item.drug_name), item.direction): item
            for item in raw.suggestion_deviations
        }
        if len(deviations) != len(raw.suggestion_deviations):
            raise ValueError("suggestion_deviations contains duplicate rows")
        expected_deviation_keys = {
            (_normalize_text(name), direction)
            for name, direction in actual_differences
        }
        if set(deviations) != expected_deviation_keys:
            raise ValueError(
                "suggestion_deviations must exactly explain every final add/remove"
            )
        if any(not item.rationale.strip() for item in raw.suggestion_deviations):
            raise ValueError("suggestion_deviations contains an empty rationale")
    elif raw.suggestion_deviations:
        raise ValueError("suggestion_deviations requires a supervised suggestion")
    _validate_audit_patch_reviews(
        raw.audit_patch_reviews,
        audit_patch_suggestions or [],
        selected_keys=selected_keys,
        suggested_medications=suggested_medications,
    )
    if audit_patch_review_only:
        if suggested_medications is None or not audit_patch_suggestions:
            raise ValueError(
                "audit_patch_review_only requires a supervised baseline and patch suggestions"
            )
        expected_keys = _expected_audit_patch_review_keys(
            suggested_medications=suggested_medications,
            suggestions=audit_patch_suggestions,
            reviews=raw.audit_patch_reviews,
            canonical=canonical,
        )
        if selected_keys != expected_keys:
            raise ValueError(
                "Strict audit patch review changed medications outside applied suggestions: "
                f"expected={sorted(expected_keys)}, actual={sorted(selected_keys)}"
            )
    canonical_units = [
        item.model_copy(
            update={"recommended_drugs": unit_names[item.unit_id]}
        )
        for item in raw.unit_reconciliations
    ] if required_unit_ids is not None else raw.unit_reconciliations
    return raw.model_copy(
        update={
            "recommended_drugs": selected,
            "excluded_priority_drugs": excluded,
            "unit_reconciliations": canonical_units,
        }
    )


def _expected_audit_patch_review_keys(
    *,
    suggested_medications: set[str],
    suggestions: list[dict[str, Any]],
    reviews: list[AuditPatchSuggestionReview],
    canonical: dict[str, str],
) -> set[str]:
    """Return the only medication set permitted by strict review-only mode."""

    expected = {_normalize_text(name) for name in suggested_medications}
    reviews_by_id = {item.suggestion_id: item for item in reviews}
    for suggestion in suggestions:
        suggestion_id = str(suggestion["suggestion_id"])
        review = reviews_by_id[suggestion_id]
        if review.disposition != "apply":
            continue
        source_raw = str(suggestion.get("drug_name") or "").strip()
        source_key = _normalize_text(source_raw)
        if source_key not in canonical:
            raise ValueError(
                f"Audit patch suggestion names unknown medication: {source_raw!r}"
            )
        action = str(suggestion.get("action_type") or "")
        if action == "add_drug":
            expected.add(source_key)
        elif action == "remove_drug":
            expected.discard(source_key)
        elif action == "replace_drug":
            replacement_raw = str(
                suggestion.get("replacement_drug_name") or ""
            ).strip()
            replacement_key = _normalize_text(replacement_raw)
            if replacement_key not in canonical:
                raise ValueError(
                    "Audit patch replacement names unknown medication: "
                    f"{replacement_raw!r}"
                )
            expected.discard(source_key)
            expected.add(replacement_key)
        else:
            raise ValueError(f"Unsupported audit patch action: {action!r}")
    return expected


def _applied_audit_patch_additions(
    *,
    suggestions: list[dict[str, Any]],
    reviews: list[AuditPatchSuggestionReview],
) -> set[str]:
    reviews_by_id = {item.suggestion_id: item for item in reviews}
    return {
        _normalize_text(
            str(
                item.get("replacement_drug_name")
                if str(item.get("action_type") or "") == "replace_drug"
                else item.get("drug_name")
                or ""
            )
        )
        for item in suggestions
        if str(item.get("action_type") or "") in {"add_drug", "replace_drug"}
        and reviews_by_id[str(item["suggestion_id"])].disposition == "apply"
    }


def _applied_audit_patch_removals(
    *,
    suggestions: list[dict[str, Any]],
    reviews: list[AuditPatchSuggestionReview],
) -> set[str]:
    reviews_by_id = {item.suggestion_id: item for item in reviews}
    return {
        _normalize_text(str(item.get("drug_name") or ""))
        for item in suggestions
        if str(item.get("action_type") or "") in {"remove_drug", "replace_drug"}
        and reviews_by_id[str(item["suggestion_id"])].disposition == "apply"
    }


def _selection_repair_details(
    raw: CaseMedicationSelectionDraft,
    *,
    allowed_names: list[str],
    suggested_medications: set[str] | None,
    permitted_suggestion_additions: set[str] | None = None,
    permitted_suggestion_removals: set[str] | None = None,
    audit_patch_suggestions: list[dict[str, Any]] | None = None,
    audit_patch_review_only: bool = False,
) -> dict[str, Any]:
    canonical = {_normalize_text(name): name for name in allowed_names}
    selected = [
        canonical[key]
        for value in raw.recommended_drugs
        if (key := _normalize_text(value)) in canonical
    ]
    selected_by_key = {_normalize_text(name): name for name in selected}
    unit_owners: dict[str, list[str]] = {}
    for item in raw.unit_reconciliations:
        for value in item.recommended_drugs:
            key = _normalize_text(value)
            if key in canonical:
                unit_owners.setdefault(key, []).append(item.unit_id)
    missing_from_units = [
        name for key, name in selected_by_key.items() if key not in unit_owners
    ]
    extra_in_units = [
        canonical[key] for key in unit_owners if key not in selected_by_key
    ]
    duplicate_ownership = [
        {"drug_name": canonical[key], "unit_ids": unit_ids}
        for key, unit_ids in unit_owners.items()
        if len(unit_ids) > 1
    ]
    expected_deviations: list[dict[str, str]] = []
    unsupported_suggestion_additions: list[str] = []
    unsupported_suggestion_removals: list[str] = []
    if suggested_medications is not None:
        suggested = {
            _normalize_text(name): canonical.get(_normalize_text(name), name)
            for name in suggested_medications
        }
        expected_deviations.extend(
            {"drug_name": name, "direction": "remove"}
            for key, name in suggested.items()
            if key not in selected_by_key
        )
        expected_deviations.extend(
            {"drug_name": name, "direction": "add"}
            for key, name in selected_by_key.items()
            if key not in suggested
        )
        permitted = {
            _normalize_text(name)
            for name in (permitted_suggestion_additions or set())
        }
        unsupported_suggestion_additions = [
            name
            for key, name in selected_by_key.items()
            if key not in suggested and key not in permitted
        ]
        if permitted_suggestion_removals is not None:
            permitted_removals = {
                _normalize_text(name) for name in permitted_suggestion_removals
            }
            unsupported_suggestion_removals = [
                name
                for key, name in suggested.items()
                if key not in selected_by_key and key not in permitted_removals
            ]
    return {
        "top_level_recommended_drugs": selected,
        "missing_from_all_units": missing_from_units,
        "extra_in_units": extra_in_units,
        "duplicate_unit_ownership": duplicate_ownership,
        "expected_suggestion_deviations": expected_deviations,
        "unsupported_suggestion_additions": unsupported_suggestion_additions,
        "unsupported_suggestion_removals": unsupported_suggestion_removals,
        "permitted_suggestion_additions": sorted(
            permitted_suggestion_additions or set()
        ),
        "permitted_suggestion_removals": (
            sorted(permitted_suggestion_removals)
            if permitted_suggestion_removals is not None
            else None
        ),
        "required_audit_patch_suggestion_ids": [
            str(item["suggestion_id"])
            for item in (audit_patch_suggestions or [])
        ],
        "audit_patch_review_only": audit_patch_review_only,
    }


def _suggestion_deviations(
    suggested_medications: set[str] | None,
    final_medications: list[str],
    *,
    reason: str,
) -> list[MedicationSuggestionDeviation]:
    if suggested_medications is None:
        return []
    suggested = {_normalize_text(name): name for name in suggested_medications}
    final = {_normalize_text(name): name for name in final_medications}
    return [
        MedicationSuggestionDeviation(
            drug_name=name,
            direction="remove",
            rationale=reason,
        )
        for key, name in sorted(suggested.items())
        if key not in final
    ] + [
        MedicationSuggestionDeviation(
            drug_name=name,
            direction="add",
            rationale=reason,
        )
        for key, name in sorted(final.items())
        if key not in suggested
    ]


def _calibrate_selection_draft(
    draft: CaseMedicationSelectionDraft,
    *,
    options: list[dict[str, Any]],
) -> CaseMedicationSelectionDraft:
    """Apply the validation-selected precision/recall policy to one LLM draft."""

    if _RETAIN_ALL_REVIEW_OPTIONS or _RETAIN_SUPPORTED_REVIEW_OPTIONS:
        selected = [
            option["drug_name"]
            for option in options
            if _is_review_option(option)
            and (
                _RETAIN_ALL_REVIEW_OPTIONS
                or bool(option.get("priority"))
                or bool(option.get("selected_locally"))
                or _maximum_entity_prevalence(option) >= _MIN_RECOVERY_ENTITY_PREVALENCE
            )
            and not _has_negative_rule_for_option(option)
        ]
        excluded = [
            option["drug_name"]
            for option in options
            if _is_review_option(option)
            and _normalize_text(option["drug_name"])
            not in {_normalize_text(name) for name in selected}
        ]
        return draft.model_copy(
            update={
                "recommended_drugs": selected,
                "excluded_priority_drugs": excluded,
                "selection_rationale": (
                    f"{draft.selection_rationale.strip()} "
                    "Recall-oriented replay retained every bounded review option; "
                    "the review boundary, vocabulary, and supplied evidence remain "
                    "unchanged."
                ).strip(),
            }
        )

    selected_keys = {
        _normalize_text(name) for name in draft.recommended_drugs
    }
    selected: list[str] = []
    for option in options:
        key = _normalize_text(option["drug_name"])
        model_retained = key in selected_keys and (
            _evidence_grade(option) != "weak"
            or _supported_current_procedure_option(option)
            or (
                bool(option.get("recovery_review"))
                and _ALLOW_WEAK_RECOVERY_REVIEW
            )
        )
        retain = bool(_is_review_option(option) and model_retained)
        if option.get("priority") and _must_retain_supported_option(option):
            retain = True
        if retain and not _must_drop_unsupported_local_option(option):
            selected.append(option["drug_name"])

    selected_key_set = {_normalize_text(name) for name in selected}
    excluded = [
        option["drug_name"]
        for option in options
        if _is_review_option(option)
        and _normalize_text(option["drug_name"]) not in selected_key_set
    ]
    rationale = draft.selection_rationale.strip()
    calibration_note = (
        "Training-calibrated reconciliation retained independently supported core "
        "evidence within the deterministic priority boundary."
    )
    return draft.model_copy(
        update={
            "recommended_drugs": selected,
            "excluded_priority_drugs": excluded,
            "selection_rationale": (
                f"{rationale} {calibration_note}".strip()
            ),
        }
    )


def _must_retain_supported_option(option: dict[str, Any]) -> bool:
    signals = {str(value) for value in option.get("signals", [])}
    if (
        "admission_or_home_medication" in signals
        and not _has_negative_rule_for_option(option)
    ):
        return True
    procedure_prevalence = max(
        (
            float(value.get("candidate_prevalence", 0.0))
            for value in option.get("context_links", [])
            if isinstance(value, dict)
            and value.get("entity_type") == "procedure"
            and isinstance(value.get("candidate_prevalence"), (int, float))
        ),
        default=0.0,
    )
    if _has_strong_positive_rule(option) and procedure_prevalence >= 0.30:
        return True

    return False


def _must_drop_unsupported_local_option(option: dict[str, Any]) -> bool:
    signals = {str(value) for value in option.get("signals", [])}
    if (
        "admission_or_home_medication" in signals
        or _has_strong_positive_rule(option)
        or "strong_entity_prevalence" in signals
        or _supported_current_procedure_option(option)
    ):
        return False
    return bool(
        option.get("selected_locally")
    )


def _has_strong_positive_rule(option: dict[str, Any]) -> bool:
    signals = {str(value) for value in option.get("signals", [])}
    if "strong_matched_rule" in signals:
        return True
    key = _normalize_text(option["drug_name"])
    for value in option.get("matched_rule_guidance", []):
        if not isinstance(value, dict):
            continue
        confidence = value.get("confidence")
        strong = value.get("reliability") == "high" or (
            value.get("reliability") != "case_specific"
            and
            isinstance(confidence, (int, float)) and float(confidence) >= 0.65
        )
        if not strong or value.get("action") not in {"prefer", "rank_up", "replace"}:
            continue
        if key in {
            _normalize_text(name) for name in value.get("target_regimen", [])
        }:
            return True
    return False


def _has_tentative_positive_rule(option: dict[str, Any]) -> bool:
    key = _normalize_text(option["drug_name"])
    return any(
        isinstance(value, dict)
        and value.get("reliability") == "case_specific"
        and value.get("action") in {"prefer", "rank_up"}
        and key
        in {
            _normalize_text(name)
            for name in value.get("target_regimen", [])
        }
        for value in option.get("matched_rule_guidance", [])
    )


def _has_negative_rule_for_option(option: dict[str, Any]) -> bool:
    key = _normalize_text(option["drug_name"])
    for value in option.get("matched_rule_guidance", []):
        if not isinstance(value, dict):
            continue
        action = value.get("action")
        if action in {"avoid", "rank_down"}:
            return True
        if action == "replace" and key in {
            _normalize_text(name) for name in value.get("source_regimen", [])
        }:
            return True
    return False


def _supported_current_procedure_option(option: dict[str, Any]) -> bool:
    cohort_rank = option.get("cohort_rank")
    if not isinstance(cohort_rank, int) or cohort_rank > 20:
        return False
    return any(
        isinstance(link, dict)
        and link.get("entity_type") == "procedure"
        and isinstance(link.get("candidate_prevalence"), (int, float))
        and float(link["candidate_prevalence"]) >= 0.20
        for link in option.get("context_links", [])
    )


def _canonical_names(
    values: list[str],
    canonical: dict[str, str],
) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    unknown: list[str] = []
    for raw in values:
        key = _normalize_text(raw)
        if key not in canonical:
            unknown.append(str(raw))
            continue
        if key not in seen:
            seen.add(key)
            result.append(canonical[key])
    if unknown:
        raise ValueError(f"Unknown medication names: {unknown}")
    return result


def _apply_case_selection(
    unit_decisions: list[UnitDecision],
    *,
    draft: CaseMedicationSelectionDraft,
    unit_reconciliations: list[CaseUnitReconciliation],
) -> list[UnitDecision]:
    selected_keys = {_normalize_text(name) for name in draft.recommended_drugs}
    local_drugs_by_unit = {
        decision.unit_id: list(decision.recommended_drugs)
        for decision in unit_decisions
    }
    final_by_unit = {item.unit_id: item for item in unit_reconciliations}
    reconciled: list[UnitDecision] = []
    for decision in unit_decisions:
        final = final_by_unit.get(decision.unit_id)
        if final is None:
            raise ValueError(
                f"Missing final Reconciler output for unit: {decision.unit_id}"
            )
        local_drugs = local_drugs_by_unit[decision.unit_id]
        recommended = _dedupe_names(final.recommended_drugs)
        removed = [
            name
            for name in local_drugs
            if _normalize_text(name)
            not in {_normalize_text(value) for value in recommended}
        ]
        local_keys = {_normalize_text(name) for name in local_drugs}
        added = [
            name
            for name in recommended
            if _normalize_text(name) not in local_keys
        ]
        original_subplan_rationale = (
            decision.original_subplan_rationale or decision.unit_rationale
        )
        changes: list[str] = []
        if added:
            changes.append(f"added {added}")
        if removed:
            changes.append(f"removed {removed}")
        reconciliation_rationale = (
            f"Case-level Reconciler {' and '.join(changes)}."
            if changes
            else "Case-level Reconciler retained the local medication ownership."
        )
        reconciled.append(
            decision.model_copy(
                update={
                    "recommended_drugs": recommended,
                    "avoided_drugs": [
                        name
                        for name in decision.avoided_drugs
                        if _normalize_text(name) not in selected_keys
                    ],
                    "certainty_level": final.certainty_level,
                    "evidence": list(final.evidence),
                    "uncertainty_reasons": _dedupe_names(
                        final.uncertainty_reasons
                    ),
                    "unit_rationale": final.unit_rationale.strip(),
                    "original_subplan_rationale": original_subplan_rationale,
                    "reconciliation_rationale": reconciliation_rationale,
                }
            )
        )
    return reconciled


def _compact_value(value: Any, max_chars: int) -> Any:
    serialized = json.dumps(value, ensure_ascii=True, default=str)
    if len(serialized) <= max_chars:
        return value
    return _truncate_text(str(value), max_chars)


def _truncate_text(value: str, max_chars: int) -> str:
    text = str(value).strip()
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 3)].rstrip() + "..."


def _dedupe_names(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = _normalize_text(value)
        if key and key not in seen:
            seen.add(key)
            result.append(value)
    return result
