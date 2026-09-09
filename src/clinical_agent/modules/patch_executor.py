from __future__ import annotations

import json
from typing import Any, cast

from clinical_agent.config.settings import get_settings
from clinical_agent.modules.general_heuristics import module_heuristics_from_workspace
from clinical_agent.modules.global_merger import GlobalMerger
from clinical_agent.llm.client import LLMClient
from clinical_agent.llm.prompt_catalog import load_prompt
from clinical_agent.modules.memory_prompt import project_memory_bundle
from clinical_agent.schemas.audit import (
    AuditCritique,
    AuditResult,
    CalibratedPatchBatch,
    CritiqueEvidenceStrength,
    CritiqueInteractionScope,
    CritiqueSeverity,
    CritiqueSetChangeEligibility,
    CritiqueTemporalScope,
    PatchAction,
    PatchActionType,
    PatchDecision,
    PatchNarrativeResult,
    PatchedUnitNarrative,
)
from clinical_agent.schemas.decision import MergedDecision, UnitDecision
from clinical_agent.schemas.evidence import EvidenceItem
from clinical_agent.schemas.memory import MemoryBundle
from clinical_agent.modules.medication_calibration import (
    medication_set_signature,
    normalized_medication_set,
)
from clinical_agent.modules.prompt_context import build_patient_prompt_context
from clinical_agent.schemas.tools import AgentToolRequest, AgentToolUsePlan, ToolResult
from clinical_agent.tools.argument_enrichment import enrich_tool_arguments
from clinical_agent.tools.mock_tools import default_mock_tool_registry
from clinical_agent.tools.registry import ToolRegistry
from clinical_agent.workflow.state import WorkflowState


_EXECUTABLE_PATCH_ACTION_TYPES = {
    PatchActionType.REMOVE_DRUG,
    PatchActionType.REPLACE_DRUG,
    PatchActionType.ADD_DRUG,
}


class PatchExecutor:
    """Select and apply attending-level patches to workflow-local state."""

    def execute(
        self,
        *,
        state: WorkflowState,
        audit_result: AuditResult,
        tool_registry: ToolRegistry | None = None,
        apply_medication_changes: bool = True,
    ) -> WorkflowState:
        tool_registry = tool_registry or default_mock_tool_registry()
        _require_merged_decision(state)
        if _bootstrap_replay_enabled(state):
            patch_decision = PatchDecision(
                rationale=(
                    "Known-label bootstrap replay upper-bound mode preserves the reconstructed "
                    "medication set; audit critiques are retained for inspection but are not applied."
                )
            )
            state.workspace.setdefault("patch_executor", {}).setdefault(
                "attending_decisions", []
            ).append(patch_decision.model_dump(mode="json"))
            return state
        calibrated_batch = _calibrated_patch_batch(state)
        if calibrated_batch is not None:
            return self._execute_calibrated_batch(
                state=state,
                audit_result=audit_result,
                batch=calibrated_batch,
                tool_registry=tool_registry,
            )
        if not apply_medication_changes:
            patch_decision = PatchDecision(
                deferred_critique_ids=[
                    critique.critique_id for critique in audit_result.critiques
                ],
                residual_risks=[critique.message for critique in audit_result.critiques],
                rationale=(
                    "Prediction-preserving audit mode retained critiques for review "
                    "without mutating the calibrated hospitalization medication set."
                ),
            )
            state.workspace.setdefault("patch_executor", {}).setdefault(
                "attending_decisions", []
            ).append(patch_decision.model_dump(mode="json"))
            return state
        patch_decision = self.propose(
            state=state,
            audit_result=audit_result,
            tool_registry=tool_registry,
        )
        state.workspace.setdefault("patch_executor", {}).setdefault(
            "attending_decisions", []
        ).append(patch_decision.model_dump(mode="json"))
        return self.apply_actions(
            state=state,
            patch_actions=patch_decision.patch_actions,
            audit_result=audit_result,
            tool_registry=tool_registry,
        )

    def propose(
        self,
        *,
        state: WorkflowState,
        audit_result: AuditResult,
        tool_registry: ToolRegistry | None = None,
    ) -> PatchDecision:
        """Generate a normalized patch proposal without mutating medication decisions."""

        tool_registry = tool_registry or default_mock_tool_registry()
        _require_merged_decision(state)
        return _attending_patch_decision(
            state=state,
            audit_result=audit_result,
            tool_registry=tool_registry,
        )

    def _execute_calibrated_batch(
        self,
        *,
        state: WorkflowState,
        audit_result: AuditResult,
        batch: CalibratedPatchBatch,
        tool_registry: ToolRegistry,
    ) -> WorkflowState:
        assert state.merged_decision is not None
        baseline = state.merged_decision.final_candidate_drugs
        if medication_set_signature(baseline) != batch.baseline_signature:
            raise ValueError(
                "calibrated patch baseline signature does not match the current medication set"
            )

        veto_reasons = _calibrated_batch_veto_reasons(audit_result, batch)
        if veto_reasons:
            patch_workspace = state.workspace.setdefault("patch_executor", {})
            patch_workspace.setdefault("calibrated_batches", []).append(
                {
                    "batch_id": batch.batch_id,
                    "source_model": batch.source_model,
                    "status": "rejected_audit_veto",
                    "veto_reasons": veto_reasons,
                }
            )
            patch_workspace.setdefault("attending_decisions", []).append(
                PatchDecision(
                    deferred_critique_ids=[
                        critique.critique_id for critique in audit_result.critiques
                    ],
                    residual_risks=veto_reasons,
                    rationale=(
                        "The calibrated correction was rejected because at least one "
                        "independent audit gate found a strongly evidenced patient-specific risk."
                    ),
                ).model_dump(mode="json")
            )
            state.workspace.pop("calibrated_patch_batch", None)
            return state

        calibrated_actions = [
            action.model_copy(update={"source_batch_id": batch.batch_id})
            for action in batch.patch_actions
        ]
        allowed_drug_names = _allowed_patch_drug_names(state)
        contract_errors = [
            error
            for action in calibrated_actions
            if (
                error := _calibrated_action_contract_error(
                    action,
                    state=state,
                    allowed_drug_names=allowed_drug_names,
                )
            )
            is not None
        ]
        if contract_errors:
            raise ValueError(
                "invalid calibrated patch action(s): " + "; ".join(contract_errors)
            )

        trial = state.model_copy(deep=True)
        self.apply_actions(
            state=trial,
            patch_actions=calibrated_actions,
            tool_registry=tool_registry,
        )
        assert trial.merged_decision is not None
        proposed = normalized_medication_set(batch.proposed_medications)
        trial_medications = normalized_medication_set(
            trial.merged_decision.final_candidate_drugs
        )
        if trial_medications != proposed:
            raise ValueError(
                "calibrated patch actions do not produce proposed_medications exactly"
            )

        baseline_ddi = _verified_ddi_rate(
            state=state,
            tool_registry=tool_registry,
            drug_names=baseline,
        )
        proposed_ddi = _verified_ddi_rate(
            state=state,
            tool_registry=tool_registry,
            drug_names=trial.merged_decision.final_candidate_drugs,
        )
        patch_workspace = state.workspace.setdefault("patch_executor", {})
        batch_record = {
            "batch_id": batch.batch_id,
            "source_model": batch.source_model,
            "baseline_ddi_rate": baseline_ddi,
            "proposed_ddi_rate": proposed_ddi,
        }
        ddi_increased = proposed_ddi > baseline_ddi + 1e-12
        if ddi_increased and batch.case_ddi_policy == "non_increasing":
            batch_record["status"] = "rejected_ddi_increase"
            patch_workspace.setdefault("calibrated_batches", []).append(batch_record)
            state.workspace.pop("calibrated_patch_batch", None)
            decision = PatchDecision(
                deferred_critique_ids=[
                    critique.critique_id for critique in audit_result.critiques
                ],
                residual_risks=[
                    *[critique.message for critique in audit_result.critiques],
                    (
                        f"Calibrated batch {batch.batch_id} was rejected because "
                        f"DDI increased from {baseline_ddi:.6f} to {proposed_ddi:.6f}."
                    ),
                ],
                rationale=(
                    "The candidate-constrained supervised correction was atomically "
                    "rejected by the per-case non-increasing DDI guard."
                ),
            )
            patch_workspace.setdefault("attending_decisions", []).append(
                decision.model_dump(mode="json")
            )
            return state

        patch_history_count = len(state.patch_history)
        self.apply_actions(
            state=state,
            patch_actions=calibrated_actions,
            audit_result=None,
            tool_registry=tool_registry,
        )
        assert state.merged_decision is not None
        if normalized_medication_set(
            state.merged_decision.final_candidate_drugs
        ) != proposed:
            raise RuntimeError("committed calibrated patch differs from its validated trial")
        applied_actions = state.patch_history[patch_history_count:]
        _record_calibrated_batch_evidence(
            state=state,
            batch=batch,
            actions=applied_actions,
        )
        _rewrite_calibrated_patch_narratives(
            state=state,
            batch=batch,
            actions=applied_actions,
            audit_result=audit_result,
        )
        batch_record.update(
            {
                "status": (
                    "applied_ddi_increase_monitored"
                    if ddi_increased
                    else "applied"
                ),
                "applied_action_count": len(applied_actions),
            }
        )
        patch_workspace.setdefault("calibrated_batches", []).append(batch_record)
        state.workspace.pop("calibrated_patch_batch", None)
        decision = PatchDecision(
            patch_actions=applied_actions,
            deferred_critique_ids=[
                critique.critique_id for critique in audit_result.critiques
            ],
            residual_risks=[critique.message for critique in audit_result.critiques],
            rationale=(
                "Applied an atomic candidate-constrained supervised medication correction "
                "after baseline-signature, action-contract, exact-set, and held-out-validation "
                "checks. Per-case DDI was verified and handled by the batch case_ddi_policy. "
                "Audit critiques remain advisory."
            ),
        )
        patch_workspace.setdefault("attending_decisions", []).append(
            decision.model_dump(mode="json")
        )
        return state

    def apply_actions(
        self,
        *,
        state: WorkflowState,
        patch_actions: list[PatchAction],
        audit_result: AuditResult | None = None,
        tool_registry: ToolRegistry | None = None,
    ) -> WorkflowState:
        _require_merged_decision(state)
        allowed_drug_names = _allowed_patch_drug_names(state)
        critiques_by_id = {
            critique.critique_id: critique
            for critique in (audit_result.critiques if audit_result is not None else [])
        }
        for action in _select_non_conflicting_actions(state, patch_actions):
            if audit_result is not None:
                source_critiques = [
                    critiques_by_id[critique_id]
                    for critique_id in action.source_critique_ids
                    if critique_id in critiques_by_id
                ]
                if not _removal_action_has_sufficient_support(
                    action,
                    source_critiques,
                    state,
                ):
                    _record_skipped_patch_action(
                        state,
                        action,
                        "Audit-linked action did not pass the structured medication-set change gate.",
                    )
                    continue
            source_evidence = _source_evidence_for_action(action, critiques_by_id)
            if self._apply_action(state, action, allowed_drug_names, source_evidence):
                state.patch_history.append(action)
        return state

    def _apply_action(
        self,
        state: WorkflowState,
        action: PatchAction,
        allowed_drug_names: set[str],
        source_evidence: list[EvidenceItem],
    ) -> bool:
        if not _has_target_unit(state, action):
            _record_skipped_patch_action(
                state,
                action,
                "Every patch action requires an existing target_unit_id.",
            )
            return False
        if action.action_type == PatchActionType.REPLACE_DRUG and not _is_allowed_patch_drug(
            action.replacement_drug_name,
            allowed_drug_names,
        ):
            _record_skipped_patch_action(
                state,
                action,
                f"Replacement drug {action.replacement_drug_name} is outside available candidates.",
            )
            return False
        if action.action_type == PatchActionType.ADD_DRUG and not _is_allowed_patch_drug(
            action.drug_name,
            allowed_drug_names,
        ):
            _record_skipped_patch_action(
                state,
                action,
                f"Added drug {action.drug_name} is outside available candidates.",
            )
            return False
        if action.action_type not in _EXECUTABLE_PATCH_ACTION_TYPES:
            return False
        if not _patch_action_changes_unit_medications(state, action):
            _record_skipped_patch_action(
                state,
                action,
                "Patch action does not change the target unit medication state.",
            )
            return False

        _synchronize_unit_decisions(state, action, source_evidence)
        state.merged_decision = GlobalMerger().merge(state.unit_decisions)
        return True


def _calibrated_batch_veto_reasons(
    audit_result: AuditResult,
    batch: CalibratedPatchBatch,
) -> list[str]:
    levels = audit_result.audit_level_results
    if not levels:
        raise ValueError("calibrated patch batch requires per-gate audit reviews")
    invalid = [
        level.audit_level
        for level in levels
        if level.reviewed_calibrated_batch_id != batch.batch_id
        or level.calibrated_batch_verdict not in {"approve", "veto"}
    ]
    if invalid:
        raise ValueError(
            "calibrated patch batch lacks valid gate review(s): " + ", ".join(invalid)
        )
    return [
        f"{level.audit_level}: {level.calibrated_batch_reason}"
        for level in levels
        if level.calibrated_batch_verdict == "veto"
    ]


def _rewrite_calibrated_patch_narratives(
    *,
    state: WorkflowState,
    batch: CalibratedPatchBatch,
    actions: list[PatchAction],
    audit_result: AuditResult,
) -> None:
    affected_ids = list(
        dict.fromkeys(action.target_unit_id for action in actions if action.target_unit_id)
    )
    if not affected_ids:
        return
    decisions = {
        decision.unit_id: decision
        for decision in state.unit_decisions
        if decision.unit_id in affected_ids
    }
    if set(decisions) != set(affected_ids):
        raise ValueError("calibrated patch narrative references an unknown affected unit")
    prompt = {
        "agent": "attending_patch_narrative_editor",
        "task": (
            "Rewrite the complete current rationale, certainty, uncertainty, and concise "
            "patch rationale for every affected unit after the approved medication actions. "
            "Do not change any medication or avoidance list."
        ),
        "rules": {
            "medications": (
                "Echo recommended_drugs and avoided_drugs exactly, including spelling and order."
            ),
            "rationale": (
                "Describe the patch-adjusted current decision, not the obsolete pre-patch state. "
                "Do not claim administration, timing, dose, or patient facts absent from context."
            ),
            "certainty": (
                "Use high only when the retained selection has strong candidate or patient support "
                "and no important unresolved concern. Explain every medium/low rating."
            ),
            "scope": "Return exactly one narrative object for each affected unit and no others.",
        },
        "patient_context": build_patient_prompt_context(
            state.patient_state,
            include_current_clinical_facts=True,
        ) if state.patient_state is not None else {},
        "calibrated_batch": batch.model_dump(mode="json"),
        "approved_gate_reviews": [
            {
                "audit_level": level.audit_level,
                "verdict": level.calibrated_batch_verdict,
                "reason": level.calibrated_batch_reason,
            }
            for level in audit_result.audit_level_results
        ],
        "actions": [action.model_dump(mode="json") for action in actions],
        "affected_units": [
            _patch_unit_decision_payload(decisions[unit_id])
            | {"unit_id": unit_id}
            for unit_id in affected_ids
        ],
        "problem_units": _patch_problem_unit_decision_context(state),
        "candidate_memory": _compact_patch_memory(state.memory_bundles_by_unit),
    }
    mock_factory = lambda system, user, schema: PatchNarrativeResult(
        units=[
            PatchedUnitNarrative(
                unit_id=unit_id,
                recommended_drugs=list(decisions[unit_id].recommended_drugs),
                avoided_drugs=list(decisions[unit_id].avoided_drugs),
                certainty_level=decisions[unit_id].certainty_level,
                uncertainty_reasons=(
                    list(decisions[unit_id].uncertainty_reasons)
                    if decisions[unit_id].certainty_level == "high"
                    or decisions[unit_id].uncertainty_reasons
                    else ["The calibrated correction remains subject to final audit review."]
                ),
                unit_rationale=decisions[unit_id].unit_rationale,
                patch_rationale=(
                    "Applied the approved candidate-constrained calibrated medication correction."
                ),
            )
            for unit_id in affected_ids
        ]
    )
    raw = cast(
        PatchNarrativeResult,
        LLMClient(structured_mock_factory=mock_factory).generate_structured(
            load_prompt("pipeline/patch_narrative.md"),
            json.dumps(prompt, ensure_ascii=True, default=str),
            PatchNarrativeResult,
        ),
    )
    updates = {item.unit_id: item for item in raw.units}
    if len(updates) != len(raw.units) or set(updates) != set(affected_ids):
        raise ValueError("patch narrative output does not cover affected units exactly")
    for unit_id in affected_ids:
        decision = decisions[unit_id]
        update = updates[unit_id]
        if update.recommended_drugs != decision.recommended_drugs:
            raise ValueError("patch narrative changed recommended_drugs")
        if update.avoided_drugs != decision.avoided_drugs:
            raise ValueError("patch narrative changed avoided_drugs")
        if update.certainty_level != "high" and not update.uncertainty_reasons:
            raise ValueError("non-high patch certainty requires uncertainty reasons")
        decision.certainty_level = update.certainty_level
        decision.uncertainty_reasons = _dedupe_preserve_order(
            update.uncertainty_reasons
        )
        decision.unit_rationale = update.unit_rationale.strip()
        decision.reconciliation_rationale = update.patch_rationale.strip()
    state.workspace.setdefault("patch_executor", {}).setdefault(
        "narrative_updates", []
    ).append(
        {
            "batch_id": batch.batch_id,
            "system_prompt": load_prompt("pipeline/patch_narrative.md"),
            "user_prompt": prompt,
            "llm_output": raw.model_dump(mode="json"),
        }
    )


def _attending_patch_decision(
    *,
    state: WorkflowState,
    audit_result: AuditResult,
    tool_registry: ToolRegistry,
) -> PatchDecision:
    if not audit_result.critiques:
        return PatchDecision(rationale="Audit passed; no patch required.")

    tool_results = _run_attending_tools(
        state=state,
        audit_result=audit_result,
        tool_registry=tool_registry,
    )
    prompt = {
        "agent": "attending_patch_executor",
        "role": (
            "Act as an attending physician who weighs all audit critiques globally "
            "before selecting bounded patch actions."
        ),
        "task": (
            "Review all critiques globally and choose the smallest coherent set of directly executable "
            "medication patches. Do not mechanically apply every critique."
        ),
        "patch_policy": {
            "patch_scope": (
                "Each critique must either have an executable add_drug, remove_drug, or replace_drug "
                "action, or be deferred with a residual risk. Do not emit conflicting or duplicate actions "
                "for the same medication in one unit. Every action requires target_unit_id and affects only that unit. "
                "Set mark_as_avoided=true only when explicit patient evidence makes the drug unacceptable across "
                "the hospitalization course for that unit. A temporary hold, later replacement, uncertain current "
                "administration, or missing mention in the current note does not remove a drug from this encounter-level "
                "prediction target. Do not mark a drug avoided merely because it is redundant, unnecessary, or replaced. "
                "For each action, provide source_critique_ids identifying the supplied audit critique(s) "
                "whose evidence directly supports that action."
            ),
            "eligibility_and_evidence": (
                "Add or replace only within the candidate boundary. Candidate memory is binding for eligibility; "
                "matched experiential and strategic memory are high-priority defaults. Depart only for an explicit "
                "patient-specific safety or evidence-based reason in the supplied context or audit evidence. Tool "
                "results are supplemental and cannot alone override well-supported matched memory. Recent historical "
                "use is positive continuity evidence; absence from a current note is not evidence of absence throughout "
                "the hospitalization. Do not introduce unsupported clinical intuition."
            ),
            "conflict_resolution": (
                "Prioritize clinically meaningful interactions introduced across independently generated units, because "
                "those medications have not yet been jointly weighed. For a within-unit drug pair, first inspect "
                "that unit's rationale for an intentional combination, loading-maintenance, transition, bridge, or "
                "possible sequential use. Do not remove a within-unit medication solely because a set-level DDI "
                "result lists the pair. Still act on a clearly severe, overlapping, or hospitalization-wide "
                "contraindication. A high-severity concern that only supports monitoring, a temporary hold, or uncertain "
                "timing should be deferred rather than converted into encounter-level removal. When critiques conflict, "
                "prioritize patient-specific facts and critical safety concerns; otherwise preserve candidate eligibility, "
                "historical continuity, and matched memory. "
                "Choose one coherent global resolution and explain the tradeoff in conflict_notes."
            ),
            "structured_execution_gate": (
                "A medication-set action is executable only when every linked critique has "
                "set_change_eligibility=allowed and strong or explicit evidence. For a DDI-driven "
                "remove/replace action, require temporal_scope=overlap_established and "
                "interaction_scope=cross_unit, unless the critique documents an explicit patient-specific "
                "absolute contraindication. Defer sequential_possible, timing_uncertain, within_unit, "
                "global_uncertain, monitor_only, and missing structured fields. Audit-derived add_drug "
                "actions are advisory only because Audit has no independent evidence beyond the final "
                "Reconciler inputs; only a separately held-out calibrated patch batch may add a medication."
            ),
        },
        "context": _patch_context(state),
        "audit": _patch_audit_context(audit_result),
        "tool_results": [result.model_dump(mode="json") for result in tool_results],
    }
    mock_factory = (
        lambda system_prompt, user_prompt, schema: _mock_patch_decision(
            state=state,
            audit_result=audit_result,
        )
    )
    try:
        raw_decision = LLMClient(structured_mock_factory=mock_factory).generate_structured(
            load_prompt("pipeline/patch.md"),
            json.dumps(prompt, ensure_ascii=True, default=str),
            PatchDecision,
        )
    except Exception as exc:
        _record_patch_decision_failure(state, audit_result, exc)
        raise RuntimeError("Patch executor LLM failed; no medication patch was applied.") from exc
    decision = cast(PatchDecision, raw_decision)
    state.workspace.setdefault("patch_executor", {})["last_patch_failed"] = False
    return _normalize_patch_decision(decision, audit_result, state=state)


def _run_attending_tools(
    *,
    state: WorkflowState,
    audit_result: AuditResult,
    tool_registry: ToolRegistry,
) -> list[ToolResult]:
    settings = get_settings()
    allowed_tools = [
        name
        for name in tool_registry.tool_names
        if name
        in {
            "ddi_conflict_checker",
            "medical_entity_resolver",
            "biomedical_knowledge_retriever",
            "similar_case_retriever",
        }
    ]
    if settings.use_mock_llm or not settings.enable_agent_tool_llm or not allowed_tools:
        return []

    patch_workspace = state.workspace.setdefault("patch_executor", {})
    results: list[ToolResult] = []
    seen_requests: set[str] = set()
    max_rounds = max(1, settings.patch_max_tool_rounds)
    max_initial_requests = max(1, settings.patch_max_initial_tool_requests)
    max_followup_requests = max(1, settings.patch_max_followup_tool_requests_per_round)

    for round_index in range(1, max_rounds + 1):
        max_requests_this_round = (
            max_initial_requests if round_index == 1 else max_followup_requests
        )
        prompt = {
            "agent": "attending_patch_executor",
            "task": (
                f"Plan bounded supplemental tool use before patching. "
                f"{_patch_tool_round_instruction(round_index, max_rounds, max_requests_this_round)} "
                "Use tools only if the result can change whether to remove, replace, "
                "add, defer a critique, or document a residual risk. Set "
                "enough_to_decide=true when no decision-impactful follow-up tool is needed."
            ),
                "available_tools": tool_registry.tool_metadata(allowed_tools),
            "context": _patch_context(state),
            "audit": _patch_audit_context(audit_result),
            "previous_tool_results": [result.model_dump(mode="json") for result in results],
        }
        try:
            plan = LLMClient().generate_structured(
                load_prompt("pipeline/tool_planner.md"),
                json.dumps(prompt, ensure_ascii=True, default=str),
                AgentToolUsePlan,
            )
        except Exception:
            break
        parsed = cast(AgentToolUsePlan, plan)
        allowed = set(allowed_tools)
        requests = [
            request
            for request in parsed.requests[:max_requests_this_round]
            if request.tool_name in allowed
        ]
        tool_plan_record = parsed.model_copy(update={"requests": requests})
        patch_workspace.setdefault("tool_plans", []).append(
            {
                "round_index": round_index,
                **tool_plan_record.model_dump(mode="json"),
            }
        )
        if not requests:
            break

        executed_any = False
        for request in requests:
            request_key = _request_key(request)
            if request_key in seen_requests:
                continue
            seen_requests.add(request_key)
            result = _run_patch_tool_result(
                state=state,
                tool_registry=tool_registry,
                request=request,
            )
            results.append(result)
            patch_workspace.setdefault("attending_tool_results", []).append(
                {
                    "round_index": round_index,
                    "request": request.model_dump(mode="json"),
                    "result": result.model_dump(mode="json"),
                }
            )
            executed_any = True
        if not executed_any or parsed.enough_to_decide:
            break
    return results


def _patch_tool_round_instruction(
    round_index: int,
    max_rounds: int,
    max_requests_this_round: int,
) -> str:
    if round_index == 1:
        return (
            f"This is round 1 of {max_rounds}. You may request up to "
            f"{max_requests_this_round} complementary tools as an initial batch if "
            "each has distinct patch impact."
        )
    return (
        f"This is follow-up round {round_index} of {max_rounds}. After reviewing "
        f"previous_tool_results, request up to {max_requests_this_round} focused "
        "tool(s) only for newly unresolved patch questions."
    )


def _mock_patch_decision(
    *,
    state: WorkflowState,
    audit_result: AuditResult,
) -> PatchDecision:
    actions: list[PatchAction] = []
    accepted: list[str] = []
    deferred: list[str] = []
    residual_risks: list[str] = []
    merged_decision = state.merged_decision
    for critique in audit_result.critiques:
        if critique.issue_type == "ddi_conflict":
            drug_name = (
                _last_drug_from_message(critique.message, merged_decision.final_candidate_drugs)
                if merged_decision is not None
                else None
            )
            if drug_name:
                actions.append(
                    PatchAction(
                        action_type=PatchActionType.REMOVE_DRUG,
                        target_unit_id=critique.target_unit_id,
                        drug_name=drug_name,
                        mark_as_avoided=True,
                        source_critique_ids=[critique.critique_id],
                        reason=critique.message,
                        priority=100,
                    )
                )
                accepted.append(critique.critique_id)
            else:
                deferred.append(critique.critique_id)
                residual_risks.append(
                    f"Deferred {critique.critique_id}: DDI critique did not identify a removable drug."
                )
        else:
            deferred.append(critique.critique_id)
            residual_risks.append(
                f"Deferred {critique.critique_id}: no direct medication add/remove/replace patch was available."
            )
    return PatchDecision(
        patch_actions=actions,
        rationale=(
            "Deterministic fallback attending patch decision. Directly executable safety "
            "patches were applied; non-executable replan-style critiques were deferred."
        ),
        accepted_critique_ids=accepted,
        deferred_critique_ids=deferred,
        residual_risks=residual_risks,
        conflict_notes=[],
    )




def _record_patch_decision_failure(
    state: WorkflowState,
    audit_result: AuditResult,
    exc: Exception,
) -> None:
    patch_workspace = state.workspace.setdefault("patch_executor", {})
    patch_workspace["last_patch_failed"] = True
    patch_workspace.setdefault("patch_failures", []).append(
        {
            "stage": "attending_patch_decision",
            "error": str(exc) or exc.__class__.__name__,
            "critique_ids": [critique.critique_id for critique in audit_result.critiques],
        }
    )

def _normalize_patch_decision(
    decision: PatchDecision,
    audit_result: AuditResult,
    *,
    state: WorkflowState,
) -> PatchDecision:
    known_critique_ids = {critique.critique_id for critique in audit_result.critiques}
    accepted = _dedupe_known_critique_ids(decision.accepted_critique_ids, known_critique_ids)
    deferred = [
        critique_id
        for critique_id in _dedupe_known_critique_ids(decision.deferred_critique_ids, known_critique_ids)
        if critique_id not in set(accepted)
    ]

    executable_actions: list[PatchAction] = []
    residual_risks = list(decision.residual_risks)
    conflict_notes = list(decision.conflict_notes)
    allowed_drug_names = _allowed_patch_drug_names(state)
    for action in decision.patch_actions:
        contract_error = _patch_action_contract_error(action, state)
        if contract_error is not None:
            residual_risks.append(
                f"Deferred invalid patch action: {contract_error}. Reason: {action.reason}"
            )
            continue
        if not _patch_action_within_candidate_boundary(action, allowed_drug_names):
            residual_risks.append(
                f"Deferred patch action outside candidate boundary: {action.action_type.value}. Reason: {action.reason}"
            )
            conflict_notes.append(
                "Omitted add/replace patch outside current unit decisions or memory candidate layers."
            )
            continue
        source_critique_ids = _dedupe_known_critique_ids(
            action.source_critique_ids,
            known_critique_ids,
        )
        source_critique_ids = [
            critique_id
            for critique_id in source_critique_ids
            if next(
                critique
                for critique in audit_result.critiques
                if critique.critique_id == critique_id
            ).target_unit_id
            in {None, action.target_unit_id}
        ]
        if not source_critique_ids:
            source_critique_ids = _matching_critique_ids(action, audit_result.critiques)
        if not source_critique_ids:
            residual_risks.append(
                f"Deferred patch action without supporting audit critique: {action.action_type.value}. "
                f"Reason: {action.reason}"
            )
            continue
        normalized_action = action.model_copy(
            update={
                "source_critique_ids": source_critique_ids,
                "source_batch_id": None,
            }
        )
        source_critiques = [
            critique
            for critique in audit_result.critiques
            if critique.critique_id in source_critique_ids
        ]
        if normalized_action.action_type == PatchActionType.ADD_DRUG:
            residual_risks.append(
                "Deferred uncalibrated audit add_drug action; coverage critiques remain advisory "
                f"unless a held-out calibrated patch batch supports the addition. Reason: {action.reason}"
            )
            conflict_notes.append(
                "Audit did not override the final Reconciler with an uncalibrated medication addition."
            )
            continue
        if not _removal_action_has_sufficient_support(
            normalized_action,
            source_critiques,
            state,
        ):
            residual_risks.append(
                "Deferred removal or replacement without sufficiently strong, source-grounded "
                f"support: {action.action_type.value}. Reason: {action.reason}"
            )
            continue
        executable_actions.append(normalized_action)

    patched_critique_ids = {
        critique_id
        for action in executable_actions
        for critique_id in action.source_critique_ids
    }
    accepted_without_patch = [
        critique_id for critique_id in accepted if critique_id not in patched_critique_ids
    ]
    accepted = [critique_id for critique_id in accepted if critique_id in patched_critique_ids]
    for critique_id in accepted_without_patch:
        if critique_id not in deferred:
            deferred.append(critique_id)
        residual_risks.append(
            f"Deferred {critique_id}: accepted without a direct medication add/remove/replace patch."
        )

    for critique_id in known_critique_ids:
        if critique_id in accepted or critique_id in deferred:
            continue
        if critique_id in patched_critique_ids:
            accepted.append(critique_id)
        else:
            deferred.append(critique_id)
            residual_risks.append(
                f"Deferred {critique_id}: no direct medication add/remove/replace patch was selected."
            )

    return decision.model_copy(
        update={
            "patch_actions": executable_actions,
            "accepted_critique_ids": accepted,
            "deferred_critique_ids": deferred,
            "residual_risks": _dedupe_preserve_order(residual_risks),
            "conflict_notes": _dedupe_preserve_order(conflict_notes),
        }
    )


def _removal_action_has_sufficient_support(
    action: PatchAction,
    critiques: list[AuditCritique],
    state: WorkflowState,
) -> bool:
    if action.action_type == PatchActionType.ADD_DRUG:
        return False
    if not _structured_set_change_gate_allows(action, critiques):
        return False
    supported = [
        critique
        for critique in critiques
        if critique.severity in {CritiqueSeverity.HIGH, CritiqueSeverity.CRITICAL}
        and critique.evidence
    ]
    if not supported:
        return False
    if _established_cross_unit_interaction_support(supported):
        return True
    return _high_severity_hospitalization_exclusion_is_explicit(action, supported)


def _established_cross_unit_interaction_support(
    critiques: list[AuditCritique],
) -> bool:
    """Allow a strong, established cross-unit interaction to be corrected."""

    interaction_critiques = [
        critique
        for critique in critiques
        if critique.interaction_scope != CritiqueInteractionScope.NOT_APPLICABLE
    ]
    return bool(interaction_critiques) and all(
        critique.severity in {CritiqueSeverity.HIGH, CritiqueSeverity.CRITICAL}
        and critique.temporal_scope == CritiqueTemporalScope.OVERLAP_ESTABLISHED
        and critique.interaction_scope == CritiqueInteractionScope.CROSS_UNIT
        and critique.set_change_eligibility == CritiqueSetChangeEligibility.ALLOWED
        and critique.evidence_strength
        in {CritiqueEvidenceStrength.STRONG, CritiqueEvidenceStrength.EXPLICIT}
        for critique in interaction_critiques
    )


def _structured_set_change_gate_allows(
    action: PatchAction,
    critiques: list[AuditCritique],
) -> bool:
    """Require explicit structured evidence before an audit can mutate the set.

    Missing fields deserialize to conservative defaults. This keeps old audit artifacts
    reviewable but prevents them from gaining new mutation authority.
    """

    if not critiques or any(
        critique.set_change_eligibility != CritiqueSetChangeEligibility.ALLOWED
        or critique.evidence_strength
        not in {CritiqueEvidenceStrength.STRONG, CritiqueEvidenceStrength.EXPLICIT}
        for critique in critiques
    ):
        return False

    interaction_critiques = [
        critique
        for critique in critiques
        if critique.interaction_scope != CritiqueInteractionScope.NOT_APPLICABLE
    ]
    if not interaction_critiques:
        return True

    if all(
        critique.temporal_scope == CritiqueTemporalScope.OVERLAP_ESTABLISHED
        and critique.interaction_scope == CritiqueInteractionScope.CROSS_UNIT
        for critique in interaction_critiques
    ):
        return True

    return all(
        critique.evidence_strength == CritiqueEvidenceStrength.EXPLICIT
        and critique.severity == CritiqueSeverity.CRITICAL
        for critique in interaction_critiques
    ) and _high_severity_hospitalization_exclusion_is_explicit(
        action, interaction_critiques
    )


def _high_severity_hospitalization_exclusion_is_explicit(
    action: PatchAction,
    critiques: list[AuditCritique],
) -> bool:
    if not action.mark_as_avoided:
        return False
    text = " ".join(
        [
            action.reason,
            *(critique.message for critique in critiques),
            *(critique.suggested_resolution or "" for critique in critiques),
            *(
                item.summary
                for critique in critiques
                for item in critique.evidence
            ),
        ]
    ).casefold()
    explicit_exclusions = (
        "documented allergy",
        "known allergy",
        "anaphylaxis",
        "absolute contraindication",
        "contraindicated throughout",
        "must not receive",
        "must not be administered",
        "cannot receive",
        "never administer",
    )
    return any(phrase in text for phrase in explicit_exclusions)


def _dedupe_known_critique_ids(values: list[str], known_ids: set[str]) -> list[str]:
    deduped: list[str] = []
    for value in values:
        if value in known_ids and value not in deduped:
            deduped.append(value)
    return deduped


def _matching_critique_ids(action: PatchAction, critiques: list) -> list[str]:
    matched: list[str] = []
    reason = action.reason.casefold()
    drug_names = {
        drug.casefold()
        for drug in (action.drug_name, action.replacement_drug_name)
        if drug
    }
    for critique in critiques:
        if action.target_unit_id != critique.target_unit_id:
            continue
        message = critique.message.casefold()
        if reason and (reason in message or message in reason):
            matched.append(critique.critique_id)
            continue
        if drug_names and any(drug in message for drug in drug_names):
            matched.append(critique.critique_id)
    return _dedupe_preserve_order(matched)


def _patch_action_within_candidate_boundary(
    action: PatchAction,
    allowed_drug_names: set[str],
) -> bool:
    if action.action_type == PatchActionType.ADD_DRUG:
        return _is_allowed_patch_drug(action.drug_name, allowed_drug_names)
    if action.action_type == PatchActionType.REPLACE_DRUG:
        return bool(action.drug_name) and _is_allowed_patch_drug(
            action.replacement_drug_name,
            allowed_drug_names,
        )
    return action.action_type == PatchActionType.REMOVE_DRUG and bool(action.drug_name)


def _patch_action_contract_error(
    action: PatchAction,
    state: WorkflowState,
) -> str | None:
    decisions = {
        decision.unit_id: decision for decision in state.unit_decisions
    }
    decision = decisions.get(action.target_unit_id or "")
    if decision is None:
        return "target_unit_id is not a supplied unit"

    recommended = {
        drug.casefold() for drug in decision.recommended_drugs
    }
    if action.action_type == PatchActionType.ADD_DRUG:
        if not action.drug_name or action.replacement_drug_name:
            return "add_drug requires only drug_name"
        if action.drug_name.casefold() in recommended:
            return "add_drug source drug is already selected in target_unit_id"
        return None
    if action.action_type == PatchActionType.REMOVE_DRUG:
        if not action.drug_name or action.replacement_drug_name:
            return "remove_drug requires only drug_name"
    elif action.action_type == PatchActionType.REPLACE_DRUG:
        if not action.drug_name or not action.replacement_drug_name:
            return "replace_drug requires drug_name and replacement_drug_name"
        if action.drug_name.casefold() == action.replacement_drug_name.casefold():
            return "replace_drug source and replacement must differ"
        if action.replacement_drug_name.casefold() in recommended:
            return "replace_drug replacement is already selected in target_unit_id"
    if action.drug_name and action.drug_name.casefold() not in recommended:
        return "remove/replace source drug is not selected in target_unit_id"
    return None


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def _patch_audit_context(audit_result: AuditResult) -> dict[str, Any]:
    return {
        "critiques": [
            critique.model_dump(mode="json") for critique in audit_result.critiques
        ],
        "gate_summary": [
            {
                "audit_level": result.audit_level,
                "critique_ids": [
                    critique.critique_id for critique in result.critiques
                ],
            }
            for result in audit_result.audit_level_results
            if result.critiques
        ],
    }


def _patch_context(state: WorkflowState) -> dict[str, Any]:
    context = {
        "patient_context": (
            build_patient_prompt_context(state.patient_state)
            if state.patient_state is not None
            else None
        ),
        "problem_units_and_decisions": _patch_problem_unit_decision_context(state),
        "merged_decision": _compact_merged_decision(state.merged_decision),
        "memory_context": _compact_patch_memory(state.memory_bundles_by_unit),
    }
    general_heuristics = module_heuristics_from_workspace(
        state.workspace, "patch"
    )
    if general_heuristics:
        context["general_heuristics"] = general_heuristics
    return context


def _patch_problem_unit_decision_context(state: WorkflowState) -> list[dict[str, Any]]:
    decisions_by_id = {decision.unit_id: decision for decision in state.unit_decisions}
    if state.plan_output is None:
        return [
            {
                "unit_id": decision.unit_id,
                "decision": _patch_unit_decision_payload(decision),
            }
            for decision in state.unit_decisions
        ]

    summaries: list[dict[str, Any]] = []
    for unit in state.plan_output.problem_units:
        decision = decisions_by_id.get(unit.unit_id)
        summaries.append(
            {
                "unit_id": unit.unit_id,
                "role": unit.role.value,
                "anchor_diagnosis": unit.anchor_diagnosis,
                "related_diagnoses": unit.related_diagnoses,
                "related_procedures": unit.related_procedures,
                "relevant_labs": unit.relevant_labs,
                "relevant_notes": unit.relevant_notes,
                "historical_context": unit.historical_context,
                "decision": _patch_unit_decision_payload(decision),
            }
        )
    return summaries


def _patch_unit_decision_payload(
    decision: UnitDecision | None,
) -> dict[str, Any] | None:
    if decision is None:
        return None
    return {
        "recommended_drugs": decision.recommended_drugs,
        "avoided_drugs": decision.avoided_drugs,
        "certainty_level": decision.certainty_level,
        "uncertainty_reasons": decision.uncertainty_reasons,
        "evidence": [item.model_dump(mode="json") for item in decision.evidence],
        "current_unit_rationale": decision.unit_rationale,
        "original_subplan_rationale": (
            decision.original_subplan_rationale or decision.unit_rationale
        ),
        "reconciliation_rationale": decision.reconciliation_rationale,
    }


def _compact_merged_decision(merged_decision: MergedDecision | None) -> dict[str, Any] | None:
    if merged_decision is None:
        return None
    return {
        "final_candidate_drugs": merged_decision.final_candidate_drugs,
        "avoided_drugs": merged_decision.avoided_drugs,
        "conflicts": [conflict.model_dump(mode="json") for conflict in merged_decision.conflicts],
    }


def _compact_patch_memory(
    memory_bundles_by_unit: dict[str, MemoryBundle],
) -> dict[str, Any]:
    return {
        "units": [
            {
                "unit_id": unit_id,
                "memory_by_entity": project_memory_bundle(bundle),
            }
            for unit_id, bundle in memory_bundles_by_unit.items()
        ]
    }


def _run_patch_tool_result(
    *,
    state: WorkflowState,
    tool_registry: ToolRegistry,
    request: AgentToolRequest,
) -> ToolResult:
    arguments = _enrich_patch_tool_arguments(state, request.tool_name, request.arguments.to_tool_arguments())
    try:
        return cast(ToolResult, tool_registry.run_tool(request.tool_name, arguments))
    except Exception as exc:
        return ToolResult(
            tool_name=request.tool_name,
            success=False,
            content={},
            references=[],
            warnings=[],
            error=str(exc),
        )


def _enrich_patch_tool_arguments(
    state: WorkflowState,
    tool_name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    return enrich_tool_arguments(
        tool_name,
        arguments,
        patient_state=state.patient_state,
        workspace=state.workspace,
        merged_decision=state.merged_decision,
    )


def _bootstrap_replay_enabled(state: WorkflowState) -> bool:
    return any(
        bundle.patient_conditioned_replay_enabled
        for bundle in state.memory_bundles_by_unit.values()
    )


def _require_merged_decision(state: WorkflowState) -> None:
    if state.merged_decision is None:
        raise RuntimeError("PatchExecutor requires state.merged_decision; run GlobalMerger before patching.")


def _select_non_conflicting_actions(
    state: WorkflowState,
    patch_actions: list[PatchAction],
) -> list[PatchAction]:
    selected: list[PatchAction] = []
    added_drugs: set[tuple[str | None, str]] = set()
    removed_drugs: set[tuple[str | None, str]] = set()
    skipped: list[dict[str, Any]] = []

    ordered_actions = sorted(
        enumerate(patch_actions),
        key=lambda item: (-item[1].priority, item[0]),
    )
    for _index, action in ordered_actions:
        add_drug = _action_added_drug(action)
        remove_drug = _action_removed_drug(action)
        add_key = (action.target_unit_id, add_drug.casefold()) if add_drug else None
        remove_key = (action.target_unit_id, remove_drug.casefold()) if remove_drug else None
        conflict_reason = None
        if add_key and add_key in removed_drugs:
            conflict_reason = f"Action adds {add_drug}, but a higher-priority action removes it in the same unit."
        elif remove_key and remove_key in added_drugs:
            conflict_reason = f"Action removes {remove_drug}, but a higher-priority action adds it in the same unit."

        if conflict_reason is not None:
            skipped.append(
                {
                    "patch_action": action.model_dump(mode="json"),
                    "reason": conflict_reason,
                }
            )
            continue

        selected.append(action)
        if add_key:
            added_drugs.add(add_key)
        if remove_key:
            removed_drugs.add(remove_key)

    if skipped:
        state.workspace.setdefault("patch_executor", {}).setdefault("skipped_actions", []).extend(skipped)
    return selected


def _action_added_drug(action: PatchAction) -> str | None:
    if action.action_type == PatchActionType.ADD_DRUG:
        return action.drug_name
    if action.action_type == PatchActionType.REPLACE_DRUG:
        return action.replacement_drug_name
    return None


def _action_removed_drug(action: PatchAction) -> str | None:
    if action.action_type == PatchActionType.REMOVE_DRUG:
        return action.drug_name
    if action.action_type == PatchActionType.REPLACE_DRUG:
        return action.drug_name
    return None


def _allowed_patch_drug_names(state: WorkflowState) -> set[str]:
    allowed = {
        drug.casefold()
        for decision in state.unit_decisions
        for drug in decision.recommended_drugs
    }
    if state.merged_decision is not None:
        allowed.update(drug.casefold() for drug in state.merged_decision.final_candidate_drugs)
    for bundle in state.memory_bundles_by_unit.values():
        allowed.update(candidate.drug_name.casefold() for candidate in bundle.candidate_entries)
    reconciler = state.workspace.get("subplan_reconciler", {})
    if isinstance(reconciler, dict):
        ownership = reconciler.get("option_ownership", [])
        if isinstance(ownership, list):
            allowed.update(
                str(item["drug_name"]).casefold()
                for item in ownership
                if isinstance(item, dict)
                and isinstance(item.get("drug_name"), str)
                and item["drug_name"].strip()
            )
    return allowed


def _calibrated_patch_batch(
    state: WorkflowState,
) -> CalibratedPatchBatch | None:
    raw = state.workspace.get("calibrated_patch_batch")
    if raw is None:
        return None
    try:
        return CalibratedPatchBatch.model_validate(raw)
    except Exception as exc:
        raise ValueError("invalid workspace calibrated_patch_batch") from exc


def _calibrated_action_contract_error(
    action: PatchAction,
    *,
    state: WorkflowState,
    allowed_drug_names: set[str],
) -> str | None:
    error = _patch_action_contract_error(action, state)
    if error is not None:
        return error
    if not _patch_action_within_candidate_boundary(action, allowed_drug_names):
        return "action is outside the current candidate boundary"
    return None


def _verified_ddi_rate(
    *,
    state: WorkflowState,
    tool_registry: ToolRegistry,
    drug_names: list[str],
) -> float:
    if "ddi_conflict_checker" not in tool_registry.tool_names:
        raise ValueError(
            "calibrated medication patches require ddi_conflict_checker"
        )
    arguments = enrich_tool_arguments(
        "ddi_conflict_checker",
        {"drug_names": drug_names},
        patient_state=state.patient_state,
        workspace=state.workspace,
        merged_decision=state.merged_decision,
    )
    try:
        result = cast(
            ToolResult,
            tool_registry.run_tool("ddi_conflict_checker", arguments),
        )
    except Exception as exc:
        raise ValueError("calibrated patch DDI verification failed") from exc
    if not result.success:
        raise ValueError(
            f"calibrated patch DDI verification failed: {result.error or 'unknown error'}"
        )
    rate = result.content.get("ddi_rate")
    if not isinstance(rate, (int, float)) or isinstance(rate, bool):
        raise ValueError("ddi_conflict_checker did not return a numeric ddi_rate")
    return float(rate)


def _is_allowed_patch_drug(drug_name: str | None, allowed_drug_names: set[str]) -> bool:
    if not drug_name:
        return False
    return drug_name.casefold() in allowed_drug_names


def _record_skipped_patch_action(state: WorkflowState, action: PatchAction, reason: str) -> None:
    state.workspace.setdefault("patch_executor", {}).setdefault("skipped_actions", []).append(
        {
            "patch_action": action.model_dump(mode="json"),
            "reason": reason,
        }
    )



def _has_target_unit(state: WorkflowState, action: PatchAction) -> bool:
    return bool(action.target_unit_id) and any(
        decision.unit_id == action.target_unit_id for decision in state.unit_decisions
    )


def _patch_action_changes_unit_medications(
    state: WorkflowState,
    action: PatchAction,
) -> bool:
    for decision in _target_unit_decisions(state, action):
        recommended = list(decision.recommended_drugs)
        avoided = list(decision.avoided_drugs)
        if action.action_type == PatchActionType.REMOVE_DRUG:
            recommended = _remove_drug_name(recommended, action.drug_name)
            if action.mark_as_avoided:
                _append_drug_once(avoided, action.drug_name)
        elif action.action_type == PatchActionType.REPLACE_DRUG:
            recommended = _remove_drug_name(recommended, action.drug_name)
            if action.mark_as_avoided:
                _append_drug_once(avoided, action.drug_name)
            _append_drug_once(recommended, action.replacement_drug_name)
            avoided = _remove_drug_name(avoided, action.replacement_drug_name)
        elif action.action_type == PatchActionType.ADD_DRUG:
            _append_drug_once(recommended, action.drug_name)
            avoided = _remove_drug_name(avoided, action.drug_name)
        if recommended != decision.recommended_drugs or avoided != decision.avoided_drugs:
            return True
    return False


def _synchronize_unit_decisions(
    state: WorkflowState,
    action: PatchAction,
    source_evidence: list[EvidenceItem],
) -> None:
    targets = _target_unit_decisions(state, action)
    for decision in targets:
        if action.action_type == PatchActionType.REMOVE_DRUG:
            decision.recommended_drugs = _remove_drug_name(decision.recommended_drugs, action.drug_name)
            if action.mark_as_avoided:
                _append_drug_once(decision.avoided_drugs, action.drug_name)
        elif action.action_type == PatchActionType.REPLACE_DRUG:
            decision.recommended_drugs = _remove_drug_name(decision.recommended_drugs, action.drug_name)
            if action.mark_as_avoided:
                _append_drug_once(decision.avoided_drugs, action.drug_name)
            _append_drug_once(decision.recommended_drugs, action.replacement_drug_name)
            decision.avoided_drugs = _remove_drug_name(
                decision.avoided_drugs,
                action.replacement_drug_name,
            )
        elif action.action_type == PatchActionType.ADD_DRUG:
            _append_drug_once(decision.recommended_drugs, action.drug_name)
            decision.avoided_drugs = _remove_drug_name(decision.avoided_drugs, action.drug_name)
        _record_unit_patch_basis(decision, action, source_evidence)


def _target_unit_decisions(state: WorkflowState, action: PatchAction) -> list[UnitDecision]:
    return [
        decision
        for decision in state.unit_decisions
        if decision.unit_id == action.target_unit_id
    ]


def _record_unit_patch_basis(
    decision: UnitDecision,
    action: PatchAction,
    source_evidence: list[EvidenceItem],
) -> None:
    rationale_addendum = f"Patch action ({action.action_type.value}): {action.reason}"
    if rationale_addendum not in decision.unit_rationale:
        decision.unit_rationale = f"{decision.unit_rationale} {rationale_addendum}".strip()
    existing_evidence = {(item.source, item.summary) for item in decision.evidence}
    for item in source_evidence:
        key = (item.source, item.summary)
        if key not in existing_evidence:
            decision.evidence.append(item)
            existing_evidence.add(key)


def _source_evidence_for_action(
    action: PatchAction,
    critiques_by_id: dict[str, Any],
) -> list[EvidenceItem]:
    evidence: list[EvidenceItem] = []
    seen: set[tuple[str, str]] = set()
    for critique_id in action.source_critique_ids:
        critique = critiques_by_id.get(critique_id)
        if critique is None:
            continue
        for item in critique.evidence:
            key = (item.source, item.summary)
            if key not in seen:
                evidence.append(item)
                seen.add(key)
    return evidence


def _record_calibrated_batch_evidence(
    *,
    state: WorkflowState,
    batch: CalibratedPatchBatch,
    actions: list[PatchAction],
) -> None:
    summary = (
        f"Candidate-constrained correction from {batch.source_model}; held-out "
        f"validation Jaccard delta={batch.validation_jaccard_delta:.6f}, "
        f"DDI delta={batch.validation_ddi_delta:.6f}."
    )
    evidence = EvidenceItem(
        source="supervised_medication_reconciler",
        summary=summary,
    )
    target_unit_ids = {
        action.target_unit_id for action in actions if action.target_unit_id
    }
    for decision in state.unit_decisions:
        if decision.unit_id not in target_unit_ids:
            continue
        if not any(
            item.source == evidence.source and item.summary == evidence.summary
            for item in decision.evidence
        ):
            decision.evidence.append(evidence)


def _append_drug_once(drugs: list[str], drug_name: str | None) -> None:
    if drug_name and not _contains_drug_name(drugs, drug_name):
        drugs.append(drug_name)


def _remove_drug_name(drugs: list[str], drug_name: str | None) -> list[str]:
    if not drug_name:
        return list(drugs)
    return [drug for drug in drugs if drug.casefold() != drug_name.casefold()]


def _contains_drug_name(drugs: list[str], drug_name: str | None) -> bool:
    return bool(drug_name) and any(drug.casefold() == drug_name.casefold() for drug in drugs)


def _request_key(request: AgentToolRequest) -> str:
    return json.dumps(
        {
            "tool_name": request.tool_name,
            "arguments": request.arguments.to_tool_arguments(),
        },
        sort_keys=True,
        ensure_ascii=True,
        default=str,
    )


def _last_drug_from_message(message: str, candidates: list[str]) -> str | None:
    for candidate in reversed(candidates):
        if candidate in message:
            return candidate
    return candidates[-1] if candidates else None
