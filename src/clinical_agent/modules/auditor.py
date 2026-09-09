from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any, cast

from clinical_agent.config.settings import get_settings
from clinical_agent.llm.client import LLMClient
from clinical_agent.llm.prompt_catalog import load_prompt
from clinical_agent.modules.general_heuristics import module_heuristics_from_workspace
from clinical_agent.modules.memory_prompt import project_experiential_rule, project_memory_bundle
from clinical_agent.schemas.audit import (
    AuditCritique,
    AuditLevelResult,
    AuditResult,
    CritiqueEvidenceStrength,
    CritiqueInteractionScope,
    CritiqueSeverity,
    CritiqueSetChangeEligibility,
    CritiqueTemporalScope,
    PatchActionType,
)
from clinical_agent.schemas.decision import MergedDecision, UnitDecision
from clinical_agent.schemas.evidence import EvidenceItem
from clinical_agent.modules.prompt_context import (
    ENCOUNTER_MEDICATION_TARGET_POLICY,
    build_patient_prompt_context,
)
from clinical_agent.schemas.memory import MemoryBundle
from clinical_agent.schemas.patient import PatientState
from clinical_agent.schemas.planning import PlanOutput, ProblemUnitRole
from clinical_agent.schemas.tools import AgentToolRequest, AgentToolUsePlan, ToolResult
from clinical_agent.tools.argument_enrichment import enrich_tool_arguments
from clinical_agent.tools.mock_tools import default_mock_tool_registry
from clinical_agent.tools.registry import ToolRegistry


AUDIT_GATE_NAMES = (
    "hard_safety_gate",
    "clinical_adequacy_gate",
    "evidence_coherence_gate",
)
AUDIT_GATE_POLICY_VERSION = 5


class Auditor:
    """Backbone-driven three-gate auditor for merged medication decisions."""

    def audit(
        self,
        *,
        patient_state: PatientState,
        plan_output: PlanOutput,
        unit_decisions: list[UnitDecision],
        merged_decision: MergedDecision,
        memory_bundles_by_unit: dict[str, MemoryBundle] | None = None,
        workspace: dict[str, Any] | None = None,
        tool_registry: ToolRegistry | None = None,
        parallel_gates: bool = True,
    ) -> AuditResult:
        workspace = workspace if workspace is not None else {}
        tool_registry = tool_registry or default_mock_tool_registry()
        memory_bundles_by_unit = memory_bundles_by_unit or {}
        gate_names = list(AUDIT_GATE_NAMES)
        auditor_workspace = workspace.setdefault("auditor", {})
        for gate_name in gate_names:
            auditor_workspace.setdefault(gate_name, {})
        gate_kwargs = {
            "patient_state": patient_state,
            "plan_output": plan_output,
            "unit_decisions": unit_decisions,
            "merged_decision": merged_decision,
            "memory_bundles_by_unit": memory_bundles_by_unit,
            "workspace": workspace,
            "tool_registry": tool_registry,
        }

        if parallel_gates:
            with ThreadPoolExecutor(max_workers=len(gate_names)) as executor:
                futures = {
                    gate_name: executor.submit(
                        self._run_gate,
                        gate_name=gate_name,
                        **gate_kwargs,
                    )
                    for gate_name in gate_names
                }
            level_results = [futures[gate_name].result() for gate_name in gate_names]
        else:
            level_results = [
                self._run_gate(gate_name=gate_name, **gate_kwargs)
                for gate_name in gate_names
            ]
        critiques = [critique for result in level_results for critique in result.critiques]

        return AuditResult(
            passed=not critiques,
            critiques=critiques,
            audit_level_results=level_results,
        )

    def audit_gate(
        self,
        *,
        gate_name: str,
        patient_state: PatientState,
        plan_output: PlanOutput,
        unit_decisions: list[UnitDecision],
        merged_decision: MergedDecision,
        memory_bundles_by_unit: dict[str, MemoryBundle] | None = None,
        workspace: dict[str, Any] | None = None,
        tool_registry: ToolRegistry | None = None,
    ) -> AuditLevelResult:
        if gate_name not in AUDIT_GATE_NAMES:
            raise ValueError(f"Unknown audit gate: {gate_name}")
        resolved_workspace = workspace if workspace is not None else {}
        resolved_memory = memory_bundles_by_unit or {}
        resolved_workspace.setdefault("auditor", {}).setdefault(gate_name, {})
        return self._run_gate(
            gate_name=gate_name,
            patient_state=patient_state,
            plan_output=plan_output,
            unit_decisions=unit_decisions,
            merged_decision=merged_decision,
            memory_bundles_by_unit=resolved_memory,
            workspace=resolved_workspace,
            tool_registry=tool_registry or default_mock_tool_registry(),
        )

    def _run_gate(
        self,
        *,
        gate_name: str,
        patient_state: PatientState,
        plan_output: PlanOutput,
        unit_decisions: list[UnitDecision],
        merged_decision: MergedDecision,
        memory_bundles_by_unit: dict[str, MemoryBundle],
        workspace: dict[str, Any],
        tool_registry: ToolRegistry,
    ) -> AuditLevelResult:
        gate_workspace = workspace.setdefault("auditor", {}).setdefault(gate_name, {})
        tool_results: list[ToolResult] = []

        if gate_name == "hard_safety_gate" and "ddi_conflict_checker" in tool_registry.tool_names:
            ddi_result = _run_auditor_tool(
                tool_registry,
                "ddi_conflict_checker",
                {"drug_names": merged_decision.final_candidate_drugs},
                patient_state=patient_state,
                workspace=workspace,
            )
            tool_results.append(ddi_result)
            gate_workspace["mandatory_ddi_result"] = ddi_result.model_dump(mode="json")

        tool_results.extend(
            self._run_gate_optional_tools(
                gate_name=gate_name,
                patient_state=patient_state,
                plan_output=plan_output,
                unit_decisions=unit_decisions,
                merged_decision=merged_decision,
                memory_bundles_by_unit=memory_bundles_by_unit,
                existing_tool_results=tool_results,
                workspace=workspace,
                tool_registry=tool_registry,
            )
        )

        result = self._generate_gate_result(
            gate_name=gate_name,
            patient_state=patient_state,
            plan_output=plan_output,
            unit_decisions=unit_decisions,
            merged_decision=merged_decision,
            memory_bundles_by_unit=memory_bundles_by_unit,
            tool_results=tool_results,
            workspace=workspace,
        )
        gate_workspace["result"] = result.model_dump(mode="json")
        return result

    def _run_gate_optional_tools(
        self,
        *,
        gate_name: str,
        patient_state: PatientState,
        plan_output: PlanOutput,
        unit_decisions: list[UnitDecision],
        merged_decision: MergedDecision,
        memory_bundles_by_unit: dict[str, MemoryBundle],
        existing_tool_results: list[ToolResult],
        workspace: dict[str, Any],
        tool_registry: ToolRegistry,
    ) -> list[ToolResult]:
        settings = get_settings()
        if settings.use_mock_llm or not settings.enable_agent_tool_llm:
            return []
        allowed_tools = [
            name
            for name in tool_registry.tool_names
            if name in _gate_allowed_tools(gate_name)
        ]
        if not allowed_tools:
            return []
        gate_workspace = workspace.setdefault("auditor", {}).setdefault(gate_name, {})
        results: list[ToolResult] = []
        seen_requests: set[str] = set()
        max_rounds = max(1, settings.auditor_max_tool_rounds)
        max_initial_requests = max(1, settings.auditor_max_initial_tool_requests)
        max_followup_requests = max(
            1,
            settings.auditor_max_followup_tool_requests_per_round,
        )

        for round_index in range(1, max_rounds + 1):
            max_requests_this_round = (
                max_initial_requests if round_index == 1 else max_followup_requests
            )
            prompt = {
                "agent": "auditor",
                "task": (
                    f"Plan bounded supplemental tool use for {gate_name}. "
                    f"{_auditor_tool_round_instruction(round_index, max_rounds, max_requests_this_round)} "
                    "Use only available_tools. Request a tool only if its result can change "
                    "this gate's critique severity, issue type, or whether a critique is needed. "
                    "Set enough_to_decide=true when no decision-impactful follow-up tool is needed."
                ),
                "gate_role": _gate_role(gate_name),
                "available_tools": tool_registry.tool_metadata(allowed_tools),
                "context": _audit_tool_context(
                    patient_state=patient_state,
                    plan_output=plan_output,
                    unit_decisions=unit_decisions,
                    merged_decision=merged_decision,
                    memory_bundles_by_unit=memory_bundles_by_unit,
                    gate_name=gate_name,
                    mandatory_tool_results=existing_tool_results,
                    optional_tool_results=results,
                    workspace=workspace,
                ),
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
            gate_workspace.setdefault("tool_plans", []).append(
                tool_plan_record.model_dump(mode="json")
            )

            if not requests:
                break
            executed_any = False
            for request in requests:
                request_key = _request_key(request)
                if request_key in seen_requests:
                    continue
                seen_requests.add(request_key)
                try:
                    result = _run_auditor_tool(
                        tool_registry,
                        request.tool_name,
                        request.arguments.to_tool_arguments(),
                        patient_state=patient_state,
                        workspace=workspace,
                    )
                    results.append(result)
                    gate_workspace.setdefault("optional_tool_results", []).append(
                        {
                            "round_index": round_index,
                            "request": request.model_dump(mode="json"),
                            "result": result.model_dump(mode="json"),
                        }
                    )
                    executed_any = True
                except Exception as exc:
                    gate_workspace.setdefault("optional_tool_results", []).append(
                        {
                            "round_index": round_index,
                            "request": request.model_dump(mode="json"),
                            "error": str(exc),
                        }
                    )
            if not executed_any or parsed.enough_to_decide:
                break
        return results

    def _generate_gate_result(
        self,
        *,
        gate_name: str,
        patient_state: PatientState,
        plan_output: PlanOutput,
        unit_decisions: list[UnitDecision],
        merged_decision: MergedDecision,
        memory_bundles_by_unit: dict[str, MemoryBundle],
        tool_results: list[ToolResult],
        workspace: dict[str, Any],
    ) -> AuditLevelResult:
        ddi_tool_results = [
            result
            for result in tool_results
            if result.tool_name == "ddi_conflict_checker"
        ]
        optional_tool_results = [
            result
            for result in tool_results
            if result.tool_name != "ddi_conflict_checker"
        ]
        prompt = {
            "agent": "auditor",
            "task": _gate_task(gate_name),
            "gate_role": _gate_role(gate_name),
            "context": _audit_tool_context(
                patient_state=patient_state,
                plan_output=plan_output,
                unit_decisions=unit_decisions,
                merged_decision=merged_decision,
                memory_bundles_by_unit=memory_bundles_by_unit,
                gate_name=gate_name,
                mandatory_tool_results=ddi_tool_results,
                optional_tool_results=optional_tool_results,
                workspace=workspace,
            ),
            "output_policy": (
                "Return only an AuditLevelResult JSON object. Critiques should be "
                "specific and source-grounded. If a critique could require downstream "
                "changes, fill suggested_action_type and suggested_resolution as "
                "non-binding guidance; do not create final patch actions. When a calibrated "
                "patch batch is supplied, audit that exact batch and do not independently "
                "invent a different medication-set correction. Every critique must also classify "
                "temporal_scope, interaction_scope, set_change_eligibility, and evidence_strength. "
                "When overlap or encounter-wide applicability is not established, use "
                "timing_uncertain or sequential_possible and set_change_eligibility=defer or monitor_only. "
                "Always explicitly return reviewed_calibrated_batch_id, calibrated_batch_verdict, "
                "and calibrated_batch_reason. If calibrated_patch_batch is supplied, review that exact "
                "atomic batch and return approve unless strong or explicit patient-specific evidence "
                "supports a high/critical veto critique; otherwise use not_applicable with a null ID."
            ),
        }
        mock_factory = (
            lambda system_prompt, user_prompt, schema: _fallback_gate_result(
                gate_name=gate_name,
                plan_output=plan_output,
                unit_decisions=unit_decisions,
                merged_decision=merged_decision,
                tool_results=tool_results,
                calibrated_batch_id=_calibrated_batch_id(workspace),
            )
        )
        client = LLMClient(structured_mock_factory=mock_factory)
        effective_prompt = prompt
        for semantic_attempt in range(2):
            raw_result = client.generate_structured(
                load_prompt("pipeline/auditor.md"),
                json.dumps(effective_prompt, ensure_ascii=True, default=str),
                AuditLevelResult,
            )
            result = cast(AuditLevelResult, raw_result).model_copy(
                update={
                    "audit_level": gate_name,
                    "passed": not raw_result.critiques,
                    "critiques": _normalize_critiques(
                        gate_name,
                        raw_result.critiques,
                        plan_output=plan_output,
                    ),
                }
            )
            try:
                validate_audit_gate_result(
                    result,
                    gate_name=gate_name,
                    plan_output=plan_output,
                    require_structured_set_change_gate=True,
                    calibrated_batch_id=_calibrated_batch_id(workspace),
                    require_calibrated_batch_review=True,
                )
                return result
            except ValueError as exc:
                if semantic_attempt >= 1:
                    raise
                effective_prompt = {
                    **prompt,
                    "semantic_repair": {
                        "error": str(exc),
                        "previous_result": raw_result.model_dump(mode="json"),
                        "instruction": (
                            "Use only supplied problem-unit IDs for target_unit_id. "
                            "Use null only for a genuinely hospitalization-wide critique. "
                            "For every critique, explicitly return temporal_scope, interaction_scope, "
                            "set_change_eligibility, and evidence_strength; do not rely on schema defaults."
                            " When calibrated_patch_batch is supplied, explicitly return its exact batch ID, "
                            "an approve or veto verdict, and a concise reason. Veto only with a high/critical "
                            "critique supported by strong or explicit patient-specific evidence."
                        ),
                    },
                }
        raise AssertionError("unreachable audit semantic-validation loop")


def validate_audit_gate_result(
    result: AuditLevelResult,
    *,
    gate_name: str,
    plan_output: PlanOutput,
    require_structured_set_change_gate: bool = False,
    calibrated_batch_id: str | None = None,
    require_calibrated_batch_review: bool = False,
) -> None:
    if result.audit_level != gate_name:
        raise ValueError(
            f"audit_level must be {gate_name!r}, got {result.audit_level!r}"
        )
    if result.passed != (not result.critiques):
        raise ValueError("passed must be true exactly when critiques is empty")
    unit_ids = {unit.unit_id for unit in plan_output.problem_units}
    unknown = sorted(
        {
            critique.target_unit_id
            for critique in result.critiques
            if critique.target_unit_id is not None
            and critique.target_unit_id not in unit_ids
        }
    )
    if unknown:
        raise ValueError(f"critiques contain unknown target_unit_id values: {unknown}")
    if require_structured_set_change_gate:
        required_fields = {
            "temporal_scope",
            "interaction_scope",
            "set_change_eligibility",
            "evidence_strength",
        }
        incomplete = [
            critique.critique_id
            for critique in result.critiques
            if not required_fields <= critique.model_fields_set
        ]
        if incomplete:
            raise ValueError(
                "live audit critiques must explicitly classify temporal scope, interaction "
                f"scope, set-change eligibility, and evidence strength: {incomplete}"
            )
    if require_calibrated_batch_review:
        review_fields = {
            "reviewed_calibrated_batch_id",
            "calibrated_batch_verdict",
            "calibrated_batch_reason",
        }
        if not review_fields <= result.model_fields_set:
            raise ValueError(
                "live audit gate must explicitly return calibrated-batch review fields"
            )
        if calibrated_batch_id is None:
            if result.reviewed_calibrated_batch_id is not None:
                raise ValueError("audit gate reviewed a batch that was not supplied")
            if result.calibrated_batch_verdict != "not_applicable":
                raise ValueError("audit gate batch verdict must be not_applicable")
        else:
            if result.reviewed_calibrated_batch_id != calibrated_batch_id:
                raise ValueError("audit gate reviewed_calibrated_batch_id is incorrect")
            if result.calibrated_batch_verdict not in {"approve", "veto"}:
                raise ValueError("supplied calibrated batch requires approve or veto")
            if not result.calibrated_batch_reason.strip():
                raise ValueError("calibrated batch verdict requires a reason")
            if result.calibrated_batch_verdict == "veto" and not any(
                critique.severity in {CritiqueSeverity.HIGH, CritiqueSeverity.CRITICAL}
                and critique.evidence_strength
                in {CritiqueEvidenceStrength.STRONG, CritiqueEvidenceStrength.EXPLICIT}
                and critique.evidence
                for critique in result.critiques
            ):
                raise ValueError(
                    "calibrated batch veto requires a high/critical critique with "
                    "strong or explicit patient-specific evidence"
                )


def validate_audit_result(
    result: AuditResult,
    *,
    plan_output: PlanOutput,
    require_all_gates: bool = False,
) -> None:
    """Validate the same complete-audit contract for live and persisted results."""

    levels = result.audit_level_results
    if not levels:
        if require_all_gates:
            raise ValueError("audit result is missing per-gate results")
        if result.passed != (not result.critiques):
            raise ValueError("audit passed must be true exactly when critiques is empty")
        unit_ids = {unit.unit_id for unit in plan_output.problem_units}
        unknown = sorted(
            {
                critique.target_unit_id
                for critique in result.critiques
                if critique.target_unit_id is not None
                and critique.target_unit_id not in unit_ids
            }
        )
        if unknown:
            raise ValueError(
                f"critiques contain unknown target_unit_id values: {unknown}"
            )
        critique_ids = [critique.critique_id for critique in result.critiques]
        if len(critique_ids) != len(set(critique_ids)):
            raise ValueError("audit critique_id values must be unique")
        return
    level_names = [level.audit_level for level in levels]
    if level_names != list(AUDIT_GATE_NAMES):
        raise ValueError(
            "audit_level_results must contain every audit gate exactly once and "
            f"in execution order: expected={list(AUDIT_GATE_NAMES)}, actual={level_names}"
        )
    for level in levels:
        validate_audit_gate_result(
            level,
            gate_name=level.audit_level,
            plan_output=plan_output,
        )

    flattened = [
        critique
        for level in levels
        for critique in level.critiques
    ]
    if result.critiques != flattened:
        raise ValueError("audit critiques do not exactly match audit_level_results")
    if result.passed != (not flattened):
        raise ValueError("audit passed must be true exactly when critiques is empty")
    critique_ids = [critique.critique_id for critique in flattened]
    if len(critique_ids) != len(set(critique_ids)):
        raise ValueError("audit critique_id values must be unique")


def audit_gate_input_signature(
    *,
    gate_name: str,
    patient_state: PatientState,
    plan_output: PlanOutput,
    unit_decisions: list[UnitDecision],
    merged_decision: MergedDecision,
    memory_bundles_by_unit: dict[str, MemoryBundle],
    workspace: dict[str, Any],
) -> str:
    payload = {
        "policy_version": AUDIT_GATE_POLICY_VERSION,
        "gate_name": gate_name,
        "patient_state": patient_state.model_dump(
            mode="json",
            exclude={"current_medications"},
        ),
        "plan_output": plan_output.model_dump(mode="json"),
        "unit_decisions": [item.model_dump(mode="json") for item in unit_decisions],
        "merged_decision": merged_decision.model_dump(mode="json"),
        "memory_bundles_by_unit": {
            key: value.model_dump(mode="json")
            for key, value in sorted(memory_bundles_by_unit.items())
        },
        "general_heuristics": module_heuristics_from_workspace(
            workspace,
            "auditor",
            gate_name,
        ),
        "calibrated_patch_batch": workspace.get("calibrated_patch_batch"),
    }
    serialized = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _auditor_tool_round_instruction(
    round_index: int,
    max_rounds: int,
    max_requests_this_round: int,
) -> str:
    if round_index == 1:
        return (
            f"This is round 1 of {max_rounds}. You may request up to "
            f"{max_requests_this_round} complementary tools as an initial batch if "
            "each has distinct audit impact."
        )
    return (
        f"This is follow-up round {round_index} of {max_rounds}. After reviewing "
        f"known_tool_results in context, request up to {max_requests_this_round} focused "
        "tool(s) only for newly unresolved audit questions."
    )


def _gate_role(gate_name: str) -> dict[str, str]:
    if gate_name == "hard_safety_gate":
        return {
            "role": "Medication safety auditor.",
            "checks": (
                "Treat the DDI checker as a reference-level interaction alert, not proof that the patient "
                "received both drugs concurrently. Interpret it with allergy, lab, note, medication timing, "
                "and medication history context. Determine whether the drugs plausibly overlap in time and "
                "whether an interaction, contraindication, or monitoring problem is clinically meaningful."
            ),
            "later_output": (
                "After tool use, critique only a current recommended medication, a direct "
                "interaction, or a safety concern that can change present medication eligibility. "
                "Do not create a Patch critique merely to improve discussion of an unselected "
                "background medication. Each critique should state the safety issue, clinical "
                "importance, suggested_action_type, suggested_resolution, temporal_scope, "
                "interaction_scope, set_change_eligibility, and evidence_strength. A DDI checker "
                "alert without patient-specific evidence of meaningful overlap is timing_uncertain "
                "and defer or monitor_only. The Patch Executor "
                "makes the final medication change. Because the prediction target covers the whole hospitalization, "
                "do not suggest remove_drug or replace_drug solely because an appropriate acute or transitional "
                "drug was later superseded. Without evidence of clinically meaningful overlap, prefer a timing, "
                "monitoring, or residual-risk critique over deleting the earlier exposure from the set."
            ),
        }
    if gate_name == "clinical_adequacy_gate":
        return {
            "role": "Treatment coverage auditor.",
            "checks": (
                "Check whether primary and coupled treatment goals are covered, whether "
                "key problems are omitted, whether the merged list is excessive, and "
                "whether it breaks from medication history without explanation."
            ),
            "later_output": (
                "After tool use, critique only a primary or coupled treatment goal whose coverage, "
                "excess treatment, or history discontinuity could change the hospitalization medication set. "
                "Do not treat an eligible historical drug as unsupported solely because the current note does "
                "not repeat it, and do not promote a background condition with no recommended medication into "
                "a Patch critique. Include non-binding "
                "suggested_action_type and suggested_resolution when useful."
            ),
        }
    return {
        "role": "Evidence coherence auditor.",
        "checks": (
            "Check whether each recommendation is supported by unit evidence, memory, "
            "history, tools, or cases; whether unit conclusions conflict; and whether "
            "rationales and citations match the conclusions."
        ),
        "later_output": (
            "After tool use, critique only evidence that supports or contradicts the hospitalization "
            "medication set, a direct hospitalization-level avoidance decision, or a merged-plan conflict. "
            "Do not infer non-use from absence in the current note, and do not create a Patch critique for "
            "wording around an unselected background "
            "medication. Include non-binding suggested_action_type and suggested_resolution when useful."
        ),
    }


def _gate_allowed_tools(gate_name: str) -> set[str]:
    if gate_name == "hard_safety_gate":
        return {"medical_entity_resolver", "biomedical_knowledge_retriever"}
    if gate_name == "clinical_adequacy_gate":
        return {
            "medical_entity_resolver",
            "similar_case_retriever",
            "biomedical_knowledge_retriever",
        }
    return {"medical_entity_resolver", "biomedical_knowledge_retriever"}


def _gate_task(gate_name: str) -> str:
    if gate_name == "hard_safety_gate":
        return (
            "Interpret DDI checker results and patient context, including whether the drugs overlap "
            "in time. Decide whether any "
            "interaction, allergy, lab, or medication safety issue warrants a structured "
            "critique. Do not mark every listed interaction as severe automatically; explain "
            "clinical importance and management concern. When there is a critique, include "
            "a concise management direction for the downstream Patch Executor."
        )
    if gate_name == "clinical_adequacy_gate":
        return (
            "Assess whether the merged medication set adequately covers the primary "
            "treatment goals, avoids major omissions, avoids obvious over-treatment, and "
            "does not create an unreasonable break from medication history. Judge the complete encounter-level "
            "set rather than only the current time point; a temporary hold or uncertain timing is not by itself "
            "a reason to delete a medication used elsewhere in the admission. When there is a critique, include "
            "the likely correction direction for the downstream Patch Executor."
        )
    return (
        "Assess whether each recommendation is supported by memory, tools, cases, or "
        "patient context; whether local unit conclusions conflict; whether cited evidence "
        "matches conclusions; and whether the current rationale is logically self-consistent. Treat "
        "original_subplan_rationale as pre-reconciliation provenance, not as a current conclusion; when "
        "reconciliation_rationale is present, it supersedes conflicting original inclusion or exclusion language. "
        "Preserve valid historical "
        "or sequential encounter exposure even when current administration is uncertain. When there is a critique, "
        "include the likely correction direction for the downstream "
        "Patch Executor."
    )


def _audit_tool_context(
    *,
    patient_state: PatientState,
    plan_output: PlanOutput,
    unit_decisions: list[UnitDecision],
    merged_decision: MergedDecision,
    memory_bundles_by_unit: dict[str, MemoryBundle],
    gate_name: str,
    mandatory_tool_results: list[ToolResult],
    optional_tool_results: list[ToolResult],
    workspace: dict[str, Any] | None = None,
) -> dict[str, Any]:
    context: dict[str, Any] = {
        "prediction_target": ENCOUNTER_MEDICATION_TARGET_POLICY,
        "patient_context": build_patient_prompt_context(patient_state),
        "merged_decision": {
            "final_candidate_drugs": merged_decision.final_candidate_drugs,
            "avoided_drugs": merged_decision.avoided_drugs,
            "conflicts": [
                conflict.model_dump(mode="json")
                for conflict in merged_decision.conflicts
            ],
        },
        "problem_units_and_decisions": _problem_unit_decision_summary(
            plan_output=plan_output,
            unit_decisions=unit_decisions,
        ),
    }
    calibrated_batch = (workspace or {}).get("calibrated_patch_batch")
    if isinstance(calibrated_batch, dict):
        context["calibrated_patch_batch"] = {
            key: calibrated_batch.get(key)
            for key in (
                "contract_version",
                "batch_id",
                "source_model",
                "baseline_signature",
                "proposed_medications",
                "patch_actions",
                "validation_case_count",
                "validation_jaccard_delta",
                "validation_ddi_delta",
                "case_ddi_policy",
                "candidate_constrained",
                "test_labels_used",
            )
        }
    general_heuristics = module_heuristics_from_workspace(
        workspace or {}, "auditor", gate_name
    )
    if general_heuristics:
        context["general_heuristics"] = general_heuristics
    if gate_name == "hard_safety_gate":
        ddi_result = next(
            (
                result
                for result in mandatory_tool_results
                if result.tool_name == "ddi_conflict_checker"
            ),
            None,
        )
        if ddi_result is not None:
            context["ddi_checker_result"] = _compact_tool_result(ddi_result)

    if optional_tool_results:
        context["known_tool_results"] = [
            _compact_tool_result(result)
            for result in optional_tool_results
        ]

    memory_context = _memory_context_for_gate(
        gate_name=gate_name,
        unit_decisions=unit_decisions,
        final_drugs=merged_decision.final_candidate_drugs,
        memory_bundles_by_unit=memory_bundles_by_unit,
    )
    if memory_context:
        context["memory_context"] = memory_context
    return context


def _problem_unit_decision_summary(
    *,
    plan_output: PlanOutput,
    unit_decisions: list[UnitDecision],
) -> list[dict[str, Any]]:
    decision_by_id = {decision.unit_id: decision for decision in unit_decisions}
    summaries: list[dict[str, Any]] = []
    for unit in plan_output.problem_units:
        decision = decision_by_id.get(unit.unit_id)
        summary: dict[str, Any] = {
            "unit_id": unit.unit_id,
            "role": unit.role.value,
            "anchor_diagnosis": unit.anchor_diagnosis,
            "related_diagnoses": unit.related_diagnoses,
            "related_procedures": unit.related_procedures,
            "relevant_labs": unit.relevant_labs,
            "relevant_notes": unit.relevant_notes,
            "historical_context": unit.historical_context,
        }
        if decision is None:
            summary["decision"] = None
        else:
            summary["decision"] = {
                "recommended_drugs": decision.recommended_drugs,
                "avoided_drugs": decision.avoided_drugs,
                "certainty_level": decision.certainty_level,
                "uncertainty_reasons": decision.uncertainty_reasons,
                "evidence": [item.model_dump(mode="json") for item in decision.evidence],
                "current_unit_rationale": decision.unit_rationale,
                "original_subplan_rationale": (
                    decision.original_subplan_rationale
                    or decision.unit_rationale
                ),
                "reconciliation_rationale": decision.reconciliation_rationale,
            }
        summaries.append(summary)
    return summaries


def _compact_tool_result(result: ToolResult) -> dict[str, Any]:
    if result.tool_name == "ddi_conflict_checker":
        content = result.content
        return {
            "tool_name": result.tool_name,
            "success": result.success,
            "content": {
                "drug_count": content.get("drug_count"),
                "checked_pair_count": content.get("checked_pair_count"),
                "interaction_pair_count": content.get("interaction_pair_count"),
                "ddi_rate": content.get("ddi_rate"),
                "interaction_pairs": content.get(
                    "interaction_pairs",
                    content.get("severe_conflicts", []),
                ),
                "has_severe_conflict": content.get("has_severe_conflict"),
                "interpretation_note": content.get("interpretation_note"),
            },
            "warnings": result.warnings,
            "error": result.error,
        }
    return {
        "tool_name": result.tool_name,
        "success": result.success,
        "content": result.content,
        "warnings": result.warnings,
        "error": result.error,
    }


def _memory_context_for_gate(
    *,
    gate_name: str,
    unit_decisions: list[UnitDecision],
    final_drugs: list[str],
    memory_bundles_by_unit: dict[str, MemoryBundle],
) -> dict[str, Any]:
    if gate_name == "clinical_adequacy_gate":
        return {}
    final_drug_set = {drug.casefold() for drug in final_drugs}

    if gate_name == "hard_safety_gate":
        relevant_rules: list[dict[str, Any]] = []
        for unit_id, bundle in memory_bundles_by_unit.items():
            if bundle.entity_memories:
                sources = [
                    (
                        memory.entity_name,
                        "general_memory",
                        memory.general_experiential_rules,
                    )
                    for memory in bundle.entity_memories
                ] + [
                    (
                        memory.entity_name,
                        "joint_memory",
                        memory.joint_experiential_rules,
                    )
                    for memory in bundle.entity_memories
                    if memory.role_in_unit == "anchor_diagnosis"
                ]
            else:
                sources = [("legacy_unit_memory", "general_memory", bundle.experiential_rules)]
            for entity_name, memory_type, rules in sources:
                for rule in rules:
                    if final_drug_set and not (
                        {
                            drug.casefold()
                            for drug in [*rule.source_regimen, *rule.target_regimen]
                        }
                        & final_drug_set
                    ):
                        continue
                    relevant_rules.append(
                        {
                            "unit_id": unit_id,
                            "entity_name": entity_name,
                            "memory_type": memory_type,
                            **project_experiential_rule(rule),
                        }
                    )
        return {"experiential_safety_rules": relevant_rules} if relevant_rules else {}

    decision_by_id = {decision.unit_id: decision for decision in unit_decisions}
    units = [
        {
            "unit_id": unit_id,
            "recommended_drugs": (
                decision_by_id[unit_id].recommended_drugs
                if unit_id in decision_by_id
                else []
            ),
            "memory_by_entity": project_memory_bundle(bundle),
        }
        for unit_id, bundle in memory_bundles_by_unit.items()
    ]
    return {"unit_memory": units} if units else {}


def _run_auditor_tool(
    tool_registry: ToolRegistry,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    patient_state: PatientState,
    workspace: dict[str, Any],
) -> ToolResult:
    enriched_arguments = enrich_tool_arguments(
        tool_name,
        arguments,
        patient_state=patient_state,
        workspace=workspace,
    )
    try:
        return cast(ToolResult, tool_registry.run_tool(tool_name, enriched_arguments))
    except Exception as exc:
        return ToolResult(
            tool_name=tool_name,
            success=False,
            content={},
            references=[],
            warnings=[],
            error=str(exc),
        )


def _fallback_gate_result(
    *,
    gate_name: str,
    plan_output: PlanOutput,
    unit_decisions: list[UnitDecision],
    merged_decision: MergedDecision,
    tool_results: list[ToolResult],
    calibrated_batch_id: str | None = None,
) -> AuditLevelResult:
    if gate_name == "hard_safety_gate":
        critiques = _fallback_hard_safety_critiques(merged_decision, unit_decisions, tool_results)
    elif gate_name == "clinical_adequacy_gate":
        critiques = _fallback_clinical_adequacy_critiques(plan_output, unit_decisions)
    else:
        critiques = _fallback_evidence_coherence_critiques(unit_decisions, merged_decision)
    return AuditLevelResult(
        audit_level=gate_name,
        passed=not critiques,
        critiques=critiques,
        reviewed_calibrated_batch_id=calibrated_batch_id,
        calibrated_batch_verdict=(
            "approve" if calibrated_batch_id is not None else "not_applicable"
        ),
        calibrated_batch_reason=(
            "No explicit patient-specific evidence vetoed the calibrated action batch."
            if calibrated_batch_id is not None
            else "No calibrated action batch was supplied."
        ),
    )


def _calibrated_batch_id(workspace: dict[str, Any] | None) -> str | None:
    raw = (workspace or {}).get("calibrated_patch_batch")
    if not isinstance(raw, dict):
        return None
    value = raw.get("batch_id")
    return str(value) if isinstance(value, str) and value.strip() else None


def _fallback_hard_safety_critiques(
    merged_decision: MergedDecision,
    unit_decisions: list[UnitDecision],
    tool_results: list[ToolResult],
) -> list[AuditCritique]:
    critiques: list[AuditCritique] = []
    ddi_result = next(
        (result for result in tool_results if result.tool_name == "ddi_conflict_checker"),
        None,
    )
    if ddi_result is None:
        return critiques
    conflicts = ddi_result.content.get("interaction_pairs")
    if conflicts is None:
        conflicts = ddi_result.content.get("severe_conflicts", [])

    for index, conflict in enumerate(conflicts, start=1):
        drug_a = _resolve_drug_name(
            merged_decision.final_candidate_drugs,
            conflict.get("input_drug_1") or conflict.get("drug_a", ""),
        )
        drug_b = _resolve_drug_name(
            merged_decision.final_candidate_drugs,
            conflict.get("input_drug_2") or conflict.get("drug_b", ""),
        )
        management = conflict.get("management") or conflict.get("ddinter_interaction") or ""
        target_unit_id = _unit_id_for_drug_pair(unit_decisions, drug_a, drug_b)
        critiques.append(
            AuditCritique(
                critique_id=f"hard-safety-ddi-{index}",
                target_unit_id=target_unit_id,
                severity=CritiqueSeverity.HIGH,
                issue_type="ddi_conflict",
                message=(
                    f"DDInter/DrugBank interaction found between {drug_a} and {drug_b}. "
                    f"Management note: {str(management)[:500]}"
                ),
                suggested_action_type=PatchActionType.REMOVE_DRUG,
                suggested_resolution="Review timing and clinical context; monitor or defer unless meaningful overlap and a set-level change are explicitly established.",
                temporal_scope=CritiqueTemporalScope.TIMING_UNCERTAIN,
                interaction_scope=(
                    CritiqueInteractionScope.WITHIN_UNIT
                    if target_unit_id is not None
                    else CritiqueInteractionScope.GLOBAL_UNCERTAIN
                ),
                set_change_eligibility=CritiqueSetChangeEligibility.DEFER,
                evidence_strength=CritiqueEvidenceStrength.WEAK,
                evidence=[EvidenceItem(source="ddi_conflict_checker", summary=f"Interaction checker reported the {drug_a}/{drug_b} pair and its management note.")],
            )
        )
    return critiques


def _unit_id_for_drug_pair(
    unit_decisions: list[UnitDecision],
    drug_a: str,
    drug_b: str,
) -> str | None:
    target_drugs = {drug_a.casefold(), drug_b.casefold()}
    for decision in unit_decisions:
        recommended = {drug.casefold() for drug in decision.recommended_drugs}
        if target_drugs <= recommended:
            return decision.unit_id
    return None


def _fallback_clinical_adequacy_critiques(
    plan_output: PlanOutput,
    unit_decisions: list[UnitDecision],
) -> list[AuditCritique]:
    critiques: list[AuditCritique] = []
    unit_decision_by_id = {decision.unit_id: decision for decision in unit_decisions}
    for unit in plan_output.problem_units:
        decision = unit_decision_by_id.get(unit.unit_id)
        if unit.role == ProblemUnitRole.PRIMARY and not (decision and decision.recommended_drugs):
            critiques.append(
                AuditCritique(
                    critique_id=f"adequacy-primary-uncovered-{unit.unit_id}",
                    target_unit_id=unit.unit_id,
                    severity=CritiqueSeverity.HIGH,
                    issue_type="primary_unit_uncovered",
                    message=f"Primary problem unit {unit.unit_id} has no recommended drug coverage.",
                    suggested_action_type=None,
                    suggested_resolution="Primary treatment goal lacks medication coverage; defer if no candidate-bound medication patch is available.",
                    temporal_scope=CritiqueTemporalScope.NOT_APPLICABLE,
                    interaction_scope=CritiqueInteractionScope.NOT_APPLICABLE,
                    set_change_eligibility=CritiqueSetChangeEligibility.DEFER,
                    evidence_strength=CritiqueEvidenceStrength.MODERATE,
                    evidence=[EvidenceItem(source="plan", summary=f"Primary unit {unit.unit_id} has no recommended drug coverage.")],
                )
            )
    return critiques


def _fallback_evidence_coherence_critiques(
    unit_decisions: list[UnitDecision],
    merged_decision: MergedDecision,
) -> list[AuditCritique]:
    critiques: list[AuditCritique] = []
    recommending_decisions = [decision for decision in unit_decisions if decision.recommended_drugs]
    has_unit_evidence = any(
        decision.evidence for decision in recommending_decisions
    )
    if merged_decision.final_candidate_drugs and not has_unit_evidence:
        critiques.append(
            AuditCritique(
                critique_id="evidence-missing-summary",
                severity=CritiqueSeverity.MEDIUM,
                issue_type="missing_evidence",
                message="Merged decision recommends drugs without compact unit evidence summaries.",
                suggested_action_type=None,
                suggested_resolution="Summarize supporting evidence before changing the medication set.",
                temporal_scope=CritiqueTemporalScope.NOT_APPLICABLE,
                interaction_scope=CritiqueInteractionScope.NOT_APPLICABLE,
                set_change_eligibility=CritiqueSetChangeEligibility.DEFER,
                evidence_strength=CritiqueEvidenceStrength.WEAK,
                evidence=[],
            )
        )
    for decision in recommending_decisions:
        if decision.certainty_level != "low":
            continue
        critiques.append(
            AuditCritique(
                critique_id=f"evidence-low-certainty-{decision.unit_id}",
                target_unit_id=decision.unit_id,
                severity=CritiqueSeverity.MEDIUM,
                issue_type="low_certainty_unit_recommendation",
                message=f"Unit {decision.unit_id} contributed recommended drugs with low certainty.",
                suggested_action_type=None,
                suggested_resolution="Clarify evidence before relying on low-certainty recommendations.",
                temporal_scope=CritiqueTemporalScope.NOT_APPLICABLE,
                interaction_scope=CritiqueInteractionScope.NOT_APPLICABLE,
                set_change_eligibility=CritiqueSetChangeEligibility.DEFER,
                evidence_strength=CritiqueEvidenceStrength.WEAK,
                evidence=[EvidenceItem(source="unit_decision", summary=f"Unit {decision.unit_id} reported low certainty for its recommendation.")],
            )
        )
    for conflict in merged_decision.conflicts:
        critiques.append(
            AuditCritique(
                critique_id=f"evidence-merge-conflict-{conflict.conflict_id}",
                severity=CritiqueSeverity.HIGH,
                issue_type="merged_decision_conflict",
                message=conflict.description,
                suggested_action_type=None,
                suggested_resolution="Resolve the merged-decision conflict before final summary.",
                temporal_scope=CritiqueTemporalScope.NOT_APPLICABLE,
                interaction_scope=CritiqueInteractionScope.NOT_APPLICABLE,
                set_change_eligibility=CritiqueSetChangeEligibility.DEFER,
                evidence_strength=CritiqueEvidenceStrength.MODERATE,
                evidence=[EvidenceItem(source="merged_decision", summary=conflict.description)],
            )
        )
    return critiques



def _normalize_critiques(
    gate_name: str,
    critiques: list[AuditCritique],
    *,
    plan_output: PlanOutput | None = None,
) -> list[AuditCritique]:
    normalized: list[AuditCritique] = []
    seen_ids: set[str] = set()
    for index, critique in enumerate(critiques, start=1):
        base_id = critique.critique_id or str(index)
        critique_id = f"{gate_name}:{base_id}"
        if critique_id in seen_ids:
            critique_id = f"{critique_id}-{index}"
        seen_ids.add(critique_id)
        target_unit_id = _canonical_target_unit_id(
            critique.target_unit_id,
            plan_output,
        )
        normalized.append(
            critique.model_copy(
                update={
                    "critique_id": critique_id,
                    "target_unit_id": target_unit_id,
                }
            )
        )
    return normalized


def _canonical_target_unit_id(
    value: str | None,
    plan_output: PlanOutput | None,
) -> str | None:
    if value is None or plan_output is None:
        return value
    compact = "".join(character for character in value.casefold() if character.isalnum())
    if compact in {"global", "mergedplan", "hospitalization", "encounterwide"}:
        return None
    matches = [
        unit.unit_id
        for unit in plan_output.problem_units
        if "".join(
            character
            for character in unit.unit_id.casefold()
            if character.isalnum()
        )
        == compact
    ]
    return matches[0] if len(matches) == 1 else value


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



def _resolve_drug_name(candidates: list[str], normalized_name: str) -> str:
    for candidate in candidates:
        if candidate.casefold() == normalized_name.casefold():
            return candidate
    return normalized_name
