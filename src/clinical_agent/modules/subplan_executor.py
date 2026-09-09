from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any, cast

from clinical_agent.config.settings import Settings, get_settings
from clinical_agent.llm.client import LLMClient
from clinical_agent.llm.prompt_catalog import load_prompt
from clinical_agent.modules.memory_prompt import project_memory_bundle
from clinical_agent.modules.medication_aliases import medication_alias_rows
from clinical_agent.modules.prompt_context import build_patient_prompt_context
from clinical_agent.schemas.decision import UnitDecision, UnitDecisionDraft
from clinical_agent.schemas.evidence import EvidenceItem
from clinical_agent.schemas.memory import MemoryBundle, PreferenceAction
from clinical_agent.schemas.patient import CodedClinicalEntity, PatientState
from clinical_agent.schemas.planning import ProblemUnit, problem_unit_entity_names
from clinical_agent.schemas.tools import (
    AgentToolRequest,
    AgentToolUsePlan,
    ToolCallRecord,
    ToolCallStatus,
    ToolResult,
)
from clinical_agent.tools.argument_enrichment import enrich_tool_arguments as enrich_registered_tool_arguments
from clinical_agent.tools.mock_tools import default_mock_tool_registry
from clinical_agent.tools.registry import ToolRegistry


class MedicationSourceValidationError(ValueError):
    """Raised when a UnitDecision violates its medication source boundary."""



class SubPlanExecutor:
    """Bounded tool-augmented executor for one clinical problem unit."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        max_tool_rounds: int | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.max_tool_rounds = (
            self.settings.max_tool_rounds if max_tool_rounds is None else max_tool_rounds
        )
        self.max_initial_tool_requests = max(1, self.settings.max_initial_tool_requests)
        self.max_followup_tool_requests_per_round = max(
            1,
            self.settings.max_followup_tool_requests_per_round,
        )

    def execute(
        self,
        *,
        patient_state: PatientState,
        problem_unit: ProblemUnit,
        memory_bundle: MemoryBundle,
        other_problem_units: list[ProblemUnit] | None = None,
        workspace: dict[str, Any] | None = None,
        tool_registry: ToolRegistry | None = None,
        allowed_medication_names: set[str] | None = None,
        case_history_priority_names: list[str] | None = None,
    ) -> UnitDecision:
        workspace = workspace if workspace is not None else {}
        tool_registry = tool_registry or default_mock_tool_registry()
        other_problem_units = other_problem_units or []

        unit_workspace = _unit_workspace(workspace, problem_unit.unit_id)
        memory_by_entity = _memory_by_entity(
            problem_unit,
            memory_bundle,
            max_rules_per_entity=self.settings.subplan_max_experiential_rules_per_entity,
            max_rules_per_unit=self.settings.subplan_max_experiential_rules_per_unit,
            max_negative_rules_per_unit=self.settings.memory_max_negative_rules_per_unit,
            min_positive_confidence=self.settings.memory_min_positive_rule_confidence,
            min_negative_confidence=self.settings.memory_min_negative_rule_confidence,
        )
        if memory_bundle.general_heuristics:
            memory_by_entity["general_heuristics"] = list(
                memory_bundle.general_heuristics
            )
        unit_workspace["memory_by_entity"] = memory_by_entity
        unit_workspace["strategy_steps"] = [
            step
            for strategy in memory_bundle.strategic_templates
            for step in strategy.reasoning_steps
        ]
        unit_workspace["other_problem_unit_ids"] = [unit.unit_id for unit in other_problem_units]

        tool_calls: list[ToolCallRecord] = []
        tool_calls_used = 0
        llm_tool_results: list[ToolResult] = []

        replay_mode = memory_bundle.patient_conditioned_replay_enabled
        allowed_tools = [] if replay_mode else _subplan_allowed_tools(tool_registry)
        use_llm_tool_planning = (
            not replay_mode and self._should_use_llm_tool_planning(tool_registry)
        )
        if use_llm_tool_planning:
            seen_requests: set[str] = set()
            for round_index in range(1, self.max_tool_rounds + 1):
                max_requests_this_round = (
                    self.max_initial_tool_requests
                    if round_index == 1
                    else self.max_followup_tool_requests_per_round
                )
                tool_plan = _plan_agent_tool_use(
                    patient_state=patient_state,
                    problem_unit=problem_unit,
                    memory_by_entity=memory_by_entity,
                    other_problem_units=other_problem_units,
                    workspace=workspace,
                    tool_registry=tool_registry,
                    allowed_tools=allowed_tools,
                    tool_results=llm_tool_results,
                    round_index=round_index,
                    max_rounds=self.max_tool_rounds,
                    max_requests_this_round=max_requests_this_round,
                )
                unit_workspace.setdefault("tool_plans", []).append(
                    tool_plan.model_dump(mode="json")
                )
                if not tool_plan.requests:
                    break
                executed_any = False
                for request in tool_plan.requests[:max_requests_this_round]:
                    request_key = _request_key(request)
                    if request_key in seen_requests:
                        continue
                    seen_requests.add(request_key)
                    result = _run_tool(
                        tool_registry,
                        request.tool_name,
                        request.arguments.to_tool_arguments(),
                        patient_state=patient_state,
                        workspace=workspace,
                        unit_id=problem_unit.unit_id,
                    )
                    tool_calls.append(result.call_record)
                    llm_tool_results.append(result.tool_result)
                    tool_calls_used += 1
                    executed_any = True
                if not executed_any or tool_plan.enough_to_decide:
                    break

        max_total_tool_calls = 0 if replay_mode else (
            _max_total_llm_tool_calls(
                self.max_tool_rounds,
                self.max_initial_tool_requests,
                self.max_followup_tool_requests_per_round,
            )
            if use_llm_tool_planning
            else self.max_tool_rounds
        )
        if (
            not memory_bundle.candidate_entries
            and not _has_successful_tool(llm_tool_results, "similar_case_retriever")
            and "similar_case_retriever" in tool_registry.tool_names
            and workspace.get("record_index") is not None
            and tool_calls_used < max_total_tool_calls
        ):
            result = _run_tool(
                tool_registry,
                "similar_case_retriever",
                {},
                patient_state=patient_state,
                workspace=workspace,
                unit_id=problem_unit.unit_id,
            )
            tool_calls.append(result.call_record)
            llm_tool_results.append(result.tool_result)
            tool_calls_used += 1

        if (
            not memory_bundle.strategic_templates
            and not _has_successful_tool(llm_tool_results, "medical_entity_resolver")
            and tool_calls_used < max_total_tool_calls
            and "medical_entity_resolver" in tool_registry.tool_names
        ):
            result = _run_tool(
                tool_registry,
                "medical_entity_resolver",
                {
                    "entities": _clinical_entities_for_resolver(
                        patient_state,
                        problem_unit,
                    ),
                },
                patient_state=patient_state,
                workspace=workspace,
                unit_id=problem_unit.unit_id,
            )
            tool_calls.append(result.call_record)
            llm_tool_results.append(result.tool_result)
            tool_calls_used += 1

        candidate_drugs = [
            candidate.drug_name for candidate in memory_bundle.candidate_entries
        ]
        if _strategy_requests_ddi(memory_bundle) and len(candidate_drugs) >= 2:
            if tool_calls_used < max_total_tool_calls:
                result = _run_tool(
                    tool_registry,
                    "ddi_conflict_checker",
                    {"drug_names": _dedupe_preserve_order(candidate_drugs)},
                    patient_state=patient_state,
                    workspace=workspace,
                    unit_id=problem_unit.unit_id,
                )
                tool_calls.append(result.call_record)
                tool_calls_used += 1
        return _generate_unit_decision(
            patient_state=patient_state,
            problem_unit=problem_unit,
            memory_bundle=memory_bundle,
            memory_by_entity=memory_by_entity,
            other_problem_units=other_problem_units,
            tool_results=llm_tool_results,
            tool_calls=tool_calls,
            allowed_medication_names=allowed_medication_names,
            case_history_priority_names=case_history_priority_names,
        )

    def _should_use_llm_tool_planning(self, tool_registry: ToolRegistry) -> bool:
        return (
            self.settings.enable_agent_tool_llm
            and not self.settings.use_mock_llm
            and bool(_subplan_allowed_tools(tool_registry))
        )


class ToolExecutionRecord:
    def __init__(self, *, tool_result: ToolResult, call_record: ToolCallRecord) -> None:
        self.tool_result = tool_result
        self.call_record = call_record


def _run_tool(
    tool_registry: ToolRegistry,
    tool_name: str,
    input_data: dict[str, Any],
    *,
    patient_state: PatientState,
    workspace: dict[str, Any],
    unit_id: str,
) -> ToolExecutionRecord:
    requested_arguments = dict(input_data)
    input_data = _enrich_tool_arguments(
        tool_name,
        input_data,
        patient_state=patient_state,
        workspace=workspace,
    )
    try:
        tool_result = cast(ToolResult, tool_registry.run_tool(tool_name, input_data))
        status = ToolCallStatus.SUCCEEDED if tool_result.success else ToolCallStatus.FAILED
        call_record = ToolCallRecord(
            tool_name=tool_name,
            arguments=_visible_tool_arguments(tool_name, requested_arguments, input_data),
            result_summary=tool_result.content,
            status=status,
            error=tool_result.error,
        )
    except Exception as exc:
        tool_result = ToolResult(
            tool_name=tool_name,
            success=False,
            content={},
            error=str(exc),
        )
        call_record = ToolCallRecord(
            tool_name=tool_name,
            arguments=_visible_tool_arguments(tool_name, requested_arguments, input_data),
            result_summary={},
            status=ToolCallStatus.FAILED,
            error=str(exc),
        )

    _unit_workspace(workspace, unit_id).setdefault("tool_results", []).append(
        tool_result.model_dump(mode="json")
    )
    _unit_workspace(workspace, unit_id).setdefault("tool_calls", []).append(
        call_record.model_dump(mode="json")
    )
    return ToolExecutionRecord(tool_result=tool_result, call_record=call_record)


def _visible_tool_arguments(
    tool_name: str,
    requested_arguments: dict[str, Any],
    enriched_arguments: dict[str, Any],
) -> dict[str, Any]:
    if tool_name == "similar_case_retriever":
        return requested_arguments
    return enriched_arguments


def _subplan_allowed_tools(tool_registry: ToolRegistry) -> list[str]:
    allowed = {
        "medical_entity_resolver",
        "similar_case_retriever",
        "biomedical_knowledge_retriever",
    }
    return [name for name in tool_registry.tool_names if name in allowed]


def _max_total_llm_tool_calls(
    max_rounds: int,
    max_initial_requests: int,
    max_followup_requests_per_round: int,
) -> int:
    if max_rounds <= 0:
        return 0
    return max_initial_requests + max(0, max_rounds - 1) * max_followup_requests_per_round


def _plan_agent_tool_use(
    *,
    patient_state: PatientState,
    problem_unit: ProblemUnit,
    memory_by_entity: dict[str, Any],
    other_problem_units: list[ProblemUnit],
    workspace: dict[str, Any],
    tool_registry: ToolRegistry,
    allowed_tools: list[str],
    tool_results: list[ToolResult],
    round_index: int,
    max_rounds: int,
    max_requests_this_round: int,
) -> AgentToolUsePlan:
    if not allowed_tools:
        return AgentToolUsePlan(enough_to_decide=True)
    round_instruction = (
        ( f"This is round 1 of {max_rounds}. You may request up to "
        f"{max_requests_this_round} complementary tools if each has a distinct "
        "decision impact.")
        if round_index == 1
        else (
            f"This is follow-up round {round_index} of {max_rounds}. After reviewing "
            f"previous_tool_results, request up to {max_requests_this_round} focused "
            "tool(s) only for newly unresolved questions."
        )
    )
    patient_context = build_patient_prompt_context(
        patient_state,
        include_current_clinical_facts=True,
    )
    patient_context.pop("visit_history", None)
    patient_context["history"] = _subplan_history(
        patient_state.medication_history
    )
    prompt = {
        "agent": "subplan_executor",
        "task": (
            "Decide whether bounded follow-up tools are needed before finalizing the "
            "local medication decision for this single problem unit. "
            f"{round_instruction} Use only tools listed in available_tools. For each "
            "request, set arguments as a JSON object using that tool's listed "
            "arguments. Request a tool only if the result could change "
            "recommended_drugs, avoided_drugs, certainty_level, "
            "or uncertainty_reasons. Set "
            "enough_to_decide=true when no decision-impactful tool is needed."
        ),
        "available_tools": tool_registry.tool_metadata(allowed_tools),
        "patient": patient_context,
        "problem_unit": problem_unit.model_dump(mode="json"),
        "other_problem_units": [
            _compact_other_problem_unit(unit) for unit in other_problem_units
        ],
        "memory_by_entity": memory_by_entity,
        "previous_tool_results": [
            result.model_dump(mode="json") for result in tool_results
        ],
    }
    try:
        plan = LLMClient().generate_structured(
            load_prompt("pipeline/tool_planner.md"),
            json.dumps(prompt, ensure_ascii=True, default=str),
            AgentToolUsePlan,
        )
    except Exception:
        return AgentToolUsePlan(
            requests=_fallback_tool_requests(
                patient_state,
                problem_unit,
                workspace,
                allowed_tools,
                has_candidate_memory=_has_candidate_memory(memory_by_entity),
            ),
            rationale="Fallback tool plan after LLM tool planning failed.",
            enough_to_decide=False,
        )
    parsed = cast(AgentToolUsePlan, plan)
    allowed = set(allowed_tools)
    requests = [
        request
        for request in parsed.requests[:max_requests_this_round]
        if request.tool_name in allowed
    ]
    if requests:
        return parsed.model_copy(update={"requests": requests})
    fallback_requests = _fallback_tool_requests(
        patient_state,
        problem_unit,
        workspace,
        allowed_tools,
        has_candidate_memory=_has_candidate_memory(memory_by_entity),
    )
    if fallback_requests and not parsed.enough_to_decide:
        return parsed.model_copy(update={"requests": fallback_requests[:max_requests_this_round]})
    return parsed.model_copy(update={"requests": []})


def _fallback_tool_requests(
    patient_state: PatientState,
    problem_unit: ProblemUnit,
    workspace: dict[str, Any],
    allowed_tools: list[str],
    *,
    has_candidate_memory: bool,
) -> list[AgentToolRequest]:
    allowed = set(allowed_tools)
    if (
        not has_candidate_memory
        and "similar_case_retriever" in allowed
        and workspace.get("record_index") is not None
    ):
        return [
            AgentToolRequest(
                tool_name="similar_case_retriever",
                arguments={},
                reason="Problem unit has no candidate memory; retrieve similar case medication patterns.",
                decision_impact="May provide weak medication candidates when memory has no candidates.",
            )
        ]
    return []


def _enrich_tool_arguments(
    tool_name: str,
    input_data: dict[str, Any],
    *,
    patient_state: PatientState,
    workspace: dict[str, Any],
) -> dict[str, Any]:
    return enrich_registered_tool_arguments(
        tool_name,
        input_data,
        patient_state=patient_state,
        workspace=workspace,
    )


def _diagnosis_by_name(patient_state: PatientState):
    diagnoses = list(patient_state.diagnoses)
    for visit in patient_state.medication_history:
        for entity in visit.get("diagnoses", []):
            if isinstance(entity, CodedClinicalEntity):
                diagnoses.append(entity)
                continue
            if isinstance(entity, dict):
                try:
                    diagnoses.append(CodedClinicalEntity.model_validate(entity))
                except Exception:
                    continue
    return {
        _normalize_text(entity.description): entity
        for entity in diagnoses
    }


def _clinical_entities_for_resolver(
    patient_state: PatientState,
    problem_unit: ProblemUnit,
) -> list[dict[str, Any]]:
    diagnosis_index = _diagnosis_by_name(patient_state)
    procedure_index = {
        _normalize_text(entity.description): entity
        for entity in patient_state.procedures
    }
    entities: list[dict[str, Any]] = []
    for entity_type, names, index in (
        (
            "diagnosis",
            problem_unit_entity_names(
                problem_unit,
                "diagnosis",
                diagnosis_names=patient_state.diagnosis_names,
                procedure_names=patient_state.procedure_names,
            ),
            diagnosis_index,
        ),
        (
            "procedure",
            problem_unit_entity_names(
                problem_unit,
                "procedure",
                diagnosis_names=patient_state.diagnosis_names,
                procedure_names=patient_state.procedure_names,
            ),
            procedure_index,
        ),
    ):
        for name in names:
            coded = index.get(_normalize_text(name))
            entities.append(
                {
                    "entity_type": entity_type,
                    "name": name,
                    "code": coded.code if coded else None,
                    "coding_version": coded.coding_version if coded else None,
                }
            )
            if len(entities) == 4:
                return entities
    return entities or [
        {"entity_type": "diagnosis", "name": problem_unit.anchor_diagnosis}
    ]


def _generate_unit_decision(
    *,
    patient_state: PatientState,
    problem_unit: ProblemUnit,
    memory_bundle: MemoryBundle,
    memory_by_entity: dict[str, Any],
    other_problem_units: list[ProblemUnit],
    tool_results: list[ToolResult],
    tool_calls: list[ToolCallRecord],
    allowed_medication_names: set[str] | None,
    case_history_priority_names: list[str] | None,
) -> UnitDecision:
    memory_by_entity = _with_tool_supported_decision_hints(
        memory_by_entity,
        tool_results,
        patient_state=patient_state,
        case_history_priority_names=case_history_priority_names,
    )
    selection_memory = _decision_selection_context(memory_by_entity, tool_results)
    patient_context = build_patient_prompt_context(
        patient_state,
        include_current_clinical_facts=True,
    )
    patient_context.pop("visit_history", None)
    patient_context["history"] = _decision_history(
        patient_state.medication_history
    )
    prompt = {
        "agent": "subplan_executor",
        "task": (
            "Select medications attributable to this problem unit that were used at any "
            "time during the complete hospitalization."
        ),
        "decision_policy": {
            "objective": (
                "Reconstruct observed exposure across the target hospitalization rather than "
                "prescribe an ideal simultaneous regimen. Balance precision and recall. "
                "Sequential drugs are not concurrent conflicts, and a background or constraint "
                "unit may return no drug."
            ),
            "source": (
                "Use exact memory.medication_options[].drug_name values only. Put route, "
                "indication, conditions, and sequencing in unit_rationale, never in drug names."
            ),
            "evidence_strength": (
                "priority=true means the option must be accounted for, but does not create a presumption of "
                "selection. This unit decision is a recall-aware proposal that will be reconciled globally: "
                "select an option when it has a coherent likely role in this hospitalization and belongs to "
                "this problem unit; do not demand direct administration proof. A matched positive rule is strong evidence "
                "only when its conditions and medication direction fit the current case. Admission or home "
                "medication is continuation context, not proof of target-visit administration and not a reason "
                "to copy the same drug into unrelated units. Population, history, contextual, and fallback "
                "options require progressively stronger patient-specific support. Explicit documentation that "
                "a drug was administered is not required when a current diagnosis, procedure, abnormal lab, "
                "or treatment objective provides a clear role. A strong or moderate empirical entity association "
                "may support a likely observed exposure when its role is clinically coherent with the current "
                "diagnosis or procedure; candidate prevalence is probabilistic evidence, not merely a lookup hint. "
                "Diagnoses and related procedures in this problem "
                "unit occurred in the target hospitalization; an exact current procedure plus a coherent "
                "peri-procedural role is patient-specific support, so do not reject it merely because the compact "
                "context lacks an administration sentence. A low-prevalence fallback without a coherent role remains "
                "insufficient. A theoretical contraindication, DDI, or safety concern does not by "
                "itself prove non-exposure; use it to exclude only when the current context supports "
                "withholding, stopping, replacement throughout the visit, or impossibility. Do not "
                "select mutually substitutable "
                "alternatives unless combination or sequential exposure is supported."
            ),
            "calibration": (
                "Within matched rule guidance, reliability=high is stronger than reliability=supported. "
                "Reliability=case_specific denotes a full-training-set 1/1 rule whose narrow structured "
                "conditions match this unit. Treat it as a tentative replay clue, not a population law or an "
                "automatic selection; retain it only when the current diagnosis, procedure, lab, history, or "
                "treatment role independently supports the same direction. "
                "mean_jaccard_gain and mean_f1_gain are aggregate set-level improvements over eligible "
                "labeled memory cases; interpret them together with support_count and confidence. "
                "Smoothed candidate_prevalence is the empirical entity-medication association from memory; "
                "use it comparatively, not as proof of use in this patient. Prevalence tiers are coarse "
                "summaries of the same association."
            ),
            "memory_actions": (
                "rule_actions.disfavor and conflicts argue against a source drug; each replacement "
                "favors its target_regimen instead of its source_regimen when applicable."
            ),
            "priority_accounting": (
                "For every medication_options row with priority=true, put its drug_name exactly "
                "once in recommended_drugs or excluded_priority_drugs. Briefly explain material "
                "selections and every priority exclusion in unit_rationale."
            ),
            "replay": (
                "When patient_replay_mode is true, reproduce patient_replay_options exactly; "
                "an empty replay list means recommend none."
            ),
            "temporal": (
                "Preserve supported loading-maintenance, IV-oral, bridge, sequential, or short-term "
                "relationships without inventing dose or timing."
            ),
        },
        "patient": patient_context,
        "problem_unit": problem_unit.model_dump(mode="json"),
        "other_unit_anchors": [
            unit.anchor_diagnosis for unit in other_problem_units
        ],
        "memory": _decision_prompt_memory(selection_memory),
        "tool_evidence": _compact_decision_tool_evidence(tool_results),
    }
    priority_options = list(
        memory_by_entity.get("decision_hints", {}).get("priority_options", [])
    )
    mock_factory = (
        lambda system_prompt, user_prompt, schema: _mock_unit_decision(
            problem_unit=problem_unit,
            memory_bundle=memory_bundle,
            tool_results=tool_results,
            tool_calls=tool_calls,
            priority_options=priority_options,
        )
    )
    llm_client = LLMClient(structured_mock_factory=mock_factory)
    effective_prompt = prompt
    validated_decision: UnitDecision | None = None
    for semantic_attempt in range(2):
        raw_decision = llm_client.generate_structured(
            load_prompt("pipeline/subplan.md"),
            json.dumps(effective_prompt, ensure_ascii=True, default=str),
            UnitDecisionDraft,
        )
        draft = UnitDecisionDraft.model_validate(raw_decision.model_dump())
        try:
            accounted_decision = _validate_priority_accounting(
                draft,
                priority_options=priority_options,
                allowed_options=selection_memory["allowed_medications"],
            )
            normalized_decision = _normalize_unit_decision(
                accounted_decision,
                problem_unit=problem_unit,
            )
            validated_decision = validate_recommended_medication_sources(
                normalized_decision,
                memory_by_entity=memory_by_entity,
                tool_results=tool_results,
                allowed_medication_names=allowed_medication_names,
                exact_source_names=selection_memory["allowed_medications"],
            )
            break
        except MedicationSourceValidationError as exc:
            if semantic_attempt >= 1:
                raise
            effective_prompt = {
                **prompt,
                "semantic_repair": {
                    "error": str(exc),
                    "missing_priority_options": _missing_priority_options(
                        draft,
                        priority_options=priority_options,
                    ),
                    "previous_draft": draft.model_dump(mode="json"),
                    "instruction": (
                        "Correct only medication-name, priority-accounting, and review-list "
                        "validation. Preserve the intended selections, return every priority "
                        "option exactly once across recommended_drugs and "
                        "excluded_priority_drugs."
                    ),
                },
            }
    assert validated_decision is not None
    decision = _derive_selection_metadata(
        validated_decision,
        decision_hints=memory_by_entity.get("decision_hints", {}),
        selection_memory=selection_memory,
        tool_results=tool_results,
    )
    return decision


def _with_tool_supported_decision_hints(
    memory_by_entity: dict[str, Any],
    tool_results: list[ToolResult],
    *,
    patient_state: PatientState | None = None,
    case_history_priority_names: list[str] | None = None,
) -> dict[str, Any]:
    projected = dict(memory_by_entity)
    hints = dict(projected.get("decision_hints", {}))
    replay_mode = hints.get("patient_replay_mode") is True
    replay_options = list(hints.get("patient_replay_options", []))
    replay_names = _dedupe_preserve_order(
        [
            str(item.get("drug_name"))
            for item in replay_options
            if isinstance(item, dict) and item.get("drug_name")
        ]
    )
    rule_favored = _dedupe_preserve_order(hints.get("rule_favored", []))
    conditional_rule_candidates = _dedupe_preserve_order(
        hints.get("conditional_rule_candidates", [])
    )
    tentative_rule_candidates = _dedupe_preserve_order(
        hints.get("tentative_rule_candidates", [])
    )
    recurrent = _dedupe_preserve_order(hints.get("recurrent_candidates", []))
    contextual = _dedupe_preserve_order(hints.get("contextual_candidates", []))
    admission_supported = _admission_supported_candidates(patient_state, projected)
    history_supported = _history_supported_candidates(patient_state, projected)
    similar_keys = {
        _normalize_text(name)
        for name in _similar_case_medications(tool_results, limit=None)
    }
    rule_priority = [] if replay_mode else rule_favored
    tentative_rule_priority = [] if replay_mode else tentative_rule_candidates
    if case_history_priority_names is None and patient_state is not None:
        case_history_priority_names = _case_history_priority_candidates(
            patient_state,
            [projected],
        )
    case_history_priority_keys = {
        _normalize_text(name)
        for name in (case_history_priority_names or [])
    }
    excluded_history_keys = {
        _normalize_text(name)
        for name in [
            *admission_supported,
            *rule_priority,
            *tentative_rule_priority,
            *recurrent,
        ]
    }
    history_priority = [] if replay_mode else [
        name
        for name in history_supported
        if _normalize_text(name) in case_history_priority_keys
        and _normalize_text(name) not in excluded_history_keys
    ]
    history_priority_keys = {
        _normalize_text(name)
        for name in history_priority
    }
    history_contextual = [
        name
        for name in history_supported
        if _normalize_text(name) not in history_priority_keys
    ][:_MAX_HISTORY_CONTEXT_OPTIONS_PER_UNIT]
    excluded_contextual_keys = {
        _normalize_text(name)
        for name in [
            *replay_names,
            *admission_supported,
            *rule_priority,
            *history_priority,
            *recurrent,
        ]
    }
    hints.update(
        {
            "priority_options": replay_names if replay_mode else _dedupe_preserve_order(
                [
                    *admission_supported,
                    *rule_priority,
                    *tentative_rule_priority,
                    *history_priority,
                    *recurrent,
                ]
            ),
            "admission_supported_options": [] if replay_mode else admission_supported,
            "rule_priority_options": rule_priority,
            "rule_tentative_options": tentative_rule_priority,
            "rule_contextual_options": [] if replay_mode else [
                name
                for name in conditional_rule_candidates
                if _normalize_text(name) not in excluded_contextual_keys
            ],
            "history_priority_options": history_priority,
            "history_contextual_options": [] if replay_mode else history_contextual,
            "population_prior_options": [] if replay_mode else recurrent,
            "contextual_options": [] if replay_mode else [
                name
                for name in contextual
                if _normalize_text(name) in similar_keys
                and _normalize_text(name) not in excluded_contextual_keys
            ],
        }
    )
    projected["decision_hints"] = hints
    return projected


_SELECTION_CATEGORY_KEYS = (
    "priority_options",
    "admission_supported_options",
    "rule_priority_options",
    "rule_tentative_options",
    "rule_contextual_options",
    "history_priority_options",
    "history_contextual_options",
    "population_prior_options",
    "contextual_options",
)
_MAX_SELECTION_STRATEGY_CHARS = 2400
_MAX_SELECTION_HEURISTIC_CHARS = 1200
_MAX_FALLBACK_CANDIDATES_PER_ENTITY = 6
_MAX_FALLBACK_CANDIDATES_PER_UNIT = 12
_MAX_HISTORY_CONTEXT_OPTIONS_PER_UNIT = 4
_MAX_OPTION_ENTITY_SUPPORT = 4
_MAX_OPTION_RULE_GUIDANCE = 4
_SELECTION_SIGNAL_NAMES = {
    "admission_supported_options": "admission_or_home_medication",
    "rule_priority_options": "strong_matched_rule",
    "rule_tentative_options": "tentative_matched_rule",
    "rule_contextual_options": "conditional_matched_rule",
    "history_priority_options": "recent_history_priority",
    "history_contextual_options": "recent_history_context",
    "population_prior_options": "strong_entity_prevalence",
    "contextual_options": "moderate_entity_prevalence_with_similar_case",
    "fallback_candidate_options": "entity_candidate_fallback",
}


def _decision_selection_context(
    memory_by_entity: dict[str, Any],
    tool_results: list[ToolResult],
) -> dict[str, Any]:
    hints = dict(memory_by_entity.get("decision_hints", {}))
    categories = {
        key: list(hints.get(key, []))
        for key in _SELECTION_CATEGORY_KEYS
    }
    allowed = _decision_prompt_drug_names(hints)
    allowed_keys = {_normalize_text(name) for name in allowed}
    fallback_candidates = _rank_fallback_candidates(
        memory_by_entity,
        excluded_keys=allowed_keys,
    )
    categories["fallback_candidate_options"] = _dedupe_preserve_order(
        fallback_candidates
    )
    allowed.extend(fallback_candidates)
    allowed.extend(_similar_case_medications(tool_results, limit=None))
    return {
        "allowed_medications": _dedupe_preserve_order(allowed),
        "entity_catalog": _decision_entity_catalog(memory_by_entity),
        "medication_options": _medication_option_rows(
            _dedupe_preserve_order(allowed),
            memory_by_entity=memory_by_entity,
            categories=categories,
        ),
        "selection_categories": categories,
        "rule_actions": {
            "disfavor": list(hints.get("disfavor", [])),
            "replacements": list(hints.get("replacements", [])),
            "conflicts": list(hints.get("conflicts", [])),
        },
        "patient_replay_mode": hints.get("patient_replay_mode") is True,
        "patient_replay_options": list(hints.get("patient_replay_options", [])),
        "strategy_steps": _bounded_strategy_steps(memory_by_entity),
        "general_heuristics": _bounded_text_items(
            memory_by_entity.get("general_heuristics", []),
            max_chars=_MAX_SELECTION_HEURISTIC_CHARS,
        ),
    }


def _rank_fallback_candidates(
    memory_by_entity: dict[str, Any],
    *,
    excluded_keys: set[str],
) -> list[str]:
    statistics: dict[str, dict[str, Any]] = {}
    order = 0
    for entity_index, entity in enumerate(memory_by_entity.get("entities", [])):
        is_anchor = entity.get("role_in_unit") == "anchor_diagnosis"
        is_procedure = entity.get("entity_type") == "procedure"
        candidates = entity.get("general_memory", {}).get("candidate_layer", [])
        accepted_for_entity = 0
        for rank, raw_name in enumerate(candidates, start=1):
            name = str(raw_name)
            key = _normalize_text(name)
            if not key or key in excluded_keys:
                continue
            accepted_for_entity += 1
            item = statistics.setdefault(
                key,
                {
                    "name": name,
                    "entity_ids": set(),
                    "anchor": False,
                    "procedure": False,
                    "min_rank": rank,
                    "order": order,
                },
            )
            item["entity_ids"].add(entity_index)
            item["anchor"] = item["anchor"] or is_anchor
            item["procedure"] = item["procedure"] or is_procedure
            item["min_rank"] = min(item["min_rank"], rank)
            order += 1
            if accepted_for_entity >= _MAX_FALLBACK_CANDIDATES_PER_ENTITY:
                break

    ranked = sorted(
        statistics.values(),
        key=lambda item: (
            -len(item["entity_ids"]),
            -int(item["anchor"]),
            -int(item["procedure"]),
            item["min_rank"],
            item["order"],
            item["name"],
        ),
    )
    return [
        item["name"]
        for item in ranked[:_MAX_FALLBACK_CANDIDATES_PER_UNIT]
    ]


def _decision_prompt_memory(selection_memory: dict[str, Any]) -> dict[str, Any]:
    """Expose one compact evidence row per medication instead of parallel name lists."""

    return {
        "entity_catalog": list(selection_memory.get("entity_catalog", [])),
        "medication_options": list(selection_memory.get("medication_options", [])),
        "rule_actions": dict(selection_memory.get("rule_actions", {})),
        "patient_replay_mode": selection_memory.get("patient_replay_mode") is True,
        "patient_replay_options": list(
            selection_memory.get("patient_replay_options", [])
        ),
        "strategy_steps": list(selection_memory.get("strategy_steps", [])),
        "general_heuristics": list(
            selection_memory.get("general_heuristics", [])
        ),
    }


def _decision_entity_catalog(memory_by_entity: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "entity_id": f"e{index}",
            "entity_type": entity.get("entity_type"),
            "entity_name": entity.get("entity_name"),
            "role": entity.get("role_in_unit"),
        }
        for index, entity in enumerate(memory_by_entity.get("entities", []))
    ]


def _medication_option_rows(
    allowed_names: list[str],
    *,
    memory_by_entity: dict[str, Any],
    categories: dict[str, list[str]],
) -> list[dict[str, Any]]:
    priority_keys = {
        _normalize_text(name)
        for name in categories.get("priority_options", [])
    }
    signals_by_key: dict[str, list[str]] = {}
    for category, signal in _SELECTION_SIGNAL_NAMES.items():
        for name in categories.get(category, []):
            key = _normalize_text(name)
            if key:
                signals_by_key.setdefault(key, []).append(signal)

    entity_support_by_key: dict[str, list[dict[str, Any]]] = {}
    rule_guidance_by_key: dict[str, list[dict[str, Any]]] = {}
    for entity_index, entity in enumerate(memory_by_entity.get("entities", [])):
        general = entity.get("general_memory", {})
        candidates = [str(name) for name in general.get("candidate_layer", [])]
        tiers = {
            _normalize_text(str(name)): str(tier)
            for name, tier in general.get(
                "candidate_prevalence_tiers", {}
            ).items()
        }
        prevalence = {
            _normalize_text(str(name)): float(value)
            for name, value in general.get("candidate_prevalence", {}).items()
            if isinstance(value, (int, float))
        }
        for rank, name in enumerate(candidates, start=1):
            key = _normalize_text(name)
            if not key:
                continue
            support = {
                "entity_id": f"e{entity_index}",
                "candidate_rank": rank,
                "prevalence_tier": tiers.get(key, "long_tail"),
            }
            if key in prevalence:
                support["candidate_prevalence"] = round(prevalence[key], 4)
            bucket = entity_support_by_key.setdefault(key, [])
            if support not in bucket and len(bucket) < _MAX_OPTION_ENTITY_SUPPORT:
                bucket.append(support)

        scoped_rules = [
            *(
                ("general", rule)
                for rule in general.get("experiential_layer", [])
            ),
            *(
                ("joint", rule)
                for rule in entity.get("joint_memory", {}).get(
                    "experiential_layer", []
                )
            ),
        ]
        entity_reference = {
            "entity_id": f"e{entity_index}",
            "entity_type": entity.get("entity_type"),
            "entity_name": entity.get("entity_name"),
            "role": entity.get("role_in_unit"),
        }
        for memory_scope, rule in scoped_rules:
            matched_conditions = _compact_matched_rule_conditions(
                rule.get("conditions", {}),
                owner_entity=entity_reference,
            )
            guidance = {
                "rule_id": rule.get("rule_id"),
                "action": rule.get("preference_action"),
                "reliability": rule.get("reliability", "supported"),
                "confidence": rule.get("confidence"),
                "support_count": rule.get("support_count"),
                "eligible_count": rule.get("eligible_count"),
                "mean_jaccard_gain": rule.get("mean_jaccard_gain"),
                "mean_f1_gain": rule.get("mean_f1_gain"),
                "rationale": rule.get("rationale"),
                "entity": entity_reference,
                "memory_scope": memory_scope,
            }
            if matched_conditions:
                guidance["conditions"] = matched_conditions
            source_regimen = list(rule.get("source_regimen", []))
            target_regimen = list(rule.get("target_regimen", []))
            if source_regimen:
                guidance["source_regimen"] = source_regimen
            if target_regimen:
                guidance["target_regimen"] = target_regimen
            for name, drug_role in _rule_drug_roles(
                str(guidance["action"]),
                source_regimen,
                target_regimen,
            ):
                key = _normalize_text(str(name))
                item = {**guidance, "drug_role": drug_role}
                bucket = rule_guidance_by_key.setdefault(key, [])
                signature = _rule_guidance_signature(item)
                if not any(
                    _rule_guidance_signature(existing) == signature
                    for existing in bucket
                ):
                    bucket.append(item)

    for key, values in rule_guidance_by_key.items():
        rule_guidance_by_key[key] = sorted(
            values,
            key=_rule_guidance_sort_key,
        )[:_MAX_OPTION_RULE_GUIDANCE]

    rows: list[dict[str, Any]] = []
    for name in allowed_names:
        key = _normalize_text(name)
        row: dict[str, Any] = {
            "drug_name": name,
            "priority": key in priority_keys,
            "signals": _dedupe_preserve_order(signals_by_key.get(key, [])),
        }
        if entity_support := entity_support_by_key.get(key):
            row["entity_support"] = entity_support
        if rule_guidance := rule_guidance_by_key.get(key):
            row["matched_rule_guidance"] = rule_guidance
        rows.append(row)
    return rows


def _rule_drug_roles(
    action: str,
    source_regimen: list[str],
    target_regimen: list[str],
) -> list[tuple[str, str]]:
    source_keys = {_normalize_text(name) for name in source_regimen}
    target_keys = {_normalize_text(name) for name in target_regimen}
    result: list[tuple[str, str]] = []
    if action in {"avoid", "rank_down"}:
        return [(name, "source") for name in source_regimen]
    if action != "replace":
        return [(name, "target") for name in target_regimen]
    for name in source_regimen:
        result.append(
            (name, "retained" if _normalize_text(name) in target_keys else "source")
        )
    result.extend(
        (name, "target")
        for name in target_regimen
        if _normalize_text(name) not in source_keys
    )
    return result


def _compact_matched_rule_conditions(
    raw: Any,
    *,
    owner_entity: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    owner_key = (
        str(owner_entity.get("entity_type") or ""),
        _normalize_text(str(owner_entity.get("entity_name") or "")),
    )
    result: dict[str, Any] = {}
    for key in ("all_of", "any_of", "none_of"):
        values = []
        for value in raw.get(key, []):
            if not isinstance(value, dict):
                continue
            condition_key = (
                str(value.get("entity_type") or ""),
                _normalize_text(str(value.get("name") or "")),
            )
            if key != "none_of" and condition_key == owner_key:
                continue
            values.append(value)
        if values:
            result[key] = values
    demographics = [
        value for value in raw.get("demographics", [])
        if isinstance(value, dict)
    ]
    if demographics:
        result["demographics"] = demographics
    factors = raw.get("clinical_factors")
    if isinstance(factors, dict):
        compact_factors = {
            key: list(factors.get(key, []))
            for key in (
                "abnormal_labs",
                "allergies",
                "historical_medications",
            )
            if factors.get(key)
        }
        if compact_factors:
            result["clinical_factors"] = compact_factors
    return result


def _rule_guidance_signature(value: dict[str, Any]) -> str:
    return json.dumps(
        {
            key: value.get(key)
            for key in (
                "rule_id",
                "action",
                "source_regimen",
                "target_regimen",
                "entity",
                "memory_scope",
                "conditions",
                "drug_role",
            )
        },
        ensure_ascii=True,
        sort_keys=True,
        default=str,
    )


def _rule_guidance_sort_key(value: dict[str, Any]) -> tuple[Any, ...]:
    jaccard_gain = value.get("mean_jaccard_gain")
    f1_gain = value.get("mean_f1_gain")
    confidence = value.get("confidence")
    support = value.get("support_count")
    eligible = value.get("eligible_count")
    return (
        _rule_guidance_conflict_priority(value),
        -float(jaccard_gain) if isinstance(jaccard_gain, (int, float)) else 0.0,
        -float(f1_gain) if isinstance(f1_gain, (int, float)) else 0.0,
        -float(confidence) if isinstance(confidence, (int, float)) else 0.0,
        -int(support) if isinstance(support, int) else 0,
        -int(eligible) if isinstance(eligible, int) else 0,
        str(value.get("memory_scope") or ""),
        str(value.get("action") or ""),
    )


def _rule_guidance_conflict_priority(value: dict[str, Any]) -> int:
    action = str(value.get("action") or "")
    drug_role = str(value.get("drug_role") or "")
    if action in {"avoid", "rank_down"} or (
        action == "replace" and drug_role == "source"
    ):
        return 0
    if action == "replace" and drug_role == "retained":
        return 1
    return 2


def _decision_prompt_drug_names(hints: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for value in hints.values():
        if not isinstance(value, list):
            continue
        for item in value:
            if isinstance(item, str):
                names.append(item)
                continue
            if not isinstance(item, dict):
                continue
            drug_name = item.get("drug_name")
            if drug_name:
                names.append(str(drug_name))
            names.extend(str(name) for name in item.get("source_regimen", []))
            names.extend(str(name) for name in item.get("target_regimen", []))
    return _dedupe_preserve_order(names)


def _bounded_strategy_steps(memory_by_entity: dict[str, Any]) -> list[str]:
    steps = [
        str(step)
        for entity in memory_by_entity.get("entities", [])
        for strategy in entity.get("general_memory", {}).get("strategic_layer", [])
        for step in strategy.get("reasoning_steps", [])
    ]
    return _bounded_text_items(steps, max_chars=_MAX_SELECTION_STRATEGY_CHARS)


def _bounded_text_items(values: Any, *, max_chars: int) -> list[str]:
    selected: list[str] = []
    used = 0
    for value in values if isinstance(values, list) else []:
        text = str(value).strip()
        if not text or text in selected:
            continue
        if selected and used + len(text) > max_chars:
            break
        selected.append(text)
        used += len(text)
        if used >= max_chars:
            break
    return selected


def _compact_decision_tool_evidence(
    tool_results: list[ToolResult],
) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for result in tool_results:
        item: dict[str, Any] = {
            "tool_name": result.tool_name,
            "success": result.success,
        }
        if result.references:
            item["references"] = result.references[:5]
        if result.warnings:
            item["warnings"] = result.warnings[:3]
        if result.error:
            item["error"] = result.error
        if result.content:
            serialized = json.dumps(result.content, ensure_ascii=True, default=str)
            item["content"] = (
                result.content
                if len(serialized) <= 1200
                else {"available_fields": list(result.content)[:12]}
            )
        evidence.append(item)
    return evidence


def _admission_supported_candidates(
    patient_state: PatientState | None,
    memory_by_entity: dict[str, Any],
) -> list[str]:
    if patient_state is None or not patient_state.admission_medication_text:
        return []
    candidates = _dedupe_preserve_order(
        [
            str(name)
            for entity in memory_by_entity.get("entities", [])
            for name in entity.get("general_memory", {}).get("candidate_layer", [])
        ]
    )
    candidate_by_key = {
        _normalize_text(name): name
        for name in candidates
        if _normalize_text(name)
    }
    match_specs: list[tuple[str, list[str], int]] = [
        (candidate, [candidate], 0)
        for candidate in candidates
        if candidate.strip()
    ]
    for aliases, canonical_names in _medication_alias_rows(patient_state.dataset_name):
        matched_targets = _dedupe_preserve_order(
            [
                candidate_by_key[key]
                for name in canonical_names
                if (key := _normalize_text(name)) in candidate_by_key
            ]
        )
        if not matched_targets:
            continue
        match_specs.extend(
            (alias, matched_targets, 1)
            for alias in aliases
            if len(alias.strip()) >= 3
        )
    occurrences: list[tuple[int, int, int, int, list[str]]] = []
    text = patient_state.admission_medication_text
    for phrase, targets, source_rank in match_specs:
        pattern = _bounded_medication_phrase_pattern(phrase)
        for occurrence in pattern.finditer(text):
            start, end = occurrence.span()
            occurrences.append((-(end - start), start, end, source_rank, targets))
    occupied_spans: list[tuple[int, int]] = []
    matched: list[tuple[int, int, str]] = []
    for _negative_length, start, end, _source_rank, targets in sorted(occurrences):
        if any(
            start < occupied_end and occupied_start < end
            for occupied_start, occupied_end in occupied_spans
        ):
            continue
        occupied_spans.append((start, end))
        matched.extend(
            (start, target_index, target)
            for target_index, target in enumerate(targets)
        )
    return _dedupe_preserve_order(
        [name for _position, _target_index, name in sorted(matched)]
    )


def _medication_alias_rows(
    dataset_name: str,
) -> tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]:
    """Backward-compatible private alias for existing internal callers/tests."""

    return medication_alias_rows(dataset_name)


@lru_cache(maxsize=32768)
def _bounded_medication_phrase_pattern(phrase: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?<!\w){re.escape(phrase)}(?!\w)",
        flags=re.IGNORECASE,
    )


def warm_admission_medication_matcher(dataset_name: str) -> None:
    """Compile shared alias patterns before concurrent patient retrieval."""

    for aliases, _canonical_names in _medication_alias_rows(dataset_name):
        for alias in aliases:
            _bounded_medication_phrase_pattern(alias)


def _history_supported_candidates(
    patient_state: PatientState | None,
    memory_by_entity: dict[str, Any],
) -> list[str]:
    if patient_state is None:
        return []
    candidates = [
        str(name)
        for entity in memory_by_entity.get("entities", [])
        for name in entity.get("general_memory", {}).get("candidate_layer", [])
    ]
    candidate_by_key = {
        _normalize_text(name): name
        for name in _dedupe_preserve_order(candidates)
        if _normalize_text(name)
    }
    history_names = [
        str(name)
        for visit in patient_state.medication_history[-1:]
        for name in visit.get("medications", [])
    ]
    return _dedupe_preserve_order(
        [
            candidate_by_key[key]
            for name in history_names
            if (key := _normalize_text(name)) in candidate_by_key
        ]
    )


def _case_history_priority_candidates(
    patient_state: PatientState,
    memory_by_unit: list[dict[str, Any]],
    *,
    max_options: int = 5,
    min_baseline_options_to_skip: int = 10,
    case_admission_priority_names: list[str] | None = None,
) -> list[str]:
    history_supported: list[str] = []
    baseline_keys: set[str] = set()
    moderate_keys: set[str] = set()
    entity_coverage: dict[str, set[tuple[str, str]]] = {}
    canonical_by_key: dict[str, str] = {}
    for memory_by_entity in memory_by_unit:
        hints = memory_by_entity.get("decision_hints", {})
        baseline_keys.update(
            _normalize_text(name)
            for name in [
                *_admission_supported_candidates(patient_state, memory_by_entity),
                *hints.get("rule_favored", []),
                *hints.get("recurrent_candidates", []),
            ]
        )
        moderate_keys.update(
            _normalize_text(name)
            for name in hints.get("contextual_candidates", [])
        )
        history_supported.extend(
            _history_supported_candidates(patient_state, memory_by_entity)
        )
        for entity_index, entity in enumerate(
            memory_by_entity.get("entities", [])
        ):
            entity_key = (
                str(entity.get("entity_type") or ""),
                _normalize_text(
                    str(entity.get("entity_name") or entity_index)
                ),
            )
            for name in entity.get("general_memory", {}).get(
                "candidate_layer", []
            ):
                canonical = str(name)
                key = _normalize_text(canonical)
                if key:
                    canonical_by_key.setdefault(key, canonical)
                    entity_coverage.setdefault(key, set()).add(entity_key)
    baseline_keys.update(
        _normalize_text(name)
        for name in (case_admission_priority_names or [])
        if _normalize_text(name)
    )
    if len(baseline_keys) >= max(0, min_baseline_options_to_skip):
        return []

    ordered_history = _dedupe_preserve_order(history_supported)
    history_position = {
        _normalize_text(name): index
        for index, name in enumerate(ordered_history)
    }
    eligible_keys = [
        key
        for name in ordered_history
        if (key := _normalize_text(name)) not in baseline_keys
    ]
    ranked_keys = sorted(
        _dedupe_preserve_order(eligible_keys),
        key=lambda key: (
            -len(entity_coverage.get(key, set())),
            0 if key in moderate_keys else 1,
            history_position[key],
        ),
    )
    return [
        canonical_by_key.get(key, key)
        for key in ranked_keys[:max(0, max_options)]
    ]


def _mock_unit_decision(
    *,
    problem_unit: ProblemUnit,
    memory_bundle: MemoryBundle,
    tool_results: list[ToolResult],
    tool_calls: list[ToolCallRecord],
    priority_options: list[str],
) -> UnitDecisionDraft:
    if memory_bundle.patient_conditioned_replay_enabled:
        recommended_drugs = [
            reference.drug_name
            for reference in memory_bundle.patient_conditioned_references
        ]
    elif priority_options:
        recommended_drugs = list(priority_options)
    else:
        recommended_drugs = []
    if not recommended_drugs:
        recommended_drugs = _similar_case_medications(tool_results)
    for rule in memory_bundle.experiential_rules:
        if rule.preference_action == PreferenceAction.AVOID:
            source = set(rule.source_regimen)
            if source <= set(recommended_drugs):
                recommended_drugs = [
                    drug for drug in recommended_drugs if drug not in source
                ]
        elif rule.preference_action == PreferenceAction.REPLACE:
            source = set(rule.source_regimen)
            if source <= set(recommended_drugs):
                recommended_drugs = [
                    drug for drug in recommended_drugs if drug not in source
                ]
                for drug in rule.target_regimen:
                    if drug not in recommended_drugs:
                        recommended_drugs.append(drug)
        elif rule.preference_action in {PreferenceAction.PREFER, PreferenceAction.RANK_UP}:
            recommended_drugs = _rank_up(recommended_drugs, rule.target_regimen)
        elif rule.preference_action == PreferenceAction.RANK_DOWN:
            recommended_drugs = _rank_down(recommended_drugs, rule.source_regimen)

    recommended_drugs = _dedupe_preserve_order(recommended_drugs)
    recommended_keys = {_normalize_text(name) for name in recommended_drugs}
    return UnitDecisionDraft(
        unit_id=problem_unit.unit_id,
        recommended_drugs=recommended_drugs,
        excluded_priority_drugs=[
            name
            for name in priority_options
            if _normalize_text(name) not in recommended_keys
        ],
        unit_rationale=_short_rationale(memory_bundle, tool_calls),
    )


def _missing_priority_options(
    draft: UnitDecisionDraft,
    *,
    priority_options: list[str],
) -> list[str]:
    accounted_keys = {
        _normalize_text(name)
        for name in [*draft.recommended_drugs, *draft.excluded_priority_drugs]
        if _normalize_text(name)
    }
    return [
        name
        for name in _dedupe_preserve_order(priority_options)
        if _normalize_text(name) not in accounted_keys
    ]


def _validate_priority_accounting(
    draft: UnitDecisionDraft,
    *,
    priority_options: list[str],
    allowed_options: list[str] | None = None,
) -> UnitDecision:
    priority_by_key = {
        _normalize_text(name): name
        for name in _dedupe_preserve_order(priority_options)
        if _normalize_text(name)
    }
    recommended_keys = {
        _normalize_text(name)
        for name in draft.recommended_drugs
        if _normalize_text(name)
    }
    excluded_keys = {
        _normalize_text(name)
        for name in draft.excluded_priority_drugs
        if _normalize_text(name)
    }
    overlap = sorted(recommended_keys & excluded_keys)
    if overlap:
        raise MedicationSourceValidationError(
            "priority options cannot be both recommended and excluded: "
            f"{[priority_by_key.get(key, key) for key in overlap]}"
        )

    unknown = sorted(excluded_keys - set(priority_by_key))
    if unknown:
        raise MedicationSourceValidationError(
            "excluded_priority_drugs contains unknown priority options: "
            f"{unknown}"
        )

    missing = [
        name
        for key, name in priority_by_key.items()
        if key not in recommended_keys and key not in excluded_keys
    ]
    if missing:
        raise MedicationSourceValidationError(
            "UnitDecisionDraft does not account for priority options: "
            f"{missing}"
        )

    decision_payload = draft.model_dump(exclude={"excluded_priority_drugs"})
    return UnitDecision.model_validate(decision_payload)


def _derive_selection_metadata(
    decision: UnitDecision,
    *,
    decision_hints: dict[str, Any],
    selection_memory: dict[str, Any],
    tool_results: list[ToolResult],
) -> UnitDecision:
    selected = _dedupe_preserve_order(decision.recommended_drugs)
    selected_keys = {_normalize_text(name) for name in selected}
    categories = selection_memory.get("selection_categories", {})

    def selected_from(category: str) -> list[str]:
        return [
            name
            for name in categories.get(category, [])
            if _normalize_text(name) in selected_keys
        ]

    evidence: list[EvidenceItem] = []
    evidence_specs = (
        ("experiential_memory", "matched experiential rules", "rule_priority_options"),
        ("patient_context", "admission or home medication context", "admission_supported_options"),
        ("history", "prior-visit medication context", "history_priority_options"),
        ("history", "prior-visit contextual options", "history_contextual_options"),
        ("candidate_memory", "population-supported candidates", "population_prior_options"),
        ("candidate_memory", "contextual candidate memory", "contextual_options"),
        ("candidate_memory", "fallback candidates with direct context", "fallback_candidate_options"),
    )
    for source, label, category in evidence_specs:
        names = selected_from(category)
        if names:
            evidence.append(
                EvidenceItem(
                    source=source,
                    summary=f"{label}: {', '.join(names[:8])}.",
                )
            )
    if selection_memory.get("strategy_steps") and selected:
        evidence.append(
            EvidenceItem(
                source="strategic_memory",
                summary="Anchor-specific strategy guided patient-context selection.",
            )
        )
    for result in tool_results:
        if result.success:
            evidence.append(
                EvidenceItem(
                    source=result.tool_name,
                    summary="Successful supplemental tool evidence was available.",
                )
            )

    replay_mode = decision_hints.get("patient_replay_mode") is True
    strong_keys = {
        _normalize_text(name)
        for name in categories.get("rule_priority_options", [])
    }
    conflict_keys = {
        _normalize_text(name)
        for name in [
            *decision_hints.get("disfavor", []),
            *decision_hints.get("conflicts", []),
        ]
    }
    if not selected:
        certainty = "low"
        uncertainty = ["No allowed medication had sufficient current-unit support."]
    elif replay_mode:
        certainty = "high"
        uncertainty = []
    elif selected_keys <= strong_keys and not (selected_keys & conflict_keys):
        certainty = "high"
        uncertainty = []
    else:
        certainty = "medium"
        uncertainty = [
            "Some selections require patient-context judgment beyond strong matched rules."
        ]
    return decision.model_copy(
        update={
            "recommended_drugs": selected,
            "certainty_level": certainty,
            "uncertainty_reasons": uncertainty,
            "evidence": _dedupe_evidence(evidence),
        }
    )


def _normalize_unit_decision(
    decision: UnitDecision,
    *,
    problem_unit: ProblemUnit,
) -> UnitDecision:
    return decision.model_copy(
        update={
            "unit_id": problem_unit.unit_id,
            "recommended_drugs": _dedupe_preserve_order(decision.recommended_drugs),
            "avoided_drugs": _dedupe_preserve_order(decision.avoided_drugs),
            "uncertainty_reasons": _dedupe_preserve_order(decision.uncertainty_reasons),
            "evidence": _dedupe_evidence(decision.evidence),
        }
    )



def validate_recommended_medication_sources(
    decision: UnitDecision,
    *,
    memory_by_entity: dict[str, Any],
    tool_results: list[ToolResult],
    allowed_medication_names: set[str] | None,
    additional_source_names: list[str] | None = None,
    exact_source_names: list[str] | None = None,
) -> UnitDecision:
    source_names: list[str] = list(exact_source_names or [])
    if exact_source_names is None:
        for entity in memory_by_entity.get("entities", []):
            source_names.extend(
                str(name)
                for name in entity.get("general_memory", {}).get("candidate_layer", [])
            )
        for item in memory_by_entity.get("decision_hints", {}).get(
            "patient_replay_options", []
        ):
            if isinstance(item, dict) and item.get("drug_name"):
                source_names.append(str(item["drug_name"]))
        source_names.extend(_similar_case_medications(tool_results, limit=None))
    source_names.extend(additional_source_names or [])
    source_by_key = {
        _normalize_text(name): name
        for name in _dedupe_preserve_order(source_names)
        if _normalize_text(name)
    }

    unknown_sources = [
        name
        for name in decision.recommended_drugs
        if _normalize_text(name) not in source_by_key
    ]
    if unknown_sources:
        raise MedicationSourceValidationError(
            "recommended_drugs contains values that are not exact candidate or "
            f"similar-case medication names: {unknown_sources}"
        )

    canonical_names = [
        source_by_key[_normalize_text(name)] for name in decision.recommended_drugs
    ]
    if allowed_medication_names is not None:
        vocabulary_keys = {_normalize_text(name) for name in allowed_medication_names}
        outside_vocabulary = [
            name for name in canonical_names if _normalize_text(name) not in vocabulary_keys
        ]
        if outside_vocabulary:
            raise MedicationSourceValidationError(
                "recommended_drugs contains medication names outside the dataset "
                f"medication vocabulary: {outside_vocabulary}"
            )

    return decision.model_copy(
        update={"recommended_drugs": _dedupe_preserve_order(canonical_names)}
    )


def _memory_by_entity(
    problem_unit: ProblemUnit,
    memory_bundle: MemoryBundle,
    *,
    max_rules_per_entity: int | None = None,
    max_rules_per_unit: int | None = None,
    max_negative_rules_per_unit: int = 4,
    min_positive_confidence: float = 0.5,
    min_negative_confidence: float = 0.6,
) -> dict[str, Any]:
    return project_memory_bundle(
        memory_bundle,
        problem_unit,
        max_rules_per_entity=max_rules_per_entity,
        max_rules_per_unit=max_rules_per_unit,
        max_negative_rules_per_unit=max_negative_rules_per_unit,
        min_positive_confidence=min_positive_confidence,
        min_negative_confidence=min_negative_confidence,
    )


def _has_candidate_memory(memory_by_entity: dict[str, Any]) -> bool:
    return any(
        entity.get("general_memory", {}).get("candidate_layer")
        for entity in memory_by_entity.get("entities", [])
    )


def _request_key(request: AgentToolRequest) -> str:
    return json.dumps(
        {"tool_name": request.tool_name, "arguments": request.arguments.to_tool_arguments()},
        ensure_ascii=True,
        sort_keys=True,
        default=str,
    )


def _normalize_text(value: str) -> str:
    return " ".join(value.casefold().split())


def _similar_case_medications(
    tool_results: list[ToolResult],
    *,
    limit: int | None = 8,
) -> list[str]:
    counts: dict[str, int] = {}
    for result in tool_results:
        if result.tool_name != "similar_case_retriever" or not result.success:
            continue
        for neighbor in result.content.get("neighbors", []):
            for visit in neighbor.get("last_three_visits", []):
                for drug in visit.get("medications", []):
                    counts[str(drug)] = counts.get(str(drug), 0) + 1
    medications = [
        drug for drug, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    return medications if limit is None else medications[:limit]


def _has_successful_tool(tool_results: list[ToolResult], tool_name: str) -> bool:
    return any(result.tool_name == tool_name and result.success for result in tool_results)


def _unit_workspace(workspace: dict[str, Any], unit_id: str) -> dict[str, Any]:
    return workspace.setdefault("subplan_executor", {}).setdefault(unit_id, {})



def _rank_up(drugs: list[str], target_drugs: list[str]) -> list[str]:
    target_set = set(target_drugs)
    return [drug for drug in drugs if drug in target_set] + [
        drug for drug in drugs if drug not in target_set
    ]


def _rank_down(drugs: list[str], target_drugs: list[str]) -> list[str]:
    target_set = set(target_drugs)
    return [drug for drug in drugs if drug not in target_set] + [
        drug for drug in drugs if drug in target_set
    ]


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped



def _dedupe_evidence(evidence: list[EvidenceItem]) -> list[EvidenceItem]:
    seen: set[tuple[str, str]] = set()
    deduped: list[EvidenceItem] = []
    for item in evidence:
        key = (item.source.strip(), item.summary.strip())
        if not all(key) or key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped

def _compact_other_problem_unit(unit: ProblemUnit) -> dict[str, Any]:
    """Expose cross-unit ownership without repeating patient evidence."""
    return {
        "unit_id": unit.unit_id,
        "anchor_diagnosis": unit.anchor_diagnosis,
        "related_diagnoses": list(unit.related_diagnoses),
        "related_procedures": list(unit.related_procedures),
        "role": unit.role.value,
    }


def _decision_history(medication_history: list[dict[str, Any]]) -> dict[str, Any]:
    recent = medication_history[-1] if medication_history else {}
    return {
        "prior_visit_count": len(medication_history),
        "most_recent_medications": _dedupe_preserve_order(
            [str(name) for name in recent.get("medications", [])]
        ),
    }


def _subplan_history(medication_history: list[dict[str, Any]]) -> dict[str, Any]:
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


def _strategy_requests_ddi(memory_bundle: MemoryBundle) -> bool:
    return any(
        trigger in {"check_ddi", "ddi_conflict_checker"}
        for strategy in memory_bundle.strategic_templates
        for trigger in strategy.tool_triggers
    )

def _short_rationale(memory_bundle: MemoryBundle, tool_calls: list[ToolCallRecord]) -> str:
    parts: list[str] = []
    if memory_bundle.candidate_entries:
        parts.append("Used candidate memory")
    if memory_bundle.experiential_rules:
        parts.append("applied experiential rules")
    if memory_bundle.strategic_templates:
        parts.append("followed strategy memory")
    if tool_calls:
        parts.append("used mock tools for gaps")
    if not parts:
        return "No memory candidates available; returned empty local decision."
    return "; ".join(parts) + "."
