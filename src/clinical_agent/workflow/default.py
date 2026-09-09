from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from clinical_agent.config.settings import get_settings
from clinical_agent.evolver.case_card_writer import CaseCardWriter
from clinical_agent.memory.store import MemoryStore
from clinical_agent.modules.auditor import (
    AUDIT_GATE_NAMES,
    Auditor,
    validate_audit_result,
)
from clinical_agent.modules.bootstrap_replay import load_bootstrap_replay_references
from clinical_agent.modules.general_heuristics import module_heuristics_from_workspace
from clinical_agent.modules.global_merger import GlobalMerger
from clinical_agent.modules.memory_prompt import project_memory_bundle
from clinical_agent.modules.memory_retriever import MemoryRetriever
from clinical_agent.modules.patch_executor import PatchExecutor
from clinical_agent.modules.patient_state_constructor import (
    PATIENT_CONTEXT_POLICY_VERSION,
    PatientStateConstructor,
    patient_state_source_signature,
)
from clinical_agent.modules.planner import Planner
from clinical_agent.modules.subplan_executor import (
    SubPlanExecutor,
    _case_history_priority_candidates,
)
from clinical_agent.modules.subplan_reconciler import reconcile_subplan_decisions
from clinical_agent.modules.summarizer import Summarizer
from clinical_agent.schemas.audit import AuditLevelResult, AuditResult, scope_audit_critique_ids
from clinical_agent.schemas.decision import UnitDecision
from clinical_agent.schemas.memory import MemoryBundle
from clinical_agent.schemas.planning import ProblemUnit, parse_problem_unit_anchor
from clinical_agent.tools.clinical_tools import default_clinical_tool_registry
from clinical_agent.tools.mock_tools import default_mock_tool_registry
from clinical_agent.tools.registry import ToolRegistry
from clinical_agent.workflow.engine import WorkflowEngine
from clinical_agent.workflow.state import WorkflowState


MEMORY_RETRIEVAL_POLICY_VERSION = 3
AUDIT_PATCH_LOOP_POLICY_VERSION = 4


@lru_cache(maxsize=32)
def _memory_artifact_sha256_cached(
    resolved_path: str,
    size: int,
    mtime_ns: int,
) -> str:
    del size, mtime_ns
    digest = hashlib.sha256()
    with Path(resolved_path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def memory_artifact_sha256(memory_path: str | Path) -> str:
    path = Path(memory_path).resolve()
    stat = path.stat()
    return _memory_artifact_sha256_cached(
        str(path),
        stat.st_size,
        stat.st_mtime_ns,
    )


def memory_retrieval_signature(
    memory_path: str | Path,
    *,
    policy_version: int = MEMORY_RETRIEVAL_POLICY_VERSION,
) -> str:
    path = Path(memory_path).resolve()
    stat = path.stat()
    settings = get_settings()
    payload: dict[str, Any] = {
        "policy_version": policy_version,
        "memory_path": str(path),
        "max_rules_per_entity": settings.memory_max_experiential_rules_per_entity,
        "max_rules_per_unit": settings.memory_max_experiential_rules_per_unit,
        "max_negative_rules_per_unit": settings.memory_max_negative_rules_per_unit,
        "max_strategies_per_unit": settings.memory_max_strategic_templates_per_unit,
        "candidate_prevalence_smoothing": settings.memory_candidate_prevalence_smoothing,
        "strong_candidate_prevalence": settings.memory_strong_candidate_prevalence,
        "moderate_candidate_prevalence": settings.memory_moderate_candidate_prevalence,
        "min_positive_rule_confidence": settings.memory_min_positive_rule_confidence,
        "min_negative_rule_confidence": settings.memory_min_negative_rule_confidence,
        "bootstrap_replay": settings.enable_bootstrap_replay,
    }
    if policy_version >= 3:
        payload["memory_sha256"] = memory_artifact_sha256(path)
    else:
        payload["memory_mtime_ns"] = stat.st_mtime_ns
        payload["memory_size"] = stat.st_size
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def memory_retrieval_signature_is_compatible(
    recorded_signature: object,
    memory_path: str | Path,
    problem_units: Iterable[ProblemUnit],
    *,
    diagnosis_names: list[str] | None = None,
    procedure_names: list[str] | None = None,
) -> bool:
    """Accept v1 only when the procedure-anchor fix cannot change retrieval."""

    if recorded_signature == memory_retrieval_signature(memory_path):
        return True
    if recorded_signature == memory_retrieval_signature(
        memory_path,
        policy_version=2,
    ):
        return True
    has_procedure_anchor = any(
        parse_problem_unit_anchor(
            unit.anchor_diagnosis,
            diagnosis_names=diagnosis_names,
            procedure_names=procedure_names,
        )[0]
        == "procedure"
        for unit in problem_units
    )
    return not has_procedure_anchor and recorded_signature == memory_retrieval_signature(
        memory_path,
        policy_version=1,
    )


def build_default_workflow() -> WorkflowEngine:
    """Build the default per-patient clinical workflow."""

    engine = WorkflowEngine()
    engine.register_step("construct_patient_state", construct_patient_state)
    engine.register_step("plan", plan_patient)
    engine.register_step("retrieve_memory", retrieve_memory)
    engine.register_step("execute_subplans", execute_subplans)
    engine.register_step("merge", merge_decisions)
    engine.register_step("audit_patch_loop", run_audit_patch_loop)
    engine.register_step("summarize", summarize_decision)
    engine.register_step("write_case_card", write_case_card)
    return engine


def construct_patient_state(state: WorkflowState) -> WorkflowState:
    raw_record = state.workspace["raw_record"]
    record_index = state.workspace.get("record_index")
    dataset_name = state.workspace.get("dataset_name", "MIMIC-III")
    state.patient_state = PatientStateConstructor(dataset_name=dataset_name).build(
        raw_record,
        record_index=record_index,
    )
    pipeline_workspace = state.workspace.setdefault("batch_pipeline", {})
    pipeline_workspace["patient_context_policy_version"] = (
        PATIENT_CONTEXT_POLICY_VERSION
    )
    pipeline_workspace["patient_state_source_signature"] = (
        patient_state_source_signature(state.patient_state)
    )
    return state


def plan_patient(state: WorkflowState) -> WorkflowState:
    assert state.patient_state is not None
    heuristics: list[str] = []
    memory_path_value = state.workspace.get("memory_path")
    if memory_path_value:
        memory_path = Path(str(memory_path_value))
        if memory_path.exists():
            memory_store = MemoryStore.from_json(memory_path)
            heuristics = memory_store.retrieve_planner_heuristics(
                state.patient_state.diagnosis_names,
                state.patient_state.procedure_names,
            )
    state.plan_output = Planner().plan(
        state.patient_state,
        advisory_heuristics=heuristics,
    )
    return state


def retrieve_memory(state: WorkflowState) -> WorkflowState:
    assert state.patient_state is not None
    assert state.plan_output is not None
    state.patient_state = _refresh_admission_medication_text(state)
    memory_path = Path(state.workspace["memory_path"])
    memory_store = MemoryStore.from_json(memory_path)
    settings = get_settings()
    retriever = MemoryRetriever(
        memory_store,
        max_rules_per_entity=settings.memory_max_experiential_rules_per_entity,
        max_rules_per_unit=settings.memory_max_experiential_rules_per_unit,
        max_negative_rules_per_unit=settings.memory_max_negative_rules_per_unit,
        max_strategies_per_unit=settings.memory_max_strategic_templates_per_unit,
        candidate_prevalence_smoothing=settings.memory_candidate_prevalence_smoothing,
        strong_candidate_prevalence=settings.memory_strong_candidate_prevalence,
        moderate_candidate_prevalence=settings.memory_moderate_candidate_prevalence,
        min_positive_rule_confidence=settings.memory_min_positive_rule_confidence,
        min_negative_rule_confidence=settings.memory_min_negative_rule_confidence,
    )
    heuristic_cache = state.workspace.setdefault("general_heuristics_by_scope", {})
    heuristic_cache["subplan"] = memory_store.retrieve_module_heuristics("subplan")
    heuristic_cache["patch"] = memory_store.retrieve_module_heuristics("patch")
    for gate_name in AUDIT_GATE_NAMES:
        heuristic_cache[f"auditor:{gate_name}"] = memory_store.retrieve_module_heuristics(
            "auditor", gate_name
        )
    state.memory_bundles_by_unit = {
        unit.unit_id: retriever.retrieve(
            unit,
            state.patient_state,
            case_problem_units=state.plan_output.problem_units,
        )
        for unit in state.plan_output.problem_units
    }
    projected_memory = [
        project_memory_bundle(bundle, unit)
        for unit in state.plan_output.problem_units
        if (bundle := state.memory_bundles_by_unit.get(unit.unit_id)) is not None
    ]
    state.workspace.pop("subplan_global_admission_priority_names", None)
    state.workspace["subplan_priority_policy_version"] = 5
    state.workspace["subplan_history_priority_names"] = (
        _case_history_priority_candidates(
            state.patient_state,
            projected_memory,
        )
        if not settings.enable_bootstrap_replay
        else []
    )
    if settings.enable_bootstrap_replay:
        record_index = state.workspace.get("record_index")
        case_output_dir = state.workspace.get("bootstrap_case_output_dir")
        if record_index is None or not case_output_dir:
            raise ValueError(
                "Bootstrap replay requires record_index and bootstrap_case_output_dir"
            )
        references = load_bootstrap_replay_references(
            case_output_dir=case_output_dir,
            record_index=int(record_index),
            dataset_name=state.patient_state.dataset_name,
            problem_units=state.plan_output.problem_units,
        )
        state.memory_bundles_by_unit = {
            unit_id: bundle.model_copy(
                update={
                    "patient_conditioned_replay_enabled": True,
                    "patient_conditioned_references": references.get(unit_id, []),
                }
            )
            for unit_id, bundle in state.memory_bundles_by_unit.items()
        }
        state.workspace.setdefault("batch_pipeline", {})["bootstrap_replay"] = True
    state.workspace["memory_retrieval_signature"] = memory_retrieval_signature(
        memory_path
    )
    state.workspace["memory_sha256"] = memory_artifact_sha256(memory_path)
    return state


def execute_subplan_unit(
    state: WorkflowState,
    unit_index: int,
    *,
    allowed_medication_names: set[str] | None = None,
) -> tuple[UnitDecision, dict[str, Any]]:
    assert state.patient_state is not None
    assert state.plan_output is not None
    units = state.plan_output.problem_units
    unit = units[unit_index]
    other_units = [
        other_unit for other_unit in units if other_unit.unit_id != unit.unit_id
    ]
    unit_workspace = dict(state.workspace)
    unit_workspace["subplan_executor"] = {}
    memory_bundle = state.memory_bundles_by_unit.get(unit.unit_id, MemoryBundle()).model_copy(
        update={
            "general_heuristics": module_heuristics_from_workspace(
                state.workspace, "subplan"
            )
        }
    )
    patient_state = _refresh_admission_medication_text(state)
    history_priority_names = state.workspace.get(
        "subplan_history_priority_names"
    )
    if (
        not isinstance(history_priority_names, list)
        or state.workspace.get("subplan_priority_policy_version") != 5
    ):
        history_priority_names = _case_history_priority_candidates(
            patient_state,
            [
                project_memory_bundle(bundle, other_unit)
                for other_unit in units
                if (bundle := state.memory_bundles_by_unit.get(other_unit.unit_id))
                is not None
            ],
        )
    decision = SubPlanExecutor().execute(
        patient_state=patient_state,
        problem_unit=unit,
        memory_bundle=memory_bundle,
        other_problem_units=other_units,
        workspace=unit_workspace,
        tool_registry=_default_tool_registry(),
        allowed_medication_names=allowed_medication_names,
        case_history_priority_names=history_priority_names,
    )
    return decision, unit_workspace.get("subplan_executor", {})


def _refresh_admission_medication_text(state: WorkflowState) -> PatientState:
    assert state.patient_state is not None
    patient_state = state.patient_state
    if (
        patient_state.admission_medication_text
        or state.workspace.get("raw_record") is None
    ):
        return patient_state
    refreshed = PatientStateConstructor(
        dataset_name=patient_state.dataset_name
    ).build(
        state.workspace["raw_record"],
        patient_id=patient_state.patient_id,
        record_index=state.workspace.get("record_index"),
    )
    return patient_state.model_copy(
        update={
            "admission_medication_text": refreshed.admission_medication_text
        }
    )


def execute_subplans(
    state: WorkflowState,
    *,
    parallel: bool | None = None,
) -> WorkflowState:
    assert state.patient_state is not None
    assert state.plan_output is not None
    units = state.plan_output.problem_units
    settings = get_settings()

    def run_unit(index_and_unit):
        index, _ = index_and_unit
        decision, unit_workspace = execute_subplan_unit(state, index)
        return index, decision, unit_workspace

    use_parallel = settings.enable_parallel_subplans if parallel is None else parallel
    if not use_parallel or len(units) <= 1:
        results = [run_unit(item) for item in enumerate(units)]
    else:
        max_workers = max(1, min(len(units), settings.max_parallel_subplans))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(run_unit, enumerate(units)))

    state.unit_decisions = [
        decision
        for _, decision, _ in sorted(results, key=lambda item: item[0])
    ]
    merged_subplan_workspace = state.workspace.setdefault("subplan_executor", {})
    for _, _, unit_subplan_workspace in results:
        merged_subplan_workspace.update(unit_subplan_workspace)
    return reconcile_subplans(state)


def reconcile_subplans(state: WorkflowState) -> WorkflowState:
    assert state.patient_state is not None
    assert state.plan_output is not None
    history_priority_names = state.workspace.get(
        "subplan_history_priority_names",
        [],
    )
    if not isinstance(history_priority_names, list):
        history_priority_names = []
    # Preserve the local unit outputs as immutable provenance. Final
    # Reconciler decisions must never become their own candidate source.
    if "subplan_local_decisions" not in state.workspace:
        state.workspace["subplan_local_decisions"] = [
            item.model_dump(mode="json") for item in state.unit_decisions
        ]
    suggestion = state.workspace.get("subplan_reconciliation_suggestion")
    if not isinstance(suggestion, dict):
        suggestion = state.workspace.get("subplan_pre_reconciliation", {})
    suggested_medications: set[str] | None = None
    suggestion_source: str | None = None
    suggestion_confidences: dict[str, float] | None = None
    if isinstance(suggestion, dict) and suggestion:
        suggested_medications = {
            str(name)
            for name in suggestion.get(
                "suggested_drugs",
                suggestion.get("recommended_drugs", []),
            )
        }
        suggestion_source = str(suggestion.get("source") or "")
        raw_confidences = suggestion.get("confidence_by_medication", {})
        if isinstance(raw_confidences, dict):
            suggestion_confidences = {
                str(name): float(value)
                for name, value in raw_confidences.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
    decisions, metadata = reconcile_subplan_decisions(
        patient_state=state.patient_state,
        plan_output=state.plan_output,
        memory_bundles_by_unit=state.memory_bundles_by_unit,
        unit_decisions=state.unit_decisions,
        history_priority_names=history_priority_names,
        suggested_medications=suggested_medications,
        suggestion_source=suggestion_source,
        suggestion_confidences=suggestion_confidences,
        tool_registry=_default_tool_registry(),
    )
    state.unit_decisions = decisions
    state.workspace["subplan_reconciled_decisions"] = [
        item.model_dump(mode="json") for item in decisions
    ]
    state.workspace["subplan_reconciler"] = metadata
    return state


def merge_decisions(state: WorkflowState) -> WorkflowState:
    assert state.patient_state is not None
    assert state.plan_output is not None
    state.merged_decision = GlobalMerger().merge(state.unit_decisions)
    return state


def run_audit_patch_loop(state: WorkflowState) -> WorkflowState:
    settings = get_settings()
    max_patch_loops = int(
        state.workspace.get("max_patch_loops", settings.max_patch_loops)
    )
    loop_workspace = state.workspace.setdefault("audit_patch_loop", {})
    loop_workspace["policy_version"] = AUDIT_PATCH_LOOP_POLICY_VERSION
    loop_workspace.pop("finished", None)
    loop_workspace.pop("stop_reason", None)
    tool_registry = _default_tool_registry()

    for loop_index in range(max_patch_loops + 1):
        audit_once(
            state,
            loop_index=loop_index,
            tool_registry=tool_registry,
        )
        if _audit_patch_finished(state):
            break
        patch_once(state, tool_registry=tool_registry)
        if _audit_patch_finished(state):
            break
    return state


def audit_once(
    state: WorkflowState,
    *,
    loop_index: int,
    parallel_gates: bool = True,
    tool_registry: ToolRegistry | None = None,
) -> WorkflowState:
    state.workspace.setdefault("audit_patch_loop", {})[
        "policy_version"
    ] = AUDIT_PATCH_LOOP_POLICY_VERSION
    if audit_patch_loop_finished(state):
        return state
    assert state.patient_state is not None
    assert state.plan_output is not None
    assert state.merged_decision is not None

    audit = Auditor().audit(
        patient_state=state.patient_state,
        plan_output=state.plan_output,
        unit_decisions=state.unit_decisions,
        merged_decision=state.merged_decision,
        memory_bundles_by_unit=state.memory_bundles_by_unit,
        workspace=state.workspace,
        tool_registry=tool_registry or _default_tool_registry(),
        parallel_gates=parallel_gates,
    )
    return _record_audit_result(state, audit=audit, loop_index=loop_index)


def record_audit_results(
    state: WorkflowState,
    *,
    level_results: list[AuditLevelResult],
    loop_index: int,
) -> WorkflowState:
    critiques = [
        critique for level_result in level_results for critique in level_result.critiques
    ]
    audit = AuditResult(
        passed=not critiques,
        critiques=critiques,
        audit_level_results=level_results,
    )
    return _record_audit_result(state, audit=audit, loop_index=loop_index)


def _record_audit_result(
    state: WorkflowState,
    *,
    audit: AuditResult,
    loop_index: int,
) -> WorkflowState:
    audit = scope_audit_critique_ids(audit, loop_index=loop_index)
    assert state.plan_output is not None
    validate_audit_result(audit, plan_output=state.plan_output)
    state.workspace.setdefault("audit_patch_loop", {})[
        "policy_version"
    ] = AUDIT_PATCH_LOOP_POLICY_VERSION
    state.audit_history.append(audit)

    auditor_workspace = state.workspace.get("auditor", {})
    if isinstance(auditor_workspace, dict):
        for level_result in audit.audit_level_results:
            gate_workspace = auditor_workspace.get(level_result.audit_level)
            if isinstance(gate_workspace, dict):
                gate_workspace["result"] = level_result.model_dump(mode="json")

    settings = get_settings()
    max_patch_loops = int(
        state.workspace.get("max_patch_loops", settings.max_patch_loops)
    )
    if audit.passed and not _has_pending_calibrated_patch(state):
        _finish_audit_patch(state, "audit_passed")
    elif loop_index >= max_patch_loops:
        _finish_audit_patch(state, "max_patch_loops_reached")
    return state



def patch_once(
    state: WorkflowState,
    *,
    tool_registry: ToolRegistry | None = None,
) -> WorkflowState:
    if audit_patch_loop_finished(state):
        return state
    if not state.audit_history:
        raise ValueError("An audit result is required before patch execution.")

    patch_history_count = len(state.patch_history)
    patch_input_state = _patch_relevant_state(state)
    patch_kwargs = {
        "state": state,
        "audit_result": state.audit_history[-1],
        "tool_registry": tool_registry or _default_tool_registry(),
    }
    patch_kwargs["apply_medication_changes"] = (
        get_settings().enable_audit_medication_patches
    )
    PatchExecutor().execute(**patch_kwargs)
    loop_workspace = state.workspace.setdefault("audit_patch_loop", {})
    if state.workspace.get("patch_executor", {}).get("last_patch_failed"):
        loop_workspace["stopped_after_patch_failure"] = True
        _finish_audit_patch(state, "patch_failure")
    elif len(state.patch_history) == patch_history_count:
        loop_workspace["stopped_after_no_patch_actions"] = True
        _finish_audit_patch(state, "no_patch_actions")
    elif _patch_relevant_state(state) == patch_input_state:
        loop_workspace["stopped_after_unchanged_patch"] = True
        _finish_audit_patch(state, "unchanged_patch")
    return state


def summarize_decision(state: WorkflowState) -> WorkflowState:
    assert state.patient_state is not None
    assert state.plan_output is not None
    assert state.merged_decision is not None
    state.final_recommendation = Summarizer().summarize(
        patient_state=state.patient_state,
        plan_output=state.plan_output,
        merged_decision=state.merged_decision,
        unit_decisions=state.unit_decisions,
        audit_history=state.audit_history,
        patch_history=state.patch_history,
        workspace=state.workspace,
    )
    return state


def write_case_card(state: WorkflowState) -> WorkflowState:
    CaseCardWriter().write(state)
    return state


def audit_patch_loop_finished(state: WorkflowState) -> bool:
    loop = state.workspace.get("audit_patch_loop", {})
    return bool(
        loop.get("finished")
        and loop.get("policy_version") == AUDIT_PATCH_LOOP_POLICY_VERSION
    )


def _has_pending_calibrated_patch(state: WorkflowState) -> bool:
    raw_batch = state.workspace.get("calibrated_patch_batch")
    if raw_batch is None:
        return False
    batch_id = raw_batch.get("batch_id") if isinstance(raw_batch, dict) else None
    if not isinstance(batch_id, str) or not batch_id:
        # Invalid input must reach PatchExecutor and fail closed instead of being
        # silently skipped by a passed audit.
        return True
    consumed = state.workspace.get("patch_executor", {}).get(
        "calibrated_batches", []
    )
    return not any(
        isinstance(record, dict) and record.get("batch_id") == batch_id
        for record in consumed
    )


def _audit_patch_finished(state: WorkflowState) -> bool:
    return audit_patch_loop_finished(state)


def _finish_audit_patch(state: WorkflowState, reason: str) -> None:
    loop_workspace = state.workspace.setdefault("audit_patch_loop", {})
    loop_workspace["policy_version"] = AUDIT_PATCH_LOOP_POLICY_VERSION
    loop_workspace["finished"] = True
    loop_workspace["stop_reason"] = reason


def _patch_relevant_state(state: WorkflowState) -> dict[str, object]:
    return {
        "unit_medication_state": [
            {
                "unit_id": decision.unit_id,
                "recommended_drugs": decision.recommended_drugs,
                "avoided_drugs": decision.avoided_drugs,
            }
            for decision in state.unit_decisions
        ],
        "merged_decision": (
            state.merged_decision.model_dump(mode="json")
            if state.merged_decision is not None
            else None
        ),
    }


def default_tool_registry() -> ToolRegistry:
    settings = get_settings()
    if settings.use_mock_tools:
        return default_mock_tool_registry()
    return default_clinical_tool_registry()


# Backward-compatible private aliases retained for existing internal callers.
_audit_patch_loop = run_audit_patch_loop
_default_tool_registry = default_tool_registry
