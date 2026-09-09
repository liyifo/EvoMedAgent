from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Literal, cast

from clinical_agent.config.settings import get_settings
from clinical_agent.data.loaders import load_records, resolve_records_path
from clinical_agent.evolver.settings import EvolverSettings, get_evolver_settings
from clinical_agent.evolver.provenance import artifact_provenance, write_memory_provenance
from clinical_agent.llm.client import LLMClient
from clinical_agent.llm.prompt_catalog import load_prompt
from clinical_agent.modules.patient_state_constructor import PatientStateConstructor
from clinical_agent.modules.planner import _entity_prompt_list, _planner_clinical_summary, _planner_history
from clinical_agent.schemas.evolve import (
    BootstrapCaseAnalysis,
    BootstrapMemoryBuildResult,
    DrugEntityAttribution,
    LabelAwareBootstrapOutput,
    LabelDrugAttribution,
)
from clinical_agent.schemas.memory import (
    ExperientialConditions,
    ExperientialRule,
    PreferenceAction,
    RuleEntityCondition,
)
from clinical_agent.schemas.patient import PatientState
from clinical_agent.schemas.tools import (
    AgentToolRequest,
    AgentToolUsePlan,
    ToolCallRecord,
    ToolCallStatus,
    ToolResult,
)
from clinical_agent.tools.argument_enrichment import enrich_tool_arguments
from clinical_agent.tools.clinical_tools import default_clinical_tool_registry
from clinical_agent.tools.mock_tools import default_mock_tool_registry
from clinical_agent.tools.registry import ToolRegistry


BOOTSTRAP_SYSTEM_PROMPT = load_prompt("evolution/bootstrap.md")


class BootstrapValidationError(ValueError):
    """Raised when Phase-1 bootstrap LLM output violates the contract."""


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


class LabelDrivenBootstrapper:
    """Build an initial memory file from labeled training records without running the main pipeline."""

    def __init__(
        self,
        *,
        settings: EvolverSettings | None = None,
        llm_client: LLMClient | None = None,
        tool_registry: ToolRegistry | None = None,
    ) -> None:
        self.settings = settings or get_evolver_settings()
        self.llm_client = llm_client
        self.tool_registry = tool_registry

    def build(
        self,
        *,
        records_path: str | Path,
        dataset_name: str,
        learning_split: Literal["train", "all"] = "all",
        output_memory_path: str | Path | None = None,
        tool_registry: ToolRegistry | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> BootstrapMemoryBuildResult:
        records = load_records(records_path)
        resolved_tool_registry = tool_registry or self.tool_registry or _default_bootstrap_tool_registry()
        split_stop = int(len(records) * 0.66) if learning_split == "train" else len(records)
        max_records = self.settings.bootstrap_max_records
        selected_stop = min(split_stop, max_records) if max_records is not None else split_stop
        selected_records = records[:selected_stop]
        existing_analyses: dict[int, BootstrapCaseAnalysis] = {}
        constructor = PatientStateConstructor(dataset_name=dataset_name)
        for index, analysis in _load_existing_case_outputs(
            self.settings.bootstrap_case_output_dir,
            enabled=self.settings.bootstrap_resume,
        ).items():
            if index >= len(selected_records) or analysis.bootstrap_version < 2:
                continue
            try:
                patient_state = constructor.build(
                    selected_records[index],
                    record_index=index,
                )
                _validate_bootstrap_analysis(
                    analysis,
                    patient_state=patient_state,
                )
            except (BootstrapValidationError, TypeError, ValueError):
                continue
            existing_analyses[index] = analysis
        analyses_by_index: dict[int, BootstrapCaseAnalysis] = dict(existing_analyses)
        failures: list[dict[str, Any]] = []
        skipped_cases = 0
        tasks = [
            (index, raw_record)
            for index, raw_record in enumerate(selected_records)
            if index not in analyses_by_index
        ]

        def consume_and_report(result: dict[str, Any]) -> None:
            nonlocal skipped_cases
            skipped_cases += _consume_record_result(
                result,
                analyses_by_index=analyses_by_index,
                failures=failures,
                case_output_dir=self.settings.bootstrap_case_output_dir,
            )
            if progress_callback is None:
                return
            try:
                progress_callback(
                    {
                        "total_cases": len(selected_records),
                        "completed_cases": len(analyses_by_index) + skipped_cases + len(failures),
                        "successful_cases": len(analyses_by_index),
                        "failed_cases": len(failures),
                        "skipped_cases": skipped_cases,
                        "resumed_cases": len(existing_analyses),
                        "last_result": {
                            "index": result.get("index"),
                            "status": result.get("status"),
                            "reason": result.get("reason"),
                            "error_type": result.get("error_type"),
                            "error": result.get("error"),
                            "elapsed_seconds": result.get("elapsed_seconds"),
                        },
                    }
                )
            except Exception:
                # Progress reporting must never interrupt a long bootstrap run.
                return

        if progress_callback is not None:
            consume_start = {
                "total_cases": len(selected_records),
                "completed_cases": len(existing_analyses),
                "successful_cases": len(existing_analyses),
                "failed_cases": 0,
                "skipped_cases": 0,
                "resumed_cases": len(existing_analyses),
                "last_result": None,
            }
            try:
                progress_callback(consume_start)
            except Exception:
                pass

        max_workers = max(1, self.settings.bootstrap_max_workers)
        if max_workers == 1:
            for index, raw_record in tasks:
                result = self._process_record(
                    raw_record,
                    dataset_name=dataset_name,
                    index=index,
                    tool_registry=resolved_tool_registry,
                )
                consume_and_report(result)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(
                        self._process_record,
                        raw_record,
                        dataset_name=dataset_name,
                        index=index,
                        tool_registry=resolved_tool_registry,
                    )
                    for index, raw_record in tasks
                ]
                for future in as_completed(futures):
                    consume_and_report(future.result())

        analyses = [analysis for _, analysis in sorted(analyses_by_index.items())]
        memory_payload = _build_memory_payload(analyses, settings=self.settings)
        resolved_output_memory_path = Path(output_memory_path or self.settings.bootstrap_output_memory_path)
        resolved_output_memory_path.parent.mkdir(parents=True, exist_ok=True)
        records_input_provenance = artifact_provenance(
            {"records": resolve_records_path(records_path)}
        )
        resolved_output_memory_path.write_text(
            json.dumps(memory_payload, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
        bootstrap_kind = "bootstrap_train" if learning_split == "train" else "bootstrap"
        write_memory_provenance(
            resolved_output_memory_path,
            kind=bootstrap_kind,
            dataset_name=dataset_name,
            split=learning_split,
            case_count=len(selected_records),
            input_provenance=records_input_provenance,
        )
        if bootstrap_kind == "bootstrap_train":
            _write_json(
                resolved_output_memory_path.parent / "build_manifest.json",
                {
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "dataset_name": dataset_name,
                    "split": "train",
                    "split_policy": "sequential_66_17_17",
                    "record_count_total": len(records),
                    "included_index_start": 0,
                    "included_index_end_exclusive": len(selected_records),
                    "included_case_count": len(selected_records),
                    "source_case_output_dir": str(
                        Path(self.settings.bootstrap_case_output_dir).resolve()
                    ),
                    "memory_path": str(resolved_output_memory_path.resolve()),
                    "memory_sha256": hashlib.sha256(
                        resolved_output_memory_path.read_bytes()
                    ).hexdigest(),
                    "input_provenance": records_input_provenance,
                },
            )

        resolved_failed_cases_path = self.settings.bootstrap_failed_cases_path
        if resolved_failed_cases_path is not None:
            _write_failed_cases(resolved_failed_cases_path, failures)

        return BootstrapMemoryBuildResult(
            processed_cases=len(selected_records),
            used_label_cases=len(analyses),
            output_memory_path=str(resolved_output_memory_path),
            candidate_entry_count=_count_memory_entries(memory_payload.get("candidate_store", {})),
            experiential_rule_count=_count_memory_entries(memory_payload.get("experiential_store", {})),
            skipped_cases=skipped_cases,
            failed_cases=len(failures),
            failed_cases_path=str(resolved_failed_cases_path) if resolved_failed_cases_path is not None else None,
            warnings=_bootstrap_warnings(analyses, failures),
        )

    def _process_record(
        self,
        raw_record: Any,
        *,
        dataset_name: str,
        index: int,
        tool_registry: ToolRegistry,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        constructor = PatientStateConstructor(dataset_name=dataset_name)
        try:
            patient_state = constructor.build(raw_record, record_index=index)
            true_medications = list(patient_state.current_medications)
            if not true_medications:
                return {
                    "status": "skipped",
                    "index": index,
                    "reason": "no_label_medications",
                    "elapsed_seconds": time.perf_counter() - started,
                }
            analysis = self._analyze_labeled_case(
                patient_state,
                true_medications=true_medications,
                record_index=index,
                tool_registry=tool_registry,
            )
            return {
                "status": "ok",
                "index": index,
                "analysis": analysis,
                "elapsed_seconds": time.perf_counter() - started,
            }
        except Exception as exc:
            return {
                "status": "failed",
                "index": index,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "elapsed_seconds": time.perf_counter() - started,
            }

    def _analyze_labeled_case(
        self,
        patient_state: PatientState,
        *,
        true_medications: list[str],
        record_index: int,
        tool_registry: ToolRegistry,
    ) -> BootstrapCaseAnalysis:
        output, tool_calls, tool_results = self._generate_label_aware_output(
            patient_state,
            true_medications=true_medications,
            record_index=record_index,
            tool_registry=tool_registry,
        )
        return BootstrapCaseAnalysis(
            case_id=f"bootstrap-{patient_state.patient_id}-{patient_state.visit_id}",
            patient_id=patient_state.patient_id,
            visit_id=patient_state.visit_id,
            dataset_name=patient_state.dataset_name,
            diagnoses=list(patient_state.diagnosis_names),
            procedures=list(patient_state.procedure_names),
            true_medications=true_medications,
            drug_attributions=output.drug_attributions,
            tool_calls=tool_calls,
            tool_results=tool_results,
            bootstrap_version=2,
        )

    def _run_optional_tools(
        self,
        *,
        patient_state: PatientState,
        true_medications: list[str],
        record_index: int,
        tool_registry: ToolRegistry,
        llm_client: LLMClient,
    ) -> tuple[list[ToolCallRecord], list[ToolResult]]:
        return _run_optional_tools_impl(
            settings=self.settings,
            llm_client=llm_client,
            patient_state=patient_state,
            true_medications=true_medications,
            record_index=record_index,
            tool_registry=tool_registry,
        )

    def _generate_label_aware_output(
        self,
        patient_state: PatientState,
        *,
        true_medications: list[str],
        record_index: int,
        tool_registry: ToolRegistry,
    ) -> tuple[LabelAwareBootstrapOutput, list[ToolCallRecord], list[ToolResult]]:
        llm_client = self.llm_client or LLMClient(
            structured_mock_factory=lambda system_prompt, user_prompt, schema: _mock_bootstrap_output(
                patient_state,
                true_medications=true_medications,
            )
        )
        tool_calls, tool_results = self._run_optional_tools(
            patient_state=patient_state,
            true_medications=true_medications,
            record_index=record_index,
            tool_registry=tool_registry,
            llm_client=llm_client,
        )
        base_prompt = build_bootstrap_user_prompt(
            patient_state,
            true_medications=true_medications,
            tool_results=tool_results,
        )
        prompt = base_prompt
        attempts = max(1, self.settings.bootstrap_validation_retries + 1)
        last_error: Exception | None = None

        for attempt in range(1, attempts + 1):
            raw_output = llm_client.generate_structured(
                BOOTSTRAP_SYSTEM_PROMPT,
                prompt,
                LabelAwareBootstrapOutput,
            )
            output = raw_output if isinstance(raw_output, LabelAwareBootstrapOutput) else LabelAwareBootstrapOutput.model_validate(raw_output)
            try:
                _validate_label_attributions(
                    output,
                    patient_state=patient_state,
                    true_medications=true_medications,
                )
                return output, tool_calls, tool_results
            except BootstrapValidationError as exc:
                last_error = exc
                prompt = (
                    base_prompt
                    + "\n\nThe previous attribution output failed semantic validation. "
                    "Correct only the JSON content and satisfy every rule.\n"
                    f"Validation error: {exc}"
                )

        raise BootstrapValidationError(
            f"Label-aware bootstrap output failed validation after {attempts} attempts: {last_error}"
        )


def build_bootstrap_user_prompt(
    patient_state: PatientState,
    *,
    true_medications: list[str],
    tool_results: list[ToolResult] | None = None,
) -> str:
    context = {
        "demographics": patient_state.demographics,
        "current_visit": {
            "diagnoses": _entity_prompt_list(patient_state.diagnoses),
            "procedures": _entity_prompt_list(patient_state.procedures),
            "labs": patient_state.labs[:50],
            "clinical_summary": _planner_clinical_summary(patient_state.notes_summary),
        },
        "history": _planner_history(patient_state.medication_history),
        "true_medications": true_medications,
        "supplemental_tool_results": [
            result.model_dump(mode="json") for result in (tool_results or [])
        ],
    }
    return (
        "Map true medication labels to the current visit diagnoses/procedures.\n"
        "This is an attribution task, not medication recommendation.\n"
        "Use only current diagnoses/procedures and true medication names exactly. Do not create problem units.\n"
        "Supplemental tool results are reference context only; they may be incomplete or noisy.\n"
        "Patient context and medication labels:\n"
        f"{json.dumps(context, ensure_ascii=True, default=str)}"
    )


def _default_bootstrap_tool_registry() -> ToolRegistry:
    return default_mock_tool_registry() if get_settings().use_mock_tools else default_clinical_tool_registry()


def _bootstrap_allowed_tools(tool_registry: ToolRegistry) -> list[str]:
    allowed = {
        "medical_entity_resolver",
        "similar_case_retriever",
        "biomedical_knowledge_retriever",
    }
    return [name for name in tool_registry.tool_names if name in allowed]


def _tool_request_key(request: AgentToolRequest) -> str:
    return json.dumps(
        {"tool_name": request.tool_name, "arguments": request.arguments.to_tool_arguments()},
        ensure_ascii=True,
        sort_keys=True,
        default=str,
    )


def _run_bootstrap_tool(
    tool_registry: ToolRegistry,
    request: AgentToolRequest,
    *,
    patient_state: PatientState,
    record_index: int,
) -> tuple[ToolCallRecord, ToolResult]:
    requested_arguments = request.arguments.to_tool_arguments()
    enriched_arguments = enrich_tool_arguments(
        request.tool_name,
        requested_arguments,
        patient_state=patient_state,
        workspace={"record_index": record_index},
    )
    visible_arguments = (
        requested_arguments
        if request.tool_name == "similar_case_retriever"
        else enriched_arguments
    )
    try:
        result = cast(ToolResult, tool_registry.run_tool(request.tool_name, enriched_arguments))
        record = ToolCallRecord(
            tool_name=request.tool_name,
            arguments=visible_arguments,
            result_summary=result.content,
            status=ToolCallStatus.SUCCEEDED if result.success else ToolCallStatus.FAILED,
            error=result.error,
        )
    except Exception as exc:
        result = ToolResult(
            tool_name=request.tool_name,
            success=False,
            content={},
            error=str(exc),
        )
        record = ToolCallRecord(
            tool_name=request.tool_name,
            arguments=visible_arguments,
            result_summary={},
            status=ToolCallStatus.FAILED,
            error=str(exc),
        )
    return record, result


def _plan_bootstrap_tool_use(
    *,
    llm_client: LLMClient,
    patient_state: PatientState,
    true_medications: list[str],
    tool_registry: ToolRegistry,
    allowed_tools: list[str],
    previous_tool_results: list[ToolResult],
    round_index: int,
    max_rounds: int,
    max_requests_this_round: int,
) -> AgentToolUsePlan:
    round_instruction = (
        f"This is round 1 of {max_rounds}. You may request up to {max_requests_this_round} "
        "complementary tools if each can materially improve attribution."
        if round_index == 1
        else f"This is follow-up round {round_index} of {max_rounds}. After reviewing "
        f"previous_tool_results, request up to {max_requests_this_round} focused tool(s) only "
        "for newly unresolved attribution questions."
    )
    prompt = {
        "agent": "label_bootstrapper",
        "task": (
            "Decide whether bounded supplemental tools are needed before mapping known "
            "medication labels to current-visit diagnoses/procedures. "
            f"{round_instruction} Use only available_tools. Request a tool only if its "
            "result could change an entity relation, attribution_confidence, rationale, "
            "or uncertainty_reasons. Do not request tools to discover or recommend drugs. "
            "Set enough_to_decide=true when no decision-impactful tool is needed."
        ),
        "available_tools": tool_registry.tool_metadata(allowed_tools),
        "patient_context": {
            "demographics": patient_state.demographics,
            "current_diagnoses": _entity_prompt_list(patient_state.diagnoses),
            "current_procedures": _entity_prompt_list(patient_state.procedures),
            "labs": patient_state.labs[:50],
            "clinical_summary": _planner_clinical_summary(patient_state.notes_summary),
            "history": _planner_history(patient_state.medication_history),
            "true_medications": true_medications,
        },
        "previous_tool_results": [
            result.model_dump(mode="json") for result in previous_tool_results
        ],
    }
    plan = llm_client.generate_structured(
        load_prompt("pipeline/tool_planner.md"),
        json.dumps(prompt, ensure_ascii=True, default=str),
        AgentToolUsePlan,
    )
    parsed = cast(AgentToolUsePlan, plan)
    allowed = set(allowed_tools)
    return parsed.model_copy(
        update={
            "requests": [
                request
                for request in parsed.requests[:max_requests_this_round]
                if request.tool_name in allowed
            ]
        }
    )


def _bootstrap_tool_client(
    llm_client: LLMClient,
    settings: EvolverSettings,
    tool_registry: ToolRegistry,
) -> bool:
    return (
        settings.bootstrap_enable_tool_use
        and not llm_client.use_mock
        and bool(_bootstrap_allowed_tools(tool_registry))
    )


def _run_optional_tools_impl(
    *,
    settings: EvolverSettings,
    llm_client: LLMClient,
    patient_state: PatientState,
    true_medications: list[str],
    record_index: int,
    tool_registry: ToolRegistry,
) -> tuple[list[ToolCallRecord], list[ToolResult]]:
    if not _bootstrap_tool_client(llm_client, settings, tool_registry):
        return [], []
    allowed_tools = _bootstrap_allowed_tools(tool_registry)
    calls: list[ToolCallRecord] = []
    results: list[ToolResult] = []
    seen_requests: set[str] = set()
    for round_index in range(1, settings.bootstrap_max_tool_rounds + 1):
        limit = (
            settings.bootstrap_max_initial_tool_requests
            if round_index == 1
            else settings.bootstrap_max_followup_tool_requests_per_round
        )
        try:
            plan = _plan_bootstrap_tool_use(
                llm_client=llm_client,
                patient_state=patient_state,
                true_medications=true_medications,
                tool_registry=tool_registry,
                allowed_tools=allowed_tools,
                previous_tool_results=results,
                round_index=round_index,
                max_rounds=settings.bootstrap_max_tool_rounds,
                max_requests_this_round=limit,
            )
        except Exception:
            break
        if not plan.requests:
            break
        executed_any = False
        for request in plan.requests:
            request_key = _tool_request_key(request)
            if request_key in seen_requests:
                continue
            seen_requests.add(request_key)
            call, result = _run_bootstrap_tool(
                tool_registry,
                request,
                patient_state=patient_state,
                record_index=record_index,
            )
            calls.append(call)
            results.append(result)
            executed_any = True
        if not executed_any or plan.enough_to_decide:
            break
    return calls, results


def _validate_label_attributions(
    output: LabelAwareBootstrapOutput,
    *,
    patient_state: PatientState,
    true_medications: list[str],
) -> None:
    expected_drugs = set(true_medications)
    expected_diagnoses = set(patient_state.diagnosis_names)
    expected_procedures = set(patient_state.procedure_names)
    has_target_entities = bool(expected_diagnoses or expected_procedures)
    observed_drugs: set[str] = set()

    if not output.drug_attributions:
        raise BootstrapValidationError("Every true medication must have one attribution object.")

    for drug_attribution in output.drug_attributions:
        drug_name = drug_attribution.drug_name
        if drug_name not in expected_drugs:
            raise BootstrapValidationError(
                f"Drug attribution contains medication not present in true labels: {drug_name!r}."
            )
        if drug_name in observed_drugs:
            raise BootstrapValidationError(
                f"Each true medication must appear exactly once; duplicate: {drug_name!r}."
            )
        if has_target_entities and not drug_attribution.attributions:
            raise BootstrapValidationError(
                f"Drug attribution for {drug_name!r} must include at least one entity relation."
            )

        observed_links: set[tuple[str, str]] = set()
        for relation in drug_attribution.attributions:
            relation_key = (relation.entity_type, relation.entity_name)
            if relation_key in observed_links:
                raise BootstrapValidationError(
                    f"Duplicate entity relation for {drug_name!r}: {relation_key!r}."
                )
            observed_links.add(relation_key)
            if relation.entity_type == "diagnosis" and relation.entity_name not in expected_diagnoses:
                raise BootstrapValidationError(
                    f"Drug attribution contains unknown diagnosis: {relation.entity_name!r}."
                )
            if relation.entity_type == "procedure" and relation.entity_name not in expected_procedures:
                raise BootstrapValidationError(
                    f"Drug attribution contains unknown procedure: {relation.entity_name!r}."
                )
            if relation.attribution_confidence != "high" and not relation.uncertainty_reasons:
                raise BootstrapValidationError(
                    f"Non-high relation for {drug_name!r} and {relation.entity_name!r} "
                    "must include uncertainty_reasons."
                )
        observed_drugs.add(drug_name)

    missing = expected_drugs - observed_drugs
    if missing:
        raise BootstrapValidationError(
            f"Every true medication must be attributed; missing: {sorted(missing)}."
        )


def _validate_bootstrap_analysis(
    analysis: BootstrapCaseAnalysis,
    *,
    patient_state: PatientState,
) -> None:
    expected_identity = (
        f"bootstrap-{patient_state.patient_id}-{patient_state.visit_id}",
        patient_state.patient_id,
        patient_state.visit_id,
        patient_state.dataset_name,
    )
    actual_identity = (
        analysis.case_id,
        analysis.patient_id,
        analysis.visit_id,
        analysis.dataset_name,
    )
    if actual_identity != expected_identity:
        raise BootstrapValidationError(
            "Persisted bootstrap case identity does not match the source record."
        )
    if analysis.diagnoses != patient_state.diagnosis_names:
        raise BootstrapValidationError(
            "Persisted bootstrap diagnoses do not match the source record."
        )
    if analysis.procedures != patient_state.procedure_names:
        raise BootstrapValidationError(
            "Persisted bootstrap procedures do not match the source record."
        )
    if analysis.true_medications != patient_state.current_medications:
        raise BootstrapValidationError(
            "Persisted bootstrap labels do not match the source record."
        )
    _validate_label_attributions(
        LabelAwareBootstrapOutput(drug_attributions=analysis.drug_attributions),
        patient_state=patient_state,
        true_medications=analysis.true_medications,
    )


def _mock_bootstrap_output(
    patient_state: PatientState,
    *,
    true_medications: list[str],
) -> LabelAwareBootstrapOutput:
    if patient_state.diagnosis_names:
        fallback_type = "diagnosis"
        fallback_name = patient_state.diagnosis_names[0]
    elif patient_state.procedure_names:
        fallback_type = "procedure"
        fallback_name = patient_state.procedure_names[0]
    else:
        fallback_type = None
        fallback_name = None
    relations = (
        [
            DrugEntityAttribution(
                entity_type=fallback_type,
                entity_name=fallback_name,
                attribution_confidence="medium",
                rationale="Mock relation to the first available clinical entity.",
                uncertainty_reasons=["Mock output does not use clinical reasoning."],
            )
        ]
        if fallback_type is not None and fallback_name is not None
        else []
    )
    return LabelAwareBootstrapOutput(
        drug_attributions=[
            LabelDrugAttribution(
                drug_name=drug,
                attributions=relations,
            )
            for drug in true_medications
        ],
    )


def _build_memory_payload(
    analyses: list[BootstrapCaseAnalysis],
    *,
    settings: EvolverSettings,
) -> dict[str, Any]:
    diagnosis_counts: dict[str, Counter[str]] = defaultdict(Counter)
    procedure_counts: dict[str, Counter[str]] = defaultdict(Counter)
    experiential_diagnosis_counts: dict[str, Counter[str]] = defaultdict(Counter)
    experiential_procedure_counts: dict[str, Counter[str]] = defaultdict(Counter)
    diagnosis_case_ids: dict[str, set[str]] = defaultdict(set)
    procedure_case_ids: dict[str, set[str]] = defaultdict(set)
    seen_candidate_links: set[tuple[str, str, str, str]] = set()
    seen_experiential_links: set[tuple[str, str, str, str]] = set()

    for analysis in analyses:
        attributed_diagnoses = {
            relation.entity_name
            for drug_attribution in analysis.drug_attributions
            for relation in drug_attribution.attributions
            if relation.entity_type == "diagnosis"
        }
        attributed_procedures = {
            relation.entity_name
            for drug_attribution in analysis.drug_attributions
            for relation in drug_attribution.attributions
            if relation.entity_type == "procedure"
        }
        for diagnosis in analysis.diagnoses or sorted(attributed_diagnoses):
            diagnosis_case_ids[diagnosis].add(analysis.case_id)
        for procedure in analysis.procedures or sorted(attributed_procedures):
            procedure_case_ids[procedure].add(analysis.case_id)

        for drug_attribution in analysis.drug_attributions:
            for relation in drug_attribution.attributions:
                seen_key = (
                    analysis.case_id,
                    relation.entity_type,
                    relation.entity_name,
                    drug_attribution.drug_name,
                )
                candidate_counts = (
                    diagnosis_counts
                    if relation.entity_type == "diagnosis"
                    else procedure_counts
                )
                experiential_counts = (
                    experiential_diagnosis_counts
                    if relation.entity_type == "diagnosis"
                    else experiential_procedure_counts
                )
                if seen_key not in seen_candidate_links:
                    candidate_counts[relation.entity_name][drug_attribution.drug_name] += 1
                    seen_candidate_links.add(seen_key)
                if (
                    _attribution_meets_threshold(
                        relation.attribution_confidence,
                        settings.bootstrap_min_attribution_confidence,
                    )
                    and seen_key not in seen_experiential_links
                ):
                    experiential_counts[relation.entity_name][drug_attribution.drug_name] += 1
                    seen_experiential_links.add(seen_key)

    diagnosis_case_counts = Counter({key: len(case_ids) for key, case_ids in diagnosis_case_ids.items()})
    procedure_case_counts = Counter({key: len(case_ids) for key, case_ids in procedure_case_ids.items()})
    candidate_store = {
        "source_a_data": {
            "diagnosis": _candidate_entries_by_key(diagnosis_counts),
            "procedure": _candidate_entries_by_key(procedure_counts),
        },
        "metadata": {
            "source_a_data": {
                "diagnosis": _candidate_metadata_by_key(
                    experiential_diagnosis_counts,
                    diagnosis_case_counts,
                ),
                "procedure": _candidate_metadata_by_key(
                    experiential_procedure_counts,
                    procedure_case_counts,
                ),
            },
        },
    }
    experiential_store = {
        "diagnosis": _experiential_rules_by_key(
            experiential_diagnosis_counts,
            diagnosis_case_counts,
            settings=settings,
        ),
        "procedure": _experiential_rules_by_key(
            experiential_procedure_counts,
            procedure_case_counts,
            settings=settings,
            key_type="procedure",
        ),
    }
    return {
        "candidate_store": candidate_store,
        "experiential_store": experiential_store,
        "strategic_store": {"diagnosis": {}},
        "general_heuristics": {
            "planner": [],
            "subplan": [],
            "auditor": [],
            "patch": [],
        },
    }


_ATTRIBUTION_CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}


def _attribution_meets_threshold(value: str, threshold: str) -> bool:
    return _ATTRIBUTION_CONFIDENCE_RANK[value] >= _ATTRIBUTION_CONFIDENCE_RANK[threshold]


def _candidate_entries_by_key(
    counts_by_key: dict[str, Counter[str]],
) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for key, drug_counts in sorted(counts_by_key.items()):
        drugs = [drug for drug, _ in drug_counts.most_common()]
        if drugs:
            result[key] = drugs
    return result


def _candidate_metadata_by_key(
    counts_by_key: dict[str, Counter[str]],
    denominator_by_key: Counter[str],
) -> dict[str, dict[str, dict[str, int]]]:
    result: dict[str, dict[str, dict[str, int]]] = {}
    for key, drug_counts in sorted(counts_by_key.items()):
        denominator = int(denominator_by_key.get(key, 0))
        if denominator <= 0:
            continue
        metadata = {
            drug: {"support": int(support), "denominator": denominator}
            for drug, support in drug_counts.most_common()
        }
        if metadata:
            result[key] = metadata
    return result


def _experiential_rules_by_key(
    counts_by_key: dict[str, Counter[str]],
    denominator_by_key: Counter[str],
    *,
    settings: EvolverSettings,
    key_type: str = "diagnosis",
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for key, drug_counts in sorted(counts_by_key.items()):
        eligible_count = int(denominator_by_key.get(key, 0))
        if eligible_count <= 0:
            continue
        qualified = [
            (drug, support, support / eligible_count)
            for drug, support in drug_counts.items()
            if support >= settings.bootstrap_min_experiential_support
            and support / eligible_count >= settings.bootstrap_min_experiential_confidence
        ]
        qualified.sort(key=lambda item: (item[2], item[1], item[0]), reverse=True)
        rules = [
            ExperientialRule(
                rule_id=_bootstrap_experiential_rule_id(
                    key_type=key_type,
                    entity_name=key,
                    drug_name=drug,
                ),
                conditions=ExperientialConditions(
                    all_of=[RuleEntityCondition(entity_type=key_type, name=key)]
                ),
                preference_action=PreferenceAction.RANK_UP,
                source_regimen=[],
                target_regimen=[drug],
                eligible_count=eligible_count,
                support_count=support,
                contradiction_count=eligible_count - support,
                confidence=round(confidence, 4),
                rationale=f"Observed association with {key_type}: {key}.",
            ).model_dump(mode="json")
            for drug, support, confidence in qualified[: settings.bootstrap_experiential_top_k]
        ]
        if rules:
            result[key] = rules
    return result


def _consume_record_result(
    result: dict[str, Any],
    *,
    analyses_by_index: dict[int, BootstrapCaseAnalysis],
    failures: list[dict[str, Any]],
    case_output_dir: Path | None,
) -> int:
    status = result.get("status")
    if status == "ok":
        index = int(result["index"])
        analysis = result["analysis"]
        analyses_by_index[index] = analysis
        _write_case_output(case_output_dir, index=index, analysis=analysis)
        return 0
    if status == "skipped":
        return 1
    if status == "failed":
        failures.append(result)
        return 0
    failures.append({"status": "failed", "error": f"Unknown bootstrap result status: {status!r}", **result})
    return 0


def _load_existing_case_outputs(output_dir: Path | None, *, enabled: bool) -> dict[int, BootstrapCaseAnalysis]:
    if not enabled or output_dir is None or not output_dir.exists():
        return {}
    analyses: dict[int, BootstrapCaseAnalysis] = {}
    for path in sorted(output_dir.glob("case_*.json")):
        try:
            index = int(path.stem.removeprefix("case_"))
            analyses[index] = BootstrapCaseAnalysis.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            continue
    return analyses


def _write_case_output(output_dir: Path | None, *, index: int, analysis: BootstrapCaseAnalysis) -> None:
    if output_dir is None:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"case_{index:06d}.json"
    path.write_text(json.dumps(analysis.model_dump(mode="json"), ensure_ascii=True, indent=2), encoding="utf-8")


def _write_failed_cases(path: Path, failures: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for failure in failures:
            file.write(json.dumps(failure, ensure_ascii=True, default=str) + "\n")


def _count_memory_entries(store: dict[str, Any]) -> int:
    if isinstance(store, list):
        return len(store)
    if isinstance(store, dict):
        return sum(_count_memory_entries(value) for value in store.values())
    return 0


def _bootstrap_warnings(analyses: list[BootstrapCaseAnalysis], failures: list[dict[str, Any]]) -> list[str]:
    warnings: list[str] = []
    if not analyses:
        warnings.append("no_labeled_cases_used")
    if failures:
        warnings.append(f"bootstrap_failed_cases:{len(failures)}")
    return warnings



def _normalize(value: str) -> str:
    return " ".join(str(value).strip().casefold().split())


def _bootstrap_experiential_rule_id(
    *,
    key_type: str,
    entity_name: str,
    drug_name: str,
) -> str:
    identity = "\x1f".join((key_type, entity_name, drug_name, PreferenceAction.RANK_UP.value))
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    return (
        f"bootstrap-exp-{_slug(key_type)}-{_slug(entity_name)}-"
        f"{_slug(drug_name)}-rank-up-{digest}"
    )


def _slug(value: str) -> str:
    normalized = _normalize(value)
    chars = [char if char.isalnum() else "-" for char in normalized]
    slug = "".join(chars).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug[:80] or "unknown"
