from __future__ import annotations

import hashlib
import json
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Any, Callable

from pydantic import BaseModel

from clinical_agent.evolver.deterministic_updates import experiential_conditions_from_failure
from clinical_agent.evolver.evolution_groups import EvolutionGroup, build_evolution_groups
from clinical_agent.evolver.memory_materializer import memory_slice
from clinical_agent.evolver.settings import EvolverSettings, get_evolver_settings
from clinical_agent.llm.client import LLMClient
from clinical_agent.llm.prompt_catalog import load_prompt
from clinical_agent.schemas.evolve import (
    CandidateEvolutionDecisionOutput,
    CandidateMutationDraft,
    ExperientialEvolutionDecisionOutput,
    ExperientialConditionsDraft,
    ExperientialMemoryScope,
    ExperientialMutationDraft,
    ExperientialRuleDraft,
    RuleDemographicConditionDraft,
    GeneralHeuristicDraft,
    GeneralHeuristicEvolutionDecisionOutput,
    GeneralHeuristicMutationDraft,
    StrategicEvolutionDecisionOutput,
    StrategicMutationDraft,
    StrategicTemplateDraft,
    FailureType,
    MemoryLayer,
    MemoryMutation,
    MemoryMutationAction,
    MemoryUpdateProposal,
    ProposalActionType,
)
from clinical_agent.schemas.memory import (
    CandidateMedication,
    ExperientialConditions,
    ExperientialRule,
    PreferenceAction,
    StrategicTemplate,
)
from clinical_agent.schemas.planning import parse_problem_unit_anchor


EvolutionDecisionOutputType = (
    CandidateEvolutionDecisionOutput
    | ExperientialEvolutionDecisionOutput
    | StrategicEvolutionDecisionOutput
    | GeneralHeuristicEvolutionDecisionOutput
)


_GENERATION_CALL_WARNING_PREFIXES = (
    "evolution_batch_",
    "experiential_revision_batch_",
    "experiential_scope_revision_batch_",
)
_GENERATION_CONTRACT_FAILURE_PREFIXES = (
    "unknown_evolution_group_ignored:",
    "duplicate_evolution_group_decision_ignored:",
    "missing_evolution_group_decision:",
    "mutation_missing_for_proposal:",
    "experiential_revision_parent_missing:",
)


def unresolved_generation_warnings(warnings: list[str]) -> list[str]:
    """Return warnings that mean an LLM group was not handled completely.

    Rejected or deferred proposals are safe no-ops and remain available for
    audit, but they do not make a stage incomplete. Batch-call warnings are
    fatal only when the call itself failed.
    """

    unresolved = []
    for warning in warnings:
        failed_call = warning.startswith(_GENERATION_CALL_WARNING_PREFIXES) and (
            "_failed:" in warning
        )
        contract_failure = warning.startswith(
            _GENERATION_CONTRACT_FAILURE_PREFIXES
        )
        if failed_call or contract_failure:
            unresolved.append(warning)
    return unresolved

_EVOLUTION_OUTPUT_SCHEMAS: dict[MemoryLayer, type[BaseModel]] = {
    MemoryLayer.CANDIDATE: CandidateEvolutionDecisionOutput,
    MemoryLayer.EXPERIENTIAL: ExperientialEvolutionDecisionOutput,
    MemoryLayer.STRATEGIC: StrategicEvolutionDecisionOutput,
    MemoryLayer.GENERAL_HEURISTIC: GeneralHeuristicEvolutionDecisionOutput,
}


EVOLVER_SYSTEM_PROMPT = load_prompt("evolution/proposal.md")


_LAYER_TASK_POLICY = {
    MemoryLayer.CANDIDATE: (
        "Candidate updates may add only a medication explicitly identified as missing for the target "
        "entity in the supplied group."
    ),
    MemoryLayer.EXPERIENTIAL: (
        "Update machine-checkable, context-conditioned medication preference rules. Distinguish "
        "anchor_general (the anchor's baseline treatment), anchor_joint_for_target (how the target "
        "entity changes anchor treatment), target_general (the target's own baseline treatment), "
        "and drug_pair (explicit pair-specific safety memory). Each source_regimen or target_regimen "
        "is one jointly used medication set; alternatives require separate rules. Use rank_up when "
        "the target regimen is preferred independently of any current source regimen. Use replace for "
        "a source-dependent regimen transition; source/target overlap is retained, source-only drugs "
        "are removed, and target-only drugs are added. Use a supplied "
        "affected_regimen only for that exact supported combination. A group may contain varying values "
        "of one coarse condition or linked missing/extra gaps for one regimen. Keep only stable, "
        "decision-relevant conditions; split genuinely distinct subtypes. Respect selection_direction: "
        "missing adds/ranks up, extra avoids/ranks down, and mixed regimen gaps replace extra-only drugs "
        "with missing-only drugs. "
        "Representative failure clinical_factors retain case-specific values for interpretation; rule clinical_factors "
        "must keep only stable abnormal-lab, allergy, and historical-medication names for coarse matching. "
        "unit_roles may use only roles supplied by representative failures and should be nonempty only "
        "when the unit's functional role materially qualifies the medication preference. "
        "Do not invent exact lab thresholds or temporal conditions. Compare against "
        "current rules and choose add, refine, split, merge, delete, or retire as warranted. "
        "Support, contradiction, and confidence statistics are recalculated from labeled CaseCards."
    ),
    MemoryLayer.STRATEGIC: (
        "Build or monotonically improve the medication-selection reasoning workflow for this anchor. "
        "The primary objective is accurate prediction of the medication set used during the target "
        "hospitalization: improve both recall of indicated medications and precision by avoiding unsupported "
        "ones. Convert current experiential rules into an ordered reasoning process and use supplied reasoning "
        "failures as corrections when present. Treat current strategic templates as previously supported "
        "memory: preserve every still-valid requirement and add, refine, split, or merge only when supported. "
        "Failure labels and benchmark medications are training supervision, not future runtime features. The "
        "workflow must be executable from prediction-time diagnoses, procedures, demographics, abnormal-lab "
        "names, allergies, pre-admission or historical medications, and the supplied admission-context note. "
        "Do not require confirmation of medication administration, continuation, ordering, prescription, or "
        "exposure later in the target hospitalization; infer the medication set from the available clinical "
        "state. Medication use explicitly present in the supplied admission context remains valid evidence. "
        "If the current template already expresses the best supported workflow, return no_change. DDI evidence "
        "is a secondary safety constraint and must not override medication-set accuracy merely because drugs "
        "used sequentially during one hospitalization could interact if given simultaneously. Do not invent "
        "timing, dose, patient facts, or medications, and do not encode a fixed medication recommendation in "
        "the strategy. Delete and retire are not allowed; defer when evidence cannot support a durable workflow."
    ),
    MemoryLayer.GENERAL_HEURISTIC: (
        "Update only broadly reusable behavior heuristics for the named pipeline module. Treat current "
        "heuristics as previously supported behavior: add a distinct reusable instruction, or refine/split/"
        "merge only supplied existing texts while preserving still-valid prior guidance and covering the "
        "current observations. Delete and retire are not allowed; defer when support conflicts. Each group "
        "is one independent behavior category: do not merge evidence across categories or turn a case-specific "
        "clinical fact into a global module rule. Return complete standalone sentences and never "
        "weaken the target module candidate boundary, safety contract, or output schema. Benchmark labels are "
        "training supervision only: never instruct a runtime module to inspect later target-hospitalization "
        "medication administration, continuation, orders, prescriptions, or exposure."
    ),
}


EXPERIENTIAL_REPAIR_SYSTEM_PROMPT = load_prompt("evolution/experiential_repair.md")


EXPERIENTIAL_SCOPE_REPAIR_SYSTEM_PROMPT = load_prompt("evolution/scope_repair.md")


def _timed_call(
    call: Callable[..., Any], *args: Any
) -> tuple[Any | None, Exception | None, float]:
    started = time.perf_counter()
    try:
        return call(*args), None, time.perf_counter() - started
    except Exception as exc:
        return None, exc, time.perf_counter() - started


def _replace_exact_strings(value: Any, replacements: dict[str, str]) -> Any:
    """Replace opaque identifiers without altering surrounding clinical text."""
    if isinstance(value, str):
        return replacements.get(value, value)
    if isinstance(value, list):
        return [_replace_exact_strings(item, replacements) for item in value]
    if isinstance(value, tuple):
        return tuple(_replace_exact_strings(item, replacements) for item in value)
    if isinstance(value, dict):
        return {
            key: _replace_exact_strings(item, replacements)
            for key, item in value.items()
        }
    return value


@dataclass(frozen=True)
class _PreparedCall:
    system_prompt: str
    serialized_prompt: str
    output_schema: type[BaseModel]
    checkpoint_path: Path | None
    expected_group_keys: tuple[str, ...] = ()
    prompt_group_keys: tuple[str, ...] = ()
    group_key_aliases: tuple[tuple[str, str], ...] = ()
    legacy_checkpoint_paths: tuple[Path, ...] = ()


class ProposalGenerator:
    """Turn complete EvolutionGroups into explicit memory mutations."""

    def __init__(
        self,
        *,
        settings: EvolverSettings | None = None,
        llm_client: LLMClient | None = None,
        checkpoint_dir: str | Path | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.settings = settings or get_evolver_settings()
        self.llm_client = llm_client or LLMClient()
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self.progress_callback = progress_callback

    def _progress_plan(self, phase: str, total: int, *, cached: int = 0) -> None:
        if self.progress_callback is not None:
            self.progress_callback(
                {
                    "event": "batch_plan",
                    "phase": phase,
                    "total": total,
                    "cached": cached,
                }
            )

    def _progress_result(
        self,
        *,
        phase: str,
        index: int,
        total: int,
        status: str,
        elapsed_seconds: float,
        error: Exception | None = None,
    ) -> None:
        if self.progress_callback is None:
            return
        payload: dict[str, Any] = {
            "event": "batch_result",
            "phase": phase,
            "index": index,
            "total": total,
            "task": f"{phase}:{index + 1}/{total}",
            "status": status,
            "elapsed_seconds": elapsed_seconds,
        }
        if error is not None:
            payload.update(
                {"error_type": type(error).__name__, "error": str(error)}
            )
        self.progress_callback(payload)

    def _prepare_call(
        self,
        *,
        namespace: str,
        system_prompt: str,
        prompt: dict[str, Any],
        output_schema: type[BaseModel],
        expected_group_keys: tuple[str, ...] = (),
    ) -> _PreparedCall:
        legacy_serialized_prompt = json.dumps(
            prompt, ensure_ascii=True, default=str
        )
        group_key_aliases = tuple(
            (f"group_{index:03d}", group_key)
            for index, group_key in enumerate(expected_group_keys, start=1)
        )
        prompt_group_keys = tuple(alias for alias, _ in group_key_aliases)
        if group_key_aliases:
            internal_to_alias = {
                internal: alias for alias, internal in group_key_aliases
            }
            prompt = _replace_exact_strings(
                deepcopy(prompt), internal_to_alias
            )
            prompt["group_key_contract"] = (
                "group_key is the short opaque identifier supplied with each "
                "EvolutionGroup. Copy it exactly; do not expand, interpret, or "
                "rewrite it."
            )
        serialized_prompt = json.dumps(prompt, ensure_ascii=True, default=str)
        checkpoint_path = None
        legacy_checkpoint_paths: tuple[Path, ...] = ()
        if self.checkpoint_dir is not None:
            checkpoint_path = self._checkpoint_path(
                namespace=namespace,
                output_schema=output_schema,
                system_prompt=system_prompt,
                serialized_prompt=serialized_prompt,
            )
            if legacy_serialized_prompt != serialized_prompt:
                legacy_checkpoint_paths = (
                    self._checkpoint_path(
                        namespace=namespace,
                        output_schema=output_schema,
                        system_prompt=system_prompt,
                        serialized_prompt=legacy_serialized_prompt,
                    ),
                )
        return _PreparedCall(
            system_prompt=system_prompt,
            serialized_prompt=serialized_prompt,
            output_schema=output_schema,
            checkpoint_path=checkpoint_path,
            expected_group_keys=expected_group_keys,
            prompt_group_keys=prompt_group_keys,
            group_key_aliases=group_key_aliases,
            legacy_checkpoint_paths=legacy_checkpoint_paths,
        )

    def _checkpoint_path(
        self,
        *,
        namespace: str,
        output_schema: type[BaseModel],
        system_prompt: str,
        serialized_prompt: str,
    ) -> Path:
        if self.checkpoint_dir is None:
            raise ValueError("checkpoint_dir is required to build a checkpoint path")
        fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "namespace": namespace,
                    "schema": output_schema.__name__,
                    "system_prompt": system_prompt,
                    "user_prompt": serialized_prompt,
                },
                ensure_ascii=True,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        return self.checkpoint_dir / f"{namespace}_{fingerprint}.json"

    @staticmethod
    def _load_prepared_checkpoint(call: _PreparedCall) -> BaseModel | None:
        paths = (
            (() if call.checkpoint_path is None else (call.checkpoint_path,))
            + call.legacy_checkpoint_paths
        )
        for path in paths:
            if not path.exists():
                continue
            try:
                output = call.output_schema.model_validate_json(
                    path.read_text(encoding="utf-8")
                )
                ProposalGenerator._validate_prepared_output(call, output)
                return output
            except (OSError, ValueError):
                continue
        return None

    @staticmethod
    def _validate_prepared_output(
        call: _PreparedCall,
        output: BaseModel,
        *,
        expected_group_keys: tuple[str, ...] | None = None,
    ) -> None:
        expected_keys = (
            call.expected_group_keys
            if expected_group_keys is None
            else expected_group_keys
        )
        if not expected_keys:
            return
        decisions = getattr(output, "decisions", None)
        if decisions is None or len(decisions) != len(expected_keys):
            actual = 0 if decisions is None else len(decisions)
            raise ValueError(
                "Evolution output decision count does not match the prompt: "
                f"{actual}!={len(expected_keys)}"
            )
        actual_keys = [str(decision.group_key) for decision in decisions]
        if (
            len(set(actual_keys)) != len(actual_keys)
            or set(actual_keys) != set(expected_keys)
        ):
            raise ValueError(
                "Evolution output group keys do not exactly match the prompt"
            )

    @staticmethod
    def _restore_internal_group_keys(
        call: _PreparedCall,
        output: BaseModel,
    ) -> BaseModel:
        if not call.group_key_aliases:
            return output
        aliases = dict(call.group_key_aliases)
        payload = output.model_dump(mode="json")
        for decision in payload.get("decisions", []):
            decision["group_key"] = aliases[decision["group_key"]]
        return call.output_schema.model_validate(payload)

    def _execute_prepared_call(self, call: _PreparedCall) -> BaseModel:
        output = self.llm_client.generate_structured(
            call.system_prompt,
            call.serialized_prompt,
            call.output_schema,
        )
        validated = call.output_schema.model_validate(output)
        self._validate_prepared_output(
            call,
            validated,
            expected_group_keys=(
                call.prompt_group_keys or call.expected_group_keys
            ),
        )
        validated = self._restore_internal_group_keys(call, validated)
        self._validate_prepared_output(call, validated)
        if call.checkpoint_path is not None:
            call.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = call.checkpoint_path.with_suffix(
                call.checkpoint_path.suffix + ".tmp"
            )
            temporary.write_text(
                validated.model_dump_json(indent=2),
                encoding="utf-8",
            )
            temporary.replace(call.checkpoint_path)
        return validated

    def _run_prepared_calls(
        self,
        *,
        phase: str,
        total: int,
        prepare_call: Callable[[int], _PreparedCall],
        warning_prefix: str,
    ) -> tuple[list[BaseModel | None], list[str]]:
        outputs: list[BaseModel | None] = [None] * total
        pending: list[int] = []
        for index in range(total):
            cached = self._load_prepared_checkpoint(prepare_call(index))
            if cached is None:
                pending.append(index)
            else:
                outputs[index] = cached

        self._progress_plan(phase, total, cached=total - len(pending))
        if not pending:
            return outputs, []

        warnings: list[str] = []
        workers = min(self.settings.batch_max_workers, len(pending))
        pending_iterator = iter(pending)

        def execute(index: int) -> BaseModel:
            return self._execute_prepared_call(prepare_call(index))

        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            futures = {
                executor.submit(_timed_call, execute, index): index
                for index in (next(pending_iterator, None) for _ in range(workers))
                if index is not None
            }
            while futures:
                completed, _ = wait(
                    futures, return_when=FIRST_COMPLETED
                )
                for future in completed:
                    index = futures.pop(future)
                    output, error, elapsed_seconds = future.result()
                    outputs[index] = output
                    if error is not None:
                        warnings.append(
                            f"{warning_prefix}_{index}_failed:"
                            f"{type(error).__name__}:{error}"
                        )
                    self._progress_result(
                        phase=phase,
                        index=index,
                        total=total,
                        status="failed" if error is not None else "completed",
                        elapsed_seconds=elapsed_seconds,
                        error=error,
                    )
                    next_index = next(pending_iterator, None)
                    if next_index is not None:
                        futures[
                            executor.submit(_timed_call, execute, next_index)
                        ] = next_index
        return outputs, warnings

    def generate(self, failure_cards) -> list[MemoryUpdateProposal]:
        groups = build_evolution_groups(failure_cards)
        proposals: list[MemoryUpdateProposal] = []
        for layer in _EVOLUTION_LAYER_ORDER:
            stage_groups = [group for group in groups if expected_layer(group) == layer]
            stage_proposals, _ = self.generate_groups(
                stage_groups,
                target_layer=layer,
            )
            proposals.extend(stage_proposals)
        return sorted(proposals, key=_proposal_sort_key)

    def generate_groups(
        self,
        groups: list[EvolutionGroup],
        *,
        memory_payload: dict[str, Any] | None = None,
        target_layer: MemoryLayer | None = None,
    ) -> tuple[list[MemoryUpdateProposal], list[str]]:
        return self.generate_batches(
            [[group] for group in groups],
            memory_payload=memory_payload,
            target_layer=target_layer,
        )

    def generate_batches(
        self,
        batches: list[list[EvolutionGroup]],
        *,
        memory_payload: dict[str, Any] | None = None,
        target_layer: MemoryLayer | None = None,
    ) -> tuple[list[MemoryUpdateProposal], list[str]]:
        batches = [batch for batch in batches if batch]
        if not batches:
            return [], []
        resolved_layer = target_layer or expected_layer(batches[0][0])
        mismatched = [
            group.group_key
            for batch in batches
            for group in batch
            if expected_layer(group) != resolved_layer
        ]
        if mismatched:
            raise ValueError(
                f"Evolution stage {resolved_layer.value} received incompatible groups: "
                f"{mismatched}"
            )
        phase = resolved_layer.value
        if self.llm_client.use_mock:
            self._progress_plan(phase, len(batches))
            outputs = [
                _mock_decisions(batch, resolved_layer) for batch in batches
            ]
            for index in range(len(batches)):
                self._progress_result(
                    phase=phase,
                    index=index,
                    total=len(batches),
                    status="completed",
                    elapsed_seconds=0.0,
                )
            return _proposals_from_outputs(
                batches, outputs, expected_target_layer=resolved_layer
            )

        outputs, warnings = self._run_prepared_calls(
            phase=phase,
            total=len(batches),
            prepare_call=lambda index: self._prepare_evolution_batch(
                batches[index], memory_payload or {}, resolved_layer
            ),
            warning_prefix="evolution_batch",
        )
        resolved_outputs = [
            output or _empty_output(resolved_layer) for output in outputs
        ]
        aligned_outputs, alignment_warnings = _align_batch_outputs(
            batches, resolved_outputs
        )
        proposals, conversion_warnings = _proposals_from_outputs(
            batches, aligned_outputs,
            expected_target_layer=resolved_layer,
        )
        if resolved_layer != MemoryLayer.EXPERIENTIAL:
            return proposals, warnings + alignment_warnings + conversion_warnings

        repair_requests = _scope_repair_requests(
            batches, aligned_outputs, conversion_warnings
        )
        if not repair_requests:
            return proposals, warnings + alignment_warnings + conversion_warnings

        repaired, repair_warnings = self._repair_experiential_scope_batches(
            repair_requests,
            memory_payload=memory_payload or {},
        )
        invalid_prefixes = {
            f"invalid_mutation_scope:{group.group_key}:"
            for groups, _, _ in repair_requests
            for group in groups
        }
        retained_warnings = [
            warning
            for warning in conversion_warnings
            if not any(warning.startswith(prefix) for prefix in invalid_prefixes)
        ]
        return (
            sorted([*proposals, *repaired], key=_proposal_sort_key),
            [
                *warnings,
                *alignment_warnings,
                *retained_warnings,
                *repair_warnings,
            ],
        )

    def _repair_experiential_scope_batches(
        self,
        requests: list[
            tuple[
                list[EvolutionGroup],
                ExperientialEvolutionDecisionOutput,
                dict[str, str],
            ]
        ],
        *,
        memory_payload: dict[str, Any],
    ) -> tuple[list[MemoryUpdateProposal], list[str]]:
        phase = "experiential_scope_revision"
        outputs, warnings = self._run_prepared_calls(
            phase=phase,
            total=len(requests),
            prepare_call=lambda index: self._prepare_experiential_scope_revision_batch(
                *requests[index], memory_payload
            ),
            warning_prefix="experiential_scope_revision_batch",
        )

        repaired: list[MemoryUpdateProposal] = []
        for (groups, _, _), output in zip(requests, outputs, strict=True):
            if output is None:
                continue
            aligned_outputs, alignment_warnings = _align_batch_outputs(
                [groups], [output]
            )
            converted, conversion_warnings = _proposals_from_outputs(
                [groups],
                aligned_outputs,
                expected_target_layer=MemoryLayer.EXPERIENTIAL,
            )
            repaired.extend(converted)
            warnings.extend(alignment_warnings)
            warnings.extend(conversion_warnings)
        return sorted(repaired, key=_proposal_sort_key), warnings

    def _prepare_experiential_scope_revision_batch(
        self,
        groups: list[EvolutionGroup],
        original_output: ExperientialEvolutionDecisionOutput,
        feedback: dict[str, str],
        memory_payload: dict[str, Any],
    ) -> _PreparedCall:
        decisions = {
            decision.group_key: decision
            for decision in original_output.decisions
        }
        prompt = {
            "task": (
                "Correct each supplied experiential decision once so it obeys its "
                "memory_scope_contract, or return defer/no_change."
            ),
            "target_memory_layer": MemoryLayer.EXPERIENTIAL.value,
            "evolution_groups": _group_prompt_items(
                groups,
                memory_payload,
                MemoryLayer.EXPERIENTIAL,
                max_examples=self.settings.batch_max_examples_per_group,
            ),
        }
        for item, group in zip(prompt["evolution_groups"], groups, strict=True):
            original = decisions[group.group_key]
            item["invalid_original_decision"] = original.model_dump(mode="json")
            item["scope_validator_feedback"] = feedback[group.group_key]
        return self._prepare_call(
            namespace="experiential_scope_revision",
            system_prompt=EXPERIENTIAL_SCOPE_REPAIR_SYSTEM_PROMPT,
            prompt=prompt,
            output_schema=ExperientialEvolutionDecisionOutput,
            expected_group_keys=tuple(group.group_key for group in groups),
        )

    def revise_experiential_groups(
        self,
        requests: list[
            tuple[EvolutionGroup, MemoryUpdateProposal, dict[str, Any]]
        ],
        *,
        memory_payload: dict[str, Any],
    ) -> tuple[list[MemoryUpdateProposal], list[str]]:
        batched = [
            (
                [group],
                {group.group_key: proposal},
                {group.group_key: assessment},
            )
            for group, proposal, assessment in requests
        ]
        return self.revise_experiential_batches(
            batched, memory_payload=memory_payload
        )

    def revise_experiential_batches(
        self,
        requests: list[
            tuple[
                list[EvolutionGroup],
                dict[str, MemoryUpdateProposal],
                dict[str, dict[str, Any]],
            ]
        ],
        *,
        memory_payload: dict[str, Any],
    ) -> tuple[list[MemoryUpdateProposal], list[str]]:
        requests = [request for request in requests if request[0]]
        if not requests:
            return [], []
        if self.llm_client.use_mock:
            return [], [
                "experiential_revision_batch_deferred:"
                + ",".join(group.group_key for group in groups)
                for groups, _, _ in requests
            ]

        phase = "experiential_evaluation_revision"
        outputs, warnings = self._run_prepared_calls(
            phase=phase,
            total=len(requests),
            prepare_call=lambda index: self._prepare_experiential_revision_batch(
                *requests[index], memory_payload
            ),
            warning_prefix="experiential_revision_batch",
        )

        converted_proposals: list[MemoryUpdateProposal] = []
        scope_repair_requests: list[
            tuple[
                list[EvolutionGroup],
                ExperientialEvolutionDecisionOutput,
                dict[str, str],
            ]
        ] = []
        originals_by_failure_ids: dict[
            frozenset[str], MemoryUpdateProposal
        ] = {}
        for (groups, originals, _), output in zip(requests, outputs, strict=True):
            originals_by_failure_ids.update(
                {
                    frozenset(failure.failure_id for failure in group.failures):
                    originals[group.group_key]
                    for group in groups
                    if group.group_key in originals
                }
            )
            if output is None:
                continue
            aligned_outputs, alignment_warnings = _align_batch_outputs(
                [groups], [output]
            )
            converted, conversion_warnings = _proposals_from_outputs(
                [groups],
                aligned_outputs,
                expected_target_layer=MemoryLayer.EXPERIENTIAL,
            )
            request_scope_repairs = _scope_repair_requests(
                [groups], aligned_outputs, conversion_warnings
            )
            if request_scope_repairs:
                scope_repair_requests.extend(request_scope_repairs)
                invalid_prefixes = {
                    f"invalid_mutation_scope:{group.group_key}:"
                    for repair_groups, _, _ in request_scope_repairs
                    for group in repair_groups
                }
                conversion_warnings = [
                    warning
                    for warning in conversion_warnings
                    if not any(
                        warning.startswith(prefix) for prefix in invalid_prefixes
                    )
                ]
            warnings.extend(alignment_warnings)
            warnings.extend(conversion_warnings)
            converted_proposals.extend(converted)

        if scope_repair_requests:
            repaired, repair_warnings = self._repair_experiential_scope_batches(
                scope_repair_requests,
                memory_payload=memory_payload,
            )
            converted_proposals.extend(repaired)
            warnings.extend(repair_warnings)

        revised: list[MemoryUpdateProposal] = []
        for proposal in converted_proposals:
            original = originals_by_failure_ids.get(
                frozenset(proposal.source_failure_ids)
            )
            if original is None:
                warnings.append(
                    f"experiential_revision_parent_missing:{proposal.proposal_id}"
                )
                continue
            payload = dict(proposal.proposed_payload)
            payload["revision_of_proposal_id"] = original.proposal_id
            revised.append(
                proposal.model_copy(
                    update={
                        "proposal_id": _revision_proposal_id(
                            original, proposal
                        ),
                        "proposed_payload": payload,
                    }
                )
            )
        return sorted(revised, key=_proposal_sort_key), warnings

    def _prepare_experiential_revision_batch(
        self,
        groups: list[EvolutionGroup],
        originals: dict[str, MemoryUpdateProposal],
        assessments: dict[str, dict[str, Any]],
        memory_payload: dict[str, Any],
    ) -> _PreparedCall:
        prompt = {
            "task": (
                "Revise the failed experiential proposals once. Return one decision "
                "for each supplied group: a corrected proposal or defer/no_change."
            ),
            "target_memory_layer": MemoryLayer.EXPERIENTIAL.value,
            "evolution_groups": _group_prompt_items(
                groups,
                memory_payload,
                MemoryLayer.EXPERIENTIAL,
                max_examples=self.settings.batch_max_examples_per_group,
            ),
        }
        for item, group in zip(prompt["evolution_groups"], groups, strict=True):
            original = originals[group.group_key]
            item["original_proposal"] = {
                "rationale": original.rationale,
                "expected_effect": original.expected_effect,
                "mutation": (
                    _mutation_draft_from_memory_mutation(original.mutation, group).model_dump(
                        mode="json"
                    )
                    if original.mutation is not None
                    else None
                ),
            }
            item["evaluator_feedback"] = assessments[group.group_key]
        return self._prepare_call(
            namespace="experiential_revision",
            system_prompt=EXPERIENTIAL_REPAIR_SYSTEM_PROMPT,
            prompt=prompt,
            output_schema=ExperientialEvolutionDecisionOutput,
            expected_group_keys=tuple(group.group_key for group in groups),
        )

    def _prepare_evolution_batch(
        self,
        groups: list[EvolutionGroup],
        memory_payload: dict[str, Any],
        target_layer: MemoryLayer,
    ) -> _PreparedCall:
        prompt = _evolution_prompt(
            groups,
            memory_payload,
            target_layer,
            max_examples=self.settings.batch_max_examples_per_group,
        )
        output_schema = _EVOLUTION_OUTPUT_SCHEMAS[target_layer]
        return self._prepare_call(
            namespace=f"evolution_{target_layer.value}",
            system_prompt=EVOLVER_SYSTEM_PROMPT,
            prompt=prompt,
            output_schema=output_schema,
            expected_group_keys=tuple(group.group_key for group in groups),
        )



def _empty_output(target_layer: MemoryLayer) -> EvolutionDecisionOutputType:
    return _EVOLUTION_OUTPUT_SCHEMAS[target_layer].model_validate({"decisions": []})


def build_evolution_batches(
    groups: list[EvolutionGroup],
    *,
    memory_payload: dict[str, Any],
    target_layer: MemoryLayer,
    settings: EvolverSettings,
) -> list[list[EvolutionGroup]]:
    """Pack regular partitions, then combine eligible cross-anchor selection tails."""
    partitions: dict[tuple[str, str], list[EvolutionGroup]] = {}
    for group in groups:
        anchor = _normalize_text(group.failures[0].anchor_diagnosis)
        partitions.setdefault((anchor, group.failure_type.value), []).append(group)

    batches: list[list[EvolutionGroup]] = []
    tail_groups: list[EvolutionGroup] = []
    for partition_key in sorted(partitions):
        partition_batches = _pack_evolution_groups(
            sorted(partitions[partition_key], key=lambda item: item.group_key),
            memory_payload=memory_payload,
            target_layer=target_layer,
            settings=settings,
        )
        if (
            target_layer == MemoryLayer.EXPERIENTIAL
            and partition_key[1] == FailureType.SELECTION_MISS.value
            and partition_batches
            and len(partition_batches[-1]) < settings.batch_max_groups_per_prompt
        ):
            tail = partition_batches.pop()
            retained = []
            for group in tail:
                if _cross_anchor_selection_tail_eligible(
                    group,
                    memory_payload=memory_payload,
                    settings=settings,
                ):
                    tail_groups.append(group)
                else:
                    retained.append(group)
            if retained:
                partition_batches.append(retained)
        batches.extend(partition_batches)

    if tail_groups:
        batches.extend(
            _pack_evolution_groups(
                sorted(tail_groups, key=lambda item: item.group_key),
                memory_payload=memory_payload,
                target_layer=target_layer,
                settings=settings,
            )
        )
    return batches


def _pack_evolution_groups(
    groups: list[EvolutionGroup],
    *,
    memory_payload: dict[str, Any],
    target_layer: MemoryLayer,
    settings: EvolverSettings,
) -> list[list[EvolutionGroup]]:
    batches: list[list[EvolutionGroup]] = []
    current: list[EvolutionGroup] = []
    for group in groups:
        candidate = [*current, group]
        exceeds_count = len(candidate) > settings.batch_max_groups_per_prompt
        exceeds_context = (
            _prompt_char_count(
                _evolution_prompt(
                    candidate,
                    memory_payload,
                    target_layer,
                    max_examples=settings.batch_max_examples_per_group,
                )
            )
            > settings.batch_max_prompt_chars
        )
        if current and (exceeds_count or exceeds_context):
            batches.append(current)
            current = [group]
        else:
            current = candidate
    if current:
        batches.append(current)
    return batches


def _cross_anchor_selection_tail_eligible(
    group: EvolutionGroup,
    *,
    memory_payload: dict[str, Any],
    settings: EvolverSettings,
) -> bool:
    if group.failure_type != FailureType.SELECTION_MISS:
        return False
    if len(group.failures) > settings.batch_max_examples_per_group:
        return False
    if any(
        failure.effective_context.get("affected_regimen")
        for failure in group.failures
    ):
        return False
    memory = _experiential_memory_for_group(memory_payload, group)
    return not memory["anchor_joint_for_target"]["rules"]


def _evolution_prompt(
    groups: list[EvolutionGroup],
    memory_payload: dict[str, Any],
    target_layer: MemoryLayer,
    *,
    max_examples: int,
) -> dict[str, Any]:
    return {
        "task": (
            f"Decide each supplied {target_layer.value} EvolutionGroup independently. "
            "Return one decision per group and do not mutate another layer."
        ),
        "layer_policy": _LAYER_TASK_POLICY[target_layer],
        "target_memory_layer": target_layer.value,
        "evolution_groups": _group_prompt_items(
            groups,
            memory_payload,
            target_layer,
            max_examples=max_examples,
        ),
    }


def _group_prompt_items(
    groups: list[EvolutionGroup],
    memory_payload: dict[str, Any],
    target_layer: MemoryLayer,
    *,
    max_examples: int,
) -> list[dict[str, Any]]:
    items = []
    for group in groups:
        item = group.prompt_summary(max_examples=max_examples)
        item["current_memory"] = _memory_for_group(
            memory_payload,
            group,
            target_layer=target_layer,
        )
        if target_layer == MemoryLayer.EXPERIENTIAL:
            item["memory_scope_contract"] = _experiential_scope_contract(group)
        items.append(item)
    return items


def _prompt_char_count(prompt: dict[str, Any]) -> int:
    return len(json.dumps(prompt, ensure_ascii=True, default=str))


def _normalize_text(value: str) -> str:
    return " ".join(str(value).strip().casefold().split())


def _memory_for_group(
    memory_payload: dict[str, Any],
    group: EvolutionGroup,
    *,
    target_layer: MemoryLayer,
) -> dict[str, Any]:
    relevant = memory_slice(memory_payload, group.target_key)
    if target_layer == MemoryLayer.CANDIDATE:
        return {"candidate_entries": relevant["candidate_entries"]}
    if target_layer == MemoryLayer.EXPERIENTIAL:
        return _experiential_memory_for_group(memory_payload, group)
    if target_layer == MemoryLayer.GENERAL_HEURISTIC:
        return {"general_heuristics": relevant["general_heuristics"]}

    anchor_diagnosis = (
        group.anchor_diagnosis
        or (group.failures[0].anchor_diagnosis if group.failures else None)
    )
    if not anchor_diagnosis:
        raise ValueError(f"Strategic group {group.group_key} has no anchor diagnosis")
    anchor_key = _anchor_experiential_key(anchor_diagnosis)
    anchor_rules = memory_slice(memory_payload, anchor_key).get(
        "experiential_rules", []
    )
    general_rules = _general_rules_for_owner(anchor_rules, anchor_key)
    general_ids = {
        ExperientialRule.model_validate(rule).rule_id for rule in general_rules
    }
    joint_rules = [
        rule
        for rule in anchor_rules
        if ExperientialRule.model_validate(rule).rule_id not in general_ids
    ]
    return {
        "current_strategic_templates": relevant["strategic_templates"],
        "current_anchor_experiential_memory": {
            "general_rules": general_rules,
            "joint_rules": joint_rules,
        },
    }


def _experiential_memory_for_group(
    memory_payload: dict[str, Any],
    group: EvolutionGroup,
) -> dict[str, Any]:
    """Expose the three clinically distinct rule sources relevant to one failure."""

    anchor_key = _anchor_experiential_key(
        group.failures[0].anchor_diagnosis
    )
    target_key = group.target_key
    anchor_rules = memory_slice(memory_payload, anchor_key).get(
        "experiential_rules", []
    )
    anchor_general = _general_rules_for_owner(anchor_rules, anchor_key)

    target_is_entity = target_key.startswith(("diagnosis:", "procedure:"))
    target_is_anchor = _normalize_text(target_key) == _normalize_text(anchor_key)
    joint_targets = _joint_target_keys_for_group(group, anchor_key)
    primary_joint_target = joint_targets[0] if joint_targets else None
    joint_rules_by_id = {}
    for joint_target in joint_targets:
        for rule in _joint_rules_for_target(anchor_rules, anchor_key, joint_target):
            validated = ExperientialRule.model_validate(rule)
            joint_rules_by_id[validated.rule_id] = validated.model_dump(mode="json")
    joint_rules = list(joint_rules_by_id.values())
    target_general = None
    if target_is_entity and not target_is_anchor:
        target_rules = memory_slice(memory_payload, target_key).get(
            "experiential_rules", []
        )
        target_general = {
            "target_key": target_key,
            "rules": _general_rules_for_owner(target_rules, target_key),
        }

    drug_pair_memory = None
    if target_key.startswith("drug_pair:"):
        drug_pair_memory = {
            "target_key": target_key,
            "rules": [
                ExperientialRule.model_validate(rule).model_dump(mode="json")
                for rule in memory_slice(memory_payload, target_key).get(
                    "experiential_rules", []
                )
            ],
        }

    return {
        "anchor_general": {
            "target_key": anchor_key,
            "rules": anchor_general,
        },
        "anchor_joint_for_target": {
            "target_key": anchor_key,
            "target_entity_key": primary_joint_target,
            "rules": joint_rules,
        },
        "target_general": target_general,
        "drug_pair": drug_pair_memory,
    }


def _joint_target_keys_for_group(
    group: EvolutionGroup,
    anchor_key: str,
) -> list[str]:
    anchor_type, anchor_name = _entity_key(anchor_key)
    anchor = (anchor_type, _normalize_text(anchor_name))
    values = []
    if group.target_key.startswith(("diagnosis:", "procedure:")):
        target_type, target_name = _entity_key(group.target_key)
        if (target_type, _normalize_text(target_name)) != anchor:
            values.append(group.target_key)
    for failure in group.failures:
        conditions = failure.effective_context.get("conditions", {})
        if not isinstance(conditions, dict):
            continue
        for raw in [*conditions.get("all_of", []), *conditions.get("any_of", [])]:
            if not isinstance(raw, dict):
                continue
            entity_type = str(raw.get("entity_type", ""))
            name = str(raw.get("name", "")).strip()
            if entity_type not in {"diagnosis", "procedure"} or not name:
                continue
            if (entity_type, _normalize_text(name)) == anchor:
                continue
            values.append(f"{entity_type}:{name}")
    return list(dict.fromkeys(values))


def _experiential_scope_contract(group: EvolutionGroup) -> dict[str, Any]:
    anchor_key = _anchor_experiential_key(
        group.failures[0].anchor_diagnosis
    )
    joint_targets = _joint_target_keys_for_group(group, anchor_key)
    target_is_distinct_entity = (
        group.target_key.startswith(("diagnosis:", "procedure:"))
        and _normalize_text(group.target_key) != _normalize_text(anchor_key)
    )
    return {
        "anchor_general": {
            "owner": anchor_key,
            "entity_conditions": f"exactly {anchor_key}",
        },
        "anchor_joint_for_target": (
            {
                "owner": anchor_key,
                "entity_conditions": (
                    f"must include {anchor_key} and at least one supplied related entity; "
                    f"preferred target: {joint_targets[0]}"
                ),
            }
            if joint_targets
            else None
        ),
        "target_general": (
            {
                "owner": group.target_key,
                "entity_conditions": f"exactly {group.target_key}",
            }
            if target_is_distinct_entity
            else None
        ),
        "drug_pair": (
            {"owner": group.target_key}
            if group.target_key.startswith("drug_pair:")
            else None
        ),
    }


def _general_rules_for_owner(
    rules: list[dict[str, Any]], owner_key: str
) -> list[dict[str, Any]]:
    owner_type, owner_name = _entity_key(owner_key)
    result = []
    for payload in rules:
        rule = ExperientialRule.model_validate(payload)
        conditions = [
            *rule.conditions.all_of,
            *rule.conditions.any_of,
            *rule.conditions.none_of,
        ]
        if all(
            condition.entity_type == owner_type
            and _normalize_text(condition.name) == _normalize_text(owner_name)
            for condition in conditions
        ):
            result.append(rule.model_dump(mode="json"))
    return result


def _anchor_experiential_key(anchor_diagnosis: str) -> str:
    if anchor_diagnosis.startswith("procedure:"):
        return anchor_diagnosis
    return f"diagnosis:{anchor_diagnosis}"


def _joint_rules_for_target(
    rules: list[dict[str, Any]], owner_key: str, target_key: str
) -> list[dict[str, Any]]:
    owner_type, owner_name = _entity_key(owner_key)
    target_type, target_name = _entity_key(target_key)
    result = []
    for payload in rules:
        rule = ExperientialRule.model_validate(payload)
        positive = [*rule.conditions.all_of, *rule.conditions.any_of]
        depends_on_target = any(
            condition.entity_type == target_type
            and _normalize_text(condition.name) == _normalize_text(target_name)
            for condition in positive
        )
        depends_beyond_owner = any(
            condition.entity_type != owner_type
            or _normalize_text(condition.name) != _normalize_text(owner_name)
            for condition in [
                *rule.conditions.all_of,
                *rule.conditions.any_of,
                *rule.conditions.none_of,
            ]
        )
        if depends_on_target and depends_beyond_owner:
            result.append(rule.model_dump(mode="json"))
    return result


def expected_layer(group: EvolutionGroup) -> MemoryLayer:
    if group.group_kind == "strategy":
        return MemoryLayer.STRATEGIC
    if group.group_kind == "module_observation":
        return MemoryLayer.GENERAL_HEURISTIC
    mapping = {
        FailureType.CANDIDATE_MISS: MemoryLayer.CANDIDATE,
        FailureType.SELECTION_MISS: MemoryLayer.EXPERIENTIAL,
        FailureType.SAFETY_MISS: MemoryLayer.EXPERIENTIAL,
        FailureType.REASONING_MISS: MemoryLayer.STRATEGIC,
        FailureType.DECOMPOSITION_MISS: MemoryLayer.GENERAL_HEURISTIC,
    }
    return mapping[group.failure_type]


_EVOLUTION_LAYER_ORDER = (
    MemoryLayer.CANDIDATE,
    MemoryLayer.EXPERIENTIAL,
    MemoryLayer.STRATEGIC,
    MemoryLayer.GENERAL_HEURISTIC,
)


def _scope_repair_requests(
    batches: list[list[EvolutionGroup]],
    outputs: list[EvolutionDecisionOutputType],
    warnings: list[str],
) -> list[
    tuple[
        list[EvolutionGroup],
        ExperientialEvolutionDecisionOutput,
        dict[str, str],
    ]
]:
    requests = []
    for batch, output in zip(batches, outputs, strict=True):
        if not isinstance(output, ExperientialEvolutionDecisionOutput):
            continue
        feedback = {}
        invalid_groups = []
        for group in batch:
            prefix = f"invalid_mutation_scope:{group.group_key}:"
            matching = next(
                (warning for warning in warnings if warning.startswith(prefix)),
                None,
            )
            if matching is not None:
                invalid_groups.append(group)
                feedback[group.group_key] = matching.removeprefix(prefix)
        if invalid_groups:
            requests.append((invalid_groups, output, feedback))
    return requests


def _align_batch_outputs(
    batches: list[list[EvolutionGroup]],
    outputs: list[EvolutionDecisionOutputType],
) -> tuple[list[EvolutionDecisionOutputType], list[str]]:
    """Keep validated LLM outputs unchanged; never infer or rewrite group keys."""
    if len(batches) != len(outputs):
        raise ValueError("Evolution output batch count does not match the prompt")
    return outputs, []


def _proposals_from_outputs(
    batches: list[list[EvolutionGroup]],
    outputs: list[EvolutionDecisionOutputType],
    *,
    expected_target_layer: MemoryLayer,
) -> tuple[list[MemoryUpdateProposal], list[str]]:
    proposals: list[MemoryUpdateProposal] = []
    warnings: list[str] = []
    for groups, output in zip(batches, outputs, strict=True):
        groups_by_key = {group.group_key: group for group in groups}
        seen_keys: set[str] = set()
        for decision in output.decisions:
            group = groups_by_key.get(decision.group_key)
            if group is None:
                warnings.append(f"unknown_evolution_group_ignored:{decision.group_key}")
                continue
            if decision.group_key in seen_keys:
                warnings.append(
                    f"duplicate_evolution_group_decision_ignored:{decision.group_key}"
                )
                continue
            seen_keys.add(decision.group_key)
            proposal, warning = _proposal_from_decision(
                group,
                decision,
                expected_target_layer=expected_target_layer,
            )
            if proposal is not None:
                proposals.append(proposal)
            if warning:
                warnings.append(warning)
        for group in groups:
            if group.group_key not in seen_keys:
                warnings.append(f"missing_evolution_group_decision:{group.group_key}")
    return sorted(proposals, key=_proposal_sort_key), warnings


def _proposal_from_decision(
    group: EvolutionGroup,
    decision: Any,
    *,
    expected_target_layer: MemoryLayer,
) -> tuple[MemoryUpdateProposal | None, str | None]:
    if decision.decision != "propose":
        return None, None
    draft = decision.mutation
    if draft is None:
        return None, f"mutation_missing_for_proposal:{group.group_key}"
    try:
        mutation = _materialize_mutation_draft(
            group,
            draft,
            target_layer=expected_target_layer,
            rationale=decision.rationale,
        )
    except ValueError as exc:
        return None, f"invalid_mutation_scope:{group.group_key}:{exc}"
    action_type = _proposal_action_for_mutation(
        mutation.target_layer, mutation.action.value
    )

    source_failure_ids = [failure.failure_id for failure in group.failures]
    source_case_ids = sorted(
        {
            *group.supporting_case_ids,
            *(failure.case_id for failure in group.failures),
        }
    )
    payload = {"updates": {"mutation": mutation.model_dump(mode="json")}}
    proposal = MemoryUpdateProposal(
        proposal_id=_proposal_id(
            group_key=group.group_key,
            target_layer=mutation.target_layer,
            target_key=mutation.target_key,
            action_type=action_type,
            source_failure_ids=source_failure_ids,
        ),
        source_failure_ids=source_failure_ids,
        source_case_ids=source_case_ids,
        target_layer=mutation.target_layer,
        target_key=mutation.target_key,
        action_type=action_type,
        rationale=decision.rationale,
        proposed_payload=payload,
        expected_effect=decision.expected_effect,
        mutation=mutation,
        validation_requirements=[
            "structural_validation",
            "layer_specific_validation",
            "no_new_safety_regression",
        ],
    )
    return proposal, None


def _materialize_mutation_draft(
    group: EvolutionGroup,
    draft: Any,
    *,
    target_layer: MemoryLayer,
    rationale: str,
) -> MemoryMutation:
    entries: list[dict[str, Any]]
    if target_layer == MemoryLayer.EXPERIENTIAL:
        _validate_experiential_scope_entries(group, draft)
    if target_layer == MemoryLayer.CANDIDATE:
        entries = [entry.model_dump(mode="json") for entry in draft.entries]
    elif target_layer == MemoryLayer.EXPERIENTIAL:
        entries = [
            ExperientialRule(
                rule_id=_entry_id(
                    "exp",
                    group,
                    draft.action,
                    draft.target_memory_ids,
                    index,
                    semantic_payload=entry.model_dump(mode="json"),
                ),
                conditions=_materialize_conditions_draft(entry.conditions),
                preference_action=entry.preference_action,
                source_regimen=entry.source_regimen,
                target_regimen=entry.target_regimen,
                rationale=entry.rationale,
            ).model_dump(mode="json")
            for index, entry in enumerate(draft.entries)
        ]
    elif target_layer == MemoryLayer.STRATEGIC:
        entries = [
            StrategicTemplate(
                strategy_id=_entry_id(
                    "strategy",
                    group,
                    draft.action,
                    draft.target_memory_ids,
                    index,
                    semantic_payload=entry.model_dump(mode="json"),
                ),
                anchor_diagnosis=entry.anchor_diagnosis,
                reasoning_steps=entry.reasoning_steps,
                required_checks=entry.required_checks,
                tool_triggers=entry.tool_triggers,
                confidence=0.0,
            ).model_dump(mode="json")
            for index, entry in enumerate(draft.entries)
        ]
    else:
        entries = [entry.model_dump(mode="json") for entry in draft.entries]

    target_key = (
        _experiential_mutation_target_key(group, draft)
        if target_layer == MemoryLayer.EXPERIENTIAL
        else group.target_key
    )
    metadata = (
        {"experiential_memory_scope": draft.memory_scope.value}
        if target_layer == MemoryLayer.EXPERIENTIAL
        else {}
    )
    return MemoryMutation(
        target_layer=target_layer,
        action=draft.action,
        target_key=target_key,
        target_memory_ids=draft.target_memory_ids,
        entries=entries,
        metadata=metadata,
        rationale=rationale,
    )


def _experiential_mutation_target_key(
    group: EvolutionGroup,
    draft: ExperientialMutationDraft,
) -> str:
    scope = draft.memory_scope
    anchor_key = _anchor_experiential_key(
        group.failures[0].anchor_diagnosis
    )
    if scope in {
        ExperientialMemoryScope.ANCHOR_GENERAL,
        ExperientialMemoryScope.ANCHOR_JOINT_FOR_TARGET,
    }:
        if scope == ExperientialMemoryScope.ANCHOR_JOINT_FOR_TARGET and draft.entries:
            positive_keys = _draft_positive_entity_keys(draft)
            anchor_type, anchor_name = _entity_key(anchor_key)
            anchor = (anchor_type, _normalize_text(anchor_name))
            if not any(key != anchor for key in positive_keys):
                raise ValueError(
                    "anchor_joint_for_target requires a positive entity distinct from anchor"
                )
        return anchor_key
    if scope == ExperientialMemoryScope.TARGET_GENERAL:
        if not group.target_key.startswith(("diagnosis:", "procedure:")):
            raise ValueError("target_general requires a diagnosis/procedure target")
        if _normalize_text(group.target_key) == _normalize_text(anchor_key):
            raise ValueError("use anchor_general when target and anchor are the same entity")
        return group.target_key
    if scope == ExperientialMemoryScope.DRUG_PAIR:
        if not group.target_key.startswith("drug_pair:"):
            raise ValueError("drug_pair scope requires a drug-pair target")
        return group.target_key
    raise ValueError(f"unsupported experiential memory scope: {scope}")


def _validate_experiential_scope_entries(
    group: EvolutionGroup,
    draft: ExperientialMutationDraft,
) -> None:
    if not draft.entries:
        return
    _validate_selection_direction_entries(group, draft)
    anchor_type, anchor_name = parse_problem_unit_anchor(
        group.failures[0].anchor_diagnosis
    )
    anchor = (anchor_type, _normalize_text(anchor_name))
    target_type, target_name = _entity_key(group.target_key)
    target = (target_type, _normalize_text(target_name))

    for entry in draft.entries:
        supplied_roles = {
            str(failure.effective_context.get("unit_role") or "")
            for failure in group.failures
        }
        unsupported_roles = set(entry.conditions.unit_roles) - supplied_roles
        if unsupported_roles:
            raise ValueError(
                "experiential unit_roles were not supplied by the group: "
                f"{sorted(unsupported_roles)}"
            )
        positive = [*entry.conditions.all_of, *entry.conditions.any_of]
        all_entities = [
            *positive,
            *entry.conditions.none_of,
        ]
        condition_keys = {
            (condition.entity_type, _normalize_text(condition.name))
            for condition in all_entities
        }
        positive_keys = {
            (condition.entity_type, _normalize_text(condition.name))
            for condition in positive
        }
        if draft.memory_scope == ExperientialMemoryScope.ANCHOR_GENERAL:
            if anchor not in positive_keys or condition_keys - {anchor}:
                raise ValueError(
                    "anchor_general entries must positively require only the anchor entity"
                )
        elif draft.memory_scope == ExperientialMemoryScope.ANCHOR_JOINT_FOR_TARGET:
            distinct_positive = positive_keys - {anchor}
            if anchor not in positive_keys or not distinct_positive:
                raise ValueError(
                    "anchor_joint_for_target entries must positively require anchor and "
                    "at least one distinct related entity"
                )
            if target != anchor and target not in positive_keys:
                raise ValueError(
                    "anchor_joint_for_target entries must positively require the group target"
                )
        elif draft.memory_scope == ExperientialMemoryScope.TARGET_GENERAL:
            if target not in positive_keys or condition_keys - {target}:
                raise ValueError(
                    "target_general entries must positively require only the target entity"
                )


def _validate_selection_direction_entries(
    group: EvolutionGroup,
    draft: ExperientialMutationDraft,
) -> None:
    for entry in draft.entries:
        _validate_selection_rule_direction(
            group,
            preference_action=entry.preference_action,
            source_regimen=entry.source_regimen,
            target_regimen=entry.target_regimen,
        )


def _validate_selection_rule_direction(
    group: EvolutionGroup,
    *,
    preference_action: PreferenceAction,
    source_regimen: list[str],
    target_regimen: list[str],
) -> None:
    if group.failure_type != FailureType.SELECTION_MISS:
        return
    missing: set[str] = set()
    extra: set[str] = set()
    supplied_regimen: set[str] = set()
    for failure in group.failures:
        context = failure.effective_context
        direction = _normalize_text(str(context.get("selection_direction") or ""))
        affected = _normalize_text(str(context.get("affected_drug") or ""))
        if affected:
            if direction == "missing":
                missing.add(affected)
            elif direction == "extra":
                extra.add(affected)
        regimen = context.get("affected_regimen")
        if isinstance(regimen, list):
            supplied_regimen.update(
                key for value in regimen if (key := _normalize_text(str(value)))
            )
    if not missing and not extra:
        return

    source = {_normalize_text(value) for value in source_regimen}
    target = {_normalize_text(value) for value in target_regimen}
    additions = target - source
    removals = source - target
    if extra and not missing:
        if preference_action in {
            PreferenceAction.PREFER,
            PreferenceAction.RANK_UP,
        }:
            raise ValueError(
                "extra-only selection group cannot propose prefer/rank_up"
            )
        if not removals <= extra:
            raise ValueError(
                "extra-only selection group may remove only affected extra medications"
            )
        if additions and not additions <= supplied_regimen - extra:
            raise ValueError(
                "extra-only replacement target is not grounded in the supplied regimen"
            )
    elif missing and not extra:
        if preference_action in {
            PreferenceAction.AVOID,
            PreferenceAction.RANK_DOWN,
            PreferenceAction.REPLACE,
        }:
            raise ValueError(
                "missing-only selection group cannot remove or replace medications"
            )
        if not additions <= (supplied_regimen or missing):
            raise ValueError(
                "missing-only rank-up contains medication outside the supplied gap"
            )
    else:
        if preference_action != PreferenceAction.REPLACE:
            raise ValueError(
                "mixed missing/extra selection group requires a replace rule"
            )
        if not additions or not additions <= missing:
            raise ValueError(
                "replace target-only medications must match affected missing medications"
            )
        if not removals or not removals <= extra:
            raise ValueError(
                "replace source-only medications must match affected extra medications"
            )


def _draft_positive_entity_keys(
    draft: ExperientialMutationDraft,
) -> set[tuple[str, str]]:
    return {
        (condition.entity_type, _normalize_text(condition.name))
        for entry in draft.entries
        for condition in [*entry.conditions.all_of, *entry.conditions.any_of]
    }


def _materialize_conditions_draft(
    draft: ExperientialConditionsDraft,
) -> ExperientialConditions:
    return ExperientialConditions(
        all_of=draft.all_of,
        any_of=draft.any_of,
        none_of=draft.none_of,
        unit_roles=draft.unit_roles,
        demographics=[
            {
                "field": condition.field,
                "operator": condition.operator,
                "value": _parse_condition_value(condition.value),
            }
            for condition in draft.demographics
        ],
        clinical_factors=draft.clinical_factors,
    )


def _parse_condition_value(value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _condition_value_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def _entry_id(
    prefix: str,
    group: EvolutionGroup,
    action: MemoryMutationAction,
    target_memory_ids: list[str],
    index: int,
    *,
    semantic_payload: dict[str, Any] | None = None,
) -> str:
    if action == MemoryMutationAction.REFINE and index < len(target_memory_ids):
        return target_memory_ids[index]
    serialized = json.dumps(
        semantic_payload or {},
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return _stable_id(
        prefix,
        group.group_key,
        action.value,
        str(index),
        serialized,
    )


def _mock_decisions(
    groups: list[EvolutionGroup], target_layer: MemoryLayer
) -> EvolutionDecisionOutputType:
    output_schema = _EVOLUTION_OUTPUT_SCHEMAS[target_layer]
    return output_schema.model_validate(
        {"decisions": [_mock_decision(group, target_layer) for group in groups]}
    )


def _mock_decision(
    group: EvolutionGroup, target_layer: MemoryLayer
) -> dict[str, Any]:
    failures = list(group.failures)
    if target_layer == MemoryLayer.CANDIDATE:
        drug_names = _drug_names(failures, "missing_drug")
        if not drug_names:
            return _defer(group, "No explicit missing medication was supplied.")
        mutation = MemoryMutation(
            target_layer=target_layer,
            action=MemoryMutationAction.ADD,
            target_key=group.target_key,
            entries=[{"drug_name": drug} for drug in drug_names],
            rationale="Add repeatedly missing labeled medications to the candidate boundary.",
        )
        return _propose(group, mutation, "Improve candidate recall.")

    if target_layer == MemoryLayer.EXPERIENTIAL:
        drug_names = _drug_names(failures, "missed_selected_drug")
        if not drug_names:
            drug_names = _drug_names(failures, "extra_selected_drug")
        if not drug_names:
            return _defer(group, "No medication-specific experiential change was supported.")
        preference = (
            PreferenceAction.RANK_UP
            if failures[0].effective_context.get("selection_direction") == "missing"
            else PreferenceAction.RANK_DOWN
        )
        key_type, key_name = _entity_key(group.target_key)
        conditions = experiential_conditions_from_failure(
            failures[0], group.target_key
        )
        explicit_regimens = {
            tuple(
                sorted(
                    {
                        str(drug)
                        for drug in failure.effective_context.get(
                            "affected_regimen", []
                        )
                        if str(drug)
                    },
                    key=str.casefold,
                )
            )
            for failure in failures
            if failure.effective_context.get("affected_regimen")
        }
        regimens = (
            [list(next(iter(explicit_regimens)))]
            if len(explicit_regimens) == 1
            else [[drug] for drug in drug_names]
        )
        entries = [
            ExperientialRule(
                rule_id=_stable_id(
                    "exp", group.group_key, "|".join(regimen), preference.value
                ),
                conditions=conditions,
                preference_action=preference,
                source_regimen=(
                    [] if preference == PreferenceAction.RANK_UP else regimen
                ),
                target_regimen=(
                    regimen if preference == PreferenceAction.RANK_UP else []
                ),
                rationale=f"Observed {preference.value} regimen for {key_name}.",
            ).model_dump(mode="json")
            for regimen in regimens
        ]
        mutation = MemoryMutation(
            target_layer=target_layer,
            action=MemoryMutationAction.ADD,
            target_key=group.target_key,
            entries=entries,
            rationale="Add a structured medication-selection preference.",
        )
        return _propose(group, mutation, "Improve conditioned medication selection.")

    if target_layer == MemoryLayer.STRATEGIC:
        anchor = group.target_key.split(":", 1)[-1]
        existing_gap_steps = [failure.observed_gap for failure in failures[:3]]
        template = StrategicTemplate(
            strategy_id=_stable_id("strategy", group.group_key),
            anchor_diagnosis=anchor,
            reasoning_steps=[
                "Review the active unit entities, patient constraints, and applicable experiential rules.",
                "Compare candidate medications against the documented selection and evidence gaps.",
            ],
            required_checks=existing_gap_steps,
            confidence=0.0,
        )
        mutation = MemoryMutation(
            target_layer=target_layer,
            action=MemoryMutationAction.ADD,
            target_key=group.target_key,
            entries=[template.model_dump(mode="json")],
            rationale="Add checks grounded in the observed reasoning failures.",
        )
        return _propose(group, mutation, "Reduce recurrence of the reasoning gap.")

    mutation = MemoryMutation(
        target_layer=MemoryLayer.GENERAL_HEURISTIC,
        action=MemoryMutationAction.ADD,
        target_key=group.target_key,
        entries=[{"text": failure.observed_gap} for failure in failures],
        rationale="Record the repeated planner decomposition failure.",
    )
    return _propose(group, mutation, "Improve planner decomposition.")


def _propose(
    group: EvolutionGroup,
    mutation: MemoryMutation,
    effect: str,
) -> dict[str, Any]:
    return {
        "group_key": group.group_key,
        "decision": "propose",
        "rationale": mutation.rationale,
        "expected_effect": effect,
        "mutation": _mutation_draft_from_memory_mutation(mutation, group).model_dump(
            mode="json"
        ),
    }


def _defer(group: EvolutionGroup, rationale: str) -> dict[str, Any]:
    return {
        "group_key": group.group_key,
        "decision": "defer",
        "rationale": rationale,
        "expected_effect": "",
        "mutation": None,
    }


def _mutation_draft_from_memory_mutation(
    mutation: MemoryMutation,
    group: EvolutionGroup,
) -> BaseModel:
    common = {
        "action": mutation.action,
        "target_memory_ids": mutation.target_memory_ids,
    }
    if mutation.target_layer == MemoryLayer.CANDIDATE:
        return CandidateMutationDraft(
            **common,
            entries=[CandidateMedication.model_validate(entry) for entry in mutation.entries],
        )
    if mutation.target_layer == MemoryLayer.EXPERIENTIAL:
        rules = [ExperientialRule.model_validate(entry) for entry in mutation.entries]
        return ExperientialMutationDraft(
            **common,
            memory_scope=_infer_experiential_memory_scope(mutation, group),
            entries=[
                ExperientialRuleDraft(
                    conditions=ExperientialConditionsDraft(
                        all_of=rule.conditions.all_of,
                        any_of=rule.conditions.any_of,
                        none_of=rule.conditions.none_of,
                        unit_roles=rule.conditions.unit_roles,
                        demographics=[
                            RuleDemographicConditionDraft(
                                field=condition.field,
                                operator=condition.operator,
                                value=_condition_value_text(condition.value),
                            )
                            for condition in rule.conditions.demographics
                        ],
                        clinical_factors=rule.conditions.clinical_factors,
                    ),
                    preference_action=rule.preference_action,
                    source_regimen=rule.source_regimen,
                    target_regimen=rule.target_regimen,
                    rationale=rule.rationale,
                )
                for rule in rules
            ],
        )
    if mutation.target_layer == MemoryLayer.STRATEGIC:
        templates = [StrategicTemplate.model_validate(entry) for entry in mutation.entries]
        return StrategicMutationDraft(
            **common,
            entries=[
                StrategicTemplateDraft(
                    anchor_diagnosis=template.anchor_diagnosis,
                    reasoning_steps=template.reasoning_steps,
                    required_checks=template.required_checks,
                    tool_triggers=template.tool_triggers,
                )
                for template in templates
            ],
        )
    return GeneralHeuristicMutationDraft(
        **common,
        entries=[GeneralHeuristicDraft.model_validate(entry) for entry in mutation.entries],
    )



def _drug_names(failures, context_key: str) -> list[str]:
    values = [
        failure.effective_context.get(context_key)
        for failure in failures
        if failure.effective_context.get(context_key)
    ]
    return list(dict.fromkeys(str(value) for value in values))


def _infer_experiential_memory_scope(
    mutation: MemoryMutation,
    group: EvolutionGroup,
) -> ExperientialMemoryScope:
    recorded_scope = mutation.metadata.get("experiential_memory_scope")
    if recorded_scope:
        return ExperientialMemoryScope(recorded_scope)
    if mutation.target_key.startswith("drug_pair:"):
        return ExperientialMemoryScope.DRUG_PAIR
    anchor_key = _anchor_experiential_key(
        group.failures[0].anchor_diagnosis
    )
    if _normalize_text(mutation.target_key) != _normalize_text(anchor_key):
        return ExperientialMemoryScope.TARGET_GENERAL
    if _normalize_text(group.target_key) == _normalize_text(anchor_key):
        return ExperientialMemoryScope.ANCHOR_GENERAL
    target_type, target_name = _entity_key(group.target_key)
    target = (target_type, _normalize_text(target_name))
    for payload in mutation.entries:
        rule = ExperientialRule.model_validate(payload)
        positive = [*rule.conditions.all_of, *rule.conditions.any_of]
        if target in {
            (condition.entity_type, _normalize_text(condition.name))
            for condition in positive
        }:
            return ExperientialMemoryScope.ANCHOR_JOINT_FOR_TARGET
    return ExperientialMemoryScope.ANCHOR_GENERAL


def _entity_key(target_key: str) -> tuple[str, str]:
    if ":" not in target_key:
        return "diagnosis", target_key
    return tuple(target_key.split(":", 1))  # type: ignore[return-value]


def _proposal_action_for_mutation(
    layer: MemoryLayer, action: str
) -> ProposalActionType:
    if layer == MemoryLayer.CANDIDATE:
        return (
            ProposalActionType.ADD_CANDIDATE
            if action == "add"
            else ProposalActionType.DOWNRANK_CANDIDATE
        )
    if layer == MemoryLayer.EXPERIENTIAL:
        if action in {"split", "merge"}:
            return ProposalActionType.SPLIT_EXPERIENTIAL_RULE
        if action in {"delete", "retire"}:
            return ProposalActionType.RETIRE_RULE
        return ProposalActionType.ADD_EXPERIENTIAL_RULE
    if layer == MemoryLayer.STRATEGIC:
        return ProposalActionType.PATCH_STRATEGY_TEMPLATE
    return ProposalActionType.ADD_GENERAL_HEURISTIC


def _proposal_id(
    *,
    group_key: str,
    target_layer: MemoryLayer,
    target_key: str,
    action_type: ProposalActionType,
    source_failure_ids: list[str],
) -> str:
    payload = json.dumps(
        {
            "group_key": group_key,
            "target_layer": target_layer.value,
            "target_key": target_key,
            "action_type": action_type.value,
            "source_failure_ids": source_failure_ids,
        },
        ensure_ascii=True,
        sort_keys=True,
    )
    return f"proposal-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def _revision_proposal_id(
    original: MemoryUpdateProposal, revised: MemoryUpdateProposal
) -> str:
    mutation = revised.mutation.model_dump(mode="json") if revised.mutation else None
    payload = json.dumps(
        {
            "revision_of": original.proposal_id,
            "mutation": mutation,
        },
        ensure_ascii=True,
        sort_keys=True,
    )
    return f"proposal-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def _stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}-{digest}"


def _proposal_sort_key(proposal: MemoryUpdateProposal) -> tuple[str, str, str]:
    return proposal.target_layer.value, proposal.target_key.casefold(), proposal.proposal_id
