from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable, Literal

from clinical_agent.evolver.committer import MemoryCommitter, append_changelog
from clinical_agent.evolver.deterministic_updates import (
    candidate_proposals,
    decomposition_proposals,
    experiential_candidate_prerequisites,
    simple_selection_proposal,
)
from clinical_agent.evolver.failure_attributor import FailureAttributor
from clinical_agent.evolver.experiential_rule_evaluator import (
    ExperientialProposalAssessment,
    ExperientialRuleEvaluator,
    RuleEvaluationCorpus,
)
from clinical_agent.evolver.memory_materializer import apply_mutations, materialize_memory
from clinical_agent.evolver.evolution_groups import (
    EvolutionGroup,
    build_evolution_groups,
    build_strategy_groups,
)
from clinical_agent.evolver.proposal_generator import (
    ProposalGenerator,
    build_evolution_batches,
    unresolved_generation_warnings,
)
from clinical_agent.evolver.settings import EvolverSettings, get_evolver_settings
from clinical_agent.evolver.validator import ProposalValidator
from clinical_agent.llm.client import LLMClient
from clinical_agent.schemas.evolve import (
    CaseCard,
    EvolverBatchResult,
    EvolvableModule,
    FailureCard,
    FailureType,
    MemoryLayer,
    MemoryCommitRecord,
    MemoryMutation,
    ModuleBehaviorCategory,
    ModuleObservationCard,
    MemoryUpdateProposal,
    ProposalStatus,
    ProposalValidationResult,
)
from clinical_agent.workflow.state import WorkflowState

BatchTriggerReason = Literal[
    "not_triggered",
    "full_dataset",
    "global_failure_threshold",
    "anchor_failure_threshold",
]
BatchSelectionMode = Literal["full_dataset", "threshold_buffer"]
_LAYER_ORDER = {
    MemoryLayer.CANDIDATE: 0,
    MemoryLayer.EXPERIENTIAL: 1,
    MemoryLayer.STRATEGIC: 2,
    MemoryLayer.GENERAL_HEURISTIC: 3,
}


_PREPARATION_CACHE_CONTRACT_VERSION = 4


@dataclass
class EvolutionStageResult:
    memory_payload: dict[str, object]
    proposals: list[MemoryUpdateProposal]
    validations: list[ProposalValidationResult]
    commits: list[MemoryCommitRecord]
    warnings: list[str]
    mutations: list[MemoryMutation]



@dataclass
class _PreparedEvolutionState:
    working_memory: dict[str, object]
    proposals: list[MemoryUpdateProposal]
    validations: list[ProposalValidationResult]
    commits: list[MemoryCommitRecord]
    mutations: list[MemoryMutation]
    experiential_batches: list[list[EvolutionGroup]]


class BatchEvolver:
    """Persistent, attribution-driven Phase-2 evolution over completed cases."""

    def __init__(
        self,
        *,
        settings: EvolverSettings | None = None,
        proposal_checkpoint_dir: str | Path | None = None,
        llm_client: LLMClient | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.settings = settings or get_evolver_settings()
        self.progress_callback = progress_callback
        self.failure_attributor = FailureAttributor(
            settings=self.settings,
            llm_client=llm_client,
        )
        self.experiential_rule_evaluator = ExperientialRuleEvaluator()
        self.proposal_generator = ProposalGenerator(
            settings=self.settings,
            llm_client=llm_client,
            checkpoint_dir=proposal_checkpoint_dir,
            progress_callback=progress_callback,
        )
        self.validator = ProposalValidator()
        self.committer = MemoryCommitter(
            min_cases_to_commit=self.settings.batch_min_cases_to_commit
        )
        self.direct_committer = MemoryCommitter(min_cases_to_commit=1)

    def evolve_from_states(
        self,
        states: list[WorkflowState],
        *,
        changelog_path: str | Path | None = None,
        intermediate_dir: str | Path | None = None,
        selection_mode: BatchSelectionMode = "threshold_buffer",
        memory_path: str | Path | None = None,
        output_memory_path: str | Path | None = None,
        require_complete_generation: bool = False,
    ) -> EvolverBatchResult:
        return self.evolve_from_case_cards(
            [_require_runner_case_card(state) for state in states],
            changelog_path=changelog_path,
            intermediate_dir=intermediate_dir,
            selection_mode=selection_mode,
            memory_path=memory_path,
            output_memory_path=output_memory_path,
            require_complete_generation=require_complete_generation,
        )

    def evolve_from_case_cards(
        self,
        case_cards: list[CaseCard],
        *,
        changelog_path: str | Path | None = None,
        intermediate_dir: str | Path | None = None,
        selection_mode: BatchSelectionMode = "threshold_buffer",
        memory_path: str | Path | None = None,
        output_memory_path: str | Path | None = None,
        require_complete_generation: bool = False,
    ) -> EvolverBatchResult:
        failures, observations = self.attribute_case_cards(case_cards)
        return self.evolve_from_attributions(
            case_cards,
            failures,
            observations,
            changelog_path=changelog_path,
            intermediate_dir=intermediate_dir,
            selection_mode=selection_mode,
            memory_path=memory_path,
            output_memory_path=output_memory_path,
            require_complete_generation=require_complete_generation,
        )

    def attribute_case_card(
        self, case_card: CaseCard
    ) -> tuple[list[FailureCard], list[ModuleObservationCard]]:
        _validate_labeled_case_cards([case_card])
        return self.failure_attributor.attribute_case(case_card)

    def attribute_case_cards(
        self, case_cards: list[CaseCard]
    ) -> tuple[list[FailureCard], list[ModuleObservationCard]]:
        _validate_labeled_case_cards(case_cards)
        return self._attribute_cases(case_cards)

    def evolve_from_attributions(
        self,
        case_cards: list[CaseCard],
        observed_failures: list[FailureCard],
        module_observations: list[ModuleObservationCard] | None = None,
        *,
        changelog_path: str | Path | None = None,
        intermediate_dir: str | Path | None = None,
        selection_mode: BatchSelectionMode = "threshold_buffer",
        memory_path: str | Path | None = None,
        output_memory_path: str | Path | None = None,
        require_complete_generation: bool = False,
        preparation_cache_path: str | Path | None = None,
        preparation_cache_key: dict[str, Any] | None = None,
    ) -> EvolverBatchResult:
        """Evolve pre-attributed cases so a future runner can checkpoint each stage."""

        if self.progress_callback is not None:
            self.progress_callback(
                {"event": "phase", "phase": "prepare_full_corpus"}
            )
        _validate_labeled_case_cards(case_cards)
        module_observations = list(module_observations or [])
        _validate_attribution_inputs(
            case_cards,
            observed_failures,
            module_observations,
        )
        resolved_changelog_path = Path(
            changelog_path or self.settings.batch_changelog_path
        )
        output_dir = (
            Path(intermediate_dir)
            if intermediate_dir is not None
            else self.settings.intermediate_dir
        )
        resolved_output_memory_path = (
            Path(output_memory_path)
            if output_memory_path is not None
            else output_dir / "memory_next.json"
        )
        buffer = FailureBuffer(output_dir / "failure_buffer.json")
        memory_payload = (
            json.loads(Path(memory_path).read_text(encoding="utf-8"))
            if memory_path is not None
            else {}
        )

        buffer_lock = (
            buffer.locked()
            if selection_mode == "threshold_buffer"
            else nullcontext()
        )
        with buffer_lock:
            warnings: list[str] = []
            if selection_mode == "full_dataset":
                new_failures = list(observed_failures)
                new_module_observations = list(module_observations)
                merged_failures = new_failures
                selected = new_failures
                trigger_reason: BatchTriggerReason = "full_dataset"
            else:
                committed_failure_ids = _load_committed_failure_ids(
                    resolved_changelog_path
                )
                new_failures = [
                    failure
                    for failure in observed_failures
                    if failure.failure_id not in committed_failure_ids
                ]
                new_module_observations = [
                    observation
                    for observation in module_observations
                    if _module_observation_failure(observation).failure_id
                    not in committed_failure_ids
                ]
                ignored_committed_count = len(observed_failures) - len(new_failures)
                ignored_module_observation_count = (
                    len(module_observations) - len(new_module_observations)
                )
                if ignored_module_observation_count:
                    warnings.append(
                        f"already_committed_module_observations_ignored:"
                        f"{ignored_module_observation_count}"
                    )
                if ignored_committed_count:
                    warnings.append(
                        f"already_committed_failures_ignored:{ignored_committed_count}"
                    )
                buffered_failures, buffer_warnings = buffer.load()
                warnings.extend(buffer_warnings)
                merged_failures = _merge_failures(buffered_failures, new_failures)
                threshold_selected, trigger_reason = _select_failures_for_evolve(
                    merged_failures,
                    global_threshold=self.settings.batch_global_failure_trigger,
                    anchor_threshold=self.settings.batch_anchor_failure_trigger,
                )
                selected_by_id = {
                    failure.failure_id: failure
                    for failure in threshold_selected
                }
                for failure in merged_failures:
                    if failure.failure_type == FailureType.CANDIDATE_MISS:
                        selected_by_id.setdefault(failure.failure_id, failure)
                selected = sorted(
                    selected_by_id.values(), key=lambda failure: failure.failure_id
                )
            evolution_groups = build_evolution_groups(selected)
            processed_group_keys = [group.group_key for group in evolution_groups]

            if (
                selection_mode != "full_dataset"
                and not selected
                and not new_module_observations
            ):
                if selection_mode == "threshold_buffer":
                    buffer.save(merged_failures)
                result = EvolverBatchResult(
                    case_count=len(case_cards),
                    failure_count=len(observed_failures),
                    proposal_count=0,
                    validation_count=0,
                    committed_count=0,
                    buffered_failure_count=len(merged_failures),
                    selected_failure_count=0,
                    remaining_buffered_failure_count=len(merged_failures),
                    trigger_reason=trigger_reason,
                    processed_group_keys=[],
                    warnings=warnings,
                    failure_cards=observed_failures,
                    module_observations=module_observations,
                )
                self._write_intermediate_if_enabled(
                    result,
                    output_dir,
                    selected_failures=[],
                )
                return result

            proposals, validations, commits, generation_warnings, mutations = (
                self._evolve_in_layer_order(
                    evolution_groups,
                    selected_failures=selected,
                    module_observations=(
                        new_module_observations
                        if selection_mode == "full_dataset" or trigger_reason != "not_triggered"
                        else []
                    ),
                    memory_payload=memory_payload,
                    evaluation_cases=case_cards,
                    changelog_path=resolved_changelog_path,
                    preparation_cache_path=preparation_cache_path,
                    preparation_cache_key=preparation_cache_key,
                )
            )
            warnings.extend(generation_warnings)
            if require_complete_generation and _has_generation_failures(
                generation_warnings
            ):
                raise RuntimeError(
                    "Phase-2 evolution is incomplete; failed LLM batches were not committed. "
                    + "; ".join(generation_warnings)
                )
            committed_failure_ids = {
                failure_id
                for commit in commits
                for failure_id in commit.source_failure_ids
            }
            materialized_path = None
            if memory_path is not None and (mutations or commits):
                if self.progress_callback is not None:
                    self.progress_callback(
                        {"event": "phase", "phase": "materialize_memory"}
                    )
                materialized_path = materialize_memory(
                    memory_path,
                    mutations,
                    resolved_output_memory_path,
                )
            remaining_failures = [
                failure
                for failure in merged_failures
                if failure.failure_id not in committed_failure_ids
            ]
            if selection_mode == "threshold_buffer":
                buffer.save(remaining_failures)
            elif remaining_failures:
                warnings.append(
                    f"uncommitted_failures_retained_in_batch_artifacts:{len(remaining_failures)}"
                )

            if proposals and not commits:
                warnings.append("no_proposal_committed_failures_retained")

            result = EvolverBatchResult(
                case_count=len(case_cards),
                failure_count=len(observed_failures),
                proposal_count=len(proposals),
                validation_count=len(validations),
                committed_count=len(commits),
                buffered_failure_count=(
                    len(merged_failures) if selection_mode == "threshold_buffer" else 0
                ),
                selected_failure_count=len(selected),
                remaining_buffered_failure_count=(
                    len(remaining_failures)
                    if selection_mode == "threshold_buffer"
                    else 0
                ),
                trigger_reason=trigger_reason,
                processed_group_keys=processed_group_keys,
                warnings=_dedupe(warnings),
                failure_cards=observed_failures,
                module_observations=module_observations,
                proposals=proposals,
                validation_results=validations,
                commits=commits,
                output_memory_path=(
                    str(materialized_path) if materialized_path is not None else None
                ),
            )
            _write_json_atomic(
                output_dir / "batch_result.json", result.model_dump(mode="json")
            )
            self._write_intermediate_if_enabled(
                result,
                output_dir,
                selected_failures=selected,
            )
            append_changelog(resolved_changelog_path, commits)
            return result

    def _evolve_in_layer_order(
        self,
        evolution_groups: list[EvolutionGroup],
        *,
        selected_failures: list[FailureCard] | None = None,
        module_observations: list[ModuleObservationCard] | None = None,
        memory_payload: dict[str, object],
        evaluation_cases: list[CaseCard],
        changelog_path: Path,
        preparation_cache_path: str | Path | None = None,
        preparation_cache_key: dict[str, Any] | None = None,
    ):
        experiential = self.evolve_experiential_stage(
            evolution_groups,
            selected_failures=selected_failures,
            memory_payload=memory_payload,
            evaluation_cases=evaluation_cases,
            changelog_path=changelog_path,
            preparation_cache_path=preparation_cache_path,
            preparation_cache_key=preparation_cache_key,
        )
        strategic = self.evolve_strategic_stage(
            selected_failures=selected_failures or [
                failure
                for group in evolution_groups
                for failure in group.failures
            ],
            memory_payload=experiential.memory_payload,
            evaluation_cases=evaluation_cases,
        )
        general = self.evolve_general_stage(
            module_observations=module_observations or [],
            memory_payload=strategic.memory_payload,
        )
        stages = (experiential, strategic, general)
        return (
            [item for stage in stages for item in stage.proposals],
            [item for stage in stages for item in stage.validations],
            [item for stage in stages for item in stage.commits],
            [item for stage in stages for item in stage.warnings],
            [item for stage in stages for item in stage.mutations],
        )

    def evolve_experiential_stage(
        self,
        evolution_groups: list[EvolutionGroup],
        *,
        selected_failures: list[FailureCard] | None,
        memory_payload: dict[str, object],
        evaluation_cases: list[CaseCard],
        changelog_path: Path,
        preparation_cache_path: str | Path | None = None,
        preparation_cache_key: dict[str, Any] | None = None,
    ) -> EvolutionStageResult:
        if selected_failures is None:
            selected_failures = [
                failure
                for group in evolution_groups
                for failure in group.failures
            ]
        prepared = _load_preparation_cache(
            preparation_cache_path,
            cache_key=preparation_cache_key,
            selected_failures=selected_failures,
            evolution_groups=evolution_groups,
            memory_payload=memory_payload,
        )
        if prepared is not None and self.progress_callback is not None:
            self.progress_callback(
                {"event": "phase", "phase": "restore_preparation_cache"}
            )
        evaluation_corpus = self.experiential_rule_evaluator.build_corpus(
            evaluation_cases
        )
        if prepared is None:
            prepared = self._prepare_deterministic_stages(
                evolution_groups,
                selected_failures=selected_failures,
                memory_payload=memory_payload,
                evaluation_cases=evaluation_cases,
                evaluation_corpus=evaluation_corpus,
                changelog_path=changelog_path,
            )
            _write_preparation_cache(
                preparation_cache_path,
                cache_key=preparation_cache_key,
                selected_failures=selected_failures,
                prepared=prepared,
            )

        working_memory = prepared.working_memory
        proposals = list(prepared.proposals)
        validations = list(prepared.validations)
        commits = list(prepared.commits)
        mutations = list(prepared.mutations)
        warnings: list[str] = []
        experiential_batches = prepared.experiential_batches
        llm_experiential, generation_warnings = (
            self.proposal_generator.generate_batches(
                experiential_batches,
                memory_payload=working_memory,
                target_layer=MemoryLayer.EXPERIENTIAL,
            )
            if experiential_batches
            else ([], [])
        )
        warnings.extend(generation_warnings)
        (
            llm_experiential,
            llm_experiential_validations,
            repair_warnings,
        ) = self._prepare_experiential_batches(
            experiential_batches,
            llm_experiential,
            working_memory=working_memory,
            evaluation_corpus=evaluation_corpus,
        )
        warnings.extend(repair_warnings)
        fallback_proposals, fallback_validations = (
            self._prepare_deferred_selection_fallbacks(
                experiential_batches,
                initial_proposals=llm_experiential,
                generation_warnings=generation_warnings,
                working_memory=working_memory,
                evaluation_corpus=evaluation_corpus,
            )
        )
        llm_experiential.extend(fallback_proposals)
        llm_experiential_validations.extend(fallback_validations)

        passed_experiential_ids = {
            validation.proposal_id
            for validation in llm_experiential_validations
            if validation.passed
        }
        candidate_prerequisites, blocked_experiential = (
            experiential_candidate_prerequisites(
                [
                    proposal
                    for proposal in llm_experiential
                    if proposal.proposal_id in passed_experiential_ids
                ],
                failures=selected_failures,
                case_cards=evaluation_cases,
                memory_payload=working_memory,
            )
        )
        prerequisite_validations = [
            self._validate_direct_proposal(
                proposal, memory_payload=working_memory
            )
            for proposal in candidate_prerequisites
        ]
        prerequisite_commits = self.direct_committer.commit(
            candidate_prerequisites,
            prerequisite_validations,
            changelog_path=changelog_path,
            persist=False,
        )
        working_memory, prerequisite_mutations = _apply_committed_stage(
            working_memory,
            candidate_prerequisites,
            prerequisite_commits,
        )
        if blocked_experiential:
            proposals_by_id = {
                proposal.proposal_id: proposal for proposal in llm_experiential
            }
            revised_validations = []
            for validation in llm_experiential_validations:
                reasons = blocked_experiential.get(validation.proposal_id)
                if not reasons or not validation.passed:
                    revised_validations.append(validation)
                    continue
                proposal = proposals_by_id.get(validation.proposal_id)
                if proposal is not None:
                    proposal.status = ProposalStatus.REJECTED
                revised_validations.append(
                    validation.model_copy(
                        update={
                            "passed": False,
                            "reasons": [*validation.reasons, *reasons],
                            "validator_name": "candidate_prerequisite",
                        }
                    )
                )
                warnings.append(
                    f"experiential_candidate_prerequisite_failed:"
                    f"{validation.proposal_id}:{'|'.join(reasons)}"
                )
            llm_experiential_validations = revised_validations

        proposals.extend(candidate_prerequisites)
        validations.extend(prerequisite_validations)
        commits.extend(prerequisite_commits)
        mutations.extend(prerequisite_mutations)

        experiential_commits = self.committer.commit(
            llm_experiential,
            llm_experiential_validations,
            changelog_path=changelog_path,
            persist=False,
        )
        working_memory, experiential_mutations = _apply_committed_stage(
            working_memory, llm_experiential, experiential_commits
        )
        proposals.extend(llm_experiential)
        validations.extend(llm_experiential_validations)
        commits.extend(experiential_commits)
        mutations.extend(experiential_mutations)
        return EvolutionStageResult(
            memory_payload=working_memory,
            proposals=proposals,
            validations=validations,
            commits=commits,
            warnings=warnings,
            mutations=mutations,
        )

    def evolve_strategic_stage(
        self,
        *,
        selected_failures: list[FailureCard],
        memory_payload: dict[str, object],
        evaluation_cases: list[CaseCard],
    ) -> EvolutionStageResult:
        strategy_groups = build_strategy_groups(
            evaluation_cases,
            selected_failures,
            memory_payload,
        )
        proposals, warnings = (
            self.proposal_generator.generate_batches(
                [[group] for group in strategy_groups],
                memory_payload=memory_payload,
                target_layer=MemoryLayer.STRATEGIC,
            )
            if strategy_groups
            else ([], [])
        )
        validations = [
            self._validate_structural_proposal(
                proposal,
                validator_name="strategy_structural",
                memory_payload=memory_payload,
            )
            for proposal in proposals
        ]
        commits = self.committer.commit(
            proposals,
            validations,
            persist=False,
        )
        updated_memory, mutations = _apply_committed_stage(
            memory_payload, proposals, commits
        )
        return EvolutionStageResult(
            memory_payload=updated_memory,
            proposals=proposals,
            validations=validations,
            commits=commits,
            warnings=warnings,
            mutations=mutations,
        )

    def evolve_general_stage(
        self,
        *,
        module_observations: list[ModuleObservationCard],
        memory_payload: dict[str, object],
    ) -> EvolutionStageResult:
        memory_payload = copy.deepcopy(memory_payload)
        general_heuristics = memory_payload.get("general_heuristics")
        if isinstance(general_heuristics, dict):
            general_heuristics.pop("all", None)
        module_groups = _module_observation_groups(
            module_observations,
            min_cases=self.settings.batch_min_module_observation_cases,
        )
        proposals, warnings = (
            self.proposal_generator.generate_batches(
                _module_observation_batches(module_groups),
                memory_payload=memory_payload,
                target_layer=MemoryLayer.GENERAL_HEURISTIC,
            )
            if module_groups
            else ([], [])
        )
        validations = [
            self._validate_structural_proposal(
                proposal,
                validator_name="general_heuristic_structural",
                memory_payload=memory_payload,
            )
            for proposal in proposals
        ]
        commits = self.committer.commit(
            proposals,
            validations,
            persist=False,
        )
        updated_memory, mutations = _apply_committed_stage(
            memory_payload, proposals, commits
        )
        return EvolutionStageResult(
            memory_payload=updated_memory,
            proposals=proposals,
            validations=validations,
            commits=commits,
            warnings=warnings,
            mutations=mutations,
        )

    def _prepare_deterministic_stages(
        self,
        evolution_groups: list[EvolutionGroup],
        *,
        selected_failures: list[FailureCard],
        memory_payload: dict[str, object],
        evaluation_cases: list[CaseCard],
        evaluation_corpus: RuleEvaluationCorpus,
        changelog_path: Path,
    ) -> _PreparedEvolutionState:
        working_memory = memory_payload
        proposals: list[MemoryUpdateProposal] = []
        validations: list[ProposalValidationResult] = []
        commits: list[MemoryCommitRecord] = []
        mutations: list[MemoryMutation] = []

        candidate_stage = candidate_proposals(
            selected_failures,
            case_cards=evaluation_cases,
        )
        candidate_validations = [
            self._validate_direct_proposal(
                proposal, memory_payload=working_memory
            )
            for proposal in candidate_stage
        ]
        candidate_commits = self.direct_committer.commit(
            candidate_stage,
            candidate_validations,
            changelog_path=changelog_path,
            persist=False,
        )
        working_memory, candidate_mutations = _apply_committed_stage(
            working_memory, candidate_stage, candidate_commits
        )
        proposals.extend(candidate_stage)
        validations.extend(candidate_validations)
        commits.extend(candidate_commits)
        mutations.extend(candidate_mutations)

        decomposition_stage = decomposition_proposals(selected_failures)
        decomposition_validations = [
            self._validate_direct_proposal(
                proposal, memory_payload=working_memory
            )
            for proposal in decomposition_stage
        ]
        decomposition_commits = self.committer.commit(
            decomposition_stage,
            decomposition_validations,
            changelog_path=changelog_path,
            persist=False,
        )
        working_memory, decomposition_mutations = _apply_committed_stage(
            working_memory, decomposition_stage, decomposition_commits
        )
        proposals.extend(decomposition_stage)
        validations.extend(decomposition_validations)
        commits.extend(decomposition_commits)
        mutations.extend(decomposition_mutations)

        experiential_groups = [
            group
            for group in evolution_groups
            if group.failure_type in {
                FailureType.SELECTION_MISS,
                FailureType.SAFETY_MISS,
            }
        ]
        direct_experiential: list[MemoryUpdateProposal] = []
        direct_validations: list[ProposalValidationResult] = []
        llm_experiential_groups: list[EvolutionGroup] = []
        for group in experiential_groups:
            direct = simple_selection_proposal(
                group,
                memory_payload=working_memory,
                min_support=self.settings.batch_min_experiential_support,
            )
            if direct is None:
                llm_experiential_groups.append(group)
                continue
            calibrated = self.experiential_rule_evaluator.calibrate(
                direct, evaluation_corpus
            )
            assessment = self._assess_experiential_proposal(
                calibrated,
                evaluation_corpus=evaluation_corpus,
                working_memory=working_memory,
            )
            direct_experiential.append(calibrated)
            if assessment.requires_revision:
                calibrated.status = ProposalStatus.REJECTED
                direct_validations.append(
                    _experiential_evaluation_failure(calibrated, assessment)
                )
                llm_experiential_groups.append(group)
            else:
                direct_validations.append(
                    self._validate_structural_proposal(
                        calibrated,
                        validator_name="full_dataset_rule_evaluator",
                        memory_payload=working_memory,
                    )
                )

        direct_commits = self.committer.commit(
            direct_experiential,
            direct_validations,
            changelog_path=changelog_path,
            persist=False,
        )
        working_memory, direct_mutations = _apply_committed_stage(
            working_memory, direct_experiential, direct_commits
        )
        proposals.extend(direct_experiential)
        validations.extend(direct_validations)
        commits.extend(direct_commits)
        mutations.extend(direct_mutations)

        experiential_batches = build_evolution_batches(
            llm_experiential_groups,
            memory_payload=working_memory,
            target_layer=MemoryLayer.EXPERIENTIAL,
            settings=self.settings,
        )
        return _PreparedEvolutionState(
            working_memory=working_memory,
            proposals=proposals,
            validations=validations,
            commits=commits,
            mutations=mutations,
            experiential_batches=experiential_batches,
        )

    def _prepare_experiential_stage(
        self,
        groups,
        initial_proposals: list[MemoryUpdateProposal],
        *,
        working_memory: dict[str, object],
        evaluation_cases: list[CaseCard],
    ) -> tuple[
        list[MemoryUpdateProposal],
        list[ProposalValidationResult],
        list[str],
    ]:
        return self._prepare_experiential_batches(
            [[group] for group in groups],
            initial_proposals,
            working_memory=working_memory,
            evaluation_corpus=self.experiential_rule_evaluator.build_corpus(
                evaluation_cases
            ),
        )

    def _prepare_experiential_batches(
        self,
        batches: list[list[EvolutionGroup]],
        initial_proposals: list[MemoryUpdateProposal],
        *,
        working_memory: dict[str, object],
        evaluation_corpus: RuleEvaluationCorpus,
    ) -> tuple[
        list[MemoryUpdateProposal],
        list[ProposalValidationResult],
        list[str],
    ]:
        group_by_failures = {
            frozenset(failure.failure_id for failure in group.failures): group
            for batch in batches
            for group in batch
        }
        batch_index_by_group = {
            group.group_key: index
            for index, batch in enumerate(batches)
            for group in batch
        }
        proposals: list[MemoryUpdateProposal] = []
        validations: list[ProposalValidationResult] = []
        failed_by_batch: dict[
            int, list[tuple[EvolutionGroup, MemoryUpdateProposal, ExperientialProposalAssessment]]
        ] = {}
        warnings: list[str] = []

        for proposal in initial_proposals:
            try:
                calibrated = self.experiential_rule_evaluator.calibrate(
                    proposal, evaluation_corpus
                )
                assessment = self._assess_experiential_proposal(
                    calibrated,
                    evaluation_corpus=evaluation_corpus,
                    working_memory=working_memory,
                )
            except ValueError as exc:
                proposal.status = ProposalStatus.REJECTED
                proposals.append(proposal)
                validations.append(_malformed_experiential_validation(proposal, exc))
                warnings.append(
                    f"malformed_experiential_proposal_rejected:{proposal.proposal_id}"
                )
                continue
            proposals.append(calibrated)
            if not assessment.requires_revision:
                validations.append(
                    self._validate_structural_proposal(
                        calibrated,
                        validator_name="full_dataset_rule_evaluator",
                        memory_payload=working_memory,
                    )
                )
                continue
            calibrated.status = ProposalStatus.REJECTED
            validations.append(
                _experiential_evaluation_failure(calibrated, assessment)
            )
            group = group_by_failures.get(
                frozenset(calibrated.source_failure_ids)
            )
            if group is None:
                warnings.append(
                    f"experiential_revision_group_missing:{calibrated.proposal_id}"
                )
                continue
            failed_by_batch.setdefault(
                batch_index_by_group[group.group_key], []
            ).append((group, calibrated, assessment))

        repair_requests = []
        for index in sorted(failed_by_batch):
            items = failed_by_batch[index]
            repair_requests.append(
                (
                    [item[0] for item in items],
                    {item[0].group_key: item[1] for item in items},
                    {
                        item[0].group_key: item[2].prompt_payload()
                        for item in items
                    },
                )
            )
        revised_proposals, revision_warnings = (
            self.proposal_generator.revise_experiential_batches(
                repair_requests, memory_payload=working_memory
            )
            if repair_requests
            else ([], [])
        )
        warnings.extend(revision_warnings)
        for proposal in revised_proposals:
            try:
                calibrated = self.experiential_rule_evaluator.calibrate(
                    proposal, evaluation_corpus
                )
                assessment = self._assess_experiential_proposal(
                    calibrated,
                    evaluation_corpus=evaluation_corpus,
                    working_memory=working_memory,
                )
            except ValueError as exc:
                proposal.status = ProposalStatus.REJECTED
                proposals.append(proposal)
                validations.append(_malformed_experiential_validation(proposal, exc))
                warnings.append(
                    f"malformed_experiential_revision_rejected:{proposal.proposal_id}"
                )
                continue
            proposals.append(calibrated)
            if assessment.requires_revision:
                calibrated.status = ProposalStatus.REJECTED
                validations.append(
                    _experiential_evaluation_failure(calibrated, assessment)
                )
            else:
                validations.append(
                    self._validate_structural_proposal(
                        calibrated,
                        validator_name="full_dataset_rule_evaluator",
                        memory_payload=working_memory,
                    )
                )

        return (
            sorted(proposals, key=_proposal_sort_key),
            sorted(validations, key=lambda item: item.proposal_id),
            warnings,
        )

    def _prepare_deferred_selection_fallbacks(
        self,
        batches: list[list[EvolutionGroup]],
        *,
        initial_proposals: list[MemoryUpdateProposal],
        generation_warnings: list[str],
        working_memory: dict[str, object],
        evaluation_corpus: RuleEvaluationCorpus,
    ) -> tuple[list[MemoryUpdateProposal], list[ProposalValidationResult]]:
        """Evaluate conservative rules for safe groups the LLM left unchanged."""

        proposed_failure_sets = {
            frozenset(proposal.source_failure_ids) for proposal in initial_proposals
        }
        failed_batch_indexes = _failed_evolution_batch_indexes(generation_warnings)
        proposals: list[MemoryUpdateProposal] = []
        validations: list[ProposalValidationResult] = []
        for batch_index, batch in enumerate(batches):
            if batch_index in failed_batch_indexes:
                continue
            for group in batch:
                failure_ids = frozenset(
                    failure.failure_id for failure in group.failures
                )
                if failure_ids in proposed_failure_sets:
                    continue
                proposal = simple_selection_proposal(
                    group,
                    memory_payload=working_memory,
                    min_support=1,
                    allow_existing_memory=True,
                    deterministic_kind=(
                        "deferred_selection_full_corpus_fallback"
                    ),
                )
                if proposal is None:
                    continue
                calibrated = self.experiential_rule_evaluator.calibrate(
                    proposal, evaluation_corpus
                )
                assessment = self._assess_experiential_proposal(
                    calibrated,
                    evaluation_corpus=evaluation_corpus,
                    working_memory=working_memory,
                )
                if assessment.requires_revision:
                    continue
                proposals.append(calibrated)
                validations.append(
                    self._validate_structural_proposal(
                        calibrated,
                        validator_name="full_dataset_rule_evaluator",
                        memory_payload=working_memory,
                    )
                )
        return proposals, validations

    def _assess_experiential_proposal(
        self,
        proposal: MemoryUpdateProposal,
        *,
        evaluation_corpus: RuleEvaluationCorpus,
        working_memory: dict[str, object],
    ) -> ExperientialProposalAssessment:
        return self.experiential_rule_evaluator.assess(
            proposal,
            evaluation_corpus,
            memory_payload=working_memory,
            min_support=self.settings.batch_min_experiential_support,
            min_confidence=self.settings.batch_min_experiential_confidence,
            min_jaccard_gain=self.settings.batch_min_experiential_jaccard_gain,
            min_f1_gain=self.settings.batch_min_experiential_f1_gain,
        )

    def _validate_direct_proposal(
        self,
        proposal: MemoryUpdateProposal,
        *,
        memory_payload: dict[str, object] | None = None,
    ) -> ProposalValidationResult:
        return self._validate_structural_proposal(
            proposal,
            validator_name="deterministic_structural",
            memory_payload=memory_payload,
        )

    def _validate_structural_proposal(
        self,
        proposal: MemoryUpdateProposal,
        *,
        validator_name: str,
        memory_payload: dict[str, object] | None = None,
    ) -> ProposalValidationResult:
        validation = self.validator.validate(
            proposal, memory_payload=memory_payload
        )
        proposal.status = (
            ProposalStatus.VALIDATED
            if validation.passed
            else ProposalStatus.REJECTED
        )
        return validation.model_copy(update={"validator_name": validator_name})

    def _attribute_cases(
        self, case_cards: list[CaseCard]
    ) -> tuple[list[FailureCard], list[ModuleObservationCard]]:
        if self.settings.batch_max_workers == 1 or len(case_cards) < 2:
            results = [
                self.failure_attributor.attribute_case(case_card)
                for case_card in case_cards
            ]
            return _merge_attribution_results(results)
        failures: list[FailureCard] = []
        observations: list[ModuleObservationCard] = []
        with ThreadPoolExecutor(
            max_workers=min(self.settings.batch_max_workers, len(case_cards))
        ) as executor:
            futures = [
                executor.submit(
                    self.failure_attributor.attribute_case,
                    case_card,
                )
                for case_card in case_cards
            ]
            for future in as_completed(futures):
                case_failures, case_observations = future.result()
                failures.extend(case_failures)
                observations.extend(case_observations)
        return (
            sorted(failures, key=lambda failure: failure.failure_id),
            sorted(
                observations,
                key=lambda observation: (
                    observation.module.value,
                    observation.case_id,
                ),
            ),
        )

    def _write_intermediate_if_enabled(
        self,
        result: EvolverBatchResult,
        output_dir: Path,
        *,
        selected_failures: list[FailureCard],
    ) -> None:
        if self.settings.write_intermediate_cards:
            _write_intermediate(
                result,
                output_dir,
                selected_failures=selected_failures,
            )



def _malformed_experiential_validation(
    proposal: MemoryUpdateProposal,
    error: ValueError,
) -> ProposalValidationResult:
    return ProposalValidationResult(
        proposal_id=proposal.proposal_id,
        passed=False,
        safety_risk=False,
        validator_name="experiential_rule_schema",
        reasons=[f"invalid_experiential_rule:{error}"],
    )


def _merge_attribution_results(
    results: list[tuple[list[FailureCard], list[ModuleObservationCard]]],
) -> tuple[list[FailureCard], list[ModuleObservationCard]]:
    failures = [failure for case_failures, _ in results for failure in case_failures]
    observations = [
        observation
        for _, case_observations in results
        for observation in case_observations
    ]
    return (
        sorted(failures, key=lambda failure: failure.failure_id),
        sorted(
            observations,
            key=lambda observation: (
                observation.module.value,
                observation.case_id,
            ),
        ),
    )


def _module_observation_groups(
    observations: list[ModuleObservationCard], *, min_cases: int
) -> list[EvolutionGroup]:
    by_behavior: dict[
        tuple[str, ModuleBehaviorCategory], list[ModuleObservationCard]
    ] = {}
    for observation in observations:
        if observation.behavior_category == ModuleBehaviorCategory.OTHER:
            continue
        scope = _module_observation_scope(observation)
        key = (scope, observation.behavior_category)
        by_behavior.setdefault(key, []).append(observation)

    groups: list[EvolutionGroup] = []
    for scope, category in sorted(
        by_behavior,
        key=lambda value: (value[0], value[1].value),
    ):
        items = by_behavior[(scope, category)]
        if len({item.case_id for item in items}) < max(1, min_cases):
            continue
        failures = tuple(
            _module_observation_failure(item)
            for item in sorted(items, key=lambda value: value.case_id)
        )
        groups.append(
            EvolutionGroup(
                group_key=f"module_heuristic|{scope}|{category.value}",
                failure_type=FailureType.DECOMPOSITION_MISS,
                target_key=f"general_heuristic:{scope}",
                failures=failures,
                group_kind="module_observation",
            )
        )
    return groups


def _module_observation_batches(
    groups: list[EvolutionGroup],
) -> list[list[EvolutionGroup]]:
    """Use one call per module scope while keeping behavior categories independent."""
    by_scope: dict[str, list[EvolutionGroup]] = {}
    for group in groups:
        by_scope.setdefault(group.target_key, []).append(group)
    return [
        sorted(by_scope[target_key], key=lambda group: group.group_key)
        for target_key in sorted(by_scope)
    ]


def _module_observation_scope(observation: ModuleObservationCard) -> str:
    module = observation.module.value
    if observation.module != EvolvableModule.AUDITOR:
        return module

    gate_by_abbreviation = {
        "hs": "hard_safety_gate",
        "ca": "clinical_adequacy_gate",
        "ec": "evidence_coherence_gate",
    }
    gates = {
        gate_by_abbreviation[parts[1]]
        for critique_id in observation.supporting_critique_ids
        if len(parts := critique_id.split("-")) >= 3
        and parts[1] in gate_by_abbreviation
    }
    if len(gates) == 1:
        return f"auditor:{next(iter(gates))}"
    return module


def _module_observation_failure(
    observation: ModuleObservationCard,
) -> FailureCard:
    scope = _module_observation_scope(observation)
    fingerprint = json.dumps(
        observation.model_dump(mode="json"),
        ensure_ascii=True,
        sort_keys=True,
    )
    suffix = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:16]
    anchor = observation.related_entities[0] if observation.related_entities else "__module__"
    return FailureCard(
        failure_id=f"module-observation-{observation.case_id}-{suffix}",
        case_id=observation.case_id,
        affected_unit_id=(
            observation.affected_unit_ids[0]
            if observation.affected_unit_ids
            else None
        ),
        anchor_diagnosis=anchor,
        related_diagnoses=list(observation.related_entities),
        failure_type=FailureType.DECOMPOSITION_MISS,
        target_key=f"general_heuristic:{scope}",
        observed_gap=observation.issue,
        effective_context={
            "module": observation.module.value,
            "heuristic_scope": scope,
            "behavior_category": observation.behavior_category.value,
            "expected_impact": observation.expected_impact,
            "affected_unit_ids": observation.affected_unit_ids,
            "supporting_critique_ids": observation.supporting_critique_ids,
            "related_entities": observation.related_entities,
        },
        suggested_update_targets=[f"general_heuristic:{scope}"],
    )


def _apply_committed_stage(
    memory_payload: dict[str, object],
    proposals: list[MemoryUpdateProposal],
    commits,
) -> tuple[dict[str, object], list]:
    committed_ids = {commit.proposal_id for commit in commits}
    stage_mutations = [
        proposal.mutation
        for proposal in proposals
        if proposal.proposal_id in committed_ids and proposal.mutation is not None
    ]
    if not stage_mutations:
        return memory_payload, []
    return apply_mutations(memory_payload, stage_mutations), stage_mutations

def _experiential_evaluation_failure(
    proposal: MemoryUpdateProposal,
    assessment: ExperientialProposalAssessment,
) -> ProposalValidationResult:
    return ProposalValidationResult(
        proposal_id=proposal.proposal_id,
        passed=False,
        safety_risk=False,
        validator_name="experiential_rule_evaluator",
        reasons=list(assessment.reasons),
    )


def _failed_evolution_batch_indexes(warnings: list[str]) -> set[int]:
    prefix = "evolution_batch_"
    marker = "_failed:"
    indexes: set[int] = set()
    for warning in warnings:
        if not warning.startswith(prefix) or marker not in warning:
            continue
        raw_index = warning[len(prefix) :].split(marker, 1)[0]
        if raw_index.isdigit():
            indexes.add(int(raw_index))
    return indexes


class FailureBufferError(RuntimeError):
    """Raised when a persisted Failure Buffer cannot be read safely."""


class FailureBuffer:
    """Atomic JSON buffer for pending FailureCards with a process-level file lock."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")

    @contextmanager
    def locked(self) -> Iterator[None]:
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def load(self) -> tuple[list[FailureCard], list[str]]:
        if not self.path.exists():
            return [], []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise FailureBufferError(
                f"Could not parse Failure Buffer {self.path}: {exc}"
            ) from exc
        if not isinstance(payload, list):
            raise FailureBufferError(
                f"Failure Buffer {self.path} must contain a JSON list."
            )

        failures: list[FailureCard] = []
        for index, item in enumerate(payload):
            try:
                failures.append(FailureCard.model_validate(item))
            except Exception as exc:
                raise FailureBufferError(
                    f"Invalid FailureCard at index {index} in {self.path}: {exc}"
                ) from exc
        return _merge_failures([], failures), []

    def save(self, failures: list[FailureCard]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary_path.write_text(
            json.dumps(
                [failure.model_dump(mode="json") for failure in failures],
                ensure_ascii=True,
                indent=2,
            ),
            encoding="utf-8",
        )
        temporary_path.replace(self.path)



def _load_committed_failure_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()

    import fcntl

    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    committed: set[str] = set()
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_SH)
        try:
            for line_number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(),
                start=1,
            ):
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                    failure_ids = payload["source_failure_ids"]
                    if not isinstance(failure_ids, list):
                        raise TypeError("source_failure_ids must be a list")
                    committed.update(str(item) for item in failure_ids)
                except Exception as exc:
                    raise FailureBufferError(
                        f"Invalid changelog line {line_number} in {path}: {exc}"
                    ) from exc
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    return committed


def _select_failures_for_evolve(
    failures: list[FailureCard],
    *,
    global_threshold: int,
    anchor_threshold: int,
) -> tuple[list[FailureCard], BatchTriggerReason]:
    if not failures:
        return [], "not_triggered"
    if len(failures) >= global_threshold:
        return failures, "global_failure_threshold"

    counts = Counter(failure.anchor_diagnosis for failure in failures)
    selected_anchors = {
        anchor for anchor, count in counts.items() if count >= anchor_threshold
    }
    if selected_anchors:
        return (
            [
                failure
                for failure in failures
                if failure.anchor_diagnosis in selected_anchors
            ],
            "anchor_failure_threshold",
        )
    return [], "not_triggered"


def _merge_failures(
    existing: list[FailureCard],
    incoming: list[FailureCard],
) -> list[FailureCard]:
    by_id = {failure.failure_id: failure for failure in existing}
    for failure in incoming:
        by_id.setdefault(failure.failure_id, failure)
    return sorted(
        by_id.values(),
        key=lambda failure: (
            failure.anchor_diagnosis.casefold(),
            failure.failure_type.value,
            failure.case_id,
            failure.failure_id,
        ),
    )



def _proposal_sort_key(proposal: MemoryUpdateProposal) -> tuple[int, str, str]:
    return (
        _LAYER_ORDER[proposal.target_layer],
        proposal.target_key.casefold(),
        proposal.proposal_id,
    )


def _validate_labeled_case_cards(case_cards: list[CaseCard]) -> None:
    unlabeled_case_ids = [
        case_card.case_id
        for case_card in case_cards
        if not case_card.true_medications
    ]
    if unlabeled_case_ids:
        raise ValueError(
            "Batch evolution requires labeled runner CaseCards; empty true_medications "
            f"for: {', '.join(unlabeled_case_ids[:10])}"
        )


def _validate_attribution_inputs(
    case_cards: list[CaseCard],
    failures: list[FailureCard],
    observations: list[ModuleObservationCard],
) -> None:
    case_ids = [case.case_id for case in case_cards]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Phase-2 CaseCard IDs must be unique.")
    known_case_ids = set(case_ids)
    unknown_failure_cases = sorted(
        {failure.case_id for failure in failures} - known_case_ids
    )
    unknown_observation_cases = sorted(
        {observation.case_id for observation in observations} - known_case_ids
    )
    failure_ids = [failure.failure_id for failure in failures]
    if unknown_failure_cases:
        raise ValueError(
            "FailureCards reference unknown cases: "
            + ", ".join(unknown_failure_cases[:10])
        )
    if unknown_observation_cases:
        raise ValueError(
            "Module observations reference unknown cases: "
            + ", ".join(unknown_observation_cases[:10])
        )
    if len(failure_ids) != len(set(failure_ids)):
        raise ValueError("Phase-2 FailureCard IDs must be unique.")


def _require_runner_case_card(state: WorkflowState) -> CaseCard:
    if state.case_card is None:
        raise ValueError(
            f"WorkflowState {state.run_id!r} has no runner-generated CaseCard. "
            "Run the case_card pipeline stage before batch evolution."
        )
    return state.case_card


def _has_generation_failures(warnings: list[str]) -> bool:
    return bool(unresolved_generation_warnings(warnings))


def _dedupe(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _load_preparation_cache(
    cache_path: str | Path | None,
    *,
    cache_key: dict[str, Any] | None,
    selected_failures: list[FailureCard],
    evolution_groups: list[EvolutionGroup],
    memory_payload: dict[str, object],
) -> _PreparedEvolutionState | None:
    if cache_path is None or cache_key is None:
        return None
    path = Path(cache_path)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("contract_version") != _PREPARATION_CACHE_CONTRACT_VERSION:
            return None
        if payload.get("cache_key") != cache_key:
            return None
        selected_ids = sorted(failure.failure_id for failure in selected_failures)
        if payload.get("selected_failure_ids") != selected_ids:
            return None

        groups_by_key = {group.group_key: group for group in evolution_groups}
        batch_keys = payload["experiential_batch_group_keys"]
        if not isinstance(batch_keys, list):
            return None
        experiential_batches: list[list[EvolutionGroup]] = []
        for raw_batch in batch_keys:
            if not isinstance(raw_batch, list) or not raw_batch:
                return None
            if any(key not in groups_by_key for key in raw_batch):
                return None
            experiential_batches.append(
                [groups_by_key[str(key)] for key in raw_batch]
            )

        mutations = [
            MemoryMutation.model_validate(item) for item in payload["mutations"]
        ]
        return _PreparedEvolutionState(
            working_memory=apply_mutations(memory_payload, mutations),
            proposals=[
                MemoryUpdateProposal.model_validate(item)
                for item in payload["proposals"]
            ],
            validations=[
                ProposalValidationResult.model_validate(item)
                for item in payload["validations"]
            ],
            commits=[
                MemoryCommitRecord.model_validate(item)
                for item in payload["commits"]
            ],
            mutations=mutations,
            experiential_batches=experiential_batches,
        )
    except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _write_preparation_cache(
    cache_path: str | Path | None,
    *,
    cache_key: dict[str, Any] | None,
    selected_failures: list[FailureCard],
    prepared: _PreparedEvolutionState,
) -> None:
    if cache_path is None or cache_key is None:
        return
    _write_json_atomic(
        Path(cache_path),
        {
            "contract_version": _PREPARATION_CACHE_CONTRACT_VERSION,
            "cache_key": cache_key,
            "selected_failure_ids": sorted(
                failure.failure_id for failure in selected_failures
            ),
            "proposals": [
                proposal.model_dump(mode="json")
                for proposal in prepared.proposals
            ],
            "validations": [
                validation.model_dump(mode="json")
                for validation in prepared.validations
            ],
            "commits": [
                commit.model_dump(mode="json") for commit in prepared.commits
            ],
            "mutations": [
                mutation.model_dump(mode="json") for mutation in prepared.mutations
            ],
            "experiential_batch_group_keys": [
                [group.group_key for group in batch]
                for batch in prepared.experiential_batches
            ],
        },
    )


def _write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _write_intermediate(
    result: EvolverBatchResult,
    output_dir: Path,
    *,
    selected_failures: list[FailureCard],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "failure_cards.json": [
            card.model_dump(mode="json") for card in result.failure_cards
        ],
        "selected_failure_cards.json": [
            card.model_dump(mode="json") for card in selected_failures
        ],
        "module_observations.json": [
            observation.model_dump(mode="json")
            for observation in result.module_observations
        ],
        "proposals.json": [
            proposal.model_dump(mode="json") for proposal in result.proposals
        ],
        "validation_results.json": [
            validation.model_dump(mode="json")
            for validation in result.validation_results
        ],
        "commits.json": [
            commit.model_dump(mode="json") for commit in result.commits
        ],
        "batch_result.json": result.model_dump(mode="json"),
    }
    for filename, payload in payloads.items():
        _write_json_atomic(output_dir / filename, payload)
