from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypeAlias

from clinical_agent.evolver.batch import BatchEvolver
from clinical_agent.evolver.bootstrapper import LabelDrivenBootstrapper
from clinical_agent.evolver.settings import EvolverSettings, get_evolver_settings
from clinical_agent.schemas.evolve import CaseCard, TrainingEvolutionResult
from clinical_agent.tools.registry import ToolRegistry
from clinical_agent.workflow.state import WorkflowState

ReplayArtifact: TypeAlias = WorkflowState | CaseCard
TrainingReplayFn: TypeAlias = Callable[[Path], Sequence[ReplayArtifact]]


class TrainingEvolutionRunner:
    __test__ = False

    """Train-time evolution: label bootstrap, then optional pipeline replay and batch evolve."""

    def __init__(self, *, settings: EvolverSettings | None = None) -> None:
        self.settings = settings or get_evolver_settings()
        self.bootstrapper = LabelDrivenBootstrapper(settings=self.settings)
        self.batch_evolver = BatchEvolver(settings=self.settings)

    def run(
        self,
        *,
        records_path: str | Path,
        dataset_name: str,
        replay_fn: TrainingReplayFn | None = None,
        replay_artifacts: Sequence[ReplayArtifact] | None = None,
        tool_registry: ToolRegistry | None = None,
        bootstrap_memory_path: str | Path | None = None,
        changelog_path: str | Path | None = None,
    ) -> TrainingEvolutionResult:
        bootstrap_result = self.bootstrapper.build(
            records_path=records_path,
            dataset_name=dataset_name,
            output_memory_path=bootstrap_memory_path,
            tool_registry=tool_registry,
        )
        artifacts = list(replay_artifacts or [])
        if replay_fn is not None:
            artifacts.extend(replay_fn(Path(bootstrap_result.output_memory_path)))

        states = [artifact for artifact in artifacts if isinstance(artifact, WorkflowState)]
        case_cards = [artifact for artifact in artifacts if isinstance(artifact, CaseCard)]
        warnings = list(bootstrap_result.warnings)
        batch_result = None
        if states:
            batch_result = self.batch_evolver.evolve_from_states(
                states,
                changelog_path=changelog_path or self.settings.training_changelog_path,
                intermediate_dir=self.settings.training_intermediate_dir,
                selection_mode="full_dataset",
                memory_path=bootstrap_result.output_memory_path,
            )
        elif case_cards:
            batch_result = self.batch_evolver.evolve_from_case_cards(
                case_cards,
                changelog_path=changelog_path or self.settings.training_changelog_path,
                intermediate_dir=self.settings.training_intermediate_dir,
                selection_mode="full_dataset",
                memory_path=bootstrap_result.output_memory_path,
            )
        else:
            warnings.append("training_pipeline_replay_not_run")

        return TrainingEvolutionResult(
            bootstrap_result=bootstrap_result,
            batch_result=batch_result,
            replay_case_count=len(artifacts),
            mode="bootstrap_plus_pipeline_replay" if artifacts else "bootstrap_only",
            warnings=warnings,
        )
