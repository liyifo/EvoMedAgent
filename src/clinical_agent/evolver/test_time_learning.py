from __future__ import annotations

from pathlib import Path

from clinical_agent.evolver.batch import BatchEvolver
from clinical_agent.evolver.settings import EvolverSettings, get_evolver_settings
from clinical_agent.schemas.evolve import CaseCard, EvolverBatchResult, TestTimeLearningMode, TestTimeLearningResult
from clinical_agent.workflow.state import WorkflowState


class TestTimeLearningRunner:
    __test__ = False

    """Test-set evolution policy wrapper: frozen memory or delayed test-time learning."""

    def __init__(self, *, settings: EvolverSettings | None = None) -> None:
        self.settings = settings or get_evolver_settings()
        self.batch_evolver = BatchEvolver(settings=self.settings)

    def run_from_case_cards(
        self,
        case_cards: list[CaseCard],
        *,
        mode: TestTimeLearningMode | str | None = None,
        changelog_path: str | Path | None = None,
        memory_path: str | Path | None = None,
    ) -> TestTimeLearningResult:
        resolved_mode = _resolve_mode(mode, self.settings)
        if resolved_mode == TestTimeLearningMode.FROZEN:
            return TestTimeLearningResult(
                mode=resolved_mode,
                case_count=len(case_cards),
                batch_result=None,
                changelog_path=None,
                warnings=["memory_frozen_no_test_time_learning"],
            )
        batch_result = self.batch_evolver.evolve_from_case_cards(
            case_cards,
            changelog_path=changelog_path or self.settings.test_time_changelog_path,
            intermediate_dir=self.settings.test_time_intermediate_dir,
            memory_path=memory_path,
        )
        return TestTimeLearningResult(
            mode=resolved_mode,
            case_count=len(case_cards),
            batch_result=batch_result,
            changelog_path=str(changelog_path or self.settings.test_time_changelog_path),
            warnings=[],
        )

    def run_from_states(
        self,
        states: list[WorkflowState],
        *,
        mode: TestTimeLearningMode | str | None = None,
        changelog_path: str | Path | None = None,
        memory_path: str | Path | None = None,
    ) -> TestTimeLearningResult:
        resolved_mode = _resolve_mode(mode, self.settings)
        if resolved_mode == TestTimeLearningMode.FROZEN:
            return TestTimeLearningResult(
                mode=resolved_mode,
                case_count=len(states),
                batch_result=None,
                changelog_path=None,
                warnings=["memory_frozen_no_test_time_learning"],
            )
        batch_result = self.batch_evolver.evolve_from_states(
            states,
            changelog_path=changelog_path or self.settings.test_time_changelog_path,
            intermediate_dir=self.settings.test_time_intermediate_dir,
            memory_path=memory_path,
        )
        return TestTimeLearningResult(
            mode=resolved_mode,
            case_count=len(states),
            batch_result=batch_result,
            changelog_path=str(changelog_path or self.settings.test_time_changelog_path),
            warnings=[],
        )


def _resolve_mode(mode: TestTimeLearningMode | str | None, settings: EvolverSettings) -> TestTimeLearningMode:
    if isinstance(mode, TestTimeLearningMode):
        return mode
    if isinstance(mode, str):
        return TestTimeLearningMode(mode)
    return TestTimeLearningMode.LEARNING if settings.test_time_learning_enabled else TestTimeLearningMode.FROZEN
