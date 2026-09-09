from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from clinical_agent.calibration import supervised
from clinical_agent.modules.medication_calibration import IndexedMedicationCalibration
from clinical_agent.schemas.decision import MergedDecision, UnitDecision
from clinical_agent.schemas.memory import CandidateMedication, MemoryBundle
from clinical_agent.schemas.patient import PatientState
from clinical_agent.schemas.planning import PlanOutput, ProblemUnit, ProblemUnitRole
from clinical_agent.workflow.checkpoints import save_checkpoint
from clinical_agent.workflow.state import WorkflowState


def _checkpoint(path: Path, *, index: int, truth: list[str]) -> None:
    local = UnitDecision(unit_id="unit-1", recommended_drugs=["Drug A"])
    state = WorkflowState(
        run_id=f"case-{index}",
        patient_state=PatientState(
            patient_id=str(index),
            visit_id=str(index),
            dataset_name="MIMIC-IV",
            raw_source_refs={"record_index": index},
        ),
        plan_output=PlanOutput(
            problem_units=[
                ProblemUnit(
                    unit_id="unit-1",
                    anchor_diagnosis="Synthetic diagnosis",
                    role=ProblemUnitRole.PRIMARY,
                )
            ]
        ),
        memory_bundles_by_unit={
            "unit-1": MemoryBundle(
                candidate_entries=[
                    CandidateMedication(drug_name="Drug A"),
                    CandidateMedication(drug_name="Drug B"),
                ]
            )
        },
        unit_decisions=[local],
        merged_decision=MergedDecision(final_candidate_drugs=["Drug A"]),
        workspace={
            "record_index": index,
            "raw_record": [[[], [], truth]],
            "subplan_local_decisions": [local.model_dump(mode="json")],
            "subplan_reconciled_decisions": [local.model_dump(mode="json")],
        },
    )
    save_checkpoint(state, path / f"case_{index:06d}.json")


def _contains_label_key(value: object) -> bool:
    if isinstance(value, dict):
        if {"truth", "ground_truth", "ground_truth_medications"}.intersection(value):
            return True
        return any(_contains_label_key(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_label_key(item) for item in value)
    return False


def test_builders_use_dynamic_split_and_never_read_test_truth(
    tmp_path, monkeypatch
) -> None:
    record_count = 12
    train_stop = int(record_count * 0.66)
    validation_stop = int(record_count * 0.83)
    fit = tmp_path / "fit"
    evaluation = tmp_path / "evaluation"
    for index in range(validation_stop):
        _checkpoint(
            fit,
            index=index,
            truth=["Drug A"] if index % 2 == 0 else ["Drug B"],
        )
    for index in range(validation_stop, record_count):
        _checkpoint(evaluation, index=index, truth=["TEST LABEL MUST NOT BE READ"])

    original_truth = supervised._truth
    observed_truth_indices: list[int] = []

    def guarded_truth(state: WorkflowState):
        index = int(state.workspace["record_index"])
        assert index < validation_stop
        observed_truth_indices.append(index)
        return original_truth(state)

    monkeypatch.setattr(supervised, "_truth", guarded_truth)
    vocabulary = {"drug a": 0, "drug b": 1}
    ddi = np.zeros((2, 2), dtype=np.int8)
    pre = tmp_path / "pre.json"
    post = tmp_path / "post.json"
    report = tmp_path / "post-report.json"

    supervised.build_pre_reconciler_calibration(
        dataset_name="MIMIC-IV",
        fit_checkpoint_dir=fit,
        evaluation_checkpoint_dir=evaluation,
        record_count=record_count,
        medication_indices=vocabulary,
        ddi_adjacency=ddi,
        output_path=pre,
    )
    supervised.build_post_reconciler_batches(
        dataset_name="MIMIC-IV",
        fit_checkpoint_dir=fit,
        evaluation_checkpoint_dir=evaluation,
        record_count=record_count,
        medication_indices=vocabulary,
        ddi_adjacency=ddi,
        output_path=post,
        report_path=report,
    )

    assert observed_truth_indices == [
        *range(validation_stop),
        *range(validation_stop),
    ]
    calibration = IndexedMedicationCalibration.from_path(
        pre, dataset_name="MIMIC-IV", split="test"
    )
    assert set(calibration.rows) == set(range(validation_stop, record_count))
    pre_payload = json.loads(pre.read_text(encoding="utf-8"))
    post_payload = json.loads(post.read_text(encoding="utf-8"))
    assert not _contains_label_key(pre_payload)
    assert not _contains_label_key(post_payload)
    assert post_payload["test_labels_used"] is False
    assert train_stop == 7
