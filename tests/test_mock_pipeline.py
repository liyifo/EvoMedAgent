from __future__ import annotations

import json
from pathlib import Path

from clinical_agent.workflow.default import build_default_workflow
from clinical_agent.workflow.mock_runner import run_mock_case
from clinical_agent.workflow.state import WorkflowStatus


def test_build_default_workflow_has_stage_n_steps() -> None:
    workflow = build_default_workflow()

    assert workflow.steps == (
        "construct_patient_state",
        "plan",
        "retrieve_memory",
        "execute_subplans",
        "merge",
        "audit_patch_loop",
        "summarize",
        "write_case_card",
    )


def test_run_mock_case_writes_required_outputs(tmp_path) -> None:
    state = run_mock_case(
        path=Path(__file__).resolve().parents[1] / "data" / "examples" / "synthetic_records.jsonl",
        index=0,
        dataset="MIMIC-III",
        memory_path=Path(__file__).resolve().parents[1] / "examples" / "sample_memory.json",
        output_root=tmp_path,
    )
    output_dir = Path(state.workspace["output_dir"])

    assert state.status == WorkflowStatus.COMPLETED
    assert (output_dir / "final_recommendation.json").exists()
    assert (output_dir / "trace.json").exists()
    assert (output_dir / "case_card.json").exists()

    final_recommendation = json.loads((output_dir / "final_recommendation.json").read_text())
    trace = json.loads((output_dir / "trace.json").read_text())
    case_card = json.loads((output_dir / "case_card.json").read_text())

    assert "final_medication_set" in final_recommendation
    assert trace["status"] == "completed"
    assert len(trace["trace_events"]) == 16
    assert case_card["case_id"] == f"case-{state.run_id}"
    assert case_card["problem_units"]
