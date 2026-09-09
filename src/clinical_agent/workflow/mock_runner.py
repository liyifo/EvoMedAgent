from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

from clinical_agent.config.settings import get_settings
from clinical_agent.data.loaders import load_records, resolve_records_path
from clinical_agent.workflow.default import build_default_workflow
from clinical_agent.workflow.state import WorkflowState, WorkflowStatus


def run_mock_case(
    *,
    path: str | Path,
    index: int,
    dataset: str,
    memory_path: str | Path,
    output_root: str | Path,
    real_llm: bool = False,
    real_tools: bool = False,
) -> WorkflowState:
    if real_llm:
        os.environ["USE_MOCK_LLM"] = "false"
    if real_tools:
        os.environ["USE_MOCK_TOOLS"] = "false"
    if real_llm or real_tools:
        get_settings.cache_clear()
    current_settings = get_settings()
    records = load_records(path)
    raw_record = records[index]
    run_id = uuid4().hex[:12]
    output_dir = Path(output_root) / f"run_{run_id}"
    state = WorkflowState(
        run_id=run_id,
        workspace={
            "raw_record": raw_record,
            "record_index": index,
            "dataset_name": dataset,
            "records_path": str(resolve_records_path(path)),
            "memory_path": str(Path(memory_path)),
            "output_dir": str(output_dir),
            "max_patch_loops": current_settings.max_patch_loops,
        },
    )

    final_state = build_default_workflow().run(state)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_mock_outputs(final_state, output_dir)

    if final_state.status == WorkflowStatus.FAILED:
        raise RuntimeError(f"Mock case workflow failed: {final_state.error}")
    return final_state


def write_mock_outputs(state: WorkflowState, output_dir: Path) -> None:
    (output_dir / "trace.json").write_text(
        json.dumps(
            {
                "run_id": state.run_id,
                "status": state.status.value,
                "error": state.error,
                "trace_events": [
                    event.model_dump(mode="json") for event in state.trace_events
                ],
            },
            ensure_ascii=True,
            indent=2,
        ),
        encoding="utf-8",
    )

    if state.final_recommendation is not None:
        (output_dir / "final_recommendation.json").write_text(
            state.final_recommendation.model_dump_json(indent=2),
            encoding="utf-8",
        )
    if state.case_card is not None:
        (output_dir / "case_card.json").write_text(
            state.case_card.model_dump_json(indent=2),
            encoding="utf-8",
        )

    if state.status != WorkflowStatus.FAILED:
        if state.final_recommendation is None:
            raise RuntimeError("Workflow did not produce final_recommendation.")
        if state.case_card is None:
            raise RuntimeError("Workflow did not produce case_card.")
