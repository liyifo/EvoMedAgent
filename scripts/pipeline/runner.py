from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from clinical_agent.calibration.supervised import (
    build_post_reconciler_batches,
    build_pre_reconciler_calibration,
)
from clinical_agent.config.settings import get_settings
from clinical_agent.llm.client import (
    clear_llm_cancellation,
    get_llm_request_stats,
    get_llm_token_usage_stats,
    request_llm_cancellation,
)
from clinical_agent.llm.proxy_pool import (
    get_managed_proxy_pool_status,
    prepare_managed_llm_proxy,
)
from clinical_agent.data.loaders import load_records, resolve_records_path
from clinical_agent.evaluation.medication_metrics import (
    evaluate_medication_predictions,
    load_medication_evaluation_resources,
)
from clinical_agent.evolver.provenance import (
    artifact_provenance,
    sha256_file,
    source_tree_provenance,
    validate_memory_provenance,
    validate_training_memory_manifest,
)
from clinical_agent.evolver.case_card_writer import validate_case_card_consistency
from clinical_agent.modules.auditor import (
    AUDIT_GATE_NAMES,
    AUDIT_GATE_POLICY_VERSION,
    Auditor,
    audit_gate_input_signature,
    validate_audit_result,
    validate_audit_gate_result,
)
from clinical_agent.modules.global_merger import merge_unit_decisions
from clinical_agent.modules.medication_prior import (
    medication_prior_provenance_path,
    validate_medication_prior_provenance,
)
from clinical_agent.modules.medication_calibration import IndexedMedicationCalibration
from clinical_agent.modules.patient_state_constructor import (
    PATIENT_CONTEXT_POLICY_VERSION,
    PatientStateConstructor,
    patient_state_source_signature,
)
from clinical_agent.modules.planner import validate_plan_output
from clinical_agent.modules.subplan_executor import (
    validate_recommended_medication_sources,
    warm_admission_medication_matcher,
)
from clinical_agent.modules.subplan_reconciler import (
    SUBPLAN_RECONCILIATION_SUGGESTION_POLICY_VERSION,
    SUBPLAN_RECONCILIATION_POLICY_VERSION,
    reconciliation_input_signature,
    _global_medication_options,
    reconcile_subplan_decisions,
)
from clinical_agent.modules.summarizer import validate_final_recommendation
from clinical_agent.schemas.audit import AuditLevelResult, CalibratedPatchBatch
from clinical_agent.schemas.decision import UnitDecision
from clinical_agent.schemas.tools import ToolResult
from clinical_agent.workflow.checkpoints import load_checkpoint
from clinical_agent.workflow.default import (
    AUDIT_PATCH_LOOP_POLICY_VERSION,
    audit_patch_loop_finished,
    construct_patient_state,
    default_tool_registry,
    execute_subplan_unit,
    merge_decisions,
    memory_retrieval_signature,
    memory_retrieval_signature_is_compatible,
    patch_once,
    plan_patient,
    reconcile_subplans,
    record_audit_results,
    retrieve_memory,
    summarize_decision,
    write_case_card,
)
from clinical_agent.workflow.stage_control import confirm_next_stage
from clinical_agent.workflow.state import WorkflowState, WorkflowStatus


DATASET_CONFIG: dict[str, dict[str, Path]] = {
    "MIMIC-III": {
        "records_path": Path("data/mimic-iii/agent_input/records_final_final.jsonl"),
        "vocabulary_path": Path("data/mimic-iii/agent_input/voc_final.pkl"),
        "ddi_path": Path("data/mimic-iii/agent_input/ddi_A_final.pkl"),
        "memory_path": Path(
            "outputs/evolver/bootstrap_mimic_iii/bootstrap_memory.json"
        ),
        "train_memory_path": Path(
            "outputs/evolver/bootstrap_mimic_iii_train/bootstrap_memory.json"
        ),
        "bootstrap_case_output_dir": Path(
            "outputs/evolver/bootstrap_mimic_iii/case_outputs"
        ),
    },
    "MIMIC-IV": {
        "records_path": Path("data/mimic-iv/agent_input/records_final_final.jsonl"),
        "vocabulary_path": Path("data/mimic-iv/agent_input/voc_final.pkl"),
        "ddi_path": Path("data/mimic-iv/agent_input/ddi_A_final.pkl"),
        "memory_path": Path(
            "outputs/evolver/bootstrap_mimic_iv/bootstrap_memory.json"
        ),
        "bootstrap_case_output_dir": Path(
            "outputs/evolver/bootstrap_mimic_iv/case_outputs"
        ),
    },
}
STAGES = (
    "planner",
    "memory",
    "subplan",
    "merge",
    "audit",
    "patch",
    "summary",
    "case_card",
)
_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SUBPLAN_UNIT_POLICY_VERSION = 11
_SUBPLAN_LOCAL_CHECKPOINT_POLICY_VERSION = 1
_SUBPLAN_RESUME_INDEX_VERSION = 1
_SUBPLAN_RESUME_INDEX_FILENAME = "subplan.json"
_INPUT_VALIDATION_CACHE_VERSION = 1
_PIPELINE_COMPLETION_INDEX_VERSION = 1
_PIPELINE_COMPLETION_INDEX_FILENAME = "pipeline_completion.json"
_STAGE_LEDGER_VERSION = 1
_RESUME_SCAN_MAX_WORKERS = 8
_CASE_CARD_SCAN_MAX_WORKERS = 32


@dataclass
class RunContext:
    args: argparse.Namespace
    records: list[Any]
    patient_indices: list[int]
    records_path: Path
    memory_path: Path
    bootstrap_case_output_dir: Path
    output_dir: Path
    checkpoint_dir: Path
    case_dir: Path
    task_output_dir: Path
    max_patch_loops: int
    markers: list[str]
    target_marker: str
    previous_marker: str | None
    input_provenance: dict[str, dict[str, str]]
    source_provenance: dict[str, Any]
    memory_sha256: str | None
    recorded_memory_sha256: str | None = None
    calibrated_patch_batches: dict[int, CalibratedPatchBatch] = field(
        default_factory=dict
    )
    expected_patient_state_signatures: dict[int, str] = field(default_factory=dict)
    allowed_medication_names: set[str] | None = None
    subplan_calibration: IndexedMedicationCalibration | None = None
    subplan_calibration_sha256: str | None = None
    subplan_resume_index: dict[str, Any] | None = None
    subplan_resume_entries: dict[str, dict[str, Any]] = field(default_factory=dict)
    stage_ledger_entries: set[int] = field(default_factory=set)
    stage_ledger_dirty_updates: int = 0
    stage_ledger_available: bool = False
    reconcile_only_indices: set[int] = field(default_factory=set)
    artifact_recovery_indices: set[int] = field(default_factory=set)
    logical_merge_cache: bool = False
    preloaded_states: dict[int, WorkflowState] = field(default_factory=dict)
    llm_token_usage_baseline: dict[str, int] = field(default_factory=dict)


class PipelineOrchestrationProgress:
    """Track automatic stage progression without owning stage execution."""

    def __init__(
        self,
        markers: list[str],
        *,
        skipped_markers: set[str] | None = None,
    ) -> None:
        self.markers = markers
        self.statuses = {marker: "waiting" for marker in markers}
        for marker in skipped_markers or set():
            if marker in self.statuses:
                self.statuses[marker] = "skipped"
        self.durations = {marker: 0.0 for marker in markers}
        self.current_stage: str | None = None

    def start(self, marker: str) -> None:
        self.current_stage = marker
        self.statuses[marker] = "running"

    def finish(self, marker: str, *, status: str, duration: float) -> None:
        self.statuses[marker] = status
        self.durations[marker] = duration
        if self.current_stage == marker:
            self.current_stage = None

    def render_table(self) -> Table:
        table = Table(title="Pipeline Stages", expand=True)
        table.add_column("Stage")
        table.add_column("Status")
        table.add_column("Duration", justify="right")
        for marker in self.markers:
            duration = self.durations[marker]
            table.add_row(
                marker,
                self.statuses[marker],
                Progress._format_seconds(duration) if duration else "-",
            )
        return table

    def payload(self) -> dict[str, Any]:
        return {
            "current_stage": self.current_stage,
            "stages": [
                {
                    "stage": marker,
                    "status": self.statuses[marker],
                    "elapsed_seconds": self.durations[marker],
                }
                for marker in self.markers
            ],
        }


class PipelineInterrupted(RuntimeError):
    """Carries completed task results after an operator interruption."""

    def __init__(self, results: list[dict[str, Any]], total_tasks: int) -> None:
        super().__init__("Pipeline interrupted by user.")
        self.results = results
        self.total_tasks = total_tasks


class _LiveProgressRenderable:
    """Re-renders progress telemetry on every Rich Live refresh."""

    def __init__(self, progress: "Progress") -> None:
        self.progress = progress

    def __rich_console__(self, console: Any, options: Any):
        yield self.progress._render()


class Progress:
    def __init__(self, context: RunContext, total: int) -> None:
        self.context = context
        self.stage = context.target_marker
        self.total = total
        self.plain = context.args.plain
        self.done = 0
        self.success = 0
        self.failed = 0
        self.started = time.perf_counter()
        self.duration_total = 0.0
        self.recent: deque[tuple[str, str, float]] = deque(maxlen=5)
        self.failure_reasons: Counter[str] = Counter()
        self.llm_request_baseline = get_llm_request_stats()
        self.last_result: dict[str, Any] | None = None
        self._live_renderable = _LiveProgressRenderable(self)
        self.live = None if self.plain else Live(
            self._live_renderable, refresh_per_second=4, transient=False
        )
        if self.live is not None:
            self.live.start()

    @property
    def task_granularity(self) -> str:
        if self.context.args.stage == "subplan":
            return "problem_unit"
        if self.context.args.stage == "audit":
            return "audit_gate"
        return "patient"

    @staticmethod
    def _format_seconds(value: float | None) -> str:
        if value is None:
            return "-"
        if value < 60:
            return f"{value:.1f}s"
        return f"{value / 60:.1f}m"

    @staticmethod
    def _short_error(result: dict[str, Any]) -> str:
        return str(result.get("error") or "unknown failure").replace("\n", " ")[:240]

    def _effective_workers(self) -> int:
        return max(1, min(self.context.args.workers, self.total))

    def _llm_request_counts(self) -> tuple[int, int]:
        total, failed = get_llm_request_stats()
        baseline_total, baseline_failed = self.llm_request_baseline
        return total - baseline_total, failed - baseline_failed

    def _estimated_remaining_seconds(self) -> float | None:
        if not self.done:
            return None
        average = self.duration_total / self.done
        pending = max(0, self.total - self.done)
        return pending * average / self._effective_workers()

    def _render(self) -> Group:
        percent = self.done / self.total if self.total else 1.0
        pending = max(0, self.total - self.done)
        summary = Table.grid(expand=True)
        summary.add_column(justify="left")
        summary.add_column(justify="right")
        summary.add_row(
            "Progress",
            f"{self.done:,} / {self.total:,} ({percent:.1%}) | "
            f"elapsed {self._format_seconds(time.perf_counter() - self.started)}",
        )
        summary.add_row(
            "Tasks",
            f"success {self.success:,} | failed {self.failed:,} | pending {pending:,}",
        )
        llm_requests, llm_failures = self._llm_request_counts()
        exception_rate = llm_failures / llm_requests if llm_requests else 0.0
        summary.add_row(
            "LLM Requests",
            f"exceptions {llm_failures:,} / {llm_requests:,} ({exception_rate:.1%})",
        )
        proxy_status = get_managed_proxy_pool_status()
        if proxy_status is not None:
            summary.add_row(
                "LLM Proxy Pool",
                f"healthy {proxy_status.available_nodes:,} / {proxy_status.total_nodes:,} | "
                f"probe-unhealthy {proxy_status.excluded_nodes:,} | round-robin",
            )
        average = self.duration_total / self.done if self.done else None
        summary.add_row(
            "Estimate",
            f"workers {self._effective_workers()} | avg {self._format_seconds(average)} / task | "
            f"ETA {self._format_seconds(self._estimated_remaining_seconds())}",
        )
        summary.add_row(
            "Stage",
            f"{self.stage} | granularity {self.task_granularity} | "
            f"workers {self.context.args.workers}",
        )
        summary.add_row(
            "Run",
            f"dataset {self.context.args.dataset_name} | "
            f"split {self.context.args.split} | "
            f"version {self.context.args.output_version}",
        )

        performance = Table(title="Processing Time", expand=True)
        performance.add_column("Average", justify="right")
        performance.add_column("Latest 5 completed tasks", justify="left")
        latest = " | ".join(
            f"{task} {status} {self._format_seconds(duration)}"
            for task, status, duration in self.recent
        ) or "-"
        performance.add_row(self._format_seconds(average), latest)

        latest_text = "Waiting for the first completed task."
        if self.last_result is not None:
            latest_text = (
                f"task={self.last_result.get('task', '-')} "
                f"status={self.last_result.get('status')} "
                f"duration={self._format_seconds(self.last_result.get('elapsed_seconds'))}"
            )
            if self.last_result.get("status") == "failed":
                latest_text += (
                    f"\n{self.last_result.get('error_type') or 'PipelineError'}: "
                    f"{self._short_error(self.last_result)}"
                )

        failures = Text("No failures in this stage run.")
        if self.failure_reasons:
            failures = Text(
                "\n".join(
                    f"{count}  {reason}"
                    for reason, count in self.failure_reasons.most_common(5)
                )
            )
        sections: list[Any] = [
            Panel(summary, title="Clinical Pipeline", border_style="cyan")
        ]
        orchestration = getattr(self.context.args, "_orchestration", None)
        if orchestration is not None:
            sections.append(orchestration.render_table())
        sections.extend(
            [
                Panel(performance, border_style="green"),
                Panel(latest_text, title="Latest Result", border_style="yellow"),
                Panel(failures, title="Failure Reasons", border_style="red"),
            ]
        )
        return Group(*sections)

    def update(self, result: dict[str, Any]) -> None:
        self.done += 1
        self.last_result = result
        status = str(result["status"])
        if status == "completed":
            self.success += 1
        else:
            self.failed += 1
            reason = (
                f"{result.get('error_type') or 'PipelineError'}: "
                f"{self._short_error(result)}"
            )
            self.failure_reasons[reason] += 1
        duration = float(result.get("elapsed_seconds", 0.0))
        self.duration_total += duration
        task = str(result.get("task") or result.get("index") or "-")
        self.recent.append((task, status, duration))

        if self.plain:
            average = self.duration_total / self.done
            recent = ", ".join(
                self._format_seconds(item[2]) for item in self.recent
            )
            llm_requests, llm_failures = self._llm_request_counts()
            exception_rate = llm_failures / llm_requests if llm_requests else 0.0
            print(
                f"[{self.stage}] {self.done}/{self.total} | success {self.success} | "
                f"failed {self.failed} | llm exceptions {llm_failures}/{llm_requests} "
                f"({exception_rate:.1%}) | avg {self._format_seconds(average)} | "
                f"eta {self._format_seconds(self._estimated_remaining_seconds())} | "
                f"recent5 {recent}",
                flush=True,
            )
        elif self.live is not None:
            self.live.update(self._live_renderable, refresh=True)

    def close(self) -> None:
        if self.live is not None:
            self.live.update(self._live_renderable, refresh=True)
            self.live.stop()
            print()


class _ScanProgressRenderable:
    def __init__(self, progress: "_ScanProgress") -> None:
        self.progress = progress

    def __rich_console__(self, console: Any, options: Any):
        yield self.progress._render()


class _ScanProgress:
    """Small local-progress display for non-LLM resume scans."""

    def __init__(self, context: RunContext, phase: str, total: int) -> None:
        self.context = context
        self.phase = phase
        self.total = total
        self.done = 0
        self.started = time.perf_counter()
        self.last_plain_report = 0
        self._renderable = _ScanProgressRenderable(self)
        self.live = None if context.args.plain else Live(
            self._renderable,
            refresh_per_second=4,
            transient=False,
        )
        if self.live is not None:
            self.live.start()

    def _render(self) -> Panel:
        percent = self.done / self.total if self.total else 1.0
        elapsed = time.perf_counter() - self.started
        return Panel(
            Text(
                f"{self.phase}: {self.done:,} / {self.total:,} ({percent:.1%}) | "
                f"elapsed {Progress._format_seconds(elapsed)}"
            ),
            title="Pipeline Resume Scan",
            border_style="blue",
        )

    def update(self) -> None:
        self.done += 1
        if self.context.args.plain:
            step = max(1, self.total // 20)
            if (
                self.done == self.total
                or self.done - self.last_plain_report >= step
            ):
                self.last_plain_report = self.done
                print(
                    f"[resume:{self.phase}] {self.done}/{self.total}",
                    flush=True,
                )
        elif self.live is not None:
            self.live.update(self._renderable, refresh=True)

    def close(self) -> None:
        if self.live is not None:
            self.live.update(self._renderable, refresh=True)
            self.live.stop()
            print()


def build_parser(*, fixed_stage: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run one stage when --stage is supplied; otherwise orchestrate all stages through summary. Calls are batched at patient, "
            "problem-unit, or audit-gate granularity."
        )
    )
    if fixed_stage is None:
        parser.add_argument("--stage", choices=STAGES)
    parser.add_argument(
        "--dataset",
        "--dataset-name",
        dest="dataset_name",
        choices=tuple(DATASET_CONFIG),
        required=True,
    )
    parser.add_argument("--output-version", required=True)
    parser.add_argument(
        "--split",
        choices=("all", "train", "train+val", "val", "test"),
        default="all",
        help=(
            "Patient-level sequential split: train=first 66%%, train+val=first "
            "83%%, val=66%%-83%%, test=final 17%%; default keeps all records."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Maximum concurrent concrete tasks in this stage.",
    )
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument(
        "--record-indices",
        default=None,
        help=(
            "Optional comma-separated absolute dataset indices and inclusive ranges, "
            "for example 7,10-12. Every selected index must belong to --split."
        ),
    )
    parser.add_argument("--timeout-seconds", type=float, default=1000.0)
    parser.add_argument("--llm-retries", type=int, default=3)
    parser.add_argument(
        "--stage-confirm-timeout-seconds",
        type=float,
        default=10.0,
        help="Seconds to wait before automatically continuing to the next stage.",
    )
    parser.add_argument("--memory-path", type=Path, default=None)
    parser.add_argument(
        "--planner-source-version",
        default=None,
        help=(
            "Seed a new output version with PatientState and PlanOutput from this completed "
            "pipeline version, then rerun from memory without another Planner LLM call."
        ),
    )
    parser.add_argument(
        "--bootstrap-case-output-dir",
        type=Path,
        default=None,
        help=(
            "Bootstrap per-case label-attribution outputs used only when writing "
            "CaseCards; defaults to the dataset bootstrap output directory."
        ),
    )
    parser.add_argument(
        "--bootstrap-replay",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable a known-label per-case bootstrap replay upper-bound experiment. "
            "This is not a leakage-free evaluation mode."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/pipeline"),
    )
    parser.add_argument("--max-patch-loops", type=int, default=None)
    parser.add_argument(
        "--subplan-calibration",
        type=Path,
        default=None,
        help=(
            "Optional label-free indexed supervised calibration applied inside "
            "Subplan reconciliation before final unit/rationale materialization."
        ),
    )
    parser.add_argument(
        "--calibrated-patch-batches",
        type=Path,
        default=None,
        help=(
            "Optional label-free, candidate-constrained supervised patch batches. "
            "Batches are audited and atomically trialed; their case-level DDI policy is "
            "declared inside the validated artifact."
        ),
    )
    parser.add_argument(
        "--auto-supervised-calibration",
        action="store_true",
        help=(
            "For a complete test run, fit dataset-specific pre- and post-Reconciler "
            "calibrators from --supervised-fit-version and run their required replays."
        ),
    )
    parser.add_argument(
        "--supervised-fit-version",
        default=None,
        help=(
            "Completed calibration-trace version containing train examples for "
            "fitting and validation examples for threshold selection. Validation "
            "labels are never used to fit estimator weights."
        ),
    )
    parser.add_argument(
        "--rebuild-supervised-calibration",
        action="store_true",
        help="Rebuild automatic calibration artifacts instead of resuming them.",
    )
    parser.add_argument(
        "--loop-index",
        type=int,
        default=None,
        help="One-based loop index; required for audit and patch.",
    )
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--plain", action="store_true")
    parser.add_argument(
        "--skip-metrics",
        action="store_true",
        help=(
            "Do not rewrite aggregate metric files. Intended for sparse recovery runs."
        ),
    )
    parser.add_argument(
        "--verify-artifacts",
        action="store_true",
        help=(
            "Perform a full per-artifact integrity scan before resuming this stage. "
            "Normal resume trusts the durable completion ledger and only runs "
            "unfinished work."
        ),
    )
    return parser


def parse_args(
    argv: list[str] | None = None,
    *,
    fixed_stage: str | None = None,
) -> argparse.Namespace:
    args = build_parser(fixed_stage=fixed_stage).parse_args(argv)
    if fixed_stage is not None:
        args.stage = fixed_stage
    return args


def _dataset_slug(dataset_name: str) -> str:
    return dataset_name.casefold().replace("-", "_")


def _split_indices(record_count: int, split: str) -> list[int]:
    train_end = int(record_count * 0.66)
    validation_end = int(record_count * 0.83)
    if split == "train":
        return list(range(train_end))
    if split == "train+val":
        return list(range(validation_end))
    if split == "val":
        return list(range(train_end, validation_end))
    if split == "test":
        return list(range(validation_end, record_count))
    return list(range(record_count))


def _parse_record_indices(value: str, *, record_count: int) -> list[int]:
    indices: list[int] = []
    for part in value.split(","):
        token = part.strip()
        if not token:
            raise SystemExit("--record-indices contains an empty item")
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            if not start_text.isdigit() or not end_text.isdigit():
                raise SystemExit(f"Invalid --record-indices range: {token!r}")
            start, end = int(start_text), int(end_text)
            if start > end:
                raise SystemExit(f"Descending --record-indices range: {token!r}")
            indices.extend(range(start, end + 1))
        elif token.isdigit():
            indices.append(int(token))
        else:
            raise SystemExit(f"Invalid --record-indices item: {token!r}")
    unique = list(dict.fromkeys(indices))
    outside_dataset = [index for index in unique if not 0 <= index < record_count]
    if outside_dataset:
        raise SystemExit(
            "--record-indices contains index values outside the dataset: "
            f"{outside_dataset[:20]}"
        )
    return unique


def _marker_sequence(max_patch_loops: int) -> list[str]:
    markers = ["planner", "memory", "subplan", "merge"]
    for loop_index in range(1, max_patch_loops + 2):
        markers.append(f"audit_{loop_index}")
        if loop_index <= max_patch_loops:
            markers.append(f"patch_{loop_index}")
    return [*markers, "summary", "case_card"]


def _skip_noop_training_audit_patch_tail(args: argparse.Namespace) -> bool:
    """Whether automatic training can stop after the first audit round.

    With free-form medication patches disabled and no calibrated residual batch,
    Patch only persists a prediction-preserving review record. The following
    Audit therefore sees the exact same medication set. Keep this optimization
    strictly inside the automatic train/train+val controller; explicit stages
    and calibrated test evaluation retain the complete audit/patch contract.
    """

    return bool(getattr(args, "_skip_noop_training_audit_patch_tail", False))


def _automatic_training_tail_is_noop(args: argparse.Namespace) -> bool:
    return bool(
        args.split in {"train", "train+val"}
        and args.calibrated_patch_batches is None
        and not args.auto_supervised_calibration
        and not get_settings().enable_audit_medication_patches
    )


def _stage_sequence_for_context(
    args: argparse.Namespace,
    max_patch_loops: int,
) -> list[str]:
    markers = _marker_sequence(max_patch_loops)
    if not _skip_noop_training_audit_patch_tail(args):
        return markers
    return [
        marker
        for marker in markers
        if not marker.startswith("patch_")
        and not (
            marker.startswith("audit_")
            and int(marker.rsplit("_", 1)[1]) > 1
        )
    ]


def _target_marker(args: argparse.Namespace, max_patch_loops: int) -> str:
    if args.stage == "audit":
        if args.loop_index is None:
            raise SystemExit("--loop-index is required for audit")
        if not 1 <= args.loop_index <= max_patch_loops + 1:
            raise SystemExit(
                f"audit --loop-index must be between 1 and {max_patch_loops + 1}"
            )
        return f"audit_{args.loop_index}"
    if args.stage == "patch":
        if args.loop_index is None:
            raise SystemExit("--loop-index is required for patch")
        if not 1 <= args.loop_index <= max_patch_loops:
            raise SystemExit(
                f"patch --loop-index must be between 1 and {max_patch_loops}"
            )
        return f"patch_{args.loop_index}"
    if args.loop_index is not None:
        raise SystemExit("--loop-index is valid only for audit or patch")
    return args.stage


def _validate_args(args: argparse.Namespace) -> None:
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    if args.max_records is not None and args.max_records < 1:
        raise SystemExit("--max-records must be at least 1")
    if args.timeout_seconds <= 0:
        raise SystemExit("--timeout-seconds must be positive")
    if args.llm_retries < 0:
        raise SystemExit("--llm-retries cannot be negative")
    if args.stage_confirm_timeout_seconds < 0:
        raise SystemExit("--stage-confirm-timeout-seconds cannot be negative")
    if args.stage is None and args.loop_index is not None:
        raise SystemExit("--loop-index requires an explicit --stage")
    if args.max_patch_loops is not None and args.max_patch_loops < 0:
        raise SystemExit("--max-patch-loops cannot be negative")
    if not _VERSION_PATTERN.fullmatch(args.output_version):
        raise SystemExit("Invalid --output-version")
    if args.planner_source_version is not None:
        if not _VERSION_PATTERN.fullmatch(args.planner_source_version):
            raise SystemExit("Invalid --planner-source-version")
        if args.planner_source_version == args.output_version:
            raise SystemExit("--planner-source-version must differ from --output-version")
        if args.stage == "planner" and not hasattr(args, "_orchestration"):
            raise SystemExit("--planner-source-version cannot be used with --stage planner")
    if args.auto_supervised_calibration:
        if args.stage is not None:
            raise SystemExit(
                "--auto-supervised-calibration cannot be combined with --stage"
            )
        if args.split != "test":
            raise SystemExit("--auto-supervised-calibration requires --split test")
        if not args.supervised_fit_version:
            raise SystemExit(
                "--auto-supervised-calibration requires --supervised-fit-version"
            )
        if args.max_records is not None or args.record_indices is not None:
            raise SystemExit(
                "Automatic supervised calibration requires the complete test split"
            )
        if args.subplan_calibration is not None or args.calibrated_patch_batches is not None:
            raise SystemExit(
                "Automatic supervised calibration cannot be combined with explicit "
                "calibration artifacts"
            )
        if args.supervised_fit_version == args.output_version:
            raise SystemExit(
                "--supervised-fit-version must differ from --output-version"
            )
        if not _VERSION_PATTERN.fullmatch(args.supervised_fit_version):
            raise SystemExit("Invalid --supervised-fit-version")
    elif args.supervised_fit_version is not None or args.rebuild_supervised_calibration:
        raise SystemExit(
            "--supervised-fit-version and --rebuild-supervised-calibration require "
            "--auto-supervised-calibration"
        )


def _configure_runtime(args: argparse.Namespace, output_dir: Path) -> None:
    os.environ["USE_MOCK_LLM"] = "true" if args.mock else "false"
    # A profile must never silently turn a benchmark run into a label-replay run.
    os.environ["ENABLE_BOOTSTRAP_REPLAY"] = (
        "true" if args.bootstrap_replay is True else "false"
    )
    os.environ["USE_MOCK_TOOLS"] = "true" if args.mock else "false"
    os.environ["OPENAI_STREAM"] = "false"
    os.environ["OPENAI_TIMEOUT_SECONDS"] = str(args.timeout_seconds)
    os.environ["OPENAI_MAX_RETRIES"] = str(args.llm_retries)
    os.environ["LLM_ERROR_DIR"] = str(output_dir / "llm_errors")
    get_settings.cache_clear()
    settings = get_settings()
    # Explicit runner arguments take precedence over profile defaults for this run.
    settings.openai_timeout_seconds = float(args.timeout_seconds)
    settings.openai_max_retries = int(args.llm_retries)
    settings.openai_stream = False
    llm_stage = args.stage in {"planner", "subplan", "audit", "patch", "summary"}
    if not args.mock and llm_stage and not settings.openai_api_key:
        raise SystemExit("OPENAI_API_KEY is empty; configure .env first")
    if not args.mock and llm_stage:
        try:
            proxy_status = prepare_managed_llm_proxy(settings)
        except Exception as exc:
            raise SystemExit(f"Managed LLM proxy preparation failed: {exc}") from exc
        if proxy_status is not None:
            print(
                "LLM proxy pool refreshed: "
                f"good {proxy_status.available_nodes}/{proxy_status.total_nodes}, "
                f"excluded {proxy_status.excluded_nodes}.",
                flush=True,
            )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_checkpoint_json(path: Path, state: WorkflowState) -> None:
    """Atomically write compact checkpoints; these dominate pipeline I/O."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(state.model_dump_json(), encoding="utf-8")
    temporary.replace(path)


def _prediction_snapshot_path(
    context: RunContext,
    marker: str,
    index: int,
) -> Path:
    return (
        context.output_dir
        / "stage_predictions"
        / marker
        / f"case_{index:06d}.json"
    )


def _prediction_medications(state: WorkflowState) -> list[str]:
    if state.merged_decision is not None:
        return list(state.merged_decision.final_candidate_drugs)
    medications: list[str] = []
    for decision in state.unit_decisions:
        for medication in decision.recommended_drugs:
            if medication not in medications:
                medications.append(medication)
    return medications


def _write_prediction_snapshot(
    context: RunContext,
    index: int,
    state: WorkflowState,
) -> None:
    if context.args.split == "all":
        return
    if state.patient_state is None:
        raise ValueError("patient_state is missing from prediction snapshot")
    _write_json(
        _prediction_snapshot_path(context, context.target_marker, index),
        {
            "index": index,
            "stage": context.target_marker,
            "predicted_medications": _prediction_medications(state),
            "ground_truth_medications": list(state.patient_state.current_medications),
        },
    )


def evaluate_stage_predictions(
    *,
    dataset_name: str,
    split: str,
    output_dir: Path,
    marker: str,
    patient_indices: list[int],
) -> dict[str, Any]:
    dataset = DATASET_CONFIG[dataset_name]
    cases: list[dict[str, Any]] = []
    missing: list[int] = []
    for index in patient_indices:
        path = output_dir / "stage_predictions" / marker / f"case_{index:06d}.json"
        if not path.exists():
            missing.append(index)
            continue
        cases.append(json.loads(path.read_text(encoding="utf-8")))
    if missing:
        raise ValueError(
            f"Missing {marker} prediction snapshots for {len(missing)} patient(s): "
            f"{missing[:20]}"
        )

    name_to_index, ddi_adjacency = load_medication_evaluation_resources(
        resolve_records_path(dataset["vocabulary_path"]),
        resolve_records_path(dataset["ddi_path"]),
    )
    metrics = evaluate_medication_predictions(
        cases,
        name_to_index=name_to_index,
        ddi_adjacency=ddi_adjacency,
    )
    report = {
        "dataset_name": dataset_name,
        "split": split,
        "source_stage": marker,
        "computed_at": datetime.now(UTC).isoformat(),
        **metrics,
    }
    _write_json(output_dir / "metrics" / f"{marker}.json", report)
    return report


def _load_calibrated_patch_batches(
    path: Path | None,
    *,
    dataset_name: str,
    split: str,
    record_count: int,
    allowed_indices: set[int],
) -> dict[int, CalibratedPatchBatch]:
    if path is None:
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Invalid calibrated patch batch file: {exc}") from exc
    if not isinstance(payload, dict):
        raise SystemExit("Calibrated patch batch file must contain one JSON object.")
    if payload.get("contract_version") != 1:
        raise SystemExit("Unsupported calibrated patch batch file contract.")
    if payload.get("dataset_name") != dataset_name:
        raise SystemExit("Calibrated patch batch dataset does not match --dataset.")
    if payload.get("split") != split:
        raise SystemExit("Calibrated patch batch split does not match --split.")
    if payload.get("test_labels_used") is not False:
        raise SystemExit("Calibrated patch batches must declare test_labels_used=false.")
    raw_rows = payload.get("rows")
    if not isinstance(raw_rows, list):
        raise SystemExit("Calibrated patch batch rows are missing.")
    result: dict[int, CalibratedPatchBatch] = {}
    source_model = payload.get("source_model")
    if not isinstance(source_model, str) or not source_model.strip():
        raise SystemExit("Calibrated patch batch source_model is missing.")
    for raw_row in raw_rows:
        if not isinstance(raw_row, dict) or not isinstance(raw_row.get("index"), int):
            raise SystemExit("Calibrated patch batch file contains an invalid row.")
        if {"truth", "ground_truth", "ground_truth_medications"}.intersection(raw_row):
            raise SystemExit("Calibrated patch batch row contains evaluation labels.")
        index = int(raw_row["index"])
        if (
            index < 0
            or index >= record_count
            or index not in allowed_indices
            or index in result
        ):
            raise SystemExit(f"Invalid calibrated patch batch index: {index}")
        try:
            batch = CalibratedPatchBatch.model_validate(raw_row.get("batch"))
        except Exception as exc:
            raise SystemExit(
                f"Invalid calibrated patch batch for case {index}: {exc}"
            ) from exc
        if batch.source_model != source_model:
            raise SystemExit(
                f"Calibrated patch source_model mismatch for case {index}."
            )
        result[index] = batch
    return result


def _merge_report_candidate_for_context(context: RunContext) -> bool:
    """Return whether persisted Merge metadata can be strictly revalidated.

    This does not itself authorize Audit. It only allows Subplan-marked
    checkpoints with an existing merged decision to enter Audit's mandatory
    `_validate_merged` preload.
    """

    report_path = context.output_dir / "stage_reports" / "merge.json"
    manifest_path = context.output_dir / "stage_manifests" / "merge.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        report.get("stage") == "merge"
        and report.get("dataset_name") == context.args.dataset_name
        and report.get("output_version") == context.args.output_version
        and report.get("task_count") == len(context.patient_indices)
        and report.get("successful_tasks") == len(context.patient_indices)
        and report.get("failed_tasks") == 0
        and report.get("interrupted") is False
        and report.get("unstarted_or_incomplete_tasks") == 0
        and manifest.get("stage") == "merge"
        and manifest.get("dataset_name") == context.args.dataset_name
        and manifest.get("split") == context.args.split
        and manifest.get("output_version") == context.args.output_version
        and manifest.get("selected_patients") == len(context.patient_indices)
        and manifest.get("memory_sha256") == context.memory_sha256
        and manifest.get("input_provenance") == context.input_provenance
        and manifest.get("max_patch_loops") == context.max_patch_loops
        and manifest.get("subplan_calibration_sha256")
        == context.subplan_calibration_sha256
    )


def _recorded_run_memory_sha256(
    output_dir: Path,
    memory_path: Path,
) -> str | None:
    """Return the hash previously recorded for this run's memory artifact."""

    for manifest_path in (
        output_dir / "stage_manifests" / "memory.json",
        output_dir / "run_manifest.json",
    ):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            recorded_path = Path(str(manifest.get("memory_path", ""))).resolve()
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue
        recorded_sha256 = manifest.get("memory_sha256")
        if (
            recorded_path == memory_path.resolve()
            and isinstance(recorded_sha256, str)
            and len(recorded_sha256) == 64
        ):
            return recorded_sha256
    return None


def _prepare_context(args: argparse.Namespace) -> RunContext:
    _validate_args(args)
    dataset = DATASET_CONFIG[args.dataset_name]
    records_path = resolve_records_path(dataset["records_path"])
    default_memory_path = (
        dataset.get("train_memory_path", dataset["memory_path"])
        if args.split != "all"
        else dataset["memory_path"]
    )
    memory_path = Path(args.memory_path or default_memory_path)
    bootstrap_case_output_dir = (
        Path(args.bootstrap_case_output_dir)
        if args.bootstrap_case_output_dir is not None
        else dataset["bootstrap_case_output_dir"]
    )
    if args.stage != "planner" and not memory_path.exists():
        raise SystemExit(
            f"Memory file does not exist: {memory_path}. Run bootstrap first or "
            "pass --memory-path."
        )
    records = load_records(records_path)
    if not isinstance(records, list):
        raise SystemExit(f"Expected list data, got {type(records).__name__}")
    _validate_medication_prior_inputs(
        dataset_name=args.dataset_name,
        records_path=records_path,
        total_record_count=len(records),
    )
    input_provenance = _pipeline_input_provenance(
        dataset_name=args.dataset_name,
        records_path=records_path,
    )
    source_provenance = source_tree_provenance(Path.cwd())
    memory_sha256 = sha256_file(memory_path) if memory_path.is_file() else None
    if args.split != "all" and "train_memory_path" in dataset:
        try:
            validate_training_memory_manifest(
                memory_path,
                dataset_name=args.dataset_name,
                total_record_count=len(records),
                bootstrap_case_output_dir=bootstrap_case_output_dir,
                records_path=records_path,
                require_manifest=args.memory_path is None,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise SystemExit(f"Invalid source memory provenance: {exc}") from exc
    if args.stage != "planner" and not args.mock:
        try:
            validate_memory_provenance(
                memory_path,
                dataset_name=args.dataset_name,
                allowed_kinds={
                    "bootstrap",
                    "bootstrap_train",
                    "final_training",
                    "final_training_metrics",
                },
                repo_root=Path.cwd(),
                # An explicitly selected, fingerprinted artifact is the compatibility
                # boundary. Unrelated Planner/runtime edits must not force Bootstrap
                # regeneration; default implicit memories remain source-tree strict.
                require_current_source=args.memory_path is None,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise SystemExit(f"Invalid runtime memory provenance: {exc}") from exc
    split_indices = _split_indices(len(records), args.split)
    if args.record_indices is not None:
        patient_indices = _parse_record_indices(
            args.record_indices,
            record_count=len(records),
        )
        split_set = set(split_indices)
        outside_split = [index for index in patient_indices if index not in split_set]
        if outside_split:
            raise SystemExit(
                f"--record-indices contains values outside --split {args.split!r}: "
                f"{outside_split[:20]}"
            )
    else:
        patient_indices = split_indices
    if args.max_records:
        patient_indices = patient_indices[: args.max_records]
    calibrated_patch_batches = _load_calibrated_patch_batches(
        args.calibrated_patch_batches,
        dataset_name=args.dataset_name,
        split=args.split,
        record_count=len(records),
        allowed_indices=set(split_indices),
    )
    subplan_calibration: IndexedMedicationCalibration | None = None
    subplan_calibration_sha256: str | None = None
    if args.subplan_calibration is not None:
        try:
            subplan_calibration = IndexedMedicationCalibration.from_path(
                args.subplan_calibration,
                dataset_name=args.dataset_name,
                split=args.split,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise SystemExit(f"Invalid Subplan calibration artifact: {exc}") from exc
        subplan_calibration_sha256 = sha256_file(args.subplan_calibration)
    output_dir = (
        args.output_root / _dataset_slug(args.dataset_name) / args.output_version
    )
    if args.split != "all":
        output_dir = output_dir / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    recorded_memory_sha256 = _recorded_run_memory_sha256(
        output_dir,
        memory_path,
    )
    _configure_runtime(args, output_dir)
    max_patch_loops = (
        args.max_patch_loops
        if args.max_patch_loops is not None
        else get_settings().max_patch_loops
    )
    markers = _stage_sequence_for_context(args, max_patch_loops)
    target = _target_marker(args, max_patch_loops)
    position = markers.index(target)
    context = RunContext(
        args=args,
        records=records,
        patient_indices=patient_indices,
        records_path=records_path,
        memory_path=memory_path,
        bootstrap_case_output_dir=bootstrap_case_output_dir,
        output_dir=output_dir,
        checkpoint_dir=output_dir / "stage_checkpoints",
        case_dir=output_dir / "cases",
        task_output_dir=output_dir / "task_outputs",
        max_patch_loops=max_patch_loops,
        markers=markers,
        target_marker=target,
        previous_marker=markers[position - 1] if position else None,
        input_provenance=input_provenance,
        source_provenance=source_provenance,
        memory_sha256=memory_sha256,
        recorded_memory_sha256=recorded_memory_sha256,
        calibrated_patch_batches=calibrated_patch_batches,
        subplan_calibration=subplan_calibration,
        subplan_calibration_sha256=subplan_calibration_sha256,
        llm_token_usage_baseline=get_llm_token_usage_stats(),
    )
    if target == "audit_1":
        context.logical_merge_cache = _merge_report_candidate_for_context(context)
    if args.planner_source_version is not None:
        _seed_planner_checkpoints(context, args.planner_source_version)
    return context


def _validate_medication_prior_inputs(
    *,
    dataset_name: str,
    records_path: Path,
    total_record_count: int,
) -> None:
    settings = get_settings()
    logits_path = _medication_prior_logits_path(dataset_name)
    manifest_path = _medication_prior_manifest_path(dataset_name)
    if not manifest_path.is_file():
        if settings.medication_prior_logits_path is not None or logits_path.is_file():
            raise SystemExit(
                "Medication-prior provenance manifest is missing for the configured "
                f"ARMR artifact: {manifest_path}"
            )
        return
    try:
        validate_medication_prior_provenance(
            manifest_path,
            dataset_name=dataset_name,
            pipeline_records_path=records_path,
            total_record_count=total_record_count,
            expected_logits_path=logits_path,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Invalid medication-prior provenance: {exc}") from exc


def _medication_prior_manifest_path(dataset_name: str) -> Path:
    return medication_prior_provenance_path(_medication_prior_logits_path(dataset_name))


def _medication_prior_logits_path(dataset_name: str) -> Path:
    settings = get_settings()
    dataset_slug = dataset_name.casefold().replace("-", "-")
    default_logits = (
        Path(settings.case_retriever_root).expanduser()
        / "armr2"
        / "patient_representations"
        / f"{dataset_slug}_armr_patient_representations_output_logits.pkl"
    )
    logits_path = (
        Path(settings.medication_prior_logits_path).expanduser()
        if settings.medication_prior_logits_path is not None
        else default_logits
    )
    return logits_path


def _pipeline_input_provenance(
    *,
    dataset_name: str,
    records_path: Path,
) -> dict[str, dict[str, str]]:
    dataset = DATASET_CONFIG[dataset_name]
    artifacts = {
        "records": records_path,
        "medication_vocabulary": resolve_records_path(dataset["vocabulary_path"]),
        "ddi_matrix": resolve_records_path(dataset["ddi_path"]),
    }
    prior_manifest = _medication_prior_manifest_path(dataset_name)
    if prior_manifest.is_file():
        artifacts["medication_prior_provenance"] = prior_manifest
    return artifact_provenance(artifacts)


def _seed_planner_checkpoints(
    context: RunContext,
    source_version: str,
) -> None:
    source_root = (
        context.args.output_root
        / _dataset_slug(context.args.dataset_name)
        / source_version
    )
    split_source = source_root / context.args.split if context.args.split != "all" else source_root
    source_dir = split_source if (split_source / "stage_checkpoints").exists() else source_root
    source_checkpoints = source_dir / "stage_checkpoints"
    if not source_checkpoints.exists():
        raise SystemExit(
            f"Planner source checkpoints do not exist: {source_checkpoints}"
        )
    source_tree_drift = False
    if not context.args.mock:
        manifest_path = source_dir / "stage_manifests" / "planner.json"
        if not manifest_path.is_file():
            raise SystemExit(
                "Planner source has no provenance manifest; rerun Planner in a "
                "new output version before reusing its checkpoints."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("stage") != "planner" or manifest.get(
            "output_version"
        ) != source_version:
            raise SystemExit("Planner source provenance does not match its version.")
        recorded = manifest.get("source_provenance", {}).get("source_tree_sha256")
        current = source_tree_provenance(Path.cwd())["source_tree_sha256"]
        source_tree_drift = recorded != current
        if source_tree_drift:
            print(
                "Planner source tree differs from the current tree; every reused "
                "PlanOutput will be rebuilt against the current PatientState and "
                "validated under the current Planner contract.",
                flush=True,
            )
        if manifest.get("input_provenance") != context.input_provenance:
            raise SystemExit(
                "Planner source uses different dataset inputs; rerun Planner "
                "instead of reusing its checkpoints."
            )

    seeded = 0
    for index in context.patient_indices:
        destination = context.checkpoint_dir / f"case_{index:06d}.json"
        if destination.exists():
            continue
        source = source_checkpoints / f"case_{index:06d}.json"
        if not source.exists():
            raise SystemExit(f"Planner source checkpoint is missing: {source}")
        state = load_checkpoint(source)
        source_pipeline = state.workspace.get("batch_pipeline", {})
        if source_pipeline.get("patient_context_policy_version") != (
            PATIENT_CONTEXT_POLICY_VERSION
        ):
            raise SystemExit(
                f"Planner source checkpoint uses a stale patient-context policy "
                f"for case {index}; rerun Planner under the current policy."
            )
        source_signature = source_pipeline.get("patient_state_source_signature")
        if state.plan_output is None:
            raise SystemExit(
                f"Planner source checkpoint has no PlanOutput for case {index}."
            )
        source_patient_id = (
            state.patient_state.patient_id
            if state.patient_state is not None
            else None
        )
        target_visit_index = (
            state.patient_state.raw_source_refs.get("target_visit_index")
            if state.patient_state is not None
            else None
        )
        state.patient_state = PatientStateConstructor(
            dataset_name=context.args.dataset_name
        ).build(
            context.records[index],
            patient_id=source_patient_id,
            record_index=index,
            visit_index=(
                target_visit_index
                if isinstance(target_visit_index, int)
                else None
            ),
        )
        state.run_id = (
            f"{_dataset_slug(context.args.dataset_name)}-"
            f"{context.args.output_version}"
            f"{'-' + context.args.split if context.args.split != 'all' else ''}-"
            f"{index:06d}"
        )
        state.memory_bundles_by_unit = {}
        state.unit_decisions = []
        state.merged_decision = None
        state.audit_history = []
        state.patch_history = []
        state.final_recommendation = None
        state.case_card = None
        state.trace_events = []
        state.status = WorkflowStatus.COMPLETED
        state.error = None
        state.workspace = {
                "raw_record": context.records[index],
                "record_index": index,
                "dataset_name": context.args.dataset_name,
                "records_path": str(context.records_path),
                "memory_path": str(context.memory_path),
                "bootstrap_case_output_dir": str(context.bootstrap_case_output_dir),
                "output_dir": str(context.case_dir / f"case_{index:06d}"),
                "max_patch_loops": context.max_patch_loops,
                "subplan_executor": {},
                "auditor": {},
                "patch_executor": {},
                "audit_patch_loop": {},
                "case_card_writer": {},
                "batch_pipeline": {
                    "completed_stage": "planner",
                    "planner_source_version": source_version,
                    "planner_source_tree_drift": source_tree_drift,
                },
                "source_tree_provenance": source_tree_provenance(Path.cwd()),
                "dataset_input_provenance": context.input_provenance,
            }
        # Rebuild deterministic patient features so reused Planner outputs receive
        # newly added label-free inputs without rerunning the Planner LLM.
        construct_patient_state(state)
        current_signature = state.workspace.get("batch_pipeline", {}).get(
            "patient_state_source_signature"
        )
        if source_signature != current_signature:
            raise SystemExit(
                f"Planner source checkpoint patient input differs for case {index}; "
                "rerun Planner instead of reusing this output."
            )
        try:
            _validate_plan(state)
        except ValueError as exc:
            raise SystemExit(
                f"Planner source output is invalid for current case {index}: {exc}."
            ) from exc
        _write_checkpoint_json(destination, state)
        seeded += 1
    if seeded:
        print(
            f"Seeded {seeded} Planner checkpoint(s) from version {source_version}; "
            "memory and all downstream state were cleared.",
            flush=True,
        )


def _checkpoint_path(context: RunContext, index: int) -> Path:
    return context.checkpoint_dir / f"case_{index:06d}.json"


def _new_state(context: RunContext, index: int) -> WorkflowState:
    split_suffix = "" if context.args.split == "all" else f"-{context.args.split}"
    return WorkflowState(
        run_id=(
            f"{_dataset_slug(context.args.dataset_name)}-"
            f"{context.args.output_version}{split_suffix}-{index:06d}"
        ),
        workspace={
            "raw_record": context.records[index],
            "record_index": index,
            "dataset_name": context.args.dataset_name,
            "records_path": str(context.records_path),
            "memory_path": str(context.memory_path),
            "bootstrap_case_output_dir": str(context.bootstrap_case_output_dir),
            "output_dir": str(context.case_dir / f"case_{index:06d}"),
            "max_patch_loops": context.max_patch_loops,
            "batch_pipeline": {},
            "source_tree_provenance": source_tree_provenance(Path.cwd()),
            "dataset_input_provenance": context.input_provenance,
        },
    )


def _load_state(context: RunContext, index: int) -> WorkflowState:
    path = _checkpoint_path(context, index)
    if not path.exists():
        raise ValueError("checkpoint does not exist")
    state = load_checkpoint(path)
    _prepare_subplan_calibration_replay(context, state)
    batch = context.calibrated_patch_batches.get(index)
    consumed_batch_ids = {
        str(record.get("batch_id"))
        for record in state.workspace.get("patch_executor", {}).get(
            "calibrated_batches", []
        )
        if isinstance(record, dict)
    }
    if batch is not None and batch.batch_id not in consumed_batch_ids:
        _prepare_calibrated_patch_replay(context, state, batch)
        state.workspace["calibrated_patch_batch"] = batch.model_dump(mode="json")
    else:
        state.workspace.pop("calibrated_patch_batch", None)
    if (
        getattr(context, "logical_merge_cache", False)
        and context.target_marker == "audit_1"
        and _completed_marker(state) == "subplan"
        and state.merged_decision is not None
    ):
        state.workspace.setdefault("batch_pipeline", {})["completed_stage"] = "merge"
    return state


def _prepare_subplan_calibration_replay(
    context: RunContext,
    state: WorkflowState,
) -> None:
    if context.target_marker != "subplan" or context.subplan_calibration is None:
        return
    current = state.workspace.get("subplan_reconciliation_suggestion")
    if not isinstance(current, dict):
        current = state.workspace.get("subplan_pre_reconciliation", {})
    if (
        isinstance(current, dict)
        and current.get("calibration_sha256") == context.subplan_calibration_sha256
        and current.get("policy_version")
        == SUBPLAN_RECONCILIATION_SUGGESTION_POLICY_VERSION
    ):
        return
    marker = _completed_marker(state)
    positions = {name: position for position, name in enumerate(context.markers)}
    if positions.get(marker, -1) < positions["subplan"]:
        return

    archive = {
        "completed_stage": marker,
        "unit_decisions": [item.model_dump(mode="json") for item in state.unit_decisions],
        "merged_decision": (
            state.merged_decision.model_dump(mode="json")
            if state.merged_decision is not None
            else None
        ),
        "audit_history": [item.model_dump(mode="json") for item in state.audit_history],
        "patch_history": [item.model_dump(mode="json") for item in state.patch_history],
        "final_recommendation": (
            state.final_recommendation.model_dump(mode="json")
            if state.final_recommendation is not None
            else None
        ),
        "case_card": (
            state.case_card.model_dump(mode="json")
            if state.case_card is not None
            else None
        ),
    }
    state.workspace.setdefault("subplan_calibration_replay_archive", []).append(
        archive
    )
    state.unit_decisions = []
    state.merged_decision = None
    state.audit_history = []
    state.patch_history = []
    state.final_recommendation = None
    state.case_card = None
    for key in (
        "subplan_reconciler",
        "subplan_calibration",
        "subplan_reconciliation_suggestion",
        "subplan_pre_reconciliation",
        "audit_patch_loop",
        "auditor",
        "patch_executor",
        "summarizer",
    ):
        state.workspace.pop(key, None)
    state.workspace["max_patch_loops"] = context.max_patch_loops
    state.workspace.setdefault("batch_pipeline", {})["completed_stage"] = "memory"


def _prepare_calibrated_patch_replay(
    context: RunContext,
    state: WorkflowState,
    batch: CalibratedPatchBatch,
) -> None:
    if context.target_marker != "audit_1":
        return
    loop = state.workspace.get("audit_patch_loop", {})
    existing = state.workspace.get("calibrated_patch_batch")
    if (
        loop.get("policy_version") == AUDIT_PATCH_LOOP_POLICY_VERSION
        and isinstance(existing, dict)
        and existing.get("batch_id") == batch.batch_id
    ):
        return
    marker = _completed_marker(state)
    positions = {name: position for position, name in enumerate(context.markers)}
    if positions.get(marker, -1) < positions["audit_1"]:
        return

    archive = {
        "completed_stage": marker,
        "audit_history": [item.model_dump(mode="json") for item in state.audit_history],
        "patch_history": [item.model_dump(mode="json") for item in state.patch_history],
        "audit_patch_loop": copy.deepcopy(loop),
        "auditor": copy.deepcopy(state.workspace.get("auditor")),
        "patch_executor": copy.deepcopy(state.workspace.get("patch_executor")),
        "final_recommendation": (
            state.final_recommendation.model_dump(mode="json")
            if state.final_recommendation is not None
            else None
        ),
        "case_card": (
            state.case_card.model_dump(mode="json")
            if state.case_card is not None
            else None
        ),
    }
    state.workspace.setdefault("calibrated_patch_replay_archive", []).append(archive)
    state.audit_history = []
    state.patch_history = []
    state.final_recommendation = None
    state.case_card = None
    for key in ("audit_patch_loop", "auditor", "patch_executor", "summarizer"):
        state.workspace.pop(key, None)
    state.workspace["max_patch_loops"] = context.max_patch_loops
    state.workspace.setdefault("batch_pipeline", {})["completed_stage"] = "merge"


def _completed_marker(state: WorkflowState) -> str | None:
    marker = state.workspace.get("batch_pipeline", {}).get("completed_stage")
    return str(marker) if marker is not None else None


def _subplan_resume_index_path(context: RunContext) -> Path:
    return (
        context.output_dir
        / "stage_indexes"
        / _SUBPLAN_RESUME_INDEX_FILENAME
    )


def _input_validation_cache_path(context: RunContext) -> Path:
    """Return the persistent cache for one stage's validated inputs."""

    return (
        context.output_dir
        / "stage_indexes"
        / f"input_validation_{context.target_marker}.json"
    )


def _stage_ledger_path(context: RunContext, marker: str | None = None) -> Path:
    """Return the durable patient-completion ledger for one pipeline stage."""

    return (
        context.output_dir
        / "stage_ledgers"
        / f"{marker or context.target_marker}.json"
    )


def _stage_ledger_header(context: RunContext, marker: str | None = None) -> dict[str, Any]:
    """Describe semantic inputs, not implementation/source-tree churn.

    A ledger is a commit record: a task enters it only after its checkpoint and
    stage artifact have been atomically materialized.  Source changes are not a
    semantic dependency; stage policies and declared input fingerprints are.
    """

    return {
        "contract_version": _STAGE_LEDGER_VERSION,
        "stage": marker or context.target_marker,
        "dataset_name": context.args.dataset_name,
        "split": context.args.split,
        "output_version": context.args.output_version,
        "record_indices": context.args.record_indices,
        "max_records": context.args.max_records,
        "max_patch_loops": context.max_patch_loops,
        "memory_path": str(context.memory_path.resolve()),
        "memory_sha256": context.memory_sha256,
        "input_provenance": context.input_provenance,
        "subplan_calibration": (
            str(context.args.subplan_calibration)
            if context.args.subplan_calibration is not None
            else None
        ),
        "subplan_calibration_sha256": context.subplan_calibration_sha256,
        "calibrated_patch_batches": (
            str(context.args.calibrated_patch_batches)
            if context.args.calibrated_patch_batches is not None
            else None
        ),
    }


def _load_stage_ledger(
    context: RunContext,
    marker: str | None = None,
) -> set[int] | None:
    """Load a compatible ledger without touching patient checkpoints.

    This is the normal resume path.  It deliberately does not stat every output
    file: completed output versions are immutable operational artifacts.  Use
    ``--verify-artifacts`` when recovering after manual edits or filesystem
    damage; that path performs the old strict per-file validation.
    """

    marker = marker or context.target_marker
    try:
        payload = json.loads(_stage_ledger_path(context, marker).read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("header") != _stage_ledger_header(
        context, marker
    ):
        return None
    completed = payload.get("completed_indices")
    if not isinstance(completed, list) or any(
        not isinstance(index, int) for index in completed
    ):
        return None
    selected = set(context.patient_indices)
    completed_set = set(completed)
    if not completed_set.issubset(selected):
        return None
    return completed_set


def _flush_stage_ledger(context: RunContext) -> None:
    """Atomically persist completion state accumulated by this stage run."""

    _write_json(
        _stage_ledger_path(context),
        {
            "header": _stage_ledger_header(context),
            "updated_at": datetime.now(UTC).isoformat(),
            "completed_indices": sorted(context.stage_ledger_entries),
        },
    )
    context.stage_ledger_dirty_updates = 0


def _prepare_stage_ledger(context: RunContext) -> set[int]:
    existing = _load_stage_ledger(context)
    context.stage_ledger_entries = set(existing or ())
    context.stage_ledger_dirty_updates = 0
    context.stage_ledger_available = existing is not None
    return context.stage_ledger_entries


def _mark_stage_ledger_completed(context: RunContext, index: int) -> None:
    """Record a patient only after the task has durably materialized its output."""

    if index not in context.patient_indices or index in context.stage_ledger_entries:
        return
    context.stage_ledger_entries.add(index)
    context.stage_ledger_dirty_updates += 1
    if context.stage_ledger_dirty_updates >= 100:
        _flush_stage_ledger(context)


def _record_stage_ledger_result(context: RunContext, result: dict[str, Any]) -> None:
    if result.get("status") != "completed" or not result.get(
        "stage_ledger_completed"
    ):
        return
    index = result.get("index")
    if isinstance(index, int):
        _mark_stage_ledger_completed(context, index)


def _file_stat(path: Path) -> dict[str, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
        "inode": stat.st_ino,
    }


def _input_validation_cache_header(
    context: RunContext,
    validator: Callable[[WorkflowState], Any],
) -> dict[str, Any]:
    """Describe the inputs that make a validation result reusable.

    The cache is deliberately separate from checkpoints. A validation marker
    must never mutate a checkpoint, because changing its mtime would invalidate
    the very marker that is meant to make resume cheap.
    """

    calibration_path = getattr(context.args, "subplan_calibration", None)
    calibrated_batches_path = getattr(
        context.args, "calibrated_patch_batches", None
    )
    return {
        "contract_version": _INPUT_VALIDATION_CACHE_VERSION,
        "stage": context.target_marker,
        "validator": getattr(validator, "__name__", repr(validator)),
        "dataset_name": context.args.dataset_name,
        "split": context.args.split,
        "output_version": context.args.output_version,
        "max_patch_loops": context.max_patch_loops,
        "records_path": str(context.records_path.resolve()),
        "memory_path": str(context.memory_path.resolve()),
        "memory_sha256": context.memory_sha256,
        "input_provenance": context.input_provenance,
        "source_provenance": context.source_provenance,
        "subplan_calibration": (
            str(calibration_path) if calibration_path is not None else None
        ),
        "subplan_calibration_sha256": getattr(
            context, "subplan_calibration_sha256", None
        ),
        "calibrated_patch_batches": (
            str(calibrated_batches_path)
            if calibrated_batches_path is not None
            else None
        ),
        "calibrated_patch_batches_stat": (
            _file_stat(Path(calibrated_batches_path))
            if calibrated_batches_path is not None
            else None
        ),
    }


def _load_input_validation_cache(
    context: RunContext,
    validator: Callable[[WorkflowState], Any],
) -> dict[str, dict[str, int]]:
    path = _input_validation_cache_path(context)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    if payload.get("header") != _input_validation_cache_header(context, validator):
        return {}
    cases = payload.get("cases")
    if not isinstance(cases, dict):
        return {}
    return {
        str(index): stat
        for index, stat in cases.items()
        if isinstance(stat, dict)
        and all(isinstance(value, int) for value in stat.values())
    }


def _write_input_validation_cache(
    context: RunContext,
    validator: Callable[[WorkflowState], Any],
    cases: dict[str, dict[str, int]],
) -> None:
    _write_json(
        _input_validation_cache_path(context),
        {
            "header": _input_validation_cache_header(context, validator),
            "updated_at": datetime.now(UTC).isoformat(),
            "cases": cases,
        },
    )


def _subplan_resume_index_header(context: RunContext) -> dict[str, Any]:
    return {
        "contract_version": _SUBPLAN_RESUME_INDEX_VERSION,
        "stage": "subplan",
        "dataset_name": context.args.dataset_name,
        "split": context.args.split,
        "output_version": context.args.output_version,
        "max_patch_loops": context.max_patch_loops,
        "memory_path": str(context.memory_path.resolve()),
        "memory_sha256": context.memory_sha256,
        "source_provenance": context.source_provenance,
        "input_provenance": context.input_provenance,
        "unit_policy_version": _SUBPLAN_UNIT_POLICY_VERSION,
        "reconciliation_policy_version": SUBPLAN_RECONCILIATION_POLICY_VERSION,
        "reconciliation_suggestion_policy_version": (
            SUBPLAN_RECONCILIATION_SUGGESTION_POLICY_VERSION
        ),
        "subplan_calibration_sha256": context.subplan_calibration_sha256,
    }


def _load_subplan_resume_index(
    context: RunContext,
) -> dict[str, Any] | None:
    if context.subplan_resume_index is not None:
        return context.subplan_resume_index
    path = _subplan_resume_index_path(context)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    expected = _subplan_resume_index_header(context)
    for key, value in expected.items():
        # The resume index records materialized artifacts, whose compatibility
        # is governed by the explicit unit/reconciler policy and input
        # provenance below.  A source-tree hash also changes for unrelated
        # runner/UI fixes and would unnecessarily force a full strict scan.
        # Changes that affect Subplan semantics must bump one of those policy
        # versions (or the index contract version).
        if key == "source_provenance":
            continue
        if payload.get(key) != value:
            return None
    cases = payload.get("cases")
    if not isinstance(cases, dict):
        return None
    context.subplan_resume_index = payload
    context.subplan_resume_entries = {
        str(index): entry
        for index, entry in cases.items()
        if isinstance(entry, dict)
    }
    return payload


def _subplan_resume_entry_is_current(
    context: RunContext,
    index: int,
    entry: dict[str, Any],
) -> bool:
    checkpoint = entry.get("checkpoint")
    reconciliation = entry.get("reconciliation")
    units = entry.get("units")
    if (
        not isinstance(checkpoint, dict)
        or not isinstance(reconciliation, dict)
        or not isinstance(units, list)
    ):
        return False
    if _file_stat(_checkpoint_path(context, index)) != checkpoint:
        return False
    reconciliation_path = _reconciliation_path(context, index)
    if _file_stat(reconciliation_path) != reconciliation:
        return False
    if entry.get("local_checkpoint_policy_version") == (
        _SUBPLAN_LOCAL_CHECKPOINT_POLICY_VERSION
    ):
        # Reconciler-only replays persist an already-validated local Subplan
        # checkpoint. Do not restat every unit artifact on each resume.
        return True
    for raw_unit in units:
        if not isinstance(raw_unit, dict):
            return False
        unit_index = raw_unit.get("unit_index")
        recorded_stat = raw_unit.get("stat")
        if not isinstance(unit_index, int) or not isinstance(recorded_stat, dict):
            return False
        if _file_stat(_unit_path(context, index, unit_index)) != recorded_stat:
            return False
    return True


def _subplan_resume_repair_scope(
    context: RunContext,
    index: int,
    entry: dict[str, Any],
) -> str:
    """Classify an explicit integrity repair without parsing every artifact."""

    checkpoint = entry.get("checkpoint")
    reconciliation = entry.get("reconciliation")
    units = entry.get("units")
    if not isinstance(checkpoint, dict) or _file_stat(_checkpoint_path(context, index)) != checkpoint:
        return "local"
    if not isinstance(reconciliation, dict) or _file_stat(
        _reconciliation_path(context, index)
    ) != reconciliation:
        return "reconcile"
    if entry.get("local_checkpoint_policy_version") == (
        _SUBPLAN_LOCAL_CHECKPOINT_POLICY_VERSION
    ):
        return "current"
    if not isinstance(units, list):
        return "local"
    for raw_unit in units:
        if not isinstance(raw_unit, dict):
            return "local"
        unit_index = raw_unit.get("unit_index")
        stat = raw_unit.get("stat")
        if not isinstance(unit_index, int) or not isinstance(stat, dict):
            return "local"
        if _file_stat(_unit_path(context, index, unit_index)) != stat:
            return "local"
    return "current"


def _hydrate_checkpoint_local_subplan(state: WorkflowState) -> bool:
    """Restore durable local unit decisions without rereading unit artifacts.

    A completed Subplan checkpoint persists the validated local decisions and
    their source workspace. Reconciler/ARMR changes must not force another
    64k-file unit-artifact scan merely to replay the patient-level Reconciler.
    """

    if state.plan_output is None:
        return False
    policy_version = state.workspace.get("subplan_local_checkpoint_policy_version")
    if policy_version not in (None, _SUBPLAN_LOCAL_CHECKPOINT_POLICY_VERSION):
        return False
    raw_decisions = state.workspace.get("subplan_local_decisions")
    executor_workspace = state.workspace.get("subplan_executor")
    if not isinstance(raw_decisions, list) or not isinstance(executor_workspace, dict):
        return False
    try:
        decisions = [UnitDecision.model_validate(item) for item in raw_decisions]
    except Exception:
        return False
    unit_ids = [unit.unit_id for unit in state.plan_output.problem_units]
    if [decision.unit_id for decision in decisions] != unit_ids:
        return False
    if any(not isinstance(executor_workspace.get(unit_id), dict) for unit_id in unit_ids):
        return False
    state.unit_decisions = decisions
    return True


def _checkpoint_reconciliation_is_current(
    context: RunContext,
    state: WorkflowState,
) -> bool:
    """Cheaply decide whether a checkpoint needs only Reconciler replay.

    The checkpoint stores the input signature accepted by the previous
    Reconciler. Comparing that certificate with the current local decisions is
    sufficient to detect an ARMR/Reconciler change; parsing every historical
    Reconciler artifact merely to rediscover the mismatch is wasted work.
    """

    metadata = state.workspace.get("subplan_reconciler")
    if not isinstance(metadata, dict):
        return False
    # ARMR is consumed by Reconciler. It is intentionally excluded from the
    # PatientState compatibility check, but any provenance change must replay
    # this patient-level decision without revalidating local unit artifacts.
    if state.workspace.get("dataset_input_provenance") != context.input_provenance:
        return False
    return (
        metadata.get("policy_version") == SUBPLAN_RECONCILIATION_POLICY_VERSION
        and metadata.get("input_signature") == _reconciliation_signature(state)
    )


def _build_subplan_resume_entry(
    context: RunContext,
    index: int,
    state: WorkflowState,
    *,
    local_checkpoint_only: bool = False,
) -> dict[str, Any] | None:
    if state.plan_output is None:
        return None
    checkpoint_stat = _file_stat(_checkpoint_path(context, index))
    reconciliation_stat = _file_stat(_reconciliation_path(context, index))
    if checkpoint_stat is None or reconciliation_stat is None:
        return None
    if local_checkpoint_only:
        return {
            "checkpoint": checkpoint_stat,
            "reconciliation": reconciliation_stat,
            "units": [],
            "local_checkpoint_policy_version": (
                _SUBPLAN_LOCAL_CHECKPOINT_POLICY_VERSION
            ),
        }
    units: list[dict[str, Any]] = []
    for unit_index, unit in enumerate(state.plan_output.problem_units):
        stat = _file_stat(_unit_path(context, index, unit_index))
        if stat is None:
            return None
        units.append(
            {
                "unit_index": unit_index,
                "unit_id": unit.unit_id,
                "stat": stat,
            }
        )
    return {
        "checkpoint": checkpoint_stat,
        "reconciliation": reconciliation_stat,
        "units": units,
    }


def _write_subplan_resume_index(context: RunContext) -> None:
    if context.target_marker != "subplan":
        return
    payload = {
        **_subplan_resume_index_header(context),
        "updated_at": datetime.now(UTC).isoformat(),
        "cases": context.subplan_resume_entries,
    }
    _write_json(_subplan_resume_index_path(context), payload)


def _save_checkpoint(
    context: RunContext,
    index: int,
    state: WorkflowState,
    *,
    completed_marker: str | None = None,
) -> None:
    state.status = WorkflowStatus.COMPLETED
    state.error = None
    state.workspace.setdefault("batch_pipeline", {})[
        "completed_stage"
    ] = completed_marker or context.target_marker
    _write_checkpoint_json(_checkpoint_path(context, index), state)


def _case_card_output_ready(context: RunContext, index: int) -> bool:
    path = context.case_dir / f"case_{index:06d}.json"
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        state_payload = payload.get("state")
        if not isinstance(state_payload, dict):
            return False
        state = WorkflowState.model_validate(state_payload)
        validate_case_card_consistency(state)
        return (
            state.case_card is not None
            and _patient_state_matches_context(context, index, state)
            and state.workspace.get("source_tree_provenance")
            == context.source_provenance
            and Path(
                str(state.workspace.get("bootstrap_case_output_dir") or "")
            ).resolve()
            == context.bootstrap_case_output_dir.resolve()
        )
    except Exception:
        return False


def _pending_case_card_indices(context: RunContext) -> list[int]:
    positions = {marker: index for index, marker in enumerate(context.markers)}
    minimum_marker = "merge"
    minimum_position = positions[minimum_marker]
    pending: list[int] = []
    missing: list[tuple[int, str]] = []

    def inspect(index: int) -> tuple[int, bool, str | None]:
        if _case_card_output_ready(context, index):
            return index, False, None
        try:
            state = _load_state(context, index)
            if not _patient_state_matches_context(context, index, state):
                return index, False, "patient context or source signature is stale"
            marker = _completed_marker(state)
            if positions.get(marker, -1) < minimum_position:
                return index, False, f"completed_stage={marker!r}"
            _validate_case_card(state)
            return index, True, None
        except Exception as exc:
            return index, False, f"{type(exc).__name__}: {exc}"

    scan = _ScanProgress(
        context,
        "case_card checkpoint preload",
        len(context.patient_indices),
    )
    workers = max(
        1,
        min(
            context.args.workers,
            _CASE_CARD_SCAN_MAX_WORKERS,
            len(context.patient_indices),
        ),
    )
    inspected: list[tuple[int, bool, str | None]] = []
    if workers == 1:
        for index in context.patient_indices:
            inspected.append(inspect(index))
            scan.update()
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(inspect, index) for index in context.patient_indices
            ]
            for future in as_completed(futures):
                inspected.append(future.result())
                scan.update()
    scan.close()

    for index, is_pending, error in inspected:
        if error is not None:
            missing.append((index, error))
        elif is_pending:
            pending.append(index)
    if missing:
        sample = "; ".join(f"index {index}: {reason}" for index, reason in missing[:10])
        raise SystemExit(
            f"Cannot run case_card: {len(missing)} patient(s) lack complete "
            f"{minimum_marker} output. {sample}"
        )
    return pending




def _subplan_artifacts_ready(
    context: RunContext,
    index: int,
    state: WorkflowState,
) -> bool:
    if state.plan_output is None:
        return False
    allowed_medication_names = _allowed_medication_names(context)
    reconstructed = copy.deepcopy(state)
    decisions: list[UnitDecision] = []
    merged_workspace = reconstructed.workspace.setdefault("subplan_executor", {})
    for unit_index, unit in enumerate(state.plan_output.problem_units):
        loaded = _load_unit(
            context,
            index,
            unit_index,
            unit.unit_id,
            _subplan_unit_input_signature(state, unit_index),
            allowed_medication_names,
        )
        if loaded is None:
            return False
        decision, workspace = loaded
        decisions.append(decision)
        merged_workspace.update(workspace)
    reconstructed.unit_decisions = decisions
    reconstructed.workspace["subplan_local_decisions"] = [
        item.model_dump(mode="json") for item in decisions
    ]
    _prepare_pre_reconciliation_calibration(context, index, reconstructed)
    loaded = _load_reconciliation(
        context,
        index,
        reconstructed,
        allowed_medication_names,
    )
    if loaded is None:
        return False
    reconstructed.unit_decisions, metadata = loaded
    reconstructed.workspace["subplan_reconciled_decisions"] = [
        item.model_dump(mode="json") for item in reconstructed.unit_decisions
    ]
    reconstructed.workspace["subplan_reconciler"] = metadata
    if context.subplan_calibration is not None:
        suggestion = reconstructed.workspace.get(
            "subplan_reconciliation_suggestion", {}
        )
        reconstructed.workspace["subplan_suggestion"] = {
            "policy_version": SUBPLAN_RECONCILIATION_SUGGESTION_POLICY_VERSION,
            "source": suggestion.get("source") if isinstance(suggestion, dict) else None,
            "calibration_sha256": context.subplan_calibration_sha256,
            "final_recommended_drugs": list(metadata.get("recommended_drugs", [])),
            "suggested_drugs": list(
                suggestion.get("suggested_drugs", [])
                if isinstance(suggestion, dict)
                else []
            ),
            "deviations": list(metadata.get("suggestion_deviations", [])),
        }
    try:
        _validate_unit_decisions(reconstructed)
    except Exception:
        return False
    return True


def _allowed_medication_names(context: RunContext) -> set[str]:
    if context.allowed_medication_names is None:
        dataset = DATASET_CONFIG[context.args.dataset_name]
        name_to_index, _ddi_adjacency = load_medication_evaluation_resources(
            resolve_records_path(dataset["vocabulary_path"]),
            resolve_records_path(dataset["ddi_path"]),
        )
        context.allowed_medication_names = set(name_to_index)
    return context.allowed_medication_names


def _pending_subplan_indices_after_strict_scan(
    context: RunContext,
    *,
    patient_indices: list[int] | None = None,
    force_reconcile: bool = False,
    force_local_rebuild: bool = False,
) -> list[int]:
    """Find Subplan work while parallelizing expensive artifact validation."""

    selected_indices = (
        patient_indices if patient_indices is not None else context.patient_indices
    )
    positions = {marker: index for index, marker in enumerate(context.markers)}
    target_position = positions[context.target_marker]
    memory_position = positions["memory"]
    pending: list[int] = []
    missing: list[tuple[int, str]] = []
    candidates: list[tuple[int, WorkflowState]] = []
    checkpoint_scan = _ScanProgress(
        context,
        "checkpoint preload",
        len(selected_indices),
    )

    for index in selected_indices:
        path = _checkpoint_path(context, index)
        marker: str | None = None
        state: WorkflowState | None = None
        if path.exists():
            try:
                state = _load_state(context, index)
                marker = _completed_marker(state)
            except Exception as exc:
                missing.append((index, f"invalid checkpoint: {exc}"))
                checkpoint_scan.update()
                continue

        marker_position = positions.get(marker, -1)
        if state is not None and marker_position >= 0 and not _patient_state_matches_context(
            context, index, state
        ):
            missing.append(
                (
                    index,
                    "patient context policy or source record is stale; rerun "
                    "from planner in a new output version",
                )
            )
            checkpoint_scan.update()
            continue

        if (
            state is not None
            and marker_position >= memory_position
            and not _memory_artifacts_ready_for_context(context, state)
        ):
            if (
                target_position == memory_position
                and marker_position == memory_position
            ):
                pending.append(index)
            else:
                persisted_path = state.workspace.get("memory_path")
                missing.append(
                    (
                        index,
                        "checkpoint memory differs from this command "
                        f"(checkpoint={persisted_path!r}, requested="
                        f"{str(context.memory_path)!r}); rerun from the memory stage "
                        "in a new output version",
                    )
                )
            checkpoint_scan.update()
            continue

        if (
            target_position == positions["subplan"]
            and marker_position >= target_position
            and state is not None
        ):
            # A later checkpoint may contain a valid old Reconciler result.
            # Re-check the current Reconciler signature so a new ARMR prior
            # forces only the patient-level reconciliation replay.
            candidates.append((index, state))
        elif marker_position == target_position and state is not None:
            candidates.append((index, state))
        elif marker_position < target_position:
            if marker != context.previous_marker:
                missing.append((index, f"completed_stage={marker!r}"))
            else:
                pending.append(index)
                if state is not None:
                    # Carry a compatibility-migrated memory signature into
                    # execution-time input validation without rereading the
                    # stale on-disk checkpoint.
                    context.preloaded_states[index] = state
        # A marker after Subplan is already complete for this target.
        checkpoint_scan.update()
    checkpoint_scan.close()

    allowed_medication_names: set[str] | None = None
    if candidates:
        # Avoid a race while lazily loading the vocabulary for worker threads.
        allowed_medication_names = _allowed_medication_names(context)
    artifact_scan = _ScanProgress(
        context,
        "strict artifact validation",
        len(candidates),
    )

    def validate_candidate(
        item: tuple[int, WorkflowState],
    ) -> tuple[
        int,
        WorkflowState,
        str,
        dict[str, Any] | None,
    ]:
        index, state = item
        try:
            if force_local_rebuild and not _subplan_artifacts_ready(
                context, index, state
            ):
                return index, state, "pending", None
            # The checkpoint already contains validated local unit outputs. If
            # only the Reconciler input changed (for example ARMR provenance),
            # replay exactly that patient-level step and leave units untouched.
            if _hydrate_checkpoint_local_subplan(state):
                _prepare_pre_reconciliation_calibration(context, index, state)
                checkpoint_current = _checkpoint_reconciliation_is_current(
                    context,
                    state,
                )
                if force_reconcile or not checkpoint_current:
                    # An interrupted legacy run can have already persisted a
                    # fully valid Reconciler artifact before its checkpoint
                    # write completed. Reuse that real LLM output only after
                    # validating it against the *current* local decisions,
                    # ARMR suggestion, vocabulary, and evidence sources.
                    recovered = _load_reconciliation(
                        context,
                        index,
                        state,
                        allowed_medication_names or set(),
                    )
                    if recovered is not None:
                        decisions, metadata = recovered
                        state.unit_decisions = decisions
                        state.workspace["subplan_reconciled_decisions"] = [
                            item.model_dump(mode="json") for item in decisions
                        ]
                        state.workspace["subplan_reconciler"] = metadata
                        if context.subplan_calibration is not None:
                            suggestion = state.workspace.get(
                                "subplan_reconciliation_suggestion", {}
                            )
                            state.workspace["subplan_suggestion"] = {
                                "policy_version": (
                                    SUBPLAN_RECONCILIATION_SUGGESTION_POLICY_VERSION
                                ),
                                "source": (
                                    suggestion.get("source")
                                    if isinstance(suggestion, dict)
                                    else None
                                ),
                                "calibration_sha256": context.subplan_calibration_sha256,
                                "final_recommended_drugs": list(
                                    metadata.get("recommended_drugs", [])
                                ),
                                "suggested_drugs": list(
                                    suggestion.get("suggested_drugs", [])
                                    if isinstance(suggestion, dict)
                                    else []
                                ),
                                "deviations": list(
                                    metadata.get("suggestion_deviations", [])
                                ),
                            }
                        return index, state, "artifact_recovery", None
                    return index, state, "reconcile_only", None
                entry = _build_subplan_resume_entry(
                    context,
                    index,
                    state,
                    local_checkpoint_only=True,
                )
                return index, state, ("ready" if entry is not None else "pending"), entry
            if not _subplan_artifacts_ready(context, index, state):
                return index, state, "pending", None
            entry = _build_subplan_resume_entry(context, index, state)
            return index, state, ("ready" if entry is not None else "pending"), entry
        except Exception:
            return index, state, "pending", None

    workers = max(
        1,
        min(context.args.workers, _RESUME_SCAN_MAX_WORKERS, len(candidates)),
    )
    if workers == 1:
        validated = [validate_candidate(item) for item in candidates]
        for result in validated:
            artifact_scan.update()
    else:
        validated = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(validate_candidate, item) for item in candidates]
            for future in as_completed(futures):
                validated.append(future.result())
                artifact_scan.update()
    artifact_scan.close()

    for index, state, status, entry in validated:
        if status == "ready" and entry is not None:
            context.subplan_resume_entries[str(index)] = entry
            # This strict scan is the one-time migration proof for old runs
            # that predate the canonical ledger. The checkpoint already
            # contains complete local decisions and a current Reconciler
            # signature, so carry that proof forward rather than rediscovering
            # it on every later resume.
            _mark_stage_ledger_completed(context, index)
        else:
            pending.append(index)
            # Preserve any in-memory checkpoint compatibility migration for
            # the execution-time validator. It will be saved once the
            # patient-level reconciliation is materialized.
            context.preloaded_states[index] = state
            if status == "reconcile_only":
                context.reconcile_only_indices.add(index)
            elif status == "artifact_recovery":
                context.artifact_recovery_indices.add(index)

    if missing:
        sample = "; ".join(f"index {i}: {reason}" for i, reason in missing[:10])
        raise SystemExit(
            f"Cannot run {context.target_marker}: {len(missing)} patient(s) lack "
            f"complete {context.previous_marker or 'raw input'} output. {sample}"
        )
    return sorted(pending)


def _pending_indices(context: RunContext) -> list[int]:
    # The normal resume contract is ledger-first.  A stage writes an entry only
    # after atomically materializing its checkpoint/output, so completed work
    # must not be rediscovered by rereading every checkpoint on every retry.
    # ``--verify-artifacts`` intentionally opts into the slower strict scanner
    # for manual repair after external edits or filesystem damage.
    if not context.args.verify_artifacts and context.stage_ledger_available:
        pending = [
            index
            for index in context.patient_indices
            if index not in context.stage_ledger_entries
        ]
        if context.target_marker == "subplan" and pending:
            # A partial Subplan ledger commonly means the patient-level
            # Reconciler was interrupted. Classify only unfinished patients so
            # their checkpoint-local unit decisions are restored and they stay
            # in the Reconciler-only path. Returning bare indices here would
            # lose that repair scope and could incorrectly schedule unit work.
            return _pending_subplan_indices_after_strict_scan(
                context,
                patient_indices=pending,
            )
        return pending

    if not context.args.verify_artifacts and context.target_marker == "subplan":
        # New runs have a committed Memory ledger but no Subplan ledger yet.
        # Start the required Subplan input load directly; do not first perform a
        # redundant checkpoint discovery pass.  Older runs with the legacy
        # subplan index still take its one-time migration/recovery path below.
        legacy_index = _load_subplan_resume_index(context)
        upstream = _load_stage_ledger(context, "memory")
        if legacy_index is None and upstream is not None and set(
            context.patient_indices
        ).issubset(upstream):
            return list(context.patient_indices)

    if (
        not context.args.verify_artifacts
        and context.target_marker != "subplan"
        and context.previous_marker is not None
    ):
        upstream = _load_stage_ledger(context, context.previous_marker)
        if upstream is not None and set(context.patient_indices).issubset(upstream):
            # There is no need for a second checkpoint-preload scan merely to
            # prove the upstream stage that was already committed.  The target
            # stage still performs its necessary per-task input load exactly once.
            return list(context.patient_indices)

    if context.target_marker == "case_card":
        return _pending_case_card_indices(context)
    if context.target_marker == "subplan":
        resume_index = _load_subplan_resume_index(context)
        if resume_index is not None:
            cases = resume_index["cases"]
            if cases:
                if not context.args.verify_artifacts:
                    # Legacy indexes were populated only after the complete
                    # patient-level Reconciler materialization.  Promote that
                    # durable history into the canonical ledger without another
                    # 7k-checkpoint/65k-unit metadata scan.  Operators who need
                    # to distrust old files can request --verify-artifacts.
                    completed = {
                        index
                        for index in context.patient_indices
                        if isinstance(cases.get(str(index)), dict)
                    }
                    context.stage_ledger_entries.update(completed)
                    return [
                        index
                        for index in context.patient_indices
                        if index not in completed
                    ]
                reconcile_only_indices: list[int] = []
                local_rebuild_indices: list[int] = []
                for index in context.patient_indices:
                    entry = cases.get(str(index))
                    if not isinstance(entry, dict):
                        local_rebuild_indices.append(index)
                        continue
                    scope = _subplan_resume_repair_scope(context, index, entry)
                    if scope == "reconcile":
                        reconcile_only_indices.append(index)
                    elif scope != "current":
                        local_rebuild_indices.append(index)
                if not reconcile_only_indices and not local_rebuild_indices:
                    return []
                pending: list[int] = []
                if reconcile_only_indices:
                    pending.extend(
                        _pending_subplan_indices_after_strict_scan(
                            context,
                            patient_indices=reconcile_only_indices,
                            force_reconcile=True,
                        )
                    )
                if local_rebuild_indices:
                    pending.extend(
                        _pending_subplan_indices_after_strict_scan(
                            context,
                            patient_indices=local_rebuild_indices,
                            force_local_rebuild=True,
                        )
                    )
                return sorted(set(pending))
            # A previous attempt may have invalidated the full-Reconciler
            # index before it could rewrite entries. Recover once from each
            # checkpoint's durable local-decision certificate. The strict scan
            # promotes cases whose Reconciler signature is already current and
            # queues only cases whose Reconciler input actually changed.
            context.subplan_resume_index = None
        return _pending_subplan_indices_after_strict_scan(
            context,
        )
    positions = {marker: index for index, marker in enumerate(context.markers)}
    target_position = positions[context.target_marker]
    memory_position = positions["memory"]
    checkpoint_progress = _ScanProgress(
        context,
        f"{context.target_marker} checkpoint load",
        len(context.patient_indices),
    )

    def inspect(
        index: int,
    ) -> tuple[int, WorkflowState | None, bool, str | None]:
        path = _checkpoint_path(context, index)
        marker: str | None = None
        state: WorkflowState | None = None
        if path.exists():
            try:
                state = _load_state(context, index)
                marker = _resume_marker_for_context(context, state)
            except Exception as exc:
                return index, None, False, f"invalid checkpoint: {exc}"
        marker_position = positions.get(marker, -1)
        if state is not None and marker_position >= 0 and not _patient_state_matches_context(
            context, index, state
        ):
            if target_position == 0:
                return index, state, True, None
            return (
                index,
                state,
                False,
                "patient context policy or source record is stale; rerun "
                "from planner in a new output version",
            )
        if (
            state is not None
            and target_position >= memory_position
            and marker_position >= memory_position
            and not _memory_artifacts_ready_for_context(context, state)
        ):
            if target_position == memory_position and marker_position == memory_position:
                return index, state, True, None
            persisted_path = state.workspace.get("memory_path")
            return (
                index,
                state,
                False,
                "checkpoint memory differs from this command "
                f"(checkpoint={persisted_path!r}, requested="
                f"{str(context.memory_path)!r}); rerun from the memory stage "
                "in a new output version",
            )
        if marker_position >= target_position:
            pending = False
            if (
                context.target_marker == "planner"
                and marker_position == target_position
                and state is not None
                and not _validator_accepts(_validate_plan, state)
            ):
                pending = True
            elif (
                context.target_marker == "memory"
                and marker_position == target_position
                and state is not None
                and not _memory_artifacts_ready_for_context(context, state)
            ):
                pending = True
            elif (
                context.target_marker.startswith("audit_")
                and marker_position == target_position
                and state is not None
                and not _audit_artifacts_ready(context, index, state)
            ):
                pending = True
            elif (
                context.target_marker == "merge"
                and marker_position == target_position
                and state is not None
                and not _validator_accepts(_validate_merged, state)
            ):
                pending = True
            elif (
                context.target_marker.startswith("patch_")
                and marker_position == target_position
                and state is not None
                and not _validator_accepts(_validate_completed_patch, state)
            ):
                pending = True
            elif (
                context.target_marker == "summary"
                and marker_position == target_position
                and state is not None
                and not _validator_accepts(_validate_completed_summary, state)
            ):
                pending = True
            return index, state, pending, None
        if marker != context.previous_marker:
            return index, state, False, f"completed_stage={marker!r}"
        return index, state, True, None

    pending: list[int] = []
    missing: list[tuple[int, str]] = []
    workers = max(
        1,
        min(
            context.args.workers,
            _RESUME_SCAN_MAX_WORKERS,
            len(context.patient_indices),
        ),
    )

    def consume(
        result: tuple[int, WorkflowState | None, bool, str | None],
    ) -> None:
        index, state, is_pending, error = result
        if error is not None:
            missing.append((index, error))
        elif is_pending:
            pending.append(index)
            if state is not None:
                context.preloaded_states[index] = state
        else:
            # One-time migration for checkpoints produced before stage ledgers
            # existed. ``inspect`` has already validated the target-stage
            # artifact (and all required upstream provenance), so persist that
            # result and never rediscover it on later retries.
            _mark_stage_ledger_completed(context, index)
        checkpoint_progress.update()

    if workers == 1:
        for index in context.patient_indices:
            consume(inspect(index))
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(inspect, index) for index in context.patient_indices
            ]
            for future in as_completed(futures):
                consume(future.result())
    checkpoint_progress.close()
    if missing:
        missing.sort(key=lambda item: item[0])
        sample = "; ".join(f"index {i}: {reason}" for i, reason in missing[:10])
        required = context.previous_marker or "raw input"
        raise SystemExit(
            f"Cannot run {context.target_marker}: {len(missing)} patient(s) lack "
            f"complete {required} output. {sample}"
        )
    return sorted(pending)


def _resume_marker_for_context(context: RunContext, state: WorkflowState) -> str | None:
    """Collapse legacy no-op training tails when resuming the shortened path."""

    marker = _completed_marker(state)
    if not _skip_noop_training_audit_patch_tail(context.args):
        return marker
    if not (
        marker is not None
        and (
            marker.startswith("patch_")
            or (
                marker.startswith("audit_")
                and int(marker.rsplit("_", 1)[1]) > 1
            )
        )
    ):
        return marker
    if _has_material_patch_effect(state):
        return marker
    return "audit_1"


def _has_material_patch_effect(state: WorkflowState) -> bool:
    """Return whether a persisted patch changed the medication decision."""

    if state.patch_history:
        return True
    patch_workspace = state.workspace.get("patch_executor", {})
    if not isinstance(patch_workspace, dict):
        return False
    for record in patch_workspace.get("calibrated_batches", []):
        if isinstance(record, dict) and str(record.get("status", "")).startswith(
            "applied"
        ):
            return True
    for decision in patch_workspace.get("attending_decisions", []):
        if isinstance(decision, dict) and decision.get("patch_actions"):
            return True
    return False


def _validate_plan(state: WorkflowState) -> list[str]:
    if state.patient_state is None:
        raise ValueError("patient_state is missing")
    pipeline_workspace = state.workspace.get("batch_pipeline", {})
    if pipeline_workspace.get("patient_context_policy_version") != (
        PATIENT_CONTEXT_POLICY_VERSION
    ):
        raise ValueError("patient context policy version is stale")
    expected_signature = pipeline_workspace.get("patient_state_source_signature")
    if expected_signature != patient_state_source_signature(state.patient_state):
        raise ValueError("patient state source signature is stale or invalid")
    if state.plan_output is None:
        raise ValueError("plan_output is missing")
    validate_plan_output(state.plan_output, patient_state=state.patient_state)
    unit_ids = [unit.unit_id for unit in state.plan_output.problem_units]
    if not unit_ids:
        raise ValueError("problem_units is empty")
    if len(unit_ids) != len(set(unit_ids)):
        raise ValueError("duplicate unit_id values")
    return unit_ids


def _patient_state_matches_context(
    context: RunContext,
    index: int,
    state: WorkflowState,
) -> bool:
    try:
        if state.patient_state is None:
            return False
        pipeline_workspace = state.workspace.get("batch_pipeline", {})
        # ARMR is a downstream Reconciler input. Adding or refreshing its
        # provenance must invalidate Reconciler artifacts, but must not make
        # the already-valid Planner/Memory patient context stale.
        recorded_inputs = state.workspace.get("dataset_input_provenance", {})
        if not _patient_context_input_provenance_matches(
            recorded_inputs,
            context.input_provenance,
        ):
            return False
        if pipeline_workspace.get("patient_context_policy_version") != (
            PATIENT_CONTEXT_POLICY_VERSION
        ):
            return False
        if pipeline_workspace.get("patient_state_source_signature") != (
            patient_state_source_signature(state.patient_state)
        ):
            return False
        expected = context.expected_patient_state_signatures.get(index)
        if expected is None:
            current = PatientStateConstructor(
                dataset_name=context.args.dataset_name
            ).build(context.records[index], record_index=index)
            expected = patient_state_source_signature(current)
            context.expected_patient_state_signatures[index] = expected
        recorded = pipeline_workspace.get(
            "patient_state_source_signature"
        )
        return recorded == expected
    except (IndexError, TypeError, ValueError):
        return False


def _patient_context_input_provenance_matches(
    recorded: object,
    current: object,
) -> bool:
    """Compare provenance relevant to PatientState, excluding ARMR artifacts.

    ARMR is intentionally allowed to change between a cached Planner/Memory
    run and a later Reconciler replay. Records, medication vocabulary, and DDI
    inputs remain strict so genuine patient-context changes still fail closed.
    """

    if not isinstance(recorded, dict) or not isinstance(current, dict):
        return False
    ignored_keys = {"medication_prior_provenance"}
    recorded_base = {
        key: value for key, value in recorded.items() if key not in ignored_keys
    }
    current_base = {
        key: value for key, value in current.items() if key not in ignored_keys
    }
    return recorded_base == current_base


def _validate_memory(state: WorkflowState) -> list[str]:
    unit_ids = _validate_plan(state)
    if set(state.memory_bundles_by_unit) != set(unit_ids):
        raise ValueError(
            "memory unit IDs do not exactly match planner unit IDs: "
            f"expected={unit_ids}, actual={sorted(state.memory_bundles_by_unit)}"
        )
    if not _memory_artifacts_ready(state):
        raise ValueError(
            "memory retrieval signature is stale; rerun the memory stage before "
            "using this checkpoint"
        )
    return unit_ids


def _memory_artifacts_ready(
    state: WorkflowState,
    *,
    expected_path: Path | None = None,
) -> bool:
    memory_path = state.workspace.get("memory_path")
    if not memory_path:
        return False
    try:
        persisted_path = Path(str(memory_path)).resolve()
        if (
            expected_path is not None
            and persisted_path != expected_path.resolve()
        ):
            return False
        return memory_retrieval_signature_is_compatible(
            state.workspace.get("memory_retrieval_signature"),
            persisted_path,
            state.plan_output.problem_units if state.plan_output is not None else [],
            diagnosis_names=(
                state.patient_state.diagnosis_names if state.patient_state else None
            ),
            procedure_names=(
                state.patient_state.procedure_names if state.patient_state else None
            ),
        )
    except OSError:
        return False


def _memory_artifacts_ready_for_context(
    context: RunContext,
    state: WorkflowState,
) -> bool:
    if _memory_artifacts_ready(state, expected_path=context.memory_path):
        return True
    memory_path = state.workspace.get("memory_path")
    if not memory_path:
        return False
    try:
        if Path(str(memory_path)).resolve() != context.memory_path.resolve():
            return False
    except OSError:
        return False
    if (
        context.memory_sha256 is None
        or context.recorded_memory_sha256 != context.memory_sha256
    ):
        return False
    state.workspace["memory_retrieval_signature"] = memory_retrieval_signature(
        context.memory_path
    )
    state.workspace["memory_sha256"] = context.memory_sha256
    return True


def _validate_unit_decisions(state: WorkflowState) -> list[str]:
    unit_ids = _validate_memory(state)
    decision_ids = [decision.unit_id for decision in state.unit_decisions]
    if decision_ids != unit_ids:
        raise ValueError(
            "unit decisions are incomplete or out of order: "
            f"expected={unit_ids}, actual={decision_ids}"
        )
    local_payload = state.workspace.get("subplan_local_decisions")
    if local_payload is None:
        if state.workspace.get("subplan_reconciler"):
            raise ValueError(
                "completed reconciliation is missing subplan_local_decisions; "
                "rerun the subplan reconciliation stage"
            )
        local_decisions = list(state.unit_decisions)
    else:
        if not isinstance(local_payload, list):
            raise ValueError("subplan_local_decisions is invalid")
        try:
            local_decisions = [
                UnitDecision.model_validate(item) for item in local_payload
            ]
        except Exception as exc:
            raise ValueError(
                "subplan_local_decisions contains invalid decisions"
            ) from exc
    local_ids = [item.unit_id for item in local_decisions]
    if local_ids != unit_ids:
        raise ValueError(
            "subplan_local_decisions are incomplete or out of order: "
            f"expected={unit_ids}, actual={local_ids}"
        )
    assert state.patient_state is not None
    assert state.plan_output is not None
    global_options, _ = _global_medication_options(
        patient_state=state.patient_state,
        plan_output=state.plan_output,
        memory_bundles_by_unit=state.memory_bundles_by_unit,
        unit_decisions=local_decisions,
        history_priority_names=state.workspace.get(
            "subplan_history_priority_names", []
        ),
    )
    global_candidate_names = [str(option["drug_name"]) for option in global_options]
    reconciliation_metadata = state.workspace.get("subplan_reconciler", {})
    reconciled_payload = state.workspace.get("subplan_reconciled_decisions")
    if isinstance(reconciliation_metadata, dict) and reconciliation_metadata:
        if not isinstance(reconciled_payload, list):
            raise ValueError(
                "completed reconciliation is missing subplan_reconciled_decisions; "
                "rerun the subplan reconciliation stage"
            )
        try:
            source_decisions = [
                UnitDecision.model_validate(item) for item in reconciled_payload
            ]
        except Exception as exc:
            raise ValueError(
                "subplan_reconciled_decisions contains invalid decisions"
            ) from exc
        reconciled_ids = [item.unit_id for item in source_decisions]
        if reconciled_ids != unit_ids:
            raise ValueError(
                "subplan_reconciled_decisions are incomplete or out of order: "
                f"expected={unit_ids}, actual={reconciled_ids}"
            )
    else:
        source_decisions = state.unit_decisions
    patch_source_names: list[str] = []
    for action in state.patch_history:
        if action.action_type.value == "add_drug" and action.drug_name:
            patch_source_names.append(action.drug_name)
        elif action.action_type.value == "replace_drug" and action.replacement_drug_name:
            patch_source_names.append(action.replacement_drug_name)
    executor_workspace = state.workspace.get("subplan_executor", {})
    if not isinstance(executor_workspace, dict):
        raise ValueError("subplan_executor workspace is missing or invalid")
    for decision in source_decisions:
        unit_workspace = executor_workspace.get(decision.unit_id)
        if not isinstance(unit_workspace, dict):
            raise ValueError(
                f"subplan workspace is missing for unit {decision.unit_id!r}"
            )
        validate_recommended_medication_sources(
            decision,
            memory_by_entity=unit_workspace.get("memory_by_entity", {}),
            tool_results=[
                ToolResult.model_validate(item)
                for item in unit_workspace.get("tool_results", [])
            ],
            allowed_medication_names=None,
            exact_source_names=global_candidate_names,
        )
    if source_decisions is not state.unit_decisions:
        for decision in state.unit_decisions:
            unit_workspace = executor_workspace.get(decision.unit_id)
            if not isinstance(unit_workspace, dict):
                raise ValueError(
                    f"subplan workspace is missing for unit {decision.unit_id!r}"
                )
            validate_recommended_medication_sources(
                decision,
                memory_by_entity=unit_workspace.get("memory_by_entity", {}),
                tool_results=[
                    ToolResult.model_validate(item)
                    for item in unit_workspace.get("tool_results", [])
                ],
                allowed_medication_names=None,
                exact_source_names=[*global_candidate_names, *patch_source_names],
            )
    if isinstance(reconciliation_metadata, dict) and reconciliation_metadata:
        metadata_names = reconciliation_metadata.get("recommended_drugs")
        if not isinstance(metadata_names, list):
            raise ValueError("reconciliation metadata recommended_drugs is invalid")
        decision_names = {
            " ".join(name.casefold().split())
            for decision in source_decisions
            for name in decision.recommended_drugs
        }
        metadata_keys = {
            " ".join(str(name).casefold().split()) for name in metadata_names
        }
        if len(metadata_keys) != len(metadata_names):
            raise ValueError("reconciliation metadata recommended_drugs is duplicated")
        if metadata_keys != decision_names:
            raise ValueError(
                "reconciliation metadata recommended_drugs does not match the "
                "final unit-decision medication union"
            )
    return unit_ids


def _validate_merged(state: WorkflowState) -> None:
    _validate_unit_decisions(state)
    if state.merged_decision is None:
        raise ValueError("merged_decision is missing")
    expected = merge_unit_decisions(state.unit_decisions)
    if state.merged_decision.model_dump(mode="json") != expected.model_dump(mode="json"):
        raise ValueError("merged_decision is inconsistent with unit_decisions")


def _validate_patch(state: WorkflowState) -> None:
    _validate_merged(state)
    _validate_audit_patch_history(state)
    if (
        not audit_patch_loop_finished(state)
        and not state.audit_history
    ):
        raise ValueError("active patch loop has no preceding audit result")


def _validate_completed_patch(state: WorkflowState) -> None:
    _validate_merged(state)
    _validate_audit_patch_history(state)
    if not state.audit_history:
        raise ValueError("completed patch stage has no preceding audit result")
    has_applied_calibrated_batch = any(
        isinstance(record, dict)
        and str(record.get("status", "")).startswith("applied")
        for record in state.workspace.get("patch_executor", {}).get(
            "calibrated_batches", []
        )
    )
    if (
        state.audit_history[-1].passed
        and not audit_patch_loop_finished(state)
        and not has_applied_calibrated_batch
    ):
        raise ValueError("passed audit did not finish the audit-patch loop")


def _validate_summary(state: WorkflowState) -> None:
    _validate_merged(state)
    _validate_audit_patch_history(state)
    if not state.audit_history:
        raise ValueError("audit_history is empty")


def _validate_completed_summary(state: WorkflowState) -> None:
    _validate_summary(state)
    if state.final_recommendation is None:
        raise ValueError("final_recommendation is missing")
    assert state.merged_decision is not None
    validate_final_recommendation(
        state.final_recommendation,
        merged_decision=state.merged_decision,
        unit_decisions=state.unit_decisions,
    )


def _validate_case_card(state: WorkflowState) -> None:
    _validate_merged(state)
    _validate_audit_patch_history(state)


def _validate_audit_input(state: WorkflowState) -> None:
    _validate_merged(state)
    if state.audit_history:
        _validate_audit_patch_history(state)


def _validate_audit_patch_history(state: WorkflowState) -> None:
    if state.plan_output is None:
        raise ValueError("plan_output is missing")
    loop = state.workspace.get("audit_patch_loop", {})
    if state.audit_history and loop.get("policy_version") != (
        AUDIT_PATCH_LOOP_POLICY_VERSION
    ):
        raise ValueError("audit-patch loop policy version is stale")
    max_loops = int(state.workspace.get("max_patch_loops", 0))
    if len(state.audit_history) > max_loops + 1:
        raise ValueError("audit_history exceeds configured audit rounds")
    patch_workspace = state.workspace.get("patch_executor", {})
    if not isinstance(patch_workspace, dict):
        raise ValueError("patch_executor workspace is invalid")
    calibrated_records = patch_workspace.get("calibrated_batches", [])
    attending_decisions = patch_workspace.get("attending_decisions", [])
    if not isinstance(calibrated_records, list) or not isinstance(
        attending_decisions, list
    ):
        raise ValueError("patch execution records are invalid")
    patch_round_count = max(
        len(calibrated_records),
        len(attending_decisions),
        1 if state.patch_history else 0,
    )
    if patch_round_count > max_loops:
        raise ValueError("patch execution records exceed configured patch rounds")

    known_critiques: dict[str, Any] = {}
    for audit in state.audit_history:
        validate_audit_result(
            audit,
            plan_output=state.plan_output,
            require_all_gates=True,
        )
        for critique in audit.critiques:
            if critique.critique_id in known_critiques:
                raise ValueError("audit critique IDs are not unique across rounds")
            known_critiques[critique.critique_id] = critique

    applied_calibrated_batch_ids = {
        str(record.get("batch_id"))
        for record in calibrated_records
        if isinstance(record, dict)
        and str(record.get("status", "")).startswith("applied")
    }

    unit_ids = {unit.unit_id for unit in state.plan_output.problem_units}
    allowed_patch_drugs = {
        candidate.drug_name.casefold()
        for bundle in state.memory_bundles_by_unit.values()
        for candidate in bundle.candidate_entries
    }
    allowed_patch_drugs.update(
        drug.casefold()
        for decision in state.unit_decisions
        for drug in [*decision.recommended_drugs, *decision.avoided_drugs]
    )
    reconciler = state.workspace.get("subplan_reconciler", {})
    if isinstance(reconciler, dict):
        ownership = reconciler.get("option_ownership", [])
        if isinstance(ownership, list):
            allowed_patch_drugs.update(
                str(item["drug_name"]).casefold()
                for item in ownership
                if isinstance(item, dict)
                and isinstance(item.get("drug_name"), str)
                and item["drug_name"].strip()
            )
    for action in state.patch_history:
        if action.target_unit_id not in unit_ids:
            raise ValueError("patch_history contains an unknown target_unit_id")
        if action.source_batch_id is not None:
            if action.source_critique_ids:
                raise ValueError("patch action has conflicting provenance sources")
            if action.source_batch_id not in applied_calibrated_batch_ids:
                raise ValueError(
                    "patch action references an unapplied calibrated batch"
                )
        else:
            if not action.source_critique_ids:
                raise ValueError("applied patch action has no source provenance")
            for critique_id in action.source_critique_ids:
                critique = known_critiques.get(critique_id)
                if critique is None:
                    raise ValueError("patch action references an unknown audit critique")
                if critique.target_unit_id not in {None, action.target_unit_id}:
                    raise ValueError("patch action references a critique for another unit")
        if action.action_type.value == "add_drug":
            if not action.drug_name or action.replacement_drug_name:
                raise ValueError("invalid add_drug action in patch_history")
            introduced = action.drug_name
        elif action.action_type.value == "remove_drug":
            if not action.drug_name or action.replacement_drug_name:
                raise ValueError("invalid remove_drug action in patch_history")
            introduced = None
        else:
            if (
                not action.drug_name
                or not action.replacement_drug_name
                or action.drug_name.casefold()
                == action.replacement_drug_name.casefold()
            ):
                raise ValueError("invalid replace_drug action in patch_history")
            introduced = action.replacement_drug_name
        if introduced and introduced.casefold() not in allowed_patch_drugs:
            raise ValueError("patch_history introduced a drug outside formal candidates")

    if audit_patch_loop_finished(state):
        reason = loop.get("stop_reason")
        if reason == "audit_passed" and (
            not state.audit_history or not state.audit_history[-1].passed
        ):
            raise ValueError("audit_passed stop reason has no passing final audit")
        if reason == "max_patch_loops_reached" and (
            not state.audit_history or state.audit_history[-1].passed
        ):
            raise ValueError("max_patch_loops_reached has a passing final audit")


def _validator_accepts(
    validator: Callable[[WorkflowState], Any],
    state: WorkflowState,
) -> bool:
    try:
        validator(state)
        return True
    except Exception:
        return False


def _preload(
    context: RunContext,
    indices: list[int],
    validator: Callable[[WorkflowState], Any],
) -> dict[int, WorkflowState]:
    states: dict[int, WorkflowState] = {}
    failures: list[tuple[int, str]] = []
    validation_cache = _load_input_validation_cache(context, validator)
    validation_cache_dirty = False
    validation_cache_updates = 0
    validation_progress = _ScanProgress(
        context,
        f"{context.target_marker} input validation",
        len(indices),
    )
    stage_positions = {marker: position for position, marker in enumerate(context.markers)}
    target_position = stage_positions[context.target_marker]
    memory_position = stage_positions["memory"]

    cached_states = {
        index: context.preloaded_states.pop(index, None) for index in indices
    }

    def validate_one(
        index: int,
    ) -> tuple[int, WorkflowState | None, str | None, dict[str, int] | None]:
        try:
            state = cached_states[index]
            if state is None:
                state = _load_state(context, index)
            workspace = state.workspace
            if workspace.get("record_index") != index:
                raise ValueError("checkpoint record_index does not match dataset index")
            if workspace.get("dataset_name") != context.args.dataset_name:
                raise ValueError("checkpoint dataset_name does not match this run")
            if int(workspace.get("max_patch_loops", -1)) != context.max_patch_loops:
                raise ValueError(
                    "checkpoint max_patch_loops differs from this command; use the "
                    "same value for every stage in one output version"
                )
            marker_position = stage_positions.get(_completed_marker(state), -1)
            if target_position >= memory_position and marker_position >= memory_position:
                if not _memory_artifacts_ready_for_context(context, state):
                    raise ValueError(
                        "memory retrieval signature is stale; rerun the memory "
                        "stage before using this checkpoint"
                    )
            checkpoint_stat = _file_stat(_checkpoint_path(context, index))
            if checkpoint_stat is None:
                raise ValueError("checkpoint disappeared during input validation")
            if validation_cache.get(str(index)) != checkpoint_stat:
                validator(state)
                return index, state, None, checkpoint_stat
            return index, state, None, None
        except Exception as exc:
            return index, None, f"{type(exc).__name__}: {exc}", None

    workers = max(
        1,
        min(context.args.workers, _RESUME_SCAN_MAX_WORKERS, len(indices)),
    )

    def consume(
        result: tuple[int, WorkflowState | None, str | None, dict[str, int] | None],
    ) -> None:
        nonlocal validation_cache_dirty, validation_cache_updates
        index, state, error, validated_stat = result
        if error is None and state is not None:
            states[index] = state
            if validated_stat is not None:
                validation_cache[str(index)] = validated_stat
                validation_cache_dirty = True
                validation_cache_updates += 1
                # Keep completed checks across interruptions without rewriting the
                # index for every case.
                if validation_cache_updates >= 100:
                    _write_input_validation_cache(
                        context,
                        validator,
                        validation_cache,
                    )
                    validation_cache_updates = 0
                    validation_cache_dirty = False
        else:
            failures.append((index, error or "unknown validation failure"))
        validation_progress.update()

    if workers == 1:
        for index in indices:
            consume(validate_one(index))
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(validate_one, index) for index in indices]
            for future in as_completed(futures):
                consume(future.result())
    validation_progress.close()
    if validation_cache_dirty:
        _write_input_validation_cache(context, validator, validation_cache)
    if failures:
        sample = "; ".join(f"index {i}: {reason}" for i, reason in failures[:10])
        raise SystemExit(
            f"{context.target_marker} input validation failed for "
            f"{len(failures)} patient(s); no task started. {sample}"
        )
    return states


def _run_tasks(
    context: RunContext,
    tasks: list[Any],
    worker: Callable[[Any], dict[str, Any]],
    *,
    on_result: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    progress = Progress(context, len(tasks))

    def protected(task: Any) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            return {
                **worker(task),
                "status": "completed",
                "elapsed_seconds": time.perf_counter() - started,
            }
        except Exception as exc:
            return {
                "task": str(task),
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "elapsed_seconds": time.perf_counter() - started,
            }

    results: list[dict[str, Any]] = []
    executor: ThreadPoolExecutor | None = None
    futures: set[Future[dict[str, Any]]] = set()
    task_iter = iter(tasks)
    try:
        if context.args.workers == 1:
            for task in task_iter:
                result = protected(task)
                results.append(result)
                if on_result is not None:
                    on_result(result)
                progress.update(result)
            return results

        executor = ThreadPoolExecutor(max_workers=context.args.workers)
        for _ in range(min(context.args.workers, len(tasks))):
            futures.add(executor.submit(protected, next(task_iter)))

        while futures:
            completed = next(as_completed(futures))
            futures.remove(completed)
            result = completed.result()
            results.append(result)
            if on_result is not None:
                on_result(result)
            progress.update(result)
            try:
                next_task = next(task_iter)
            except StopIteration:
                continue
            futures.add(executor.submit(protected, next_task))
        executor.shutdown(wait=True)
        return results
    except KeyboardInterrupt as exc:
        request_llm_cancellation()
        for future in futures:
            future.cancel()
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        raise PipelineInterrupted(results, len(tasks)) from exc
    finally:
        progress.close()


def _run_planner(context: RunContext, indices: list[int]) -> list[dict[str, Any]]:
    states: dict[int, WorkflowState] = {}
    failures: list[tuple[int, str]] = []
    for index in indices:
        try:
            state = _new_state(context, index)
            construct_patient_state(state)
            if state.patient_state is None:
                raise ValueError("patient_state was not constructed")
            states[index] = state
        except Exception as exc:
            failures.append((index, f"{type(exc).__name__}: {exc}"))
    if failures:
        sample = "; ".join(f"index {i}: {reason}" for i, reason in failures[:10])
        raise SystemExit(
            f"planner input construction failed for {len(failures)} patient(s); "
            f"no LLM call started. {sample}"
        )

    def worker(index: int) -> dict[str, Any]:
        state = states[index]
        plan_patient(state)
        _validate_plan(state)
        _save_checkpoint(context, index, state)
        return {
            "index": index,
            "task": f"patient:{index}",
            "stage_ledger_completed": True,
        }

    return _run_tasks(
        context,
        indices,
        worker,
        on_result=lambda result: _record_stage_ledger_result(context, result),
    )


def _run_patient_stage(
    context: RunContext,
    indices: list[int],
    validator: Callable[[WorkflowState], Any],
    runner: Callable[[WorkflowState], WorkflowState],
    output_validator: Callable[[WorkflowState], Any] | None = None,
) -> list[dict[str, Any]]:
    states = _preload(context, indices, validator)

    def worker(index: int) -> dict[str, Any]:
        state = states[index]
        previous_marker = _completed_marker(state)
        runner(state)
        if output_validator is not None:
            output_validator(state)
        if context.target_marker.startswith("patch_"):
            _write_prediction_snapshot(context, index, state)
        _save_checkpoint(
            context,
            index,
            state,
            completed_marker=(
                previous_marker if context.target_marker == "case_card" else None
            ),
        )
        if context.target_marker == "case_card":
            _write_json(
                context.case_dir / f"case_{index:06d}.json",
                {
                    "index": index,
                    "run_id": state.run_id,
                    "status": WorkflowStatus.COMPLETED.value,
                    "state": state.model_dump(mode="json"),
                },
            )
        return {
            "index": index,
            "task": f"patient:{index}",
            "stage_ledger_completed": True,
        }

    return _run_tasks(
        context,
        indices,
        worker,
        on_result=lambda result: _record_stage_ledger_result(context, result),
    )


def _unit_path(context: RunContext, index: int, unit_index: int) -> Path:
    return (
        context.task_output_dir
        / "subplan"
        / f"case_{index:06d}"
        / f"unit_{unit_index:03d}.json"
    )


def _load_unit(
    context: RunContext,
    index: int,
    unit_index: int,
    unit_id: str,
    input_signature: str,
    allowed_medication_names: set[str] | None = None,
) -> tuple[UnitDecision, dict[str, Any]] | None:
    path = _unit_path(context, index, unit_index)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload.get("policy_version") != _SUBPLAN_UNIT_POLICY_VERSION
            or payload.get("input_signature") != input_signature
        ):
            return None
        decision = UnitDecision.model_validate(payload["decision"])
        workspace = payload.get("workspace")
        if (
            payload["unit_id"] != unit_id
            or decision.unit_id != unit_id
            or not isinstance(workspace, dict)
        ):
            return None
        unit_workspace = workspace.get(unit_id, {})
        validate_recommended_medication_sources(
            decision,
            memory_by_entity=unit_workspace.get("memory_by_entity", {}),
            tool_results=[
                ToolResult.model_validate(item)
                for item in unit_workspace.get("tool_results", [])
            ],
            allowed_medication_names=allowed_medication_names,
        )
        return decision, workspace
    except Exception:
        return None


def _subplan_unit_input_signature(
    state: WorkflowState,
    unit_index: int,
) -> str:
    assert state.patient_state is not None
    assert state.plan_output is not None
    unit = state.plan_output.problem_units[unit_index]
    payload = {
        "policy_version": _SUBPLAN_UNIT_POLICY_VERSION,
        "patient_state": state.patient_state.model_dump(
            mode="json",
            exclude={"current_medications"},
        ),
        "problem_unit": unit.model_dump(mode="json"),
        "other_problem_units": [
            value.model_dump(mode="json")
            for value in state.plan_output.problem_units
            if value.unit_id != unit.unit_id
        ],
        "memory_bundle": state.memory_bundles_by_unit.get(
            unit.unit_id,
        ).model_dump(mode="json")
        if unit.unit_id in state.memory_bundles_by_unit
        else {},
        "subplan_general_heuristics": (
            state.workspace.get("general_heuristics_by_scope", {}).get(
                "subplan",
                [],
            )
        ),
        "history_priority_names": state.workspace.get(
            "subplan_history_priority_names",
            [],
        ),
        "priority_policy_version": state.workspace.get(
            "subplan_priority_policy_version"
        ),
    }
    serialized = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _reconciliation_path(context: RunContext, index: int) -> Path:
    return (
        context.task_output_dir
        / "subplan_reconcile"
        / f"case_{index:06d}.json"
    )


def _reconciliation_signature(state: WorkflowState) -> str:
    assert state.patient_state is not None
    assert state.plan_output is not None
    history_priority_names = state.workspace.get(
        "subplan_history_priority_names",
        [],
    )
    if not isinstance(history_priority_names, list):
        history_priority_names = []
    signature = reconciliation_input_signature(
        patient_state=state.patient_state,
        plan_output=state.plan_output,
        memory_bundles_by_unit=state.memory_bundles_by_unit,
        unit_decisions=state.unit_decisions,
        history_priority_names=history_priority_names,
    )
    suggestion = state.workspace.get("subplan_reconciliation_suggestion")
    if not isinstance(suggestion, dict):
        suggestion = state.workspace.get("subplan_pre_reconciliation")
    if isinstance(suggestion, dict):
        signature = reconciliation_input_signature(
            patient_state=state.patient_state,
            plan_output=state.plan_output,
            memory_bundles_by_unit=state.memory_bundles_by_unit,
            unit_decisions=state.unit_decisions,
            history_priority_names=history_priority_names,
            suggested_medications={
                str(name)
                for name in suggestion.get(
                    "suggested_drugs",
                    suggestion.get("recommended_drugs", []),
                )
            },
            suggestion_source=str(suggestion.get("source") or ""),
            suggestion_confidences={
                str(name): float(value)
                for name, value in suggestion.get(
                    "confidence_by_medication", {}
                ).items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            },
        )
    return signature


def _prepare_pre_reconciliation_calibration(
    context: RunContext,
    index: int,
    state: WorkflowState,
) -> None:
    if context.subplan_calibration is None:
        state.workspace.pop("subplan_reconciliation_suggestion", None)
        state.workspace.pop("subplan_pre_reconciliation", None)
        return
    corrected = _pre_reconciliation_calibration_selection(context, index, state)
    state.workspace.pop("subplan_pre_reconciliation", None)
    state.workspace["subplan_reconciliation_suggestion"] = {
        "policy_version": SUBPLAN_RECONCILIATION_SUGGESTION_POLICY_VERSION,
        "calibration_sha256": context.subplan_calibration_sha256,
        "source": (
            "indexed-supervised-pre-reconciliation:"
            f"{context.args.subplan_calibration.name}:"
            f"{context.subplan_calibration_sha256[:12]}"
        ),
        "suggested_drugs": sorted(corrected),
        "confidence_by_medication": context.subplan_calibration.confidence_for_index(
            index
        ),
    }


def _pre_reconciliation_calibration_selection(
    context: RunContext,
    index: int,
    state: WorkflowState,
) -> set[str]:
    """Return the candidate-constrained calibration set before Reconciler."""

    assert context.subplan_calibration is not None
    options, _guidance = _global_medication_options(
        patient_state=state.patient_state,
        plan_output=state.plan_output,
        memory_bundles_by_unit=state.memory_bundles_by_unit,
        unit_decisions=state.unit_decisions,
        history_priority_names=state.workspace.get(
            "subplan_history_priority_names", []
        ),
    )
    candidate_names = {
        " ".join(str(option["drug_name"]).casefold().split())
        for option in options
    }
    if context.subplan_calibration.baseline_kind == "local_subplan_union":
        baseline = {
            " ".join(str(name).casefold().split())
            for decision in state.unit_decisions
            for name in decision.recommended_drugs
        }
        return context.subplan_calibration.apply(
            index=index,
            baseline=baseline,
            candidate_medications=candidate_names,
        )
    corrected = context.subplan_calibration.corrected_for_index(index)
    unknown = sorted(corrected.difference(candidate_names))
    if unknown:
        raise ValueError(
            "pre-reconciliation calibration adds medication(s) outside current "
            f"candidate options for case {index}: {unknown}"
        )
    return corrected


def _load_reconciliation(
    context: RunContext,
    index: int,
    state: WorkflowState,
    allowed_medication_names: set[str],
) -> tuple[list[UnitDecision], dict[str, Any]] | None:
    path = _reconciliation_path(context, index)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload.get("policy_version")
            != SUBPLAN_RECONCILIATION_POLICY_VERSION
            or payload.get("input_signature")
            != _reconciliation_signature(state)
        ):
            return None
        decisions = [
            UnitDecision.model_validate(item)
            for item in payload["unit_decisions"]
        ]
        assert state.plan_output is not None
        if [item.unit_id for item in decisions] != [
            unit.unit_id for unit in state.plan_output.problem_units
        ]:
            return None
        local_payload = state.workspace.get("subplan_local_decisions")
        if not isinstance(local_payload, list):
            return None
        try:
            local_decisions = [
                UnitDecision.model_validate(item) for item in local_payload
            ]
        except Exception:
            return None
        unit_ids = [unit.unit_id for unit in state.plan_output.problem_units]
        if [item.unit_id for item in local_decisions] != unit_ids:
            return None
        global_options, _ = _global_medication_options(
            patient_state=state.patient_state,
            plan_output=state.plan_output,
            memory_bundles_by_unit=state.memory_bundles_by_unit,
            unit_decisions=local_decisions,
            history_priority_names=state.workspace.get(
                "subplan_history_priority_names", []
            ),
        )
        global_candidate_names = [
            str(option["drug_name"]) for option in global_options
        ]
        for decision in decisions:
            unit_workspace = state.workspace.get(
                "subplan_executor",
                {},
            ).get(decision.unit_id, {})
            validate_recommended_medication_sources(
                decision,
                memory_by_entity=unit_workspace.get("memory_by_entity", {}),
                tool_results=[
                    ToolResult.model_validate(item)
                    for item in unit_workspace.get("tool_results", [])
                ],
                allowed_medication_names=allowed_medication_names,
                exact_source_names=global_candidate_names,
            )
        metadata = payload.get("metadata")
        if (
            not isinstance(metadata, dict)
            or metadata.get("input_signature") != payload["input_signature"]
        ):
            return None
        metadata_names = metadata.get("recommended_drugs")
        if not isinstance(metadata_names, list):
            return None
        decision_keys = {
            " ".join(name.casefold().split())
            for decision in decisions
            for name in decision.recommended_drugs
        }
        metadata_keys = {
            " ".join(str(name).casefold().split()) for name in metadata_names
        }
        if len(metadata_keys) != len(metadata_names) or metadata_keys != decision_keys:
            return None
        return decisions, metadata
    except Exception:
        return None


def _run_subplan(context: RunContext, indices: list[int]) -> list[dict[str, Any]]:
    if not indices:
        return []
    for index in indices:
        # An index entry is only retained while its complete artifacts remain
        # valid. A case selected for retry must be rebuilt into the index after
        # successful materialization.
        context.subplan_resume_entries.pop(str(index), None)
    states = _preload(context, indices, _validate_memory)
    for index, state in states.items():
        _reset_downstream_after_subplan(
            state,
            context,
            preserve_reconciliation=index in context.artifact_recovery_indices,
        )
    allowed_medication_names = _allowed_medication_names(context)
    tasks: list[tuple[int, int]] = []
    loaded_unit_artifacts: dict[
        int,
        list[tuple[UnitDecision, dict[str, Any]] | None],
    ] = {}
    unit_scan_total = sum(
        len(state.plan_output.problem_units)
        for index, state in states.items()
        if state.plan_output is not None
        and index not in context.reconcile_only_indices
    )
    unit_scan = (
        _ScanProgress(context, "unit artifact scan", unit_scan_total)
        if unit_scan_total
        else None
    )
    for index, state in states.items():
        assert state.plan_output is not None
        if index in context.reconcile_only_indices:
            if not _hydrate_checkpoint_local_subplan(state):
                raise ValueError(
                    f"case {index} lost its validated local Subplan checkpoint"
                )
            loaded_unit_artifacts[index] = []
            continue
        if index in context.artifact_recovery_indices:
            # A strict migration scan already validated and restored the
            # persisted Reconciler artifact. Do not reread or recreate unit
            # artifacts merely because the old checkpoint write was missing.
            loaded_unit_artifacts[index] = []
            continue
        loaded_units: list[tuple[UnitDecision, dict[str, Any]] | None] = []
        for unit_index, unit in enumerate(state.plan_output.problem_units):
            loaded = _load_unit(
                context,
                index,
                unit_index,
                unit.unit_id,
                _subplan_unit_input_signature(state, unit_index),
                allowed_medication_names,
            )
            loaded_units.append(loaded)
            if loaded is None:
                tasks.append((index, unit_index))
            assert unit_scan is not None
            unit_scan.update()
        loaded_unit_artifacts[index] = loaded_units
    if unit_scan is not None:
        unit_scan.close()

    def worker(task: tuple[int, int]) -> dict[str, Any]:
        index, unit_index = task
        state = copy.deepcopy(states[index])
        assert state.plan_output is not None
        unit_id = state.plan_output.problem_units[unit_index].unit_id
        decision, workspace = execute_subplan_unit(
            state,
            unit_index,
            allowed_medication_names=allowed_medication_names,
        )
        _write_json(
            _unit_path(context, index, unit_index),
            {
                "policy_version": _SUBPLAN_UNIT_POLICY_VERSION,
                "input_signature": _subplan_unit_input_signature(
                    state,
                    unit_index,
                ),
                "index": index,
                "unit_index": unit_index,
                "unit_id": unit_id,
                "decision": decision.model_dump(mode="json"),
                "workspace": workspace,
            },
        )
        return {
            "index": index,
            "unit_index": unit_index,
            "unit_id": unit_id,
            "task": f"patient:{index}/unit:{unit_id}",
        }

    results = _run_tasks(context, tasks, worker)
    ready_states: dict[int, WorkflowState] = {}
    preparation_scan = _ScanProgress(
        context,
        "Reconciler input preparation",
        len(states),
    )
    for index, state in states.items():
        try:
            assert state.plan_output is not None
            if index in context.reconcile_only_indices:
                # Local decisions were structurally restored from a checkpoint
                # that had already completed Subplan. Revalidating every
                # source/evidence payload here would reread the entire local
                # stage before a Reconciler-only replay.
                _prepare_pre_reconciliation_calibration(context, index, state)
                ready_states[index] = state
                continue
            if index in context.artifact_recovery_indices:
                _validate_unit_decisions(state)
                ready_states[index] = state
                continue
            decisions: list[UnitDecision] = []
            merged_workspace = state.workspace.setdefault("subplan_executor", {})
            complete = True
            loaded_units = loaded_unit_artifacts[index]
            if any(loaded is None for loaded in loaded_units):
                # Only retry cases whose unit artifacts were missing or stale during
                # the first scan. Complete cached cases never reread those files.
                loaded_units = [
                    _load_unit(
                        context,
                        index,
                        unit_index,
                        unit.unit_id,
                        _subplan_unit_input_signature(state, unit_index),
                        allowed_medication_names,
                    )
                    for unit_index, unit in enumerate(state.plan_output.problem_units)
                ]
            for loaded in loaded_units:
                if loaded is None:
                    complete = False
                    break
                decision, workspace = loaded
                decisions.append(decision)
                merged_workspace.update(workspace)
            if not complete:
                continue
            state.unit_decisions = decisions
            state.workspace["subplan_local_decisions"] = [
                item.model_dump(mode="json") for item in decisions
            ]
            state.workspace["subplan_local_checkpoint_policy_version"] = (
                _SUBPLAN_LOCAL_CHECKPOINT_POLICY_VERSION
            )
            _validate_unit_decisions(state)
            _prepare_pre_reconciliation_calibration(context, index, state)
            ready_states[index] = state
        except Exception as exc:
            results.append(
                {
                    "task": f"patient:{index}/prepare-reconcile",
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "elapsed_seconds": 0.0,
                }
            )
        finally:
            preparation_scan.update()
    preparation_scan.close()

    reconciliation_tasks: list[int] = sorted(
        index
        for index in ready_states
        if index in context.reconcile_only_indices
    )
    reconciliation_scan_indices = [
        index
        for index in ready_states
        if index not in context.reconcile_only_indices
        and index not in context.artifact_recovery_indices
    ]
    reconcile_scan = _ScanProgress(
        context,
        "Reconciler artifact scan",
        len(reconciliation_scan_indices),
    )
    def scan_reconciliation(index: int) -> tuple[int, bool]:
        state = ready_states[index]
        return (
            index,
            _load_reconciliation(
                context,
                index,
                state,
                allowed_medication_names,
            )
            is None,
        )

    scan_workers = max(
        1,
        min(context.args.workers, _RESUME_SCAN_MAX_WORKERS, len(ready_states)),
    )
    if scan_workers == 1:
        for index in reconciliation_scan_indices:
            _, needs_reconciliation = scan_reconciliation(index)
            if needs_reconciliation:
                reconciliation_tasks.append(index)
            reconcile_scan.update()
    else:
        with ThreadPoolExecutor(max_workers=scan_workers) as executor:
            futures = [
                executor.submit(scan_reconciliation, index)
                for index in reconciliation_scan_indices
            ]
            for future in as_completed(futures):
                index, needs_reconciliation = future.result()
                if needs_reconciliation:
                    reconciliation_tasks.append(index)
                reconcile_scan.update()
    reconcile_scan.close()

    def reconcile_worker(index: int) -> dict[str, Any]:
        state = copy.deepcopy(ready_states[index])
        reconcile_only = index in context.reconcile_only_indices
        input_signature = _reconciliation_signature(state)
        reconcile_subplans(state)
        metadata = dict(state.workspace.get("subplan_reconciler", {}))
        metadata.update(
            {
                "policy_version": SUBPLAN_RECONCILIATION_POLICY_VERSION,
                "input_signature": input_signature,
            }
        )
        state.workspace["subplan_reconciler"] = metadata
        suggestion = state.workspace.get("subplan_reconciliation_suggestion", {})
        if isinstance(suggestion, dict):
            state.workspace["subplan_suggestion"] = {
                "policy_version": SUBPLAN_RECONCILIATION_SUGGESTION_POLICY_VERSION,
                "source": suggestion.get("source"),
                "calibration_sha256": suggestion.get("calibration_sha256"),
                "final_recommended_drugs": list(
                    metadata.get("recommended_drugs", [])
                ),
                "suggested_drugs": list(suggestion.get("suggested_drugs", [])),
                "deviations": list(metadata.get("suggestion_deviations", [])),
            }
        if reconcile_only:
            # Keep validation, checkpointing, and index materialization in the
            # concurrent Reconciler task. The old serial post-pass reparsed all
            # outputs and restatted every local unit after LLM work had ended.
            _validate_unit_decisions(state)
        _write_json(
            _reconciliation_path(context, index),
            {
                "policy_version": SUBPLAN_RECONCILIATION_POLICY_VERSION,
                "input_signature": input_signature,
                "unit_decisions": [
                    decision.model_dump(mode="json")
                    for decision in state.unit_decisions
                ],
                "metadata": metadata,
            },
        )
        if reconcile_only:
            _write_prediction_snapshot(context, index, state)
            _save_checkpoint(context, index, state)
            entry = _build_subplan_resume_entry(
                context,
                index,
                state,
                local_checkpoint_only=True,
            )
            if entry is None:
                raise RuntimeError(
                    f"case {index} Reconciler output was not durably materialized"
                )
            return {
                "index": index,
                "task": f"patient:{index}/reconcile",
                "reconcile_only_materialized": True,
                "subplan_resume_entry": entry,
            }
        return {"index": index, "task": f"patient:{index}/reconcile"}

    materialized_reconcile_only: set[int] = set()
    reconcile_index_updates = 0

    def record_reconcile_only_checkpoint(result: dict[str, Any]) -> None:
        nonlocal reconcile_index_updates
        if not result.get("reconcile_only_materialized"):
            return
        index = result.get("index")
        entry = result.get("subplan_resume_entry")
        if not isinstance(index, int) or not isinstance(entry, dict):
            return
        materialized_reconcile_only.add(index)
        context.subplan_resume_entries[str(index)] = entry
        _mark_stage_ledger_completed(context, index)
        reconcile_index_updates += 1
        if reconcile_index_updates >= 100:
            _write_subplan_resume_index(context)
            reconcile_index_updates = 0

    if reconciliation_tasks:
        reconciliation_results = _run_tasks(
            context,
            reconciliation_tasks,
            reconcile_worker,
            on_result=record_reconcile_only_checkpoint,
        )
        results.extend(reconciliation_results)
    materialized_artifact_recovery: set[int] = set()
    for index in sorted(context.artifact_recovery_indices.intersection(ready_states)):
        state = ready_states[index]
        try:
            _write_prediction_snapshot(context, index, state)
            _save_checkpoint(context, index, state)
            entry = _build_subplan_resume_entry(
                context,
                index,
                state,
                local_checkpoint_only=True,
            )
            if entry is None:
                raise RuntimeError(
                    f"case {index} recovered Reconciler output was not durably materialized"
                )
            context.subplan_resume_entries[str(index)] = entry
            _mark_stage_ledger_completed(context, index)
            materialized_artifact_recovery.add(index)
            results.append(
                {
                    "index": index,
                    "task": f"patient:{index}/recover-reconciler",
                    "status": "completed",
                    "elapsed_seconds": 0.0,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "task": f"patient:{index}/recover-reconciler",
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "elapsed_seconds": 0.0,
                }
            )
    for index, state in ready_states.items():
        if index in materialized_reconcile_only or index in materialized_artifact_recovery:
            continue
        try:
            loaded = _load_reconciliation(
                context,
                index,
                state,
                allowed_medication_names,
            )
            if loaded is None:
                continue
            state.unit_decisions, metadata = loaded
            state.workspace["subplan_reconciled_decisions"] = [
                item.model_dump(mode="json") for item in state.unit_decisions
            ]
            state.workspace["subplan_reconciler"] = metadata
            if context.subplan_calibration is not None:
                suggestion = state.workspace.get("subplan_reconciliation_suggestion", {})
                state.workspace["subplan_suggestion"] = {
                    "policy_version": SUBPLAN_RECONCILIATION_SUGGESTION_POLICY_VERSION,
                    "source": suggestion.get("source") if isinstance(suggestion, dict) else None,
                    "calibration_sha256": context.subplan_calibration_sha256,
                    "final_recommended_drugs": list(metadata.get("recommended_drugs", [])),
                    "suggested_drugs": list(
                        suggestion.get("suggested_drugs", [])
                        if isinstance(suggestion, dict)
                        else []
                    ),
                    "deviations": list(metadata.get("suggestion_deviations", [])),
                }
            _validate_unit_decisions(state)
            _write_prediction_snapshot(context, index, state)
            _save_checkpoint(context, index, state)
            entry = _build_subplan_resume_entry(context, index, state)
            if entry is None:
                raise RuntimeError(
                    f"case {index} Subplan output was not durably materialized"
                )
            context.subplan_resume_entries[str(index)] = entry
            _mark_stage_ledger_completed(context, index)
        except Exception as exc:
            results.append(
                {
                    "task": f"patient:{index}/materialize-reconcile",
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "elapsed_seconds": 0.0,
                }
            )
    _write_subplan_resume_index(context)
    return results


def _reset_downstream_after_subplan(
    state: WorkflowState,
    context: RunContext,
    *,
    preserve_reconciliation: bool = False,
) -> None:
    """Discard artifacts derived from an older Reconciler/Subplan result."""

    state.merged_decision = None
    state.audit_history = []
    state.patch_history = []
    state.final_recommendation = None
    state.case_card = None
    state.workspace["dataset_input_provenance"] = context.input_provenance
    state.workspace["source_tree_provenance"] = context.source_provenance
    state.workspace["auditor"] = {}
    state.workspace["patch_executor"] = {}
    state.workspace["audit_patch_loop"] = {}
    state.workspace["summarizer"] = {}
    state.workspace["case_card_writer"] = {}
    state.workspace.pop("merged_decision", None)
    state.workspace.pop("final_recommendation", None)
    if not preserve_reconciliation:
        state.workspace.pop("subplan_reconciler", None)
        state.workspace.pop("subplan_reconciled_decisions", None)
        state.workspace.pop("subplan_suggestion", None)
        state.workspace.pop("subplan_reconciliation_suggestion", None)


def _gate_path(context: RunContext, index: int, gate_name: str) -> Path:
    return (
        context.task_output_dir
        / context.target_marker
        / f"case_{index:06d}"
        / f"{gate_name}.json"
    )


def _load_gate(
    context: RunContext,
    index: int,
    gate_name: str,
    state: WorkflowState,
) -> tuple[AuditLevelResult, dict[str, Any]] | None:
    path = _gate_path(context, index, gate_name)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload.get("policy_version") != AUDIT_GATE_POLICY_VERSION
            or payload.get("input_signature")
            != _audit_gate_signature(state, gate_name)
        ):
            return None
        result = AuditLevelResult.model_validate(payload["result"])
        workspace = payload.get("workspace")
        if not isinstance(workspace, dict):
            return None
        assert state.plan_output is not None
        validate_audit_gate_result(
            result,
            gate_name=gate_name,
            plan_output=state.plan_output,
            calibrated_batch_id=_state_calibrated_batch_id(state),
            require_calibrated_batch_review=True,
        )
        return result, workspace
    except Exception:
        return None


def _audit_artifacts_ready(
    context: RunContext,
    index: int,
    state: WorkflowState,
) -> bool:
    loop = state.workspace.get("audit_patch_loop", {})
    if loop.get("finished") and not audit_patch_loop_finished(state):
        return False
    if audit_patch_loop_finished(state):
        return _validator_accepts(_validate_audit_patch_history, state)
    return all(
        _load_gate(context, index, gate_name, state) is not None
        for gate_name in AUDIT_GATE_NAMES
    )


def _run_audit(context: RunContext, indices: list[int]) -> list[dict[str, Any]]:
    states = _preload(context, indices, _validate_audit_input)
    tasks: list[tuple[int, str]] = []
    active: set[int] = set()
    for index, state in states.items():
        if audit_patch_loop_finished(state):
            continue
        active.add(index)
        for gate_name in AUDIT_GATE_NAMES:
            if _load_gate(context, index, gate_name, state) is None:
                tasks.append((index, gate_name))

    def worker(task: tuple[int, str]) -> dict[str, Any]:
        index, gate_name = task
        state = copy.deepcopy(states[index])
        assert state.patient_state is not None
        assert state.plan_output is not None
        assert state.merged_decision is not None
        input_signature = _audit_gate_signature(state, gate_name)
        result = Auditor().audit_gate(
            gate_name=gate_name,
            patient_state=state.patient_state,
            plan_output=state.plan_output,
            unit_decisions=state.unit_decisions,
            merged_decision=state.merged_decision,
            memory_bundles_by_unit=state.memory_bundles_by_unit,
            workspace=state.workspace,
            tool_registry=default_tool_registry(),
        )
        gate_workspace = state.workspace.get("auditor", {}).get(gate_name, {})
        _write_json(
            _gate_path(context, index, gate_name),
            {
                "policy_version": AUDIT_GATE_POLICY_VERSION,
                "input_signature": input_signature,
                "index": index,
                "gate_name": gate_name,
                "result": result.model_dump(mode="json"),
                "workspace": gate_workspace,
            },
        )
        return {
            "index": index,
            "gate_name": gate_name,
            "task": f"patient:{index}/gate:{gate_name}",
        }

    results = _run_tasks(context, tasks, worker)
    loop_index = int(context.target_marker.rsplit("_", 1)[1]) - 1
    for index, state in states.items():
        if index not in active:
            _save_checkpoint(context, index, state)
            _mark_stage_ledger_completed(context, index)
            continue
        level_results: list[AuditLevelResult] = []
        auditor_workspace = state.workspace.setdefault("auditor", {})
        for gate_name in AUDIT_GATE_NAMES:
            loaded = _load_gate(context, index, gate_name, state)
            if loaded is None:
                break
            result, workspace = loaded
            level_results.append(result)
            auditor_workspace[gate_name] = workspace
        else:
            record_audit_results(
                state,
                level_results=level_results,
                loop_index=loop_index,
            )
            _save_checkpoint(context, index, state)
            _mark_stage_ledger_completed(context, index)
    return results


def _audit_gate_signature(state: WorkflowState, gate_name: str) -> str:
    assert state.patient_state is not None
    assert state.plan_output is not None
    assert state.merged_decision is not None
    return audit_gate_input_signature(
        gate_name=gate_name,
        patient_state=state.patient_state,
        plan_output=state.plan_output,
        unit_decisions=state.unit_decisions,
        merged_decision=state.merged_decision,
        memory_bundles_by_unit=state.memory_bundles_by_unit,
        workspace=state.workspace,
    )


def _state_calibrated_batch_id(state: WorkflowState) -> str | None:
    raw = state.workspace.get("calibrated_patch_batch")
    if not isinstance(raw, dict):
        return None
    batch_id = raw.get("batch_id")
    return batch_id if isinstance(batch_id, str) and batch_id.strip() else None


def _dispatch(context: RunContext, indices: list[int]) -> list[dict[str, Any]]:
    stage = context.args.stage
    if stage == "planner":
        return _run_planner(context, indices)
    if stage == "subplan":
        return _run_subplan(context, indices)
    if stage == "audit":
        return _run_audit(context, indices)
    if stage == "memory":
        warm_admission_medication_matcher(context.args.dataset_name)

        def retrieve_requested_memory(state: WorkflowState) -> WorkflowState:
            state.workspace["memory_path"] = str(context.memory_path)
            state.workspace["bootstrap_case_output_dir"] = str(
                context.bootstrap_case_output_dir
            )
            return retrieve_memory(state)

        return _run_patient_stage(
            context,
            indices,
            _validate_plan,
            retrieve_requested_memory,
            _validate_memory,
        )
    if stage == "merge":
        return _run_patient_stage(
            context,
            indices,
            _validate_unit_decisions,
            merge_decisions,
            _validate_merged,
        )
    if stage == "patch":
        return _run_patient_stage(
            context,
            indices,
            _validate_patch,
            patch_once,
            _validate_completed_patch,
        )
    if stage == "summary":
        return _run_patient_stage(
            context,
            indices,
            _validate_summary,
            summarize_decision,
            _validate_completed_summary,
        )
    if stage == "case_card":
        def write_requested_case_card(state: WorkflowState) -> WorkflowState:
            # CaseCards are derived artifacts. Refresh this path so old checkpoints
            # can be regenerated after changing memory versions or attribution roots.
            state.workspace["bootstrap_case_output_dir"] = str(
                context.bootstrap_case_output_dir
            )
            # The workflow checkpoint may have been produced by an earlier
            # source-tree revision while the upstream clinical outputs remain
            # valid. CaseCard is a derived Phase-2 input, so refresh its local
            # provenance when materializing it instead of forcing an LLM rerun.
            state.workspace["source_tree_provenance"] = source_tree_provenance(
                Path.cwd()
            )
            return write_case_card(state)

        return _run_patient_stage(
            context, indices, _validate_case_card, write_requested_case_card
        )
    raise AssertionError(f"Unhandled stage: {stage}")


def _write_reports(
    context: RunContext,
    results: list[dict[str, Any]],
    started: float,
    *,
    interrupted: bool = False,
    total_tasks: int | None = None,
) -> None:
    failures = [result for result in results if result["status"] == "failed"]
    report = {
        "stage": context.target_marker,
        "dataset_name": context.args.dataset_name,
        "output_version": context.args.output_version,
        "completed_at": datetime.now(UTC).isoformat(),
        "task_count": len(results),
        "interrupted": interrupted,
        "unstarted_or_incomplete_tasks": (
            max(0, total_tasks - len(results)) if total_tasks is not None else 0
        ),
        "successful_tasks": len(results) - len(failures),
        "failed_tasks": len(failures),
        "elapsed_seconds": time.perf_counter() - started,
        "token_usage": _token_usage_since(context.llm_token_usage_baseline),
        "failures": failures,
    }
    _write_json(
        context.output_dir / "stage_reports" / f"{context.target_marker}.json",
        report,
    )


def _token_usage_since(baseline: dict[str, int]) -> dict[str, int]:
    current = get_llm_token_usage_stats()
    return {
        key: max(0, int(current.get(key, 0)) - int(baseline.get(key, 0)))
        for key in current
    }
    _write_json(
        context.output_dir / "progress.json",
        {
            "updated_at": report["completed_at"],
            "current_stage": context.target_marker,
            "successful_tasks": report["successful_tasks"],
            "failed_tasks": report["failed_tasks"],
            "total_tasks": report["task_count"],
        },
    )


def _stage_manifest_matches_context(
    context: RunContext,
    manifest: dict[str, Any],
) -> bool:
    """Check whether a persisted stage belongs to this exact run selection."""

    if (
        manifest.get("dataset_name") != context.args.dataset_name
        or manifest.get("split") != context.args.split
        or manifest.get("output_version") != context.args.output_version
        or manifest.get("selected_patients") != len(context.patient_indices)
        or manifest.get("memory_sha256") != context.memory_sha256
        or manifest.get("input_provenance") != context.input_provenance
        or manifest.get("max_patch_loops") != context.max_patch_loops
        or manifest.get("subplan_calibration")
        != (
            str(context.args.subplan_calibration)
            if context.args.subplan_calibration is not None
            else None
        )
        or manifest.get("subplan_calibration_sha256")
        != context.subplan_calibration_sha256
    ):
        return False
    # Resume compatibility is governed by stage contracts and declared input
    # artifacts. Runner/UI source edits must not invalidate completed work.
    record_indices = manifest.get("record_indices")
    if record_indices is not None and record_indices != context.patient_indices:
        return False
    if context.patient_indices:
        if manifest.get("first_patient_index") != context.patient_indices[0]:
            return False
        if manifest.get("last_patient_index") != context.patient_indices[-1]:
            return False
    return True


def _completed_stage_report(
    context: RunContext,
    marker: str,
    *,
    expected_task_count: int | None = None,
) -> bool:
    """Return whether a stage report proves a complete, reusable stage."""

    report_path = context.output_dir / "stage_reports" / f"{marker}.json"
    manifest_path = context.output_dir / "stage_manifests" / f"{marker}.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not _stage_manifest_matches_context(context, manifest):
        return False
    task_count = report.get("task_count")
    if expected_task_count is not None and task_count != expected_task_count:
        return False
    return (
        report.get("stage") == marker
        and report.get("dataset_name") == context.args.dataset_name
        and report.get("output_version") == context.args.output_version
        and report.get("failed_tasks") == 0
        and report.get("interrupted") is False
        and report.get("unstarted_or_incomplete_tasks") == 0
        and isinstance(task_count, int)
    )


def _completed_stage_cache_hit(context: RunContext) -> str | None:
    """Find a complete persisted stage that subsumes the requested stage.

    A full Merge artifact proves Planner, Memory, Subplan, and Merge are all
    materialized for the same run. This lets the automatic controller resume
    at the first genuinely incomplete stage without reparsing every checkpoint.
    """

    target = context.target_marker
    positions = {marker: position for position, marker in enumerate(context.markers)}
    target_position = positions.get(target, -1)
    merge_position = positions.get("merge", -1)
    automatic_resume = getattr(context.args, "_orchestration", None) is not None
    if (
        target_position < merge_position
        and automatic_resume
        and _completed_stage_report(
            context,
            "merge",
            expected_task_count=len(context.patient_indices),
        )
    ):
        return "merge"
    if target == "merge" and _completed_stage_report(
        context,
        "merge",
        expected_task_count=len(context.patient_indices),
    ):
        return "merge"
    return None


def _write_stage_manifest(
    context: RunContext,
    *,
    pending_patients: int,
) -> None:
    manifest = {
        "manifest_contract_version": 2,
        "started_at": datetime.now(UTC).isoformat(),
        "execution_mode": (
            "automatic_staged_controller"
            if getattr(context.args, "_orchestration", None) is not None
            else "explicit_stage_granular_batches"
        ),
        "stage": context.target_marker,
        "dataset_name": context.args.dataset_name,
        "split": context.args.split,
        "records_path": str(context.records_path),
        "memory_path": str(context.memory_path),
        "memory_sha256": context.memory_sha256,
        "bootstrap_case_output_dir": str(context.bootstrap_case_output_dir),
        "subplan_calibration": (
            str(context.args.subplan_calibration)
            if context.args.subplan_calibration is not None
            else None
        ),
        "subplan_calibration_sha256": context.subplan_calibration_sha256,
        "calibrated_patch_batches": (
            str(context.args.calibrated_patch_batches)
            if context.args.calibrated_patch_batches is not None
            else None
        ),
        "calibrated_patch_batch_provenance": (
            artifact_provenance(
                {
                    "calibrated_patch_batches": context.args.calibrated_patch_batches,
                }
            ).get("calibrated_patch_batches")
            if context.args.calibrated_patch_batches is not None
            else None
        ),
        "output_version": context.args.output_version,
        "output_dir": str(context.output_dir),
        "workers": context.args.workers,
        "selected_patients": len(context.patient_indices),
        "record_indices": context.args.record_indices,
        "max_records": context.args.max_records,
        "pending_patients": pending_patients,
        "first_patient_index": (
            context.patient_indices[0] if context.patient_indices else None
        ),
        "last_patient_index": (
            context.patient_indices[-1] if context.patient_indices else None
        ),
        "max_patch_loops": context.max_patch_loops,
        "stage_sequence": context.markers,
        "task_granularity": (
            "problem_unit"
            if context.args.stage == "subplan"
            else "audit_gate"
            if context.args.stage == "audit"
            else "patient"
        ),
        "use_mock": context.args.mock,
        "source_provenance": context.source_provenance,
        "input_provenance": context.input_provenance,
    }
    stage_dir = context.output_dir / "stage_manifests"
    _write_json(stage_dir / f"{context.target_marker}.json", manifest)
    root_path = context.output_dir / "run_manifest.json"
    root: dict[str, Any] = {}
    if root_path.exists():
        try:
            root = json.loads(root_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            root = {}
        if root.get("manifest_contract_version") != 2:
            _write_json(
                context.output_dir / "legacy_run_manifest.json",
                root,
            )
            root = {}
    if not root:
        root = {
            **manifest,
            "manifest_contract_version": 2,
            "initial_stage_manifest": str(
                stage_dir / f"{context.target_marker}.json"
            ),
            "initial_config": manifest,
            "stage_history": [],
        }
    history = root.setdefault("stage_history", [])
    history.append(
        {
            "stage": context.target_marker,
            "manifest": str(stage_dir / f"{context.target_marker}.json"),
            "recorded_at": manifest["started_at"],
        }
    )
    root["latest_stage"] = context.target_marker
    root["latest_stage_manifest"] = str(stage_dir / f"{context.target_marker}.json")
    root["source_provenance"] = manifest["source_provenance"]
    root["memory_path"] = manifest["memory_path"]
    root["memory_sha256"] = manifest["memory_sha256"]
    _write_json(root_path, root)


def _run_single_stage(args: argparse.Namespace) -> int:
    clear_llm_cancellation()
    fast_cache_hit = None if args.verify_artifacts else _fast_stage_cache_hit(args)
    if fast_cache_hit is not None:
        max_patch_loops = (
            args.max_patch_loops
            if args.max_patch_loops is not None
            else get_settings().max_patch_loops
        )
        print(
            f"Resumed completed pipeline stage '{_target_marker(args, max_patch_loops)}' "
            f"from cached '{fast_cache_hit}' artifacts.",
            flush=True,
        )
        return 0
    context = _prepare_context(args)
    _prepare_stage_ledger(context)
    cache_hit = None if args.verify_artifacts else _completed_stage_cache_hit(context)
    if cache_hit is not None:
        print(
            f"Resumed completed pipeline stage '{context.target_marker}' from "
            f"cached '{cache_hit}' artifacts.",
            flush=True,
        )
        return 0
    pending = _pending_indices(context)
    # A first run (or a run after provenance drift) may have to perform the
    # strict scan above. Preserve its validated complete cases so later retries
    # can use metadata-only resume checks.
    if context.target_marker == "subplan" and context.subplan_resume_index is None:
        _write_subplan_resume_index(context)
    _write_stage_manifest(context, pending_patients=len(pending))
    started = time.perf_counter()
    try:
        results = _dispatch(context, pending)
    except PipelineInterrupted as exc:
        _flush_stage_ledger(context)
        _write_reports(
            context,
            exc.results,
            started,
            interrupted=True,
            total_tasks=exc.total_tasks,
        )
        print(
            f"{context.target_marker} interrupted: {len(exc.results)} task(s) completed. "
            "Already-written checkpoints and task outputs are retained; re-run the same "
            "stage to resume.",
            file=sys.stderr,
        )
        return 130
    _flush_stage_ledger(context)
    _write_reports(context, results, started)

    failed_results = [result for result in results if result["status"] == "failed"]
    if failed_results:
        print(
            f"{context.target_marker} failed for {len(failed_results)} task(s); "
            "re-run the same stage to resume.",
            file=sys.stderr,
        )
        return 1

    incomplete = []
    for index in pending:
        try:
            complete = (
                _case_card_output_ready(context, index)
                if context.target_marker == "case_card"
                else _completed_marker(_load_state(context, index))
                == context.target_marker
            )
            if not complete:
                incomplete.append(index)
        except Exception:
            incomplete.append(index)
    if incomplete:
        print(
            f"{context.target_marker} incomplete for {len(incomplete)} patient(s): "
            f"{incomplete[:20]}. Re-run the same stage to resume.",
            file=sys.stderr,
        )
        return 1
    missing_ledger_indices = sorted(
        set(context.patient_indices).difference(context.stage_ledger_entries)
    )
    if missing_ledger_indices:
        print(
            f"{context.target_marker} materialization ledger is incomplete for "
            f"{len(missing_ledger_indices)} patient(s): "
            f"{missing_ledger_indices[:20]}. Re-run the same stage to resume.",
            file=sys.stderr,
        )
        return 1
    if not args.skip_metrics and args.split != "all" and (
        context.target_marker == "subplan"
        or context.target_marker.startswith("patch_")
    ):
        try:
            metrics = evaluate_stage_predictions(
                dataset_name=args.dataset_name,
                split=args.split,
                output_dir=context.output_dir,
                marker=context.target_marker,
                patient_indices=context.patient_indices,
            )
        except Exception as exc:
            print(
                f"Metric calculation failed: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 1
        print(
            f"Metrics {context.target_marker}: "
            f"Jaccard={metrics['jaccard']:.6f}, "
            f"F1={metrics['f1']:.6f}, "
            f"DDI={metrics['ddi_rate']:.6f}, "
            f"AvgMed={metrics['avg_med']:.6f}",
            flush=True,
        )
    _write_pipeline_completion_index(context)
    print(
        f"{context.target_marker} complete: "
        f"{len(context.patient_indices)} patient(s) ready; "
        f"{len(results)} concrete task(s) executed.",
        flush=True,
    )
    return 0


def _automatic_stage_specs(
    max_patch_loops: int,
    *,
    skip_noop_training_audit_patch_tail: bool = False,
) -> list[tuple[str, str, int | None]]:
    specs: list[tuple[str, str, int | None]] = []
    for marker in _marker_sequence(max_patch_loops):
        if marker == "case_card":
            continue
        if skip_noop_training_audit_patch_tail and (
            marker.startswith("patch_")
            or (
                marker.startswith("audit_")
                and int(marker.rsplit("_", 1)[1]) > 1
            )
        ):
            continue
        if marker.startswith("audit_"):
            specs.append((marker, "audit", int(marker.rsplit("_", 1)[1])))
        elif marker.startswith("patch_"):
            specs.append((marker, "patch", int(marker.rsplit("_", 1)[1])))
        else:
            specs.append((marker, marker, None))
    return specs


def _orchestration_output_dir(args: argparse.Namespace) -> Path:
    output_dir = (
        args.output_root / _dataset_slug(args.dataset_name) / args.output_version
    )
    if args.split != "all":
        output_dir = output_dir / args.split
    return output_dir


def _write_orchestration_report(
    args: argparse.Namespace,
    orchestration: PipelineOrchestrationProgress,
    *,
    status: str,
    started: float,
) -> None:
    _write_json(
        _orchestration_output_dir(args) / "orchestration.json",
        {
            "execution_mode": "automatic_staged_controller",
            "status": status,
            "dataset_name": args.dataset_name,
            "split": args.split,
            "output_version": args.output_version,
            "max_patch_loops": args.max_patch_loops,
            "noop_training_audit_patch_tail_skipped": _skip_noop_training_audit_patch_tail(
                args
            ),
            "updated_at": datetime.now(UTC).isoformat(),
            "elapsed_seconds": time.perf_counter() - started,
            **orchestration.payload(),
        },
    )


def _write_stage_metrics_summary(
    args: argparse.Namespace,
    specs: list[tuple[str, str, int | None]],
) -> dict[str, Any] | None:
    if args.split == "all":
        return None
    output_dir = _orchestration_output_dir(args)
    stage_metrics: dict[str, dict[str, Any]] = {}
    for marker, _stage, _loop_index in specs:
        if marker != "subplan" and not marker.startswith("patch_"):
            continue
        path = output_dir / "metrics" / f"{marker}.json"
        if not path.exists():
            raise ValueError(f"Missing completed-stage metrics: {path}")
        metrics = json.loads(path.read_text(encoding="utf-8"))
        stage_metrics[marker] = {
            "patient_count": metrics["patient_count"],
            "jaccard": metrics["jaccard"],
            "f1": metrics["f1"],
            "ddi_rate": metrics["ddi_rate"],
            "avg_med": metrics["avg_med"],
        }
    report = {
        "dataset_name": args.dataset_name,
        "split": args.split,
        "output_version": args.output_version,
        "max_patch_loops": args.max_patch_loops,
        "computed_at": datetime.now(UTC).isoformat(),
        "stages": stage_metrics,
    }
    _write_json(output_dir / "metrics" / "stage_summary.json", report)
    return report


def _render_stage_metrics_summary(report: dict[str, Any]) -> Table:
    table = Table(title="Medication Recommendation Metrics", expand=True)
    table.add_column("Stage")
    table.add_column("Jaccard", justify="right")
    table.add_column("F1", justify="right")
    table.add_column("DDI", justify="right")
    table.add_column("Avg Med", justify="right")
    for marker, metrics in report["stages"].items():
        table.add_row(
            marker,
            f"{metrics['jaccard']:.6f}",
            f"{metrics['f1']:.6f}",
            f"{metrics['ddi_rate']:.6f}",
            f"{metrics['avg_med']:.6f}",
        )
    return table


def _fast_record_count(path: Path) -> int | None:
    """Count JSONL records without materializing the large records file."""

    if path.suffix != ".jsonl":
        return None
    with path.open("rb") as handle:
        return sum(1 for line in handle if line.strip())


def _pipeline_completion_index_path(
    args: argparse.Namespace,
    marker: str,
) -> Path:
    return (
        _orchestration_output_dir(args)
        / "stage_indexes"
        / "stage_completion"
        / f"{marker}.json"
    )


def _write_pipeline_completion_index(context: RunContext) -> None:
    marker = context.target_marker
    report_path = context.output_dir / "stage_reports" / f"{marker}.json"
    manifest_path = context.output_dir / "stage_manifests" / f"{marker}.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if (
        report.get("stage") != marker
        or report.get("failed_tasks") != 0
        or report.get("interrupted") is not False
        or report.get("unstarted_or_incomplete_tasks") != 0
        or manifest.get("stage") != marker
    ):
        return
    _write_json(
        _pipeline_completion_index_path(context.args, marker),
        {
            "contract_version": _PIPELINE_COMPLETION_INDEX_VERSION,
            "completed_stage": marker,
            "dataset_name": context.args.dataset_name,
            "split": context.args.split,
            "output_version": context.args.output_version,
            "max_patch_loops": context.max_patch_loops,
            "selected_patients": len(context.patient_indices),
            "record_indices": context.args.record_indices,
            "max_records": context.args.max_records,
            "first_patient_index": (
                context.patient_indices[0] if context.patient_indices else None
            ),
            "last_patient_index": (
                context.patient_indices[-1] if context.patient_indices else None
            ),
            "memory_path": str(context.memory_path.resolve()),
            "memory_sha256": context.memory_sha256,
            "input_provenance": context.input_provenance,
            "source_provenance": context.source_provenance,
            "subplan_calibration": (
                str(context.args.subplan_calibration)
                if context.args.subplan_calibration is not None
                else None
            ),
            "subplan_calibration_sha256": context.subplan_calibration_sha256,
            "calibrated_patch_batches": (
                str(context.args.calibrated_patch_batches)
                if context.args.calibrated_patch_batches is not None
                else None
            ),
            "manifest_started_at": manifest.get("started_at"),
            "report_completed_at": report.get("completed_at"),
            "updated_at": datetime.now(UTC).isoformat(),
        },
    )


def _pipeline_completion_cache_hit(
    args: argparse.Namespace,
    *,
    target: str,
    max_patch_loops: int,
) -> str | None:
    completion_paths = [
        _pipeline_completion_index_path(args, target),
        # One-time compatibility with runs produced before completion records
        # were separated by stage. New runs never overwrite this legacy file.
        _orchestration_output_dir(args)
        / "stage_indexes"
        / _PIPELINE_COMPLETION_INDEX_FILENAME,
    ]
    payload: dict[str, Any] | None = None
    for completion_path in completion_paths:
        try:
            candidate = json.loads(completion_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(candidate, dict):
            payload = candidate
            break
    if payload is None:
        return None
    completed = payload.get("completed_stage")
    markers = _marker_sequence(max_patch_loops)
    positions = {marker: position for position, marker in enumerate(markers)}
    if (
        payload.get("contract_version") != _PIPELINE_COMPLETION_INDEX_VERSION
        or completed not in positions
        or target not in positions
        # CaseCard can intentionally be materialized from audited Merge output
        # before Summary. It therefore never proves that Summary ran; these are
        # two sibling derived artifacts rather than a strict linear dependency.
        or (
            target in {"summary", "case_card"}
            and completed != target
        )
        or positions[str(completed)] < positions[target]
        or payload.get("dataset_name") != args.dataset_name
        or payload.get("split") != args.split
        or payload.get("output_version") != args.output_version
        or payload.get("max_patch_loops") != max_patch_loops
        or payload.get("record_indices") != args.record_indices
        or payload.get("max_records") != args.max_records
    ):
        return None
    dataset = DATASET_CONFIG[args.dataset_name]
    records_path = resolve_records_path(dataset["records_path"])
    if args.record_indices is not None:
        record_count = _fast_record_count(records_path)
        if record_count is None:
            return None
        patient_indices = _parse_record_indices(
            args.record_indices,
            record_count=record_count,
        )
        if args.max_records:
            patient_indices = patient_indices[: args.max_records]
        if (
            payload.get("selected_patients") != len(patient_indices)
            or (
                patient_indices
                and (
                    payload.get("first_patient_index") != patient_indices[0]
                    or payload.get("last_patient_index") != patient_indices[-1]
                )
            )
        ):
            return None
    memory_path = Path(
        args.memory_path
        or (
            dataset.get("train_memory_path", dataset["memory_path"])
            if args.split != "all"
            else dataset["memory_path"]
        )
    ).resolve()
    if Path(str(payload.get("memory_path", ""))).resolve() != memory_path:
        return None
    if payload.get("subplan_calibration") != (
        str(args.subplan_calibration)
        if args.subplan_calibration is not None
        else None
    ):
        return None
    if payload.get("calibrated_patch_batches") != (
        str(args.calibrated_patch_batches)
        if args.calibrated_patch_batches is not None
        else None
    ):
        return None
    if payload.get("input_provenance") != _pipeline_input_provenance(
        dataset_name=args.dataset_name,
        records_path=records_path,
    ):
        return None
    try:
        if not memory_path.is_file():
            return None
    except OSError:
        return None
    return str(completed)


def _fast_stage_cache_hit(args: argparse.Namespace) -> str | None:
    """Check the reusable Merge cache without loading all patient records."""

    _validate_args(args)
    max_patch_loops = (
        args.max_patch_loops
        if args.max_patch_loops is not None
        else get_settings().max_patch_loops
    )
    target = _target_marker(args, max_patch_loops)
    completion_hit = _pipeline_completion_cache_hit(
        args,
        target=target,
        max_patch_loops=max_patch_loops,
    )
    if completion_hit is not None:
        return completion_hit
    markers = _marker_sequence(max_patch_loops)
    positions = {marker: position for position, marker in enumerate(markers)}
    merge_position = positions.get("merge", -1)
    target_position = positions.get(target, -1)
    automatic_resume = getattr(args, "_orchestration", None) is not None
    if not (
        target == "merge"
        or (automatic_resume and target_position < merge_position)
    ):
        return None
    if args.subplan_calibration is not None or args.calibrated_patch_batches is not None:
        return None
    dataset = DATASET_CONFIG[args.dataset_name]
    records_path = resolve_records_path(dataset["records_path"])
    memory_path = Path(
        args.memory_path
        or (
            dataset.get("train_memory_path", dataset["memory_path"])
            if args.split != "all"
            else dataset["memory_path"]
        )
    ).resolve()
    if not memory_path.is_file():
        return None
    output_dir = args.output_root / _dataset_slug(args.dataset_name) / args.output_version
    if args.split != "all":
        output_dir = output_dir / args.split
    try:
        report = json.loads(
            (output_dir / "stage_reports" / "merge.json").read_text(encoding="utf-8")
        )
        manifest = json.loads(
            (output_dir / "stage_manifests" / "merge.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return None
    patient_indices: list[int] | None = None
    if args.record_indices is not None or args.max_records:
        record_count = _fast_record_count(records_path)
        if record_count is None:
            return None
        split_indices = _split_indices(record_count, args.split)
        if args.record_indices is not None:
            patient_indices = _parse_record_indices(
                args.record_indices,
                record_count=record_count,
            )
            split_set = set(split_indices)
            if any(index not in split_set for index in patient_indices):
                return None
        else:
            patient_indices = split_indices
        if args.max_records:
            patient_indices = patient_indices[: args.max_records]
    selected_count = (
        len(patient_indices)
        if patient_indices is not None
        else manifest.get("selected_patients")
    )
    if not isinstance(selected_count, int):
        return None
    if (
        report.get("stage") != "merge"
        or report.get("dataset_name") != args.dataset_name
        or report.get("output_version") != args.output_version
        or report.get("task_count") != selected_count
        or report.get("successful_tasks") != selected_count
        or report.get("failed_tasks") != 0
        or report.get("interrupted") is not False
        or report.get("unstarted_or_incomplete_tasks") != 0
        or manifest.get("stage") != "merge"
        or manifest.get("dataset_name") != args.dataset_name
        or manifest.get("split") != args.split
        or manifest.get("output_version") != args.output_version
        or manifest.get("selected_patients") != selected_count
        or manifest.get("max_patch_loops") != max_patch_loops
        or Path(str(manifest.get("memory_path", ""))).resolve() != memory_path
        or manifest.get("subplan_calibration") is not None
        or manifest.get("subplan_calibration_sha256") is not None
        or manifest.get("record_indices") != args.record_indices
    ):
        return None
    if patient_indices is not None and patient_indices and (
        manifest.get("first_patient_index") != patient_indices[0]
        or manifest.get("last_patient_index") != patient_indices[-1]
    ):
        return None
    try:
        stage_started = datetime.fromisoformat(str(manifest["started_at"]))
        stage_started_ns = int(stage_started.timestamp() * 1_000_000_000)
        source_provenance = source_tree_provenance(Path.cwd())
    except (KeyError, OSError, TypeError, ValueError):
        return None
    recorded_source = manifest.get("source_provenance")
    if not isinstance(recorded_source, dict):
        return None
    if (
        recorded_source.get("git_head") != source_provenance.get("git_head")
        or recorded_source.get("source_tree_scope")
        != source_provenance.get("source_tree_scope")
    ):
        return None
    recorded_inputs = manifest.get("input_provenance")
    if not isinstance(recorded_inputs, dict):
        return None
    for item in recorded_inputs.values():
        if not isinstance(item, dict):
            return None
        path = Path(str(item.get("path", ""))).resolve()
        try:
            if not path.is_file() or path.stat().st_mtime_ns > stage_started_ns:
                return None
        except OSError:
            return None
    try:
        if (
            not memory_path.is_file()
            or memory_path.stat().st_mtime_ns > stage_started_ns
        ):
            return None
    except OSError:
        return None
    return "merge"


def _run_all_stages(args: argparse.Namespace) -> int:
    _validate_args(args)
    max_patch_loops = (
        args.max_patch_loops
        if args.max_patch_loops is not None
        else get_settings().max_patch_loops
    )
    args.max_patch_loops = max_patch_loops
    args._skip_noop_training_audit_patch_tail = _automatic_training_tail_is_noop(args)
    all_specs = _automatic_stage_specs(max_patch_loops)
    specs = _automatic_stage_specs(
        max_patch_loops,
        skip_noop_training_audit_patch_tail=args._skip_noop_training_audit_patch_tail,
    )
    orchestration = PipelineOrchestrationProgress(
        [marker for marker, _stage, _loop_index in all_specs],
        skipped_markers={
            marker for marker, _stage, _loop_index in all_specs
        }
        - {marker for marker, _stage, _loop_index in specs},
    )
    output_dir = _orchestration_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    _write_orchestration_report(
        args, orchestration, status="running", started=started
    )

    for index, (marker, stage, loop_index) in enumerate(specs):
        stage_args = copy.copy(args)
        stage_args.stage = stage
        stage_args.loop_index = loop_index
        stage_args._orchestration = orchestration
        orchestration.start(marker)
        _write_orchestration_report(
            args, orchestration, status="running", started=started
        )
        stage_started = time.perf_counter()
        result = _run_single_stage(stage_args)
        duration = time.perf_counter() - stage_started
        orchestration.finish(
            marker,
            status="completed" if result == 0 else "failed",
            duration=duration,
        )
        _write_orchestration_report(
            args,
            orchestration,
            status="running" if result == 0 else "failed",
            started=started,
        )
        if result != 0:
            return result
        if index >= len(specs) - 1:
            continue
        next_marker = specs[index + 1][0]
        if not confirm_next_stage(
            f"Pipeline stage {marker} completed with zero failures. "
            f"Continue to {next_marker}?",
            timeout_seconds=args.stage_confirm_timeout_seconds,
            default_yes=next_marker != "summary",
        ):
            _write_orchestration_report(
                args, orchestration, status="paused", started=started
            )
            print(
                f"Pipeline paused after {marker}; all stage checkpoints and task "
                "outputs were retained. Rerun the same command to resume.",
                flush=True,
            )
            return 0

    metrics_report = _write_stage_metrics_summary(args, specs)
    _write_orchestration_report(
        args, orchestration, status="completed", started=started
    )
    Console().print(orchestration.render_table())
    if metrics_report is not None:
        Console().print(_render_stage_metrics_summary(metrics_report))
    return 0


def _automatic_calibration_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    root = _orchestration_output_dir(args) / "supervised_calibration"
    return (
        root / "pre_reconciler_indexed.json",
        root / "post_reconciler_batches.json",
        root / "post_reconciler_report.json",
    )


def _supervised_fit_checkpoint_dir(args: argparse.Namespace) -> Path:
    assert args.supervised_fit_version is not None
    return (
        args.output_root
        / _dataset_slug(args.dataset_name)
        / args.supervised_fit_version
        / "train+val"
        / "stage_checkpoints"
    )


def _validate_supervised_fit_run(
    args: argparse.Namespace,
    *,
    record_count: int,
) -> None:
    checkpoint_dir = _supervised_fit_checkpoint_dir(args)
    run_dir = checkpoint_dir.parent
    merge_manifest_path = run_dir / "stage_manifests" / "merge.json"
    merge_report_path = run_dir / "stage_reports" / "merge.json"
    if not merge_manifest_path.is_file() or not merge_report_path.is_file():
        raise ValueError(
            f"supervised fit run {args.supervised_fit_version!r} has no completed "
            "merge stage; replay train+val with the final evolved memory through "
            "Subplan and Reconciler before starting test"
        )
    try:
        manifest = json.loads(merge_manifest_path.read_text(encoding="utf-8"))
        report = json.loads(merge_report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid supervised fit run metadata: {exc}") from exc

    fit_end = int(record_count * 0.83)
    expected_memory = Path(
        args.memory_path
        or DATASET_CONFIG[args.dataset_name].get(
            "train_memory_path", DATASET_CONFIG[args.dataset_name]["memory_path"]
        )
    ).resolve()
    if not expected_memory.is_file():
        raise ValueError(f"supervised runtime memory does not exist: {expected_memory}")
    expected_inputs = _pipeline_input_provenance(
        dataset_name=args.dataset_name,
        records_path=resolve_records_path(
            DATASET_CONFIG[args.dataset_name]["records_path"]
        ),
    )
    expected_manifest = {
        "stage": "merge",
        "dataset_name": args.dataset_name,
        "split": "train+val",
        "selected_patients": fit_end,
        "first_patient_index": 0,
        "last_patient_index": fit_end - 1,
        "memory_sha256": sha256_file(expected_memory),
        "input_provenance": expected_inputs,
    }
    mismatches = [
        key
        for key, expected in expected_manifest.items()
        if manifest.get(key) != expected
    ]
    if mismatches:
        raise ValueError(
            "supervised fit merge metadata does not match this test run: "
            f"{mismatches}; fit train+val with the same evolved memory and dataset"
        )
    if (
        report.get("stage") != "merge"
        or report.get("dataset_name") != args.dataset_name
        or report.get("failed_tasks") != 0
        or report.get("interrupted") is not False
        or report.get("unstarted_or_incomplete_tasks") != 0
    ):
        raise ValueError(
            "supervised fit merge stage is failed, interrupted, or incomplete"
        )

    missing = [
        index
        for index in range(fit_end)
        if not (checkpoint_dir / f"case_{index:06d}.json").is_file()
    ]
    if missing:
        raise ValueError(
            f"supervised fit run is missing {len(missing)} train+val checkpoint(s): "
            f"{missing[:20]}"
        )

    train_end = int(record_count * 0.66)
    sample_indices = sorted(
        index
        for index in {0, train_end - 1, train_end, fit_end - 1}
        if 0 <= index < fit_end
    )
    for index in sample_indices:
        state = load_checkpoint(checkpoint_dir / f"case_{index:06d}.json")
        if state.workspace.get("record_index") != index:
            raise ValueError(
                f"supervised fit checkpoint {index} has a mismatched record_index"
            )
        if state.workspace.get("dataset_name") != args.dataset_name:
            raise ValueError(
                f"supervised fit checkpoint {index} has a mismatched dataset"
            )
        if not _memory_artifacts_ready(state, expected_path=expected_memory):
            raise ValueError(
                f"supervised fit checkpoint {index} was not retrieved from the "
                "current evolved memory and runtime policy"
            )
        try:
            _validate_merged(state)
        except Exception as exc:
            raise ValueError(
                f"supervised fit checkpoint {index} has invalid Subplan/Reconciler "
                f"outputs: {exc}"
            ) from exc

    print(
        f"Validated supervised fit run {args.supervised_fit_version!r}: "
        f"{fit_end} train+val checkpoints through Reconciler.",
        flush=True,
    )


def _run_local_orchestration_step(
    *,
    args: argparse.Namespace,
    orchestration: PipelineOrchestrationProgress,
    marker: str,
    started: float,
    operation: Callable[[], None],
) -> int:
    orchestration.start(marker)
    _write_orchestration_report(args, orchestration, status="running", started=started)
    step_started = time.perf_counter()
    try:
        operation()
    except Exception as exc:
        orchestration.finish(
            marker,
            status="failed",
            duration=time.perf_counter() - step_started,
        )
        _write_orchestration_report(
            args, orchestration, status="failed", started=started
        )
        print(f"{marker} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    orchestration.finish(
        marker,
        status="completed",
        duration=time.perf_counter() - step_started,
    )
    _write_orchestration_report(args, orchestration, status="running", started=started)
    return 0


def _run_pipeline_orchestration_step(
    *,
    args: argparse.Namespace,
    orchestration: PipelineOrchestrationProgress,
    display_marker: str,
    stage: str,
    loop_index: int | None,
    started: float,
) -> int:
    stage_args = copy.copy(args)
    stage_args.auto_supervised_calibration = False
    stage_args.supervised_fit_version = None
    stage_args.rebuild_supervised_calibration = False
    stage_args.stage = stage
    stage_args.loop_index = loop_index
    stage_args._orchestration = orchestration
    orchestration.start(display_marker)
    _write_orchestration_report(args, orchestration, status="running", started=started)
    stage_started = time.perf_counter()
    result = _run_single_stage(stage_args)
    orchestration.finish(
        display_marker,
        status="completed" if result == 0 else "failed",
        duration=time.perf_counter() - stage_started,
    )
    _write_orchestration_report(
        args,
        orchestration,
        status="running" if result == 0 else "failed",
        started=started,
    )
    return result


def _run_supervised_test_pipeline(args: argparse.Namespace) -> int:
    _validate_args(args)
    args.max_patch_loops = (
        args.max_patch_loops
        if args.max_patch_loops is not None
        else get_settings().max_patch_loops
    )
    tail_specs = [
        item
        for item in _automatic_stage_specs(args.max_patch_loops)
        if item[0] not in {"planner", "memory", "subplan", "merge"}
    ]
    markers = [
        "supervised_fit_preflight",
        "planner",
        "memory",
        "subplan_baseline",
        "supervised_pre_reconciler",
        "subplan_calibrated",
        "merge",
        "supervised_post_reconciler",
        *[marker for marker, _stage, _loop in tail_specs],
    ]
    orchestration = PipelineOrchestrationProgress(markers)
    output_dir = _orchestration_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    _write_orchestration_report(args, orchestration, status="running", started=started)

    dataset = DATASET_CONFIG[args.dataset_name]
    records = load_records(resolve_records_path(dataset["records_path"]))
    if _run_local_orchestration_step(
        args=args,
        orchestration=orchestration,
        marker="supervised_fit_preflight",
        started=started,
        operation=lambda: _validate_supervised_fit_run(
            args, record_count=len(records)
        ),
    ):
        return 1

    for display_marker, stage in (
        ("planner", "planner"),
        ("memory", "memory"),
        ("subplan_baseline", "subplan"),
    ):
        if _run_pipeline_orchestration_step(
            args=args,
            orchestration=orchestration,
            display_marker=display_marker,
            stage=stage,
            loop_index=None,
            started=started,
        ):
            return 1

    medication_indices, ddi_adjacency = load_medication_evaluation_resources(
        resolve_records_path(dataset["vocabulary_path"]),
        resolve_records_path(dataset["ddi_path"]),
    )
    medication_indices = {
        " ".join(str(name).casefold().split()): int(index)
        for name, index in medication_indices.items()
    }
    pre_path, post_path, post_report_path = _automatic_calibration_paths(args)
    fit_checkpoints = _supervised_fit_checkpoint_dir(args)
    evaluation_checkpoints = output_dir / "stage_checkpoints"

    def build_pre() -> None:
        if pre_path.is_file() and not args.rebuild_supervised_calibration:
            IndexedMedicationCalibration.from_path(
                pre_path,
                dataset_name=args.dataset_name,
                split="test",
            )
            print(f"Resumed supervised pre-Reconciler artifact: {pre_path}", flush=True)
            return
        build_pre_reconciler_calibration(
            dataset_name=args.dataset_name,
            fit_checkpoint_dir=fit_checkpoints,
            evaluation_checkpoint_dir=evaluation_checkpoints,
            record_count=len(records),
            medication_indices=medication_indices,
            ddi_adjacency=ddi_adjacency,
            output_path=pre_path,
        )
        print(f"Built supervised pre-Reconciler artifact: {pre_path}", flush=True)

    if _run_local_orchestration_step(
        args=args,
        orchestration=orchestration,
        marker="supervised_pre_reconciler",
        started=started,
        operation=build_pre,
    ):
        return 1

    calibrated_args = copy.copy(args)
    calibrated_args.subplan_calibration = pre_path
    if _run_pipeline_orchestration_step(
        args=calibrated_args,
        orchestration=orchestration,
        display_marker="subplan_calibrated",
        stage="subplan",
        loop_index=None,
        started=started,
    ):
        return 1
    if _run_pipeline_orchestration_step(
        args=calibrated_args,
        orchestration=orchestration,
        display_marker="merge",
        stage="merge",
        loop_index=None,
        started=started,
    ):
        return 1

    def build_post() -> None:
        if (
            post_path.is_file()
            and post_report_path.is_file()
            and not args.rebuild_supervised_calibration
        ):
            _load_calibrated_patch_batches(
                post_path,
                dataset_name=args.dataset_name,
                split="test",
                record_count=len(records),
                allowed_indices=set(_split_indices(len(records), "test")),
            )
            print(f"Resumed supervised post-Reconciler batches: {post_path}", flush=True)
            return
        build_post_reconciler_batches(
            dataset_name=args.dataset_name,
            fit_checkpoint_dir=fit_checkpoints,
            evaluation_checkpoint_dir=evaluation_checkpoints,
            record_count=len(records),
            medication_indices=medication_indices,
            ddi_adjacency=ddi_adjacency,
            output_path=post_path,
            report_path=post_report_path,
        )
        print(f"Built supervised post-Reconciler batches: {post_path}", flush=True)

    if _run_local_orchestration_step(
        args=args,
        orchestration=orchestration,
        marker="supervised_post_reconciler",
        started=started,
        operation=build_post,
    ):
        return 1

    final_args = copy.copy(calibrated_args)
    final_args.calibrated_patch_batches = post_path
    for marker, stage, loop_index in tail_specs:
        if _run_pipeline_orchestration_step(
            args=final_args,
            orchestration=orchestration,
            display_marker=marker,
            stage=stage,
            loop_index=loop_index,
            started=started,
        ):
            return 1
        marker_position = markers.index(marker)
        next_marker = (
            markers[marker_position + 1]
            if marker_position + 1 < len(markers)
            else None
        )
        if next_marker is not None and not confirm_next_stage(
            f"Pipeline stage {marker} completed with zero failures. "
            f"Continue to {next_marker}?",
            timeout_seconds=args.stage_confirm_timeout_seconds,
            default_yes=next_marker != "summary",
        ):
            _write_orchestration_report(
                args, orchestration, status="paused", started=started
            )
            print(
                f"Pipeline paused after {marker}; all artifacts were retained. "
                "Rerun the same command to resume.",
                flush=True,
            )
            return 0

    metric_specs = [("subplan", "subplan", None), *tail_specs]
    metrics_report = _write_stage_metrics_summary(args, metric_specs)
    _write_orchestration_report(args, orchestration, status="completed", started=started)
    Console().print(orchestration.render_table())
    if metrics_report is not None:
        Console().print(_render_stage_metrics_summary(metrics_report))
    return 0


def main(
    argv: list[str] | None = None,
    *,
    fixed_stage: str | None = None,
) -> int:
    args = parse_args(argv, fixed_stage=fixed_stage)
    if args.auto_supervised_calibration:
        return _run_supervised_test_pipeline(args)
    if args.stage is None:
        return _run_all_stages(args)
    _validate_args(args)
    return _run_single_stage(args)
