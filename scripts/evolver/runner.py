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
from threading import Lock
from typing import Any, Callable

from pydantic import BaseModel
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from clinical_agent.config.settings import get_settings
from clinical_agent.data.loaders import resolve_records_path
from clinical_agent.evolver.batch import BatchEvolver, EvolutionStageResult
from clinical_agent.evolver.case_card_writer import validate_case_card_consistency
from clinical_agent.evolver.evolution_groups import build_evolution_groups
from clinical_agent.evolver.failure_attributor import (
    normalize_failure_card_anchors,
    validate_attributed_cards,
)
from clinical_agent.evolver.memory_finalizer import (
    MEMORY_FINALIZATION_POLICY_VERSION,
    finalize_memory,
)
from clinical_agent.evolver.memory_materializer import apply_mutations
from clinical_agent.evolver.proposal_generator import unresolved_generation_warnings
from clinical_agent.evolver.provenance import (
    artifact_provenance,
    sha256_file,
    source_tree_provenance,
    validate_memory_provenance,
    validate_training_memory_manifest,
    write_memory_provenance,
)
from clinical_agent.evolver.settings import EvolverSettings, get_evolver_settings
from clinical_agent.llm.client import (
    LLMClient,
    clear_llm_cancellation,
    get_llm_request_stats,
    request_llm_cancellation,
)
from clinical_agent.llm.proxy_pool import (
    get_managed_proxy_pool_status,
    prepare_managed_llm_proxy,
)
from clinical_agent.modules.patient_state_constructor import (
    PATIENT_CONTEXT_POLICY_VERSION,
    patient_state_source_signature,
)
from clinical_agent.modules.medication_prior import medication_prior_provenance_path
from clinical_agent.schemas.evolve import (
    CaseCard,
    EvolverBatchResult,
    FailureCard,
    MemoryCommitRecord,
    MemoryMutation,
    MemoryUpdateProposal,
    ModuleObservationCard,
    ProposalValidationResult,
)
from clinical_agent.workflow.default import memory_retrieval_signature_is_compatible
from clinical_agent.workflow.stage_control import confirm_next_stage
from clinical_agent.workflow.state import WorkflowState


ATTRIBUTION_CONTRACT_VERSION = 3
CASE_CARD_CACHE_CONTRACT_VERSION = 2
ATTRIBUTION_VALIDATION_CACHE_CONTRACT_VERSION = 2
ATTRIBUTION_CORPUS_CONTRACT_VERSION = 1
PHASE2_COMPLETION_LEDGER_VERSION = 1
EVOLUTION_CONTRACT_VERSION = 12
EVOLUTION_STAGE_CONTRACT_VERSIONS = {
    "experiential": 5,
    "strategic": 5,
    "general": 5,
}
EVOLUTION_SUBSTAGES = ("experiential", "strategic", "general")
_PHASE2_SCAN_MAX_WORKERS = 8


DATASET_CONFIG: dict[str, dict[str, Path]] = {
    "MIMIC-III": {
        "records_path": Path("data/mimic-iii/agent_input/records_final_final.jsonl"),
        "vocabulary_path": Path("data/mimic-iii/agent_input/voc_final.pkl"),
        "ddi_path": Path("data/mimic-iii/agent_input/ddi_A_final.pkl"),
        "memory_path": Path(
            "outputs/evolver/bootstrap_mimic_iii_train/bootstrap_memory.json"
        ),
    },
    "MIMIC-IV": {
        "records_path": Path("data/mimic-iv/agent_input/records_final_final.jsonl"),
        "vocabulary_path": Path("data/mimic-iv/agent_input/voc_final.pkl"),
        "ddi_path": Path("data/mimic-iv/agent_input/ddi_A_final.pkl"),
        "memory_path": Path(
            "outputs/evolver/bootstrap_mimic_iv/bootstrap_memory.json"
        ),
    },
}
STAGES = ("attribution", "evolution")
_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass
class RunContext:
    args: argparse.Namespace
    records_count: int
    pipeline_dir: Path
    case_dir: Path
    memory_path: Path
    output_dir: Path
    attribution_dir: Path
    evolution_dir: Path
    evolver_settings: EvolverSettings
    input_provenance: dict[str, dict[str, str]]
    source_provenance: dict[str, Any]
    source_memory_sha256: str
    case_card_sha256_by_index: dict[int, str] = field(default_factory=dict)


class EvolutionPaused(RuntimeError):
    def __init__(self, completed_stage: str, results: list[dict[str, Any]]) -> None:
        super().__init__(f"Evolution paused after {completed_stage}.")
        self.completed_stage = completed_stage
        self.results = results


class Phase2Interrupted(RuntimeError):
    def __init__(self, results: list[dict[str, Any]], total_tasks: int) -> None:
        super().__init__("Phase 2 interrupted by user.")
        self.results = results
        self.total_tasks = total_tasks


@dataclass
class EvolutionPhaseProgress:
    label: str
    unit: str
    total: int = 0
    done: int = 0
    success: int = 0
    failed: int = 0
    cached: int = 0
    duration_total: float = 0.0
    status: str = "waiting"
    recent_durations: deque[float] = field(
        default_factory=lambda: deque(maxlen=100)
    )


_EVOLUTION_PHASE_DISPLAY = {
    "experiential": ("Experiential", "group batches"),
    "experiential_scope_revision": ("  Scope revision", "batches"),
    "experiential_evaluation_revision": ("  Evaluation revision", "batches"),
    "strategic": ("Strategic", "anchors"),
    "general_heuristic": ("General heuristic", "modules"),
}
_EVOLUTION_STAGE_PHASE = {
    "experiential": "experiential",
    "strategic": "strategic",
    "general": "general_heuristic",
}


class RecordingLLMClient(LLMClient):
    """Persist readable Phase-2 prompts, parsed outputs, and call timing."""

    def __init__(
        self,
        record_dir: Path,
        *,
        usage_path: Path | None = None,
        stage: str | None = None,
    ) -> None:
        super().__init__()
        self.record_dir = record_dir
        self.usage_path = usage_path
        self.stage = stage
        self._record_lock = Lock()
        self._next_call_index = self._initial_call_index()

    def _initial_call_index(self) -> int:
        existing = [
            int(path.name.split("_", 1)[0])
            for path in self.record_dir.glob("*_input.json")
            if path.name.split("_", 1)[0].isdigit()
        ]
        return max(existing, default=0) + 1

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[BaseModel],
    ) -> BaseModel:
        with self._record_lock:
            call_index = self._next_call_index
            self._next_call_index += 1
        stem = f"{call_index:03d}_phase2_{output_schema.__name__}"
        started = time.perf_counter()
        _write_json(
            self.record_dir / f"{stem}_input.json",
            {
                "call_index": call_index,
                "phase": "phase2",
                "schema": output_schema.__name__,
                "system_prompt": system_prompt,
                "user_prompt": _readable_json(user_prompt),
            },
        )
        try:
            output = super().generate_structured(
                system_prompt, user_prompt, output_schema
            )
        except Exception as exc:
            usage = self.get_last_token_usage()
            _write_json(
                self.record_dir / f"{stem}_output.json",
                {
                    "call_index": call_index,
                    "schema": output_schema.__name__,
                    "status": "failed",
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                    "token_usage": usage,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            self._append_usage(call_index, output_schema.__name__, "failed", usage)
            raise
        usage = self.get_last_token_usage()
        _write_json(
            self.record_dir / f"{stem}_output.json",
            {
                "call_index": call_index,
                "schema": output_schema.__name__,
                "status": "completed",
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "token_usage": usage,
                "output": output.model_dump(mode="json"),
            },
        )
        self._append_usage(call_index, output_schema.__name__, "completed", usage)
        return output

    def _append_usage(
        self,
        call_index: int,
        schema_name: str,
        status: str,
        usage: dict[str, Any],
    ) -> None:
        if self.usage_path is None:
            return
        payload = {
            "recorded_at": datetime.now(UTC).isoformat(),
            "stage": self.stage,
            "call_index": call_index,
            "schema": schema_name,
            "status": status,
            "token_usage": usage,
        }
        with self._record_lock:
            self.usage_path.parent.mkdir(parents=True, exist_ok=True)
            with self.usage_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _readable_json(value: str) -> Any:
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return value


class _LiveRenderable:
    def __init__(self, progress: "Progress") -> None:
        self.progress = progress

    def __rich_console__(self, console: Any, options: Any):
        yield self.progress.render()


class Progress:
    def __init__(self, context: RunContext, total: int) -> None:
        self.context = context
        self.total = 0 if context.args.stage == "evolution" else total
        self.done = 0
        self.current_phase = (
            "prepare_full_corpus"
            if context.args.stage == "evolution"
            else context.args.stage
        )
        self.current_phase_total = 0
        self.current_phase_done = 0
        self.evolution_phases = {
            phase: EvolutionPhaseProgress(label=label, unit=unit)
            for phase, (label, unit) in _EVOLUTION_PHASE_DISPLAY.items()
        }
        self.success = 0
        self.failed = 0
        self.started = time.perf_counter()
        self.duration_total = 0.0
        self.recent: deque[tuple[str, str, float]] = deque(maxlen=5)
        self.failure_reasons: Counter[str] = Counter()
        self.last_result: dict[str, Any] | None = None
        self.llm_baseline = get_llm_request_stats()
        self.live = None
        if not context.args.plain:
            self.live = Live(_LiveRenderable(self), refresh_per_second=4, transient=False)
            self.live.start()

    @staticmethod
    def seconds(value: float | None) -> str:
        if value is None:
            return "-"
        return f"{value:.1f}s" if value < 60 else f"{value / 60:.1f}m"

    def llm_counts(self) -> tuple[int, int]:
        total, failed = get_llm_request_stats()
        base_total, base_failed = self.llm_baseline
        return total - base_total, failed - base_failed

    def eta(self) -> float | None:
        if self.context.args.stage == "evolution":
            phase = self.evolution_phases.get(self.current_phase)
            if phase is None or not phase.done or not phase.recent_durations:
                return None
            average = sum(phase.recent_durations) / len(phase.recent_durations)
            workers = min(self.context.args.workers, max(1, phase.total))
            return max(0, phase.total - phase.done) * average / workers
        if not self.done:
            return None
        workers = (
            min(self.context.args.workers, self.total)
            if self.context.args.stage == "attribution"
            else 1
        )
        return (
            max(0, self.total - self.done)
            * (self.duration_total / self.done)
            / max(1, workers)
        )

    def _refresh(self) -> None:
        if self.live is not None:
            self.live.update(_LiveRenderable(self), refresh=True)

    def update_internal(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "phase":
            self.current_phase = str(event.get("phase") or "evolution")
            self.current_phase_total = 0
            self.current_phase_done = 0
            self._refresh()
            return
        if kind == "batch_plan":
            self.current_phase = str(event.get("phase") or "evolution")
            planned = max(0, int(event.get("total") or 0))
            cached = min(planned, max(0, int(event.get("cached") or 0)))
            self.current_phase_total = planned
            self.current_phase_done = cached
            phase = self.evolution_phases.get(self.current_phase)
            if phase is not None:
                phase.total += planned
                phase.done += cached
                phase.success += cached
                phase.cached += cached
                phase.status = (
                    "skipped" if not planned
                    else "completed" if phase.done == phase.total
                    else "running"
                )
            self.total += planned
            self.done += cached
            self.success += cached
            self._refresh()
            return
        if kind == "batch_result":
            self.current_phase = str(event.get("phase") or self.current_phase)
            self.current_phase_done += 1
            phase = self.evolution_phases.get(self.current_phase)
            if phase is not None:
                phase.done += 1
                status = str(event.get("status") or "failed")
                if status == "completed":
                    phase.success += 1
                else:
                    phase.failed += 1
                duration = float(event.get("elapsed_seconds") or 0.0)
                phase.duration_total += duration
                phase.recent_durations.append(duration)
                phase.status = (
                    "completed" if phase.done >= phase.total else "running"
                )
            self.update(event)

    def _evolution_progress_table(self) -> Table:
        table = Table(title="Evolution Stages", expand=True)
        table.add_column("Stage")
        table.add_column("Unit")
        table.add_column("Progress", justify="right")
        table.add_column("Success", justify="right")
        table.add_column("Failed", justify="right")
        table.add_column("Cached", justify="right")
        table.add_column("Average", justify="right")
        for phase_name, phase in self.evolution_phases.items():
            if "revision" in phase_name and phase.status == "waiting":
                continue
            progress = (
                f"{phase.done:,} / {phase.total:,}"
                if phase.total
                else phase.status
            )
            executed = max(0, phase.done - phase.cached)
            average = (
                phase.duration_total / executed if executed else None
            )
            table.add_row(
                phase.label,
                phase.unit,
                progress,
                f"{phase.success:,}",
                f"{phase.failed:,}",
                f"{phase.cached:,}",
                self.seconds(average),
            )
        return table

    def render(self) -> Group:
        pending = max(0, self.total - self.done)
        percent = self.done / self.total if self.total else 1.0
        llm_total, llm_failed = self.llm_counts()
        exception_rate = llm_failed / llm_total if llm_total else 0.0
        measured_done = self.done
        if self.context.args.stage == "evolution":
            measured_done -= sum(
                phase.cached for phase in self.evolution_phases.values()
            )
        average = (
            self.duration_total / measured_done if measured_done else None
        )
        estimate_average = average
        if self.context.args.stage == "evolution":
            phase = self.evolution_phases.get(self.current_phase)
            if phase is not None and phase.recent_durations:
                estimate_average = (
                    sum(phase.recent_durations) / len(phase.recent_durations)
                )

        summary = Table.grid(expand=True)
        summary.add_column(justify="left")
        summary.add_column(justify="right")
        progress_value = (
            f"preparing | elapsed {self.seconds(time.perf_counter() - self.started)}"
            if self.context.args.stage == "evolution" and not self.total
            else (
                f"{self.done:,} / {self.total:,} ({percent:.1%}) | "
                f"elapsed {self.seconds(time.perf_counter() - self.started)}"
            )
        )
        summary.add_row("Progress", progress_value)
        if self.context.args.stage == "evolution":
            summary.add_row("Current Step", self.current_phase)
        summary.add_row(
            "Tasks",
            f"success {self.success:,} | failed {self.failed:,} | pending {pending:,}",
        )
        summary.add_row(
            "LLM Requests",
            f"exceptions {llm_failed:,} / {llm_total:,} ({exception_rate:.1%})",
        )
        proxy_status = get_managed_proxy_pool_status()
        if proxy_status is not None:
            summary.add_row(
                "LLM Proxy Pool",
                f"healthy {proxy_status.available_nodes:,} / "
                f"{proxy_status.total_nodes:,} | "
                f"excluded {proxy_status.excluded_nodes:,}",
            )
        summary.add_row(
            "Estimate",
            f"workers {self.context.args.workers} | recent avg {self.seconds(estimate_average)} | "
            f"current-stage ETA {self.seconds(self.eta())}",
        )
        summary.add_row(
            "Run",
            f"stage {self.context.args.stage} | dataset {self.context.args.dataset_name} | "
            f"pipeline {self.context.args.pipeline_version} | "
            f"phase2 {self.context.args.output_version}",
        )
        if self.context.args.stage == "evolution":
            matched = sum(
                phase.cached for phase in self.evolution_phases.values()
            )
            summary.add_row(
                "Resume",
                f"matched current plan {matched:,}",
            )

        performance = Table(title="Processing Time", expand=True)
        performance.add_column("Average", justify="right")
        performance.add_column("Latest 5 completed tasks")
        latest = " | ".join(
            f"{task} {status} {self.seconds(duration)}"
            for task, status, duration in self.recent
        ) or "-"
        performance.add_row(self.seconds(average), latest)

        latest_text = "Waiting for the first completed task."
        if self.last_result is not None:
            latest_text = (
                f"task={self.last_result.get('task', '-')} "
                f"status={self.last_result.get('status')} "
                f"duration={self.seconds(self.last_result.get('elapsed_seconds'))}"
            )
            if self.last_result.get("status") == "failed":
                latest_text += (
                    f"\n{self.last_result.get('error_type') or 'Phase2Error'}: "
                    f"{str(self.last_result.get('error') or 'unknown').replace(chr(10), ' ')[:300]}"
                )

        failures = Text("No failures in this stage run.")
        if self.failure_reasons:
            failures = Text(
                "\n".join(
                    f"{count}  {reason}"
                    for reason, count in self.failure_reasons.most_common(5)
                )
            )
        sections = [Panel(summary, title="Phase 2 Evolver", border_style="cyan")]
        if self.context.args.stage == "evolution":
            sections.append(self._evolution_progress_table())
        sections.extend(
            [
                Panel(performance, border_style="green"),
                Panel(latest_text, title="Latest Result", border_style="yellow"),
                Panel(failures, title="Failure Reasons", border_style="red"),
            ]
        )
        return Group(*sections)

    def update(self, result: dict[str, Any]) -> None:
        stage_phase = _EVOLUTION_STAGE_PHASE.get(str(result.get("task")))
        if self.context.args.stage == "evolution" and stage_phase is not None:
            self.current_phase = stage_phase
            self.last_result = result
            phase = self.evolution_phases[stage_phase]
            status = str(result["status"])
            if status == "completed":
                phase.status = "completed" if phase.total else "skipped"
            else:
                phase.status = "failed"
                if phase.failed == 0:
                    phase.total += 1
                    phase.done += 1
                    phase.failed += 1
                    self.total += 1
                    self.done += 1
                    self.failed += 1
                reason = (
                    f"{result.get('error_type') or 'Phase2Error'}: "
                    f"{str(result.get('error') or 'unknown').replace(chr(10), ' ')[:240]}"
                )
                self.failure_reasons[reason] += 1
            if self.context.args.plain:
                print(
                    f"[evolution] stage {result['task']} {phase.status} | "
                    f"batches {phase.done}/{phase.total} | failed {phase.failed}",
                    flush=True,
                )
            else:
                self._refresh()
            return
        if (
            self.context.args.stage == "evolution"
            and result.get("task") == "full_training_corpus"
        ):
            self.last_result = result
            status = str(result["status"])
            self.current_phase = "completed" if status == "completed" else "failed"
            for phase in self.evolution_phases.values():
                if phase.status == "waiting":
                    phase.status = "skipped"
                elif phase.status == "running" and phase.done >= phase.total:
                    phase.status = "completed"
            if not self.total:
                self.total = 1
                self.done = 1
                if status == "completed":
                    self.success = 1
                else:
                    self.failed = 1
            elif status != "completed":
                self.total += 1
                self.done += 1
                self.failed += 1
            self._refresh()
            return
        self.done += 1
        self.last_result = result
        status = str(result["status"])
        if status == "completed":
            self.success += 1
        else:
            self.failed += 1
            reason = (
                f"{result.get('error_type') or 'Phase2Error'}: "
                f"{str(result.get('error') or 'unknown').replace(chr(10), ' ')[:240]}"
            )
            self.failure_reasons[reason] += 1
        duration = float(result.get("elapsed_seconds", 0.0))
        self.duration_total += duration
        self.recent.append((str(result.get("task", "-")), status, duration))
        if self.context.args.plain:
            print(
                f"[{self.context.args.stage}] {self.done}/{self.total} | "
                f"success {self.success} | failed {self.failed} | "
                f"avg {self.seconds(self.duration_total / self.done)} | "
                f"eta {self.seconds(self.eta())}",
                flush=True,
            )
        else:
            self._refresh()

    def close(self) -> None:
        if self.live is not None:
            self.live.update(_LiveRenderable(self), refresh=True)
            self.live.stop()
            print()


def build_parser(*, fixed_stage: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one resumable Phase-2 evolution stage."
    )
    if fixed_stage is None:
        parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument(
        "--dataset",
        "--dataset-name",
        dest="dataset_name",
        choices=tuple(DATASET_CONFIG),
        required=True,
    )
    parser.add_argument("--pipeline-version", required=True)
    parser.add_argument("--output-version", required=True)
    parser.add_argument(
        "--split",
        choices=("train",),
        default="train",
        help=(
            "Labeled Phase-2 learning corpus. The public protocol permits only "
            "the first 66%% training partition."
        ),
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-records", type=int, default=None)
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
        "--allow-full-bootstrap-memory",
        action="store_true",
        help=(
            "Explicitly allow a bootstrap memory aggregated from all dataset "
            "labels. This is an upper-bound experiment and exposes validation/test "
            "label statistics; the default accepts only train-only bootstrap memory."
        ),
    )
    parser.add_argument(
        "--pipeline-output-root",
        type=Path,
        default=Path("outputs/pipeline"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/evolver/phase2"),
    )
    parser.add_argument("--mock", action="store_true")
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use streaming transport for LLM responses; useful behind short proxy read timeouts.",
    )
    parser.add_argument("--plain", action="store_true")
    parser.add_argument(
        "--verify-artifacts",
        action="store_true",
        help=(
            "Re-parse all CaseCard/attribution artifacts before resuming. Normal "
            "resume trusts the durable Phase-2 completion ledger and only runs "
            "missing work."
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
    for value, name in (
        (args.pipeline_version, "--pipeline-version"),
        (args.output_version, "--output-version"),
    ):
        if not _VERSION_PATTERN.fullmatch(value):
            raise SystemExit(f"Invalid {name}")
    return args


def _slug(dataset_name: str) -> str:
    return dataset_name.casefold().replace("-", "_")


def _allowed_source_memory_kinds(args: argparse.Namespace) -> set[str]:
    kinds = {
        "bootstrap_train",
        "final_training",
        "final_training_metrics",
    }
    if args.allow_full_bootstrap_memory:
        kinds.add("bootstrap")
    return kinds


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_compact_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


def _phase2_output_dir(args: argparse.Namespace) -> Path:
    return args.output_root / _slug(args.dataset_name) / args.output_version


def _phase2_completion_path(args: argparse.Namespace) -> Path:
    return _phase2_output_dir(args) / "phase2_completion" / f"{args.stage}.json"


def _phase2_fast_identity(args: argparse.Namespace) -> dict[str, Any]:
    dataset = DATASET_CONFIG[args.dataset_name]
    memory_path = Path(args.memory_path or dataset["memory_path"]).resolve()
    return {
        "contract_version": PHASE2_COMPLETION_LEDGER_VERSION,
        "dataset_name": args.dataset_name,
        "split": args.split,
        "stage": args.stage,
        "pipeline_version": args.pipeline_version,
        "output_version": args.output_version,
        "max_records": args.max_records,
        "memory_path": str(memory_path),
        "memory_sha256": sha256_file(memory_path) if memory_path.is_file() else None,
        "input_provenance": _phase2_input_provenance(args.dataset_name),
        "mock": args.mock,
        "stream": args.stream,
        "allow_full_bootstrap_memory": args.allow_full_bootstrap_memory,
    }


def _fast_phase2_completion_hit(args: argparse.Namespace) -> bool:
    """Return a ledger hit without configuring or scanning a large corpus."""

    if args.verify_artifacts:
        return False
    try:
        payload = json.loads(_phase2_completion_path(args).read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict) or payload.get("identity") != _phase2_fast_identity(
        args
    ):
        return False
    artifact = Path(str(payload.get("completion_artifact") or ""))
    return artifact.is_file()


def _write_phase2_completion(context: RunContext) -> None:
    """Commit a fully finished Phase-2 stage as one atomic ledger entry."""

    artifact = (
        _attribution_validation_cache_path(context)
        if context.args.stage == "attribution"
        else context.evolution_dir / "completed.json"
    )
    if not artifact.is_file():
        return
    _write_json(
        _phase2_completion_path(context.args),
        {
            "identity": _phase2_fast_identity(context.args),
            "completed_at": datetime.now(UTC).isoformat(),
            "completion_artifact": str(artifact),
        },
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _record_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as file:
        return sum(1 for line in file if line.strip())


def _learning_record_count(record_count: int, split: str) -> int:
    if split == "train":
        return int(record_count * 0.66)
    if split == "train+val":
        return int(record_count * 0.83)
    raise ValueError(f"Unsupported Phase-2 learning split: {split}")


def _pipeline_split_dir(root: Path, split: str) -> Path:
    split_dir = root / split
    return split_dir if (split_dir / "cases").exists() else root


def _validate_pipeline_case_provenance(
    *,
    pipeline_dir: Path,
    dataset_name: str,
    split: str,
    pipeline_version: str,
    memory_path: Path,
    memory_sha256: str,
    input_provenance: dict[str, dict[str, str]],
    source_provenance: dict[str, Any],
) -> None:
    manifest_path = pipeline_dir / "stage_manifests" / "case_card.json"
    if not manifest_path.is_file():
        raise ValueError(
            f"pipeline case-card provenance manifest does not exist: {manifest_path}"
        )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("stage") != "case_card":
        raise ValueError("pipeline provenance is not a case_card stage manifest")
    for key, expected in {
        "dataset_name": dataset_name,
        "split": split,
        "output_version": pipeline_version,
        "memory_sha256": memory_sha256,
    }.items():
        if payload.get(key) != expected:
            raise ValueError(
                f"pipeline case-card provenance mismatch for {key}: "
                f"{payload.get(key)!r} != {expected!r}"
            )
    # Source-tree provenance is useful audit metadata, but it is not a data
    # dependency.  Requiring an identical checkout made harmless runner/UI
    # edits invalidate every CaseCard and forced a corpus-wide Phase-2 scan.
    # Patient-context policy and declared input provenance remain strict below.
    if payload.get("input_provenance") != input_provenance:
        raise ValueError(
            "pipeline CaseCards use different dataset input files; rerun the "
            "pipeline before Phase 2"
        )


def _configure(args: argparse.Namespace) -> RunContext:
    dataset = DATASET_CONFIG[args.dataset_name]
    records_path = resolve_records_path(dataset["records_path"])
    total_record_count = _record_count(records_path)
    records_count = _learning_record_count(total_record_count, args.split)
    if args.max_records is not None:
        records_count = min(records_count, args.max_records)
    pipeline_root = (
        args.pipeline_output_root / _slug(args.dataset_name) / args.pipeline_version
    )
    pipeline_dir = _pipeline_split_dir(pipeline_root, args.split)
    case_dir = pipeline_dir / "cases"
    memory_path = Path(args.memory_path or dataset["memory_path"])
    if not memory_path.is_file():
        raise SystemExit(f"Memory file does not exist: {memory_path}")
    input_provenance = _phase2_input_provenance(args.dataset_name)
    source_provenance = source_tree_provenance(Path.cwd())
    memory_sha256 = sha256_file(memory_path)
    output_dir = args.output_root / _slug(args.dataset_name) / args.output_version
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        validate_training_memory_manifest(
            memory_path,
            dataset_name=args.dataset_name,
            total_record_count=total_record_count,
            records_path=records_path,
            require_manifest=args.memory_path is None,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Invalid source memory provenance: {exc}") from exc
    if not args.mock:
        try:
            validate_memory_provenance(
                memory_path,
                dataset_name=args.dataset_name,
                allowed_kinds=_allowed_source_memory_kinds(args),
                repo_root=Path.cwd(),
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise SystemExit(f"Invalid runtime memory provenance: {exc}") from exc
        try:
            _validate_pipeline_case_provenance(
                pipeline_dir=pipeline_dir,
                dataset_name=args.dataset_name,
                split=args.split,
                pipeline_version=args.pipeline_version,
                memory_path=memory_path,
                memory_sha256=memory_sha256,
                input_provenance=input_provenance,
                source_provenance=source_provenance,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise SystemExit(f"Invalid pipeline case provenance: {exc}") from exc

    os.environ["USE_MOCK_LLM"] = "true" if args.mock else "false"
    os.environ["USE_MOCK_TOOLS"] = "true" if args.mock else "false"
    os.environ["OPENAI_STREAM"] = "true" if args.stream else "false"
    os.environ["OPENAI_TIMEOUT_SECONDS"] = str(args.timeout_seconds)
    os.environ["OPENAI_MAX_RETRIES"] = str(args.llm_retries)
    os.environ["LLM_ERROR_DIR"] = str(output_dir / "llm_errors")
    get_settings.cache_clear()
    get_evolver_settings.cache_clear()
    runtime = get_settings()
    runtime.openai_stream = args.stream
    runtime.openai_timeout_seconds = args.timeout_seconds
    runtime.openai_max_retries = args.llm_retries
    if not args.mock and not runtime.openai_api_key:
        raise SystemExit("OPENAI_API_KEY is empty; configure .env first")
    if not args.mock:
        try:
            prepare_managed_llm_proxy(runtime)
        except Exception as exc:
            raise SystemExit(f"Managed LLM proxy preparation failed: {exc}") from exc

    evolver_settings = get_evolver_settings().model_copy(
        update={"batch_max_workers": args.workers}
    )
    return RunContext(
        args=args,
        records_count=records_count,
        pipeline_dir=pipeline_dir,
        case_dir=case_dir,
        memory_path=memory_path,
        output_dir=output_dir,
        attribution_dir=output_dir / "attribution",
        evolution_dir=output_dir / "evolution",
        evolver_settings=evolver_settings,
        input_provenance=input_provenance,
        source_provenance=source_provenance,
        source_memory_sha256=memory_sha256,
    )


def _phase2_input_provenance(
    dataset_name: str,
) -> dict[str, dict[str, str]]:
    dataset = DATASET_CONFIG[dataset_name]
    artifacts = {
        "records": resolve_records_path(dataset["records_path"]),
        "medication_vocabulary": resolve_records_path(dataset["vocabulary_path"]),
        "ddi_matrix": resolve_records_path(dataset["ddi_path"]),
    }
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
    prior_manifest = medication_prior_provenance_path(logits_path)
    if prior_manifest.is_file():
        artifacts["medication_prior_provenance"] = prior_manifest
    return artifact_provenance(artifacts)


def _case_path(context: RunContext, index: int) -> Path:
    return context.case_dir / f"case_{index:06d}.json"


def _case_card_cache_path(context: RunContext) -> Path:
    return context.output_dir / "case_card_cache.json"


def _case_card_cache_manifest_path(context: RunContext) -> Path:
    return context.output_dir / "case_card_cache_manifest.json"


def _file_stat_payload(path: Path) -> dict[str, int] | None:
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


def _case_card_cache_identity(context: RunContext) -> dict[str, Any]:
    return {
        "contract_version": CASE_CARD_CACHE_CONTRACT_VERSION,
        "dataset_name": context.args.dataset_name,
        "split": context.args.split,
        "pipeline_version": context.args.pipeline_version,
        "records_count": context.records_count,
        "pipeline_case_dir": str(context.case_dir.resolve()),
        "memory_path": str(context.memory_path.resolve()),
        "source_memory_sha256": context.source_memory_sha256,
        "input_provenance": context.input_provenance,
    }


def _load_case_card_cache(context: RunContext) -> list[CaseCard] | None:
    cache_path = _case_card_cache_path(context)
    manifest_path = _case_card_cache_manifest_path(context)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(
            manifest.get(key) != value
            for key, value in _case_card_cache_identity(context).items()
        ):
            return None
        if manifest.get("cache_sha256") != sha256_file(cache_path):
            return None
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or len(payload) != context.records_count:
            return None
        cards = [CaseCard.model_validate(item) for item in payload]
        for index, card in enumerate(cards):
            context.case_card_sha256_by_index[index] = _case_card_sha256(card)
        return cards
    except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _write_case_card_cache(context: RunContext, cards: list[CaseCard]) -> None:
    cache_path = _case_card_cache_path(context)
    _write_compact_json(
        cache_path,
        [card.model_dump(mode="json") for card in cards],
    )
    _write_json(
        _case_card_cache_manifest_path(context),
        {
            **_case_card_cache_identity(context),
            "cache_path": str(cache_path),
            "cache_sha256": sha256_file(cache_path),
            "case_file_stats": [
                _file_stat_payload(_case_path(context, index))
                for index in range(context.records_count)
            ],
            "updated_at": datetime.now(UTC).isoformat(),
        },
    )


def _load_case_card(context: RunContext, index: int) -> CaseCard:
    path = _case_path(context, index)
    payload = json.loads(path.read_text(encoding="utf-8"))
    state = WorkflowState.model_validate(payload["state"])
    if state.case_card is None:
        raise ValueError("runner state has no CaseCard")
    if state.patient_state is None:
        raise ValueError("CaseCard checkpoint has no PatientState")
    pipeline_workspace = state.workspace.get("batch_pipeline", {})
    if state.workspace.get("dataset_input_provenance") != context.input_provenance:
        raise ValueError("CaseCard dataset input provenance is stale")
    if pipeline_workspace.get("patient_context_policy_version") != (
        PATIENT_CONTEXT_POLICY_VERSION
    ):
        raise ValueError("CaseCard patient-context policy is stale")
    if pipeline_workspace.get("patient_state_source_signature") != (
        patient_state_source_signature(state.patient_state)
    ):
        raise ValueError("CaseCard patient-state source signature is stale or invalid")
    if state.workspace.get("record_index") != index:
        raise ValueError("CaseCard record_index does not match filename")
    case_memory_path = state.workspace.get("memory_path")
    if not case_memory_path:
        raise ValueError("CaseCard checkpoint has no source memory_path")
    if Path(str(case_memory_path)).resolve() != context.memory_path.resolve():
        raise ValueError(
            "CaseCard source memory does not match Phase-2 --memory-path"
        )
    if not memory_retrieval_signature_is_compatible(
        state.workspace.get("memory_retrieval_signature"),
        context.memory_path,
        state.case_card.problem_units,
        diagnosis_names=state.patient_state.diagnosis_names,
        procedure_names=state.patient_state.procedure_names,
    ):
        raise ValueError(
            "CaseCard memory retrieval signature is stale or uses different "
            "retrieval settings"
        )
    if state.case_card.dataset_name != context.args.dataset_name:
        raise ValueError("CaseCard dataset does not match this run")
    if not state.case_card.true_medications:
        raise ValueError("CaseCard has no ground-truth medications")
    validate_case_card_consistency(state)
    case_card = state.case_card
    context.case_card_sha256_by_index[index] = _case_card_sha256(case_card)
    return case_card


def _validate_all_case_cards(context: RunContext) -> list[CaseCard]:
    if not context.args.verify_artifacts:
        cached_cards = _load_case_card_cache(context)
        if cached_cards is not None:
            return cached_cards
    cards_by_index: dict[int, CaseCard] = {}
    failures: list[tuple[int, str]] = []

    def load_one(index: int) -> tuple[int, CaseCard | None, str | None]:
        try:
            return index, _load_case_card(context, index), None
        except Exception as exc:
            return index, None, f"{type(exc).__name__}: {exc}"

    workers = max(1, min(context.args.workers, _PHASE2_SCAN_MAX_WORKERS, context.records_count))
    if workers == 1:
        loaded = [load_one(index) for index in range(context.records_count)]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            loaded = list(executor.map(load_one, range(context.records_count)))
    for index, card, error in loaded:
        if card is not None:
            cards_by_index[index] = card
        else:
            failures.append((index, error or "unknown CaseCard validation failure"))
    if failures:
        sample = "; ".join(f"index {i}: {reason}" for i, reason in failures[:10])
        raise SystemExit(
            f"{len(failures)} CaseCard input(s) are missing or invalid; "
            f"no Phase-2 request started. {sample}"
        )
    cards = [cards_by_index[index] for index in range(context.records_count)]
    case_ids = [card.case_id for card in cards]
    if len(case_ids) != len(set(case_ids)):
        raise SystemExit("CaseCard IDs are not unique.")
    _write_case_card_cache(context, cards)
    return cards


def _attribution_path(context: RunContext, index: int) -> Path:
    return context.attribution_dir / f"case_{index:06d}.json"


def _case_card_sha256(case_card: CaseCard) -> str:
    payload = json.dumps(
        case_card.model_dump(mode="json"),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _attribution_validation_cache_path(context: RunContext) -> Path:
    return context.output_dir / "attribution_validation_cache.json"


def _attribution_validation_cache_header(context: RunContext) -> dict[str, Any]:
    return {
        "contract_version": ATTRIBUTION_VALIDATION_CACHE_CONTRACT_VERSION,
        "dataset_name": context.args.dataset_name,
        "split": context.args.split,
        "pipeline_version": context.args.pipeline_version,
        "output_version": context.args.output_version,
        "records_count": context.records_count,
        "attribution_contract_version": ATTRIBUTION_CONTRACT_VERSION,
        "pipeline_case_dir": str(context.case_dir.resolve()),
        "memory_path": str(context.memory_path.resolve()),
        "source_memory_sha256": context.source_memory_sha256,
        "input_provenance": context.input_provenance,
    }


def _load_attribution_validation_cache(
    context: RunContext,
) -> dict[str, dict[str, Any]]:
    try:
        payload = json.loads(
            _attribution_validation_cache_path(context).read_text(encoding="utf-8")
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    if payload.get("header") != _attribution_validation_cache_header(context):
        return {}
    cases = payload.get("cases")
    if not isinstance(cases, dict):
        return {}
    return {
        str(index): entry
        for index, entry in cases.items()
        if isinstance(entry, dict)
    }


def _write_attribution_validation_cache(
    context: RunContext,
    cases: dict[str, dict[str, Any]],
) -> None:
    _write_json(
        _attribution_validation_cache_path(context),
        {
            "header": _attribution_validation_cache_header(context),
            "updated_at": datetime.now(UTC).isoformat(),
            "cases": cases,
        },
    )


def _attribution_corpus_path(context: RunContext) -> Path:
    return context.evolution_dir / "attribution_corpus.json"


def _attribution_corpus_manifest_path(context: RunContext) -> Path:
    return context.evolution_dir / "attribution_corpus_manifest.json"


def _attribution_corpus_identity(context: RunContext) -> dict[str, Any]:
    cache_path = _attribution_validation_cache_path(context)
    return {
        "contract_version": ATTRIBUTION_CORPUS_CONTRACT_VERSION,
        "attribution_validation_header": _attribution_validation_cache_header(
            context
        ),
        "attribution_validation_cache_sha256": (
            sha256_file(cache_path) if cache_path.is_file() else None
        ),
        "records_count": context.records_count,
    }


def _load_attribution_corpus(
    context: RunContext,
) -> tuple[list[FailureCard], list[ModuleObservationCard]] | None:
    corpus_path = _attribution_corpus_path(context)
    manifest_path = _attribution_corpus_manifest_path(context)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("identity") != _attribution_corpus_identity(context):
            return None
        if manifest.get("corpus_sha256") != sha256_file(corpus_path):
            return None
        payload = json.loads(corpus_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return None
        failures = [FailureCard.model_validate(item) for item in payload["failure_cards"]]
        observations = [
            ModuleObservationCard.model_validate(item)
            for item in payload["module_observations"]
        ]
        return failures, observations
    except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _write_attribution_corpus(
    context: RunContext,
    failures: list[FailureCard],
    observations: list[ModuleObservationCard],
    *,
    attribution_sha256: str,
) -> None:
    corpus_path = _attribution_corpus_path(context)
    _write_compact_json(
        corpus_path,
        {
            "failure_cards": [item.model_dump(mode="json") for item in failures],
            "module_observations": [
                item.model_dump(mode="json") for item in observations
            ],
        },
    )
    _write_json(
        _attribution_corpus_manifest_path(context),
        {
            "identity": _attribution_corpus_identity(context),
            "corpus_sha256": sha256_file(corpus_path),
            # Preserve the legacy raw-artifact digest used by completed
            # evolution stages. The corpus is an acceleration layer, not a new
            # semantic input contract.
            "attribution_sha256": attribution_sha256,
            "updated_at": datetime.now(UTC).isoformat(),
        },
    )


def _attribution_cache_entry(
    context: RunContext,
    index: int,
) -> dict[str, Any] | None:
    path = _attribution_path(context, index)
    stat = _file_stat_payload(path)
    if stat is None:
        return None
    return {
        "case_card_sha256": context.case_card_sha256_by_index[index],
        "attribution_stat": stat,
    }


def _load_attribution(
    context: RunContext,
    index: int,
    case_card: CaseCard,
) -> tuple[list[FailureCard], list[ModuleObservationCard]]:
    payload = json.loads(_attribution_path(context, index).read_text(encoding="utf-8"))
    if payload.get("contract_version") != ATTRIBUTION_CONTRACT_VERSION:
        raise ValueError("attribution contract version is stale")
    if payload.get("case_id") != case_card.case_id:
        raise ValueError("attribution case_id does not match CaseCard")
    expected_case_card_sha256 = context.case_card_sha256_by_index.get(index)
    if expected_case_card_sha256 is None:
        expected_case_card_sha256 = _case_card_sha256(case_card)
        context.case_card_sha256_by_index[index] = expected_case_card_sha256
    if payload.get("case_card_sha256") != expected_case_card_sha256:
        raise ValueError("attribution CaseCard fingerprint is stale")
    failures = [FailureCard.model_validate(item) for item in payload["failure_cards"]]
    failures = normalize_failure_card_anchors(case_card, failures)
    observations = [
        ModuleObservationCard.model_validate(item)
        for item in payload["module_observations"]
    ]
    if any(item.case_id != case_card.case_id for item in [*failures, *observations]):
        raise ValueError("attribution contains another case_id")
    validate_attributed_cards(case_card, failures, observations)
    return failures, observations


def _valid_attribution(context: RunContext, index: int, card: CaseCard) -> bool:
    try:
        _load_attribution(context, index, card)
        return True
    except Exception:
        return False


def _run_tasks(
    context: RunContext,
    tasks: list[Any],
    worker: Callable[[Any], dict[str, Any]],
    *,
    workers: int,
    on_progress_created: Callable[[Progress], None] | None = None,
    on_result: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    progress = Progress(context, len(tasks))
    if on_progress_created is not None:
        on_progress_created(progress)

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
        if workers == 1:
            for task in task_iter:
                result = protected(task)
                results.append(result)
                if on_result is not None:
                    on_result(result)
                progress.update(result)
            return results

        executor = ThreadPoolExecutor(max_workers=workers)
        for _ in range(min(workers, len(tasks))):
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
        raise Phase2Interrupted(results, len(tasks)) from exc
    finally:
        progress.close()


def _run_attribution(
    context: RunContext,
    cards: list[CaseCard],
) -> tuple[list[dict[str, Any]], int]:
    validation_cache = _load_attribution_validation_cache(context)

    # A cache entry is written only after the artifact was re-parsed and
    # validated in the producing task.  Normal resume therefore reads this one
    # ledger and schedules only missing indices.  ``--verify-artifacts`` is the
    # explicit expensive recovery mode for externally modified files.
    if not context.args.verify_artifacts:
        pending = [
            index for index in range(len(cards)) if str(index) not in validation_cache
        ]
        if not pending:
            return [], 0
    else:
        pending = []

    def attribution_is_pending(index: int) -> tuple[int, bool, dict[str, Any] | None]:
        cached = validation_cache.get(str(index))
        current_entry = _attribution_cache_entry(context, index)
        if cached is not None and current_entry == cached:
            return index, False, None
        valid = _valid_attribution(context, index, cards[index])
        return index, not valid, current_entry if valid else None

    if context.args.verify_artifacts:
        workers = max(1, min(context.args.workers, _PHASE2_SCAN_MAX_WORKERS, len(cards)))
        if workers == 1:
            inspected = [attribution_is_pending(index) for index in range(len(cards))]
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                inspected = list(executor.map(attribution_is_pending, range(len(cards))))
        pending = [index for index, is_pending, _entry in inspected if is_pending]
        for index, _is_pending, entry in inspected:
            if entry is not None:
                validation_cache[str(index)] = entry
        _write_attribution_validation_cache(context, validation_cache)

    evolver = BatchEvolver(
        settings=context.evolver_settings,
        llm_client=RecordingLLMClient(
            context.attribution_dir / "llm_calls",
            usage_path=context.output_dir / "token_usage.jsonl",
            stage="attribution",
        ),
    )

    def worker(index: int) -> dict[str, Any]:
        failures, observations = evolver.attribute_case_card(cards[index])
        _write_json(
            _attribution_path(context, index),
            {
                "index": index,
                "case_id": cards[index].case_id,
                "contract_version": ATTRIBUTION_CONTRACT_VERSION,
                "case_card_sha256": context.case_card_sha256_by_index[index],
                "failure_cards": [
                    item.model_dump(mode="json") for item in failures
                ],
                "module_observations": [
                    item.model_dump(mode="json") for item in observations
                ],
            },
        )
        # Re-parse the persisted artifact once here, so a successful task proves
        # its resume artifact is valid and main() need not scan every case again.
        _load_attribution(context, index, cards[index])
        return {
            "index": index,
            "task": f"patient:{index}",
            "attribution_validation_entry": _attribution_cache_entry(
                context, index
            ),
        }

    cache_updates = 0

    def record_completed_attribution(result: dict[str, Any]) -> None:
        nonlocal cache_updates
        if result.get("status") != "completed":
            return
        index = result.get("index")
        entry = result.get("attribution_validation_entry")
        if not isinstance(index, int) or not isinstance(entry, dict):
            return
        validation_cache[str(index)] = entry
        cache_updates += 1
        if cache_updates >= 100:
            _write_attribution_validation_cache(context, validation_cache)
            cache_updates = 0

    results = _run_tasks(
        context,
        pending,
        worker,
        workers=min(context.args.workers, max(1, len(pending))),
        on_result=record_completed_attribution,
    )
    if cache_updates:
        _write_attribution_validation_cache(context, validation_cache)
    return results, len(pending)


def _load_all_attributions(
    context: RunContext,
    cards: list[CaseCard],
) -> tuple[list[FailureCard], list[ModuleObservationCard]]:
    if not context.args.verify_artifacts:
        cached = _load_attribution_corpus(context)
        if cached is not None:
            return cached

    failures_by_index: dict[int, list[FailureCard]] = {}
    observations_by_index: dict[int, list[ModuleObservationCard]] = {}
    missing: list[tuple[int, str]] = []

    def load_one(
        index: int,
    ) -> tuple[int, list[FailureCard] | None, list[ModuleObservationCard] | None, str | None]:
        try:
            case_failures, case_observations = _load_attribution(
                context, index, cards[index]
            )
            return index, case_failures, case_observations, None
        except Exception as exc:
            return index, None, None, f"{type(exc).__name__}: {exc}"

    workers = max(1, min(context.args.workers, _PHASE2_SCAN_MAX_WORKERS, len(cards)))
    if workers == 1:
        loaded = [load_one(index) for index in range(len(cards))]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            loaded = list(executor.map(load_one, range(len(cards))))
    for index, case_failures, case_observations, error in loaded:
        if case_failures is None or case_observations is None:
            missing.append((index, error or "unknown attribution validation failure"))
            continue
        failures_by_index[index] = case_failures
        observations_by_index[index] = case_observations
    if missing:
        sample = "; ".join(f"index {i}: {reason}" for i, reason in missing[:10])
        raise SystemExit(
            f"Cannot run evolution: {len(missing)} attribution output(s) are "
            f"missing or invalid. {sample}"
        )
    failures = [
        failure
        for index in range(len(cards))
        for failure in failures_by_index[index]
    ]
    observations = [
        observation
        for index in range(len(cards))
        for observation in observations_by_index[index]
    ]
    failure_ids = [failure.failure_id for failure in failures]
    if len(failure_ids) != len(set(failure_ids)):
        raise SystemExit("FailureCard IDs are not unique across attribution outputs.")
    _write_attribution_corpus(
        context,
        failures,
        observations,
        attribution_sha256=_raw_attribution_sha256(context),
    )
    return failures, observations


def _raw_attribution_sha256(context: RunContext) -> str:
    digest = hashlib.sha256()
    for index in range(context.records_count):
        path = _attribution_path(context, index)
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _attribution_sha256(context: RunContext) -> str:
    """Return the stable raw-artifact digest without recurring file scans."""

    corpus_path = _attribution_corpus_path(context)
    manifest_path = _attribution_corpus_manifest_path(context)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        digest = manifest.get("attribution_sha256")
        if (
            isinstance(digest, str)
            and len(digest) == 64
            and manifest.get("identity") == _attribution_corpus_identity(context)
            and manifest.get("corpus_sha256") == sha256_file(corpus_path)
        ):
            return digest
    except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError):
        pass
    return _raw_attribution_sha256(context)


def _evolution_input_payload(context: RunContext) -> dict[str, Any]:
    return {
        "evolution_contract_version": EVOLUTION_CONTRACT_VERSION,
        "attribution_contract_version": ATTRIBUTION_CONTRACT_VERSION,
        "attribution_sha256": _attribution_sha256(context),
        "source_memory_sha256": _sha256(context.memory_path),
        "case_count": context.records_count,
        "split": context.args.split,
        "pipeline_version": context.args.pipeline_version,
    }


def _completed_evolution(context: RunContext) -> EvolverBatchResult | None:
    result_path = context.evolution_dir / "result.json"
    manifest_path = context.evolution_dir / "completed.json"
    memory_path = context.evolution_dir / "memory_final_train_metrics.json"
    if not (result_path.exists() and manifest_path.exists() and memory_path.exists()):
        return None
    try:
        validate_memory_provenance(
            memory_path,
            dataset_name=context.args.dataset_name,
            allowed_kinds={"final_training", "final_training_metrics"},
            repo_root=Path.cwd(),
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = _evolution_input_payload(context)
        identity_keys = (
            "attribution_contract_version",
            "attribution_sha256",
            "source_memory_sha256",
            "case_count",
            "split",
            "pipeline_version",
        )
        if any(manifest.get(key) != expected[key] for key in identity_keys):
            raise SystemExit(
                "Existing Phase-2 evolution output belongs to different data, "
                "attributions, or source memory; use a new --output-version."
            )
        if (
            manifest.get("evolution_contract_version")
            != expected["evolution_contract_version"]
        ):
            return None
        if manifest.get("memory_finalization_policy_version") != (
            MEMORY_FINALIZATION_POLICY_VERSION
        ):
            return None
        if manifest.get("output_memory_sha256") != _sha256(memory_path):
            return None
        raw_memory_path = context.evolution_dir / "memory_next.json"
        if not raw_memory_path.is_file() or manifest.get(
            "raw_memory_sha256"
        ) != _sha256(raw_memory_path):
            return None
        stage_input_memory = context.memory_path
        for stage in EVOLUTION_SUBSTAGES:
            if _load_completed_stage(context, stage, stage_input_memory) is None:
                return None
            stage_input_memory = _stage_dir(context, stage) / "memory.json"
        return EvolverBatchResult.model_validate_json(
            result_path.read_text(encoding="utf-8")
        )
    except SystemExit:
        raise
    except Exception:
        return None


def _write_evolution_completion(
    context: RunContext,
    result: EvolverBatchResult,
) -> None:
    _write_json(
        context.evolution_dir / "result.json",
        result.model_dump(mode="json"),
    )
    _write_json(
        context.evolution_dir / "completed.json",
        {
            "completed_at": datetime.now(UTC).isoformat(),
            "dataset_name": context.args.dataset_name,
            "split": context.args.split,
            "output_version": context.args.output_version,
            "source_memory_path": str(context.memory_path),
            "output_memory_path": result.output_memory_path,
            "output_memory_sha256": _sha256(Path(result.output_memory_path)),
            "raw_memory_path": str(context.evolution_dir / "memory_next.json"),
            "raw_memory_sha256": _sha256(
                context.evolution_dir / "memory_next.json"
            ),
            "memory_finalization_policy_version": (
                MEMORY_FINALIZATION_POLICY_VERSION
            ),
            **_evolution_input_payload(context),
        },
    )


def _stage_dir(context: RunContext, stage: str) -> Path:
    return context.evolution_dir / "stages" / stage


def _stage_input_payload(
    context: RunContext,
    stage: str,
    input_memory_path: Path,
) -> dict[str, Any]:
    return {
        **_evolution_input_payload(context),
        "stage_contract_version": EVOLUTION_STAGE_CONTRACT_VERSIONS[stage],
        "stage": stage,
        "llm_mode": "mock" if context.args.mock else "real",
        "input_memory_path": str(input_memory_path),
        "input_memory_sha256": _sha256(input_memory_path),
        "evolver_settings": context.evolver_settings.model_dump(mode="json"),
    }


def _stage_result_payload(result: EvolutionStageResult) -> dict[str, Any]:
    return {
        "proposals": [item.model_dump(mode="json") for item in result.proposals],
        "validations": [
            item.model_dump(mode="json") for item in result.validations
        ],
        "commits": [item.model_dump(mode="json") for item in result.commits],
        "warnings": result.warnings,
        "mutations": [item.model_dump(mode="json") for item in result.mutations],
    }


def _parse_stage_result(
    payload: dict[str, Any],
    memory_payload: dict[str, object],
) -> EvolutionStageResult:
    return EvolutionStageResult(
        memory_payload=memory_payload,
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
        warnings=[str(item) for item in payload["warnings"]],
        mutations=[
            MemoryMutation.model_validate(item)
            for item in payload["mutations"]
        ],
    )


def _validate_stage_result_integrity(
    stage: str,
    result: EvolutionStageResult,
    input_memory: dict[str, object],
) -> None:
    proposal_ids = [proposal.proposal_id for proposal in result.proposals]
    validation_ids = [validation.proposal_id for validation in result.validations]
    commit_ids = [commit.proposal_id for commit in result.commits]
    if len(proposal_ids) != len(set(proposal_ids)):
        raise ValueError("evolution stage contains duplicate proposal IDs")
    if len(validation_ids) != len(set(validation_ids)):
        raise ValueError("evolution stage contains duplicate validation IDs")
    if set(validation_ids) != set(proposal_ids):
        raise ValueError("every proposal must have exactly one validation")
    if len(commit_ids) != len(set(commit_ids)):
        raise ValueError("evolution stage contains duplicate commit IDs")

    proposals = {proposal.proposal_id: proposal for proposal in result.proposals}
    validations = {
        validation.proposal_id: validation for validation in result.validations
    }
    for commit in result.commits:
        proposal = proposals.get(commit.proposal_id)
        validation = validations.get(commit.proposal_id)
        if proposal is None or validation is None or not validation.passed:
            raise ValueError("commit does not reference a validated proposal")
        expected = {
            "target_layer": proposal.target_layer,
            "target_key": proposal.target_key,
            "action_type": proposal.action_type,
            "source_failure_ids": proposal.source_failure_ids,
            "source_case_ids": proposal.source_case_ids,
            "payload": proposal.proposed_payload,
            "mutation": proposal.mutation,
        }
        actual = {
            "target_layer": commit.target_layer,
            "target_key": commit.target_key,
            "action_type": commit.action_type,
            "source_failure_ids": commit.source_failure_ids,
            "source_case_ids": commit.source_case_ids,
            "payload": commit.payload,
            "mutation": commit.mutation,
        }
        if actual != expected:
            raise ValueError("commit payload does not match its proposal")

    expected_mutations = [
        proposal.mutation
        for proposal in result.proposals
        if proposal.proposal_id in set(commit_ids) and proposal.mutation is not None
    ]
    if result.mutations != expected_mutations:
        raise ValueError("stage mutations do not exactly match committed proposals")

    base_memory = copy.deepcopy(input_memory)
    if stage == "general":
        heuristics = base_memory.get("general_heuristics")
        if isinstance(heuristics, dict):
            heuristics.pop("all", None)
    expected_memory = apply_mutations(base_memory, result.mutations)
    if result.memory_payload != expected_memory:
        raise ValueError("stage memory is not reproducible from committed mutations")


def _load_completed_stage(
    context: RunContext,
    stage: str,
    input_memory_path: Path,
) -> EvolutionStageResult | None:
    directory = _stage_dir(context, stage)
    completed_path = directory / "completed.json"
    result_path = directory / "result.json"
    memory_path = directory / "memory.json"
    if not (completed_path.exists() and result_path.exists() and memory_path.exists()):
        return None
    try:
        completed = json.loads(completed_path.read_text(encoding="utf-8"))
        expected_inputs = _stage_input_payload(context, stage, input_memory_path)
        if completed.get("inputs") != expected_inputs:
            return None
        if completed.get("memory_sha256") != _sha256(memory_path):
            return None
        recorded_result_sha256 = completed.get("result_sha256")
        if (
            recorded_result_sha256 is not None
            and recorded_result_sha256 != _sha256(result_path)
        ):
            return None
        if int(completed.get("failure_count", -1)) != 0:
            return None
        result = _parse_stage_result(
            json.loads(result_path.read_text(encoding="utf-8")),
            json.loads(memory_path.read_text(encoding="utf-8")),
        )
        _validate_stage_result_integrity(
            stage,
            result,
            json.loads(input_memory_path.read_text(encoding="utf-8")),
        )
        if _stage_failure_reasons(stage, result):
            return None
        return result
    except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _stage_failure_reasons(
    stage: str,
    result: EvolutionStageResult,
) -> list[str]:
    # A rejected proposal is a resolved no-op: validators prevent it from
    # reaching memory, while preserving the rejection for audit. Only an
    # incomplete LLM call or output-alignment contract makes the stage unsafe
    # to advance.
    return unresolved_generation_warnings(result.warnings)


def _write_completed_stage(
    context: RunContext,
    stage: str,
    input_memory_path: Path,
    result: EvolutionStageResult,
) -> Path:
    _validate_stage_result_integrity(
        stage,
        result,
        json.loads(input_memory_path.read_text(encoding="utf-8")),
    )
    reasons = _stage_failure_reasons(stage, result)
    if reasons:
        raise RuntimeError(
            f"{stage} stage has {len(reasons)} unresolved failure(s): "
            + "; ".join(reasons[:20])
        )
    directory = _stage_dir(context, stage)
    result_path = directory / "result.json"
    memory_path = directory / "memory.json"
    inputs = _stage_input_payload(context, stage, input_memory_path)
    _write_json(directory / "inputs.json", inputs)
    _write_json(result_path, _stage_result_payload(result))
    _write_json(memory_path, result.memory_payload)

    persisted_result = _parse_stage_result(
        json.loads(result_path.read_text(encoding="utf-8")),
        json.loads(memory_path.read_text(encoding="utf-8")),
    )
    _validate_stage_result_integrity(
        stage,
        persisted_result,
        json.loads(input_memory_path.read_text(encoding="utf-8")),
    )
    memory_sha256 = _sha256(memory_path)
    _write_json(
        directory / "completed.json",
        {
            "completed_at": datetime.now(UTC).isoformat(),
            "stage": stage,
            "inputs": inputs,
            "memory_path": str(memory_path),
            "memory_sha256": memory_sha256,
            "result_sha256": _sha256(result_path),
            "failure_count": 0,
            "proposal_count": len(result.proposals),
            "validation_count": len(result.validations),
            "commit_count": len(result.commits),
        },
    )
    return memory_path


def _confirm_next_stage(
    current_stage: str,
    next_stage: str,
    *,
    timeout_seconds: float,
) -> bool:
    return confirm_next_stage(
        f"Evolution stage {current_stage} completed with zero failures. "
        f"Continue to {next_stage}?",
        timeout_seconds=timeout_seconds,
    )


def _finalize_staged_evolution(
    context: RunContext,
    cards: list[CaseCard],
    failures: list[FailureCard],
    observations: list[ModuleObservationCard],
    stage_results: list[EvolutionStageResult],
) -> EvolverBatchResult:
    proposals = [
        item for stage_result in stage_results for item in stage_result.proposals
    ]
    validations = [
        item for stage_result in stage_results for item in stage_result.validations
    ]
    commits = [
        item for stage_result in stage_results for item in stage_result.commits
    ]
    warnings = list(
        dict.fromkeys(
            item for stage_result in stage_results for item in stage_result.warnings
        )
    )
    committed_failure_ids = {
        failure_id
        for commit in commits
        for failure_id in commit.source_failure_ids
    }
    uncommitted_count = sum(
        failure.failure_id not in committed_failure_ids for failure in failures
    )
    if uncommitted_count:
        warnings.append(
            f"uncommitted_failures_retained_in_batch_artifacts:{uncommitted_count}"
        )

    raw_memory_path = context.evolution_dir / "memory_next.json"
    _write_json(raw_memory_path, stage_results[-1].memory_payload)
    output_memory_path = context.evolution_dir / "memory_final_train_metrics.json"
    finalization_report_path = context.evolution_dir / "memory_finalization_report.json"
    finalization_report = finalize_memory(
        memory_path=raw_memory_path,
        base_memory_path=context.memory_path,
        case_dir=context.case_dir,
        output_path=output_memory_path,
        report_path=finalization_report_path,
        min_jaccard_gain=context.evolver_settings.batch_min_experiential_jaccard_gain,
        min_f1_gain=context.evolver_settings.batch_min_experiential_f1_gain,
        min_support=context.evolver_settings.batch_min_experiential_support,
        min_confidence=context.evolver_settings.batch_min_experiential_confidence,
        max_case_index_exclusive=context.records_count,
    )
    write_memory_provenance(
        output_memory_path,
        kind="final_training_metrics",
        dataset_name=context.args.dataset_name,
        split=context.args.split,
        source_memory_path=context.memory_path,
        source_memory_sha256=sha256_file(context.memory_path),
        patient_context_policy_version=PATIENT_CONTEXT_POLICY_VERSION,
        finalization_policy_version=MEMORY_FINALIZATION_POLICY_VERSION,
        case_count=context.records_count,
        repo_root=Path.cwd(),
    )
    result = EvolverBatchResult(
        case_count=len(cards),
        failure_count=len(failures),
        proposal_count=len(proposals),
        validation_count=len(validations),
        committed_count=len(commits),
        selected_failure_count=len(failures),
        trigger_reason="full_dataset",
        processed_group_keys=[
            group.group_key for group in build_evolution_groups(failures)
        ],
        warnings=warnings,
        failure_cards=failures,
        module_observations=observations,
        proposals=proposals,
        validation_results=validations,
        commits=commits,
        output_memory_path=str(output_memory_path),
    )
    for filename, payload in {
        "batch_result.json": result.model_dump(mode="json"),
        "failure_cards.json": [
            item.model_dump(mode="json") for item in failures
        ],
        "selected_failure_cards.json": [
            item.model_dump(mode="json") for item in failures
        ],
        "module_observations.json": [
            item.model_dump(mode="json") for item in observations
        ],
        "proposals.json": [
            item.model_dump(mode="json") for item in proposals
        ],
        "validation_results.json": [
            item.model_dump(mode="json") for item in validations
        ],
        "commits.json": [
            item.model_dump(mode="json") for item in commits
        ],
        "memory_finalization_report.json": finalization_report,
    }.items():
        _write_json(context.evolution_dir / filename, payload)
    _write_evolution_completion(context, result)
    return result


def _run_evolution(
    context: RunContext,
    cards: list[CaseCard],
) -> tuple[list[dict[str, Any]], int]:
    if _completed_evolution(context) is not None:
        return [], 0

    failures, observations = _load_all_attributions(context, cards)
    evolution_inputs = _evolution_input_payload(context)
    _write_json(context.evolution_dir / "inputs.json", evolution_inputs)
    evolution_groups = build_evolution_groups(failures)
    preparation_cache_key = {
        **evolution_inputs,
        "preparation_settings": {
            name: getattr(context.evolver_settings, name)
            for name in (
                "batch_max_groups_per_prompt",
                "batch_max_prompt_chars",
                "batch_max_examples_per_group",
                "batch_min_experiential_support",
                "batch_min_experiential_confidence",
                "batch_min_experiential_jaccard_gain",
                "batch_min_experiential_f1_gain",
                "batch_min_cases_to_commit",
            )
        },
    }

    all_task_results: list[dict[str, Any]] = []
    stage_results: list[EvolutionStageResult] = []
    input_memory_path = context.memory_path

    for stage_index, stage in enumerate(EVOLUTION_SUBSTAGES):
        cached = _load_completed_stage(context, stage, input_memory_path)
        if cached is not None:
            print(
                f"Resumed completed evolution stage '{stage}' from "
                f"{_stage_dir(context, stage) / 'memory.json'}.",
                flush=True,
            )
            result = cached
        else:
            progress_holder: dict[str, Progress] = {}

            def report_internal_progress(event: dict[str, Any]) -> None:
                progress = progress_holder.get("progress")
                if progress is not None:
                    progress.update_internal(event)

            evolver = BatchEvolver(
                settings=context.evolver_settings,
                proposal_checkpoint_dir=context.evolution_dir / "llm_checkpoints",
                llm_client=RecordingLLMClient(
                    context.evolution_dir / "llm_calls" / stage,
                    usage_path=context.output_dir / "token_usage.jsonl",
                    stage=stage,
                ),
                progress_callback=report_internal_progress,
            )

            def worker(_: str) -> dict[str, Any]:
                memory_payload = json.loads(
                    input_memory_path.read_text(encoding="utf-8")
                )
                if stage == "experiential":
                    stage_result = evolver.evolve_experiential_stage(
                        evolution_groups,
                        selected_failures=failures,
                        memory_payload=memory_payload,
                        evaluation_cases=cards,
                        changelog_path=(
                            context.evolution_dir / "memory_changelog.jsonl"
                        ),
                        preparation_cache_path=(
                            context.evolution_dir / "preparation_cache.json"
                        ),
                        preparation_cache_key=preparation_cache_key,
                    )
                elif stage == "strategic":
                    stage_result = evolver.evolve_strategic_stage(
                        selected_failures=failures,
                        memory_payload=memory_payload,
                        evaluation_cases=cards,
                    )
                else:
                    stage_result = evolver.evolve_general_stage(
                        module_observations=observations,
                        memory_payload=memory_payload,
                    )
                memory_path = _write_completed_stage(
                    context,
                    stage,
                    input_memory_path,
                    stage_result,
                )
                return {
                    "task": stage,
                    "stage_result": stage_result,
                    "memory_path": str(memory_path),
                }

            task_results = _run_tasks(
                context,
                [stage],
                worker,
                workers=1,
                on_progress_created=lambda progress: progress_holder.__setitem__(
                    "progress", progress
                ),
            )
            all_task_results.extend(task_results)
            failed = [item for item in task_results if item["status"] == "failed"]
            if failed:
                return all_task_results, len(EVOLUTION_SUBSTAGES)
            result = task_results[0].pop("stage_result")

        stage_results.append(result)
        input_memory_path = _stage_dir(context, stage) / "memory.json"
        if stage_index < len(EVOLUTION_SUBSTAGES) - 1:
            next_stage = EVOLUTION_SUBSTAGES[stage_index + 1]
            if not _confirm_next_stage(
                stage,
                next_stage,
                timeout_seconds=context.args.stage_confirm_timeout_seconds,
            ):
                raise EvolutionPaused(stage, all_task_results)

    final_result = _finalize_staged_evolution(
        context,
        cards,
        failures,
        observations,
        stage_results,
    )
    all_task_results.append(
        {
            "task": "finalize",
            "status": "completed",
            "elapsed_seconds": 0.0,
            "failure_count": final_result.failure_count,
            "committed_count": final_result.committed_count,
        }
    )
    return all_task_results, len(EVOLUTION_SUBSTAGES)

def _write_report(
    context: RunContext,
    results: list[dict[str, Any]],
    *,
    started: float,
    pending_tasks: int,
    interrupted: bool = False,
) -> None:
    failures = [item for item in results if item["status"] == "failed"]
    _write_json(
        context.output_dir / "stage_reports" / f"{context.args.stage}.json",
        {
            "stage": context.args.stage,
            "dataset_name": context.args.dataset_name,
            "split": context.args.split,
            "pipeline_version": context.args.pipeline_version,
            "output_version": context.args.output_version,
            "completed_at": datetime.now(UTC).isoformat(),
            "case_count": context.records_count,
            "pending_tasks_at_start": pending_tasks,
            "executed_tasks": len(results),
            "successful_tasks": len(results) - len(failures),
            "failed_tasks": len(failures),
            "interrupted": interrupted,
            "elapsed_seconds": time.perf_counter() - started,
            "token_usage": _token_usage_summary(context),
            "failures": failures,
        },
    )


def _token_usage_summary(context: RunContext) -> dict[str, Any]:
    summary = {
        "recorded_calls": 0,
        "completed_calls": 0,
        "failed_calls": 0,
        "usage_recorded_requests": 0,
        "usage_missing_requests": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "by_stage": {},
    }
    path = context.output_dir / "token_usage.jsonl"
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                    usage = item.get("token_usage", {})
                    if not isinstance(usage, dict):
                        continue
                    summary["recorded_calls"] += 1
                    stage = str(item.get("stage") or "unknown")
                    by_stage = summary["by_stage"].setdefault(
                        stage,
                        {
                            "recorded_calls": 0,
                            "usage_recorded_requests": 0,
                            "usage_missing_requests": 0,
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                        },
                    )
                    by_stage["recorded_calls"] += 1
                    if item.get("status") == "completed":
                        summary["completed_calls"] += 1
                    else:
                        summary["failed_calls"] += 1
                    for key in (
                        "usage_recorded_requests",
                        "usage_missing_requests",
                        "prompt_tokens",
                        "completion_tokens",
                        "total_tokens",
                    ):
                        value = usage.get(key)
                        if isinstance(value, int) and value >= 0:
                            summary[key] += value
                            by_stage[key] += value
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
    except OSError:
        pass
    return summary


def main(
    argv: list[str] | None = None,
    *,
    fixed_stage: str | None = None,
) -> int:
    clear_llm_cancellation()
    args = parse_args(argv, fixed_stage=fixed_stage)
    if _fast_phase2_completion_hit(args):
        print(
            f"Resumed completed Phase-2 stage '{args.stage}' from its durable "
            "completion ledger.",
            flush=True,
        )
        return 0
    context = _configure(args)
    cards = _validate_all_case_cards(context)
    _write_json(
        context.output_dir / "run_manifest.json",
        {
            "manifest_contract_version": 2,
            "started_at": datetime.now(UTC).isoformat(),
            "stage": args.stage,
            "dataset_name": args.dataset_name,
            "split": args.split,
            "records_count": context.records_count,
            "pipeline_version": args.pipeline_version,
            "pipeline_case_dir": str(context.case_dir),
            "source_memory_path": str(context.memory_path),
            "output_version": args.output_version,
            "output_dir": str(context.output_dir),
            "workers": args.workers,
            "use_mock": args.mock,
            "allow_full_bootstrap_memory": args.allow_full_bootstrap_memory,
            "source_provenance": source_tree_provenance(Path.cwd()),
            "input_provenance": context.input_provenance,
            "source_memory_sha256": sha256_file(context.memory_path),
        },
    )
    started = time.perf_counter()
    pending_tasks = 0
    try:
        if args.stage == "attribution":
            results, pending_tasks = _run_attribution(context, cards)
        else:
            results, pending_tasks = _run_evolution(context, cards)
    except EvolutionPaused as exc:
        _write_report(
            context,
            exc.results,
            started=started,
            pending_tasks=len(EVOLUTION_SUBSTAGES),
        )
        print(
            f"Evolution paused after {exc.completed_stage}; all completed stage "
            "artifacts were retained. Rerun the same command to resume.",
            flush=True,
        )
        return 0
    except Phase2Interrupted as exc:
        _write_report(
            context,
            exc.results,
            started=started,
            pending_tasks=exc.total_tasks,
            interrupted=True,
        )
        print(
            "Phase 2 interrupted. Completed attribution files and evolution LLM "
            "batch checkpoints are retained; rerun the same command to resume.",
            file=sys.stderr,
        )
        return 130

    _write_report(
        context,
        results,
        started=started,
        pending_tasks=pending_tasks,
    )
    failed = [item for item in results if item["status"] == "failed"]
    if failed:
        print(
            f"{args.stage} failed for {len(failed)} task(s); rerun to resume.",
            file=sys.stderr,
        )
        return 1
    if args.stage == "evolution" and _completed_evolution(context) is None:
        print("evolution did not produce a complete memory version.", file=sys.stderr)
        return 1

    _write_phase2_completion(context)

    print(
        f"{args.stage} complete: {context.records_count} case(s) ready; "
        f"{len(results)} concrete task(s) executed.",
        flush=True,
    )
    return 0
