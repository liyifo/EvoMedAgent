from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from clinical_agent.config.settings import get_settings
from clinical_agent.evolver.bootstrapper import LabelDrivenBootstrapper
from clinical_agent.evolver.settings import get_evolver_settings
from clinical_agent.llm.client import LLMClient, get_llm_token_usage_stats
from clinical_agent.tools.clinical_tools import default_clinical_tool_registry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run resumable label-driven bootstrap on a complete clinical training dataset."
    )
    parser.add_argument(
        "--records-path",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--dataset-name",
        choices=("MIMIC-III", "MIMIC-IV"),
        required=True,
    )
    parser.add_argument(
        "--split",
        choices=("train", "all"),
        default="train",
        help="Label partition used for bootstrap memory; public evaluation must use train.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--timeout-seconds", type=float, default=1000.0)
    parser.add_argument("--llm-retries", type=int, default=3)
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--disable-tools", action="store_true")
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Use line-oriented output instead of the live terminal dashboard.",
    )
    args = parser.parse_args()
    dataset_slug = args.dataset_name.casefold()
    output_slug = dataset_slug.replace("-", "_")
    if args.records_path is None:
        args.records_path = Path(
            f"data/{dataset_slug}/agent_input/records_final_final.jsonl"
        )
    if args.output_dir is None:
        split_suffix = "_train" if args.split == "train" else ""
        args.output_dir = Path(
            f"outputs/evolver/bootstrap_{output_slug}{split_suffix}"
        )
    return args


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
    temporary.replace(path)


def _short_error(last: dict[str, Any]) -> str:
    error = str(last.get("error") or last.get("reason") or "unknown failure")
    return error.replace("\n", " ")[:300]


def _load_failure_state(path: Path, legacy_path: Path) -> dict[str, dict[str, Any]]:
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            failures = payload.get("failures", {})
            if isinstance(failures, dict):
                return {str(index): value for index, value in failures.items() if isinstance(value, dict)}
        except (OSError, json.JSONDecodeError):
            pass
    failures: dict[str, dict[str, Any]] = {}
    if legacy_path.exists():
        for line in legacy_path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
                index = entry.get("index")
                if isinstance(index, int):
                    failures[str(index)] = {
                        "attempts": 1,
                        "last_error_type": entry.get("error_type"),
                        "last_error": entry.get("error"),
                        "unresolved": True,
                    }
            except json.JSONDecodeError:
                continue
    return failures


def _format_seconds(value: float | None) -> str:
    if value is None:
        return "-"
    if value < 60:
        return f"{value:.1f}s"
    return f"{value / 60:.1f}m"


def _token_usage_since(baseline: dict[str, int]) -> dict[str, int]:
    current = get_llm_token_usage_stats()
    return {
        key: max(0, int(current.get(key, 0)) - int(baseline.get(key, 0)))
        for key in current
    }


def _dashboard(
    *,
    event: dict[str, Any],
    started: float,
    durations: deque[tuple[int, str, float]],
    average_duration: float | None,
    failure_reasons: Counter[str],
    failure_state: dict[str, dict[str, Any]],
    dataset_name: str,
    workers: int,
    tools_enabled: bool,
) -> Group:
    total = int(event.get("total_cases", 0))
    completed = int(event.get("completed_cases", 0))
    percent = completed / total if total else 0.0
    summary = Table.grid(expand=True)
    summary.add_column(justify="left")
    summary.add_column(justify="right")
    summary.add_row(
        "Progress",
        f"{completed:,} / {total:,} ({percent:.1%}) | elapsed {_format_seconds(time.perf_counter() - started)}",
    )
    unresolved_failures = sum(1 for item in failure_state.values() if item.get("unresolved"))
    historical_failures = len(failure_state)
    summary.add_row(
        "Cases",
        f"success {event.get('successful_cases', 0):,} | failed this run {event.get('failed_cases', 0):,} | "
        f"unresolved {unresolved_failures:,} | ever failed {historical_failures:,}",
    )
    summary.add_row(
        "Resume",
        f"skipped {event.get('skipped_cases', 0):,} | resumed success checkpoints {event.get('resumed_cases', 0):,}",
    )
    summary.add_row(
        "Run",
        f"dataset {dataset_name} | workers {workers} | optional tools {'on' if tools_enabled else 'off'}",
    )

    performance = Table(title="Processing Time", expand=True)
    performance.add_column("Average", justify="right")
    performance.add_column("Latest 5 completed records", justify="left")
    latest = " | ".join(
        f"#{index} {status} {_format_seconds(duration)}"
        for index, status, duration in durations
    ) or "-"
    performance.add_row(_format_seconds(average_duration), latest)

    last = event.get("last_result")
    last_text = "Waiting for the first completed record."
    if last is not None:
        last_text = (
            f"Last record: index={last.get('index')} status={last.get('status')} "
            f"duration={_format_seconds(last.get('elapsed_seconds'))}"
        )
        if last.get("status") == "failed":
            last_text += f"\n{last.get('error_type') or 'BootstrapError'}: {_short_error(last)}"

    failures = Text("No failures in this process yet.")
    if failure_reasons:
        failures = Text("\n".join(
            f"{count}  {reason}" for reason, count in failure_reasons.most_common(5)
        ))
    return Group(
        Panel(summary, title="Bootstrapper", border_style="cyan"),
        Panel(performance, border_style="green"),
        Panel(last_text, title="Latest Result", border_style="yellow"),
        Panel(failures, title="Failure Reasons", border_style="red"),
    )


def main() -> int:
    args = parse_args()
    if args.workers is not None and args.workers < 1:
        raise SystemExit("--workers must be at least 1")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "progress.json"
    live_failures_path = output_dir / "failed_cases_live.jsonl"
    failure_state_path = output_dir / "failure_state.json"
    memory_path = output_dir / "bootstrap_memory.json"
    case_output_dir = output_dir / "case_outputs"
    failed_cases_path = output_dir / "failed_cases.jsonl"

    runtime = get_settings().model_copy(
        update={
            "use_mock_llm": False,
            "use_mock_tools": False,
            "openai_stream": False,
            "openai_timeout_seconds": args.timeout_seconds,
            "openai_max_retries": args.llm_retries,
        }
    )
    if not runtime.openai_api_key:
        raise SystemExit("OPENAI_API_KEY is empty; configure .env before bootstrap.")

    evolver_updates: dict[str, Any] = {
        "bootstrap_max_records": args.max_records,
        "bootstrap_output_memory_path": memory_path,
        "bootstrap_case_output_dir": case_output_dir,
        "bootstrap_failed_cases_path": failed_cases_path,
        "bootstrap_resume": True,
        "bootstrap_enable_tool_use": not args.disable_tools,
    }
    if args.workers is not None:
        evolver_updates["bootstrap_max_workers"] = args.workers
    evolver = get_evolver_settings().model_copy(update=evolver_updates)

    started = time.perf_counter()
    token_usage_baseline = get_llm_token_usage_stats()
    durations: deque[tuple[int, str, float]] = deque(maxlen=5)
    duration_total = 0.0
    duration_count = 0
    failure_state = _load_failure_state(failure_state_path, failed_cases_path)
    failure_reasons: Counter[str] = Counter(
        f"{item.get('last_error_type') or 'BootstrapError'}: "
        f"{str(item.get('last_error') or 'unknown failure').replace(chr(10), ' ')[:300]}"
        for item in failure_state.values()
    )
    current_event: dict[str, Any] = {
        "total_cases": 0,
        "completed_cases": 0,
        "successful_cases": 0,
        "failed_cases": 0,
        "skipped_cases": 0,
        "resumed_cases": 0,
        "last_result": None,
    }

    def report(event: dict[str, Any]) -> None:
        nonlocal current_event, duration_total, duration_count
        current_event = event
        last = event.get("last_result")
        if last is not None:
            duration = last.get("elapsed_seconds")
            if isinstance(duration, (int, float)):
                duration_value = float(duration)
                durations.append((int(last.get("index", -1)), str(last.get("status")), duration_value))
                duration_total += duration_value
                duration_count += 1
            index_key = str(last.get("index"))
            if last.get("status") == "failed":
                reason_key = f"{last.get('error_type') or 'BootstrapError'}: {_short_error(last)}"
                failure_reasons[reason_key] += 1
                previous_attempts = int(failure_state.get(index_key, {}).get("attempts", 0))
                failure_state[index_key] = {
                    "attempts": previous_attempts + 1,
                    "last_error_type": last.get("error_type"),
                    "last_error": last.get("error"),
                    "last_failed_at": datetime.now(UTC).isoformat(),
                    "unresolved": True,
                }
                with live_failures_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(last, ensure_ascii=True) + "\n")
            elif index_key in failure_state:
                failure_state[index_key]["unresolved"] = False
                failure_state[index_key]["resolved_at"] = datetime.now(UTC).isoformat()

        _write_json(
            progress_path,
            {
                "updated_at": datetime.now(UTC).isoformat(),
                **event,
                "average_current_run_seconds": duration_total / duration_count if duration_count else None,
                "recent_five_current_run": [
                    {"index": index, "status": status, "elapsed_seconds": duration}
                    for index, status, duration in durations
                ],
                "failure_reason_counts": dict(failure_reasons.most_common()),
                "unresolved_failed_cases": sum(1 for item in failure_state.values() if item.get("unresolved")),
                "historical_failed_cases": len(failure_state),
            },
        )
        _write_json(
            failure_state_path,
            {
                "updated_at": datetime.now(UTC).isoformat(),
                "failures": failure_state,
            },
        )
        if args.plain:
            total = max(int(event["total_cases"]), 1)
            print(
                f"[{event['completed_cases']}/{event['total_cases']} {event['completed_cases'] / total:.1%}] "
                f"success={event['successful_cases']} failed={event['failed_cases']} skipped={event['skipped_cases']}",
                flush=True,
            )
        else:
            live.update(
                _dashboard(
                    event=current_event,
                    started=started,
                    durations=durations,
                    average_duration=duration_total / duration_count if duration_count else None,
                    failure_reasons=failure_reasons,
                    failure_state=failure_state,
                    dataset_name=args.dataset_name,
                    workers=evolver.bootstrap_max_workers,
                    tools_enabled=evolver.bootstrap_enable_tool_use,
                )
            )

    initial_dashboard = _dashboard(
        event=current_event,
        started=started,
        durations=durations,
        average_duration=None,
        failure_reasons=failure_reasons,
        failure_state=failure_state,
        dataset_name=args.dataset_name,
        workers=evolver.bootstrap_max_workers,
        tools_enabled=evolver.bootstrap_enable_tool_use,
    )
    with Live(initial_dashboard, refresh_per_second=4, transient=False) as live:
        result = LabelDrivenBootstrapper(
            settings=evolver,
            llm_client=LLMClient(settings=runtime),
            tool_registry=default_clinical_tool_registry(),
        ).build(
            records_path=args.records_path,
            dataset_name=args.dataset_name,
            learning_split=args.split,
            output_memory_path=memory_path,
            progress_callback=report,
        )

    final_report = {
        "completed_at": datetime.now(UTC).isoformat(),
        "result": result.model_dump(mode="json"),
        "failure_reason_counts": dict(failure_reasons.most_common()),
        "unresolved_failed_cases": sum(1 for item in failure_state.values() if item.get("unresolved")),
        "historical_failed_cases": len(failure_state),
        "average_current_run_seconds": duration_total / duration_count if duration_count else None,
        "recent_five_current_run": [
            {"index": index, "status": status, "elapsed_seconds": duration}
            for index, status, duration in durations
        ],
        "progress_path": str(progress_path),
        "live_failures_path": str(live_failures_path),
        "token_usage": _token_usage_since(token_usage_baseline),
    }
    _write_json(output_dir / "final_report.json", final_report)
    print(json.dumps(final_report, ensure_ascii=True, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
