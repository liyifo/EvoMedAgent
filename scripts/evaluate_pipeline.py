from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from clinical_agent.data.loaders import resolve_records_path  # noqa: E402

from pipeline.runner import (  # noqa: E402
    DATASET_CONFIG,
    _dataset_slug,
    _split_indices,
    evaluate_stage_predictions,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate saved medication predictions without calling an LLM."
    )
    parser.add_argument("--dataset", choices=tuple(DATASET_CONFIG), required=True)
    parser.add_argument("--output-version", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--stage", choices=("subplan", "audit"), required=True)
    parser.add_argument(
        "--loop-index",
        type=int,
        default=None,
        help="One-based audit loop index; required only when --stage audit.",
    )
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/pipeline"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.stage == "audit":
        if args.loop_index is None or args.loop_index < 1:
            raise SystemExit("--loop-index >= 1 is required when --stage audit")
        marker = f"audit_{args.loop_index}"
    else:
        if args.loop_index is not None:
            raise SystemExit("--loop-index is valid only when --stage audit")
        marker = "subplan"
    if args.max_records is not None and args.max_records < 1:
        raise SystemExit("--max-records must be at least 1")

    record_count = _record_count(
        resolve_records_path(DATASET_CONFIG[args.dataset]["records_path"])
    )
    patient_indices = _split_indices(record_count, args.split)
    if args.max_records is not None:
        patient_indices = patient_indices[: args.max_records]
    output_dir = (
        args.output_root
        / _dataset_slug(args.dataset)
        / args.output_version
        / args.split
    )
    try:
        result = evaluate_stage_predictions(
            dataset_name=args.dataset,
            split=args.split,
            output_dir=output_dir,
            marker=marker,
            patient_indices=patient_indices,
        )
    except Exception as exc:
        raise SystemExit(f"Evaluation failed: {type(exc).__name__}: {exc}") from exc

    print(f"Stage: {marker}")
    print(f"Patients: {result['patient_count']}")
    print(f"Jaccard: {result['jaccard']:.6f}")
    print(f"F1: {result['f1']:.6f}")
    print(f"DDI Rate: {result['ddi_rate']:.6f}")
    print(f"Saved: {output_dir / 'metrics' / f'{marker}.json'}")
    return 0


def _record_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


if __name__ == "__main__":
    raise SystemExit(main())
