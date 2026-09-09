"""Validate and register a leakage-safe ARMR medication-prior artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import dill
import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_code(value: Any) -> str:
    return str(value).strip().rstrip(".")


def _pipeline_records(path: Path) -> list[Any]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _armr_vocabulary(path: Path) -> dict[str, dict[str, int]]:
    payload = _read_json(path)
    result: dict[str, dict[str, int]] = {}
    for key in ("diag_voc", "pro_voc", "med_voc"):
        raw = payload[key]["idx2word"]
        values = raw.values() if isinstance(raw, dict) else raw
        result[key] = {_normalize_code(value): index for index, value in enumerate(values)}
    return result


def _convert_pipeline_visit(visit: dict[str, Any], vocabulary: dict[str, dict[str, int]]) -> list[list[int]]:
    return [
        [vocabulary["diag_voc"][_normalize_code(item[0])] for item in visit.get("diagnosis_codes", [])],
        [vocabulary["pro_voc"][_normalize_code(item[0])] for item in visit.get("procedure_codes", [])],
        [
            vocabulary["med_voc"][_normalize_code(item)]
            for item in (visit.get("medications") or visit.get("drug_names") or [])
        ],
    ]


def _validate_alignment(
    *,
    pipeline_records_path: Path,
    armr_records_path: Path,
    vocabulary_path: Path,
    logits_path: Path,
    metadata_path: Path,
) -> tuple[int, int]:
    pipeline = _pipeline_records(pipeline_records_path)
    armr_records = _read_json(armr_records_path)
    if len(pipeline) != len(armr_records):
        raise ValueError(
            f"record count mismatch: pipeline={len(pipeline)} armr={len(armr_records)}"
        )
    vocabulary = _armr_vocabulary(vocabulary_path)
    for index, patient in enumerate(pipeline):
        converted = [
            _convert_pipeline_visit(visit, vocabulary)
            for visit in patient
        ]
        if converted != armr_records[index]:
            raise ValueError(f"ARMR record alignment mismatch at patient index {index}")

    with logits_path.open("rb") as handle:
        logits = np.asarray(dill.load(handle), dtype=np.float32)
    medication_count = len(vocabulary["med_voc"])
    if logits.shape != (len(pipeline), medication_count):
        raise ValueError(
            f"logits shape mismatch: got {logits.shape}, expected "
            f"({len(pipeline)}, {medication_count})"
        )
    if not np.isfinite(logits).all():
        raise ValueError("ARMR logits contain non-finite values")

    metadata = _read_json(metadata_path)
    if metadata.get("representation") != "output_logits":
        raise ValueError("ARMR artifact is not an output_logits representation")
    if metadata.get("input_construction", "").casefold().find("masked") < 0:
        raise ValueError("ARMR metadata does not document masked current-visit medications")
    if metadata.get("ehr_source") != "train":
        raise ValueError("ARMR metadata must declare ehr_source=train")
    if int(metadata.get("patients", -1)) != len(pipeline):
        raise ValueError("ARMR metadata patient count does not match records")
    return len(pipeline), medication_count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("MIMIC-III", "MIMIC-IV"), required=True)
    parser.add_argument("--pipeline-records", type=Path, required=True)
    parser.add_argument("--armr-records", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--logits", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = [
        args.pipeline_records,
        args.armr_records,
        args.vocabulary,
        args.logits,
        args.metadata,
        args.weights,
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing ARMR provenance input(s): {missing}")
    patient_count, medication_count = _validate_alignment(
        pipeline_records_path=args.pipeline_records,
        armr_records_path=args.armr_records,
        vocabulary_path=args.vocabulary,
        logits_path=args.logits,
        metadata_path=args.metadata,
    )
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name, path in (
        ("logits", args.logits),
        ("metadata", args.metadata),
        ("weights", args.weights),
        ("armr_records", args.armr_records),
        ("vocabulary", args.vocabulary),
        ("pipeline_records", args.pipeline_records),
    ):
        resolved = path.resolve()
        artifacts[name] = {
            "path": str(Path(os.path.relpath(resolved, output.parent))),
            "sha256": _sha256(resolved),
        }
    payload = {
        "contract_version": 1,
        "dataset_name": args.dataset,
        "patient_count": patient_count,
        "split_policy": "sequential_66_17_17",
        "training_index_start": 0,
        "training_index_end_exclusive": int(patient_count * 0.66),
        "validation_index_start": int(patient_count * 0.66),
        "validation_index_end_exclusive": int(patient_count * 0.83),
        "test_index_start": int(patient_count * 0.83),
        "test_index_end_exclusive": patient_count,
        "current_visit_medications_masked": True,
        "ehr_source": "train",
        "medication_count": medication_count,
        "inference_features": [
            "current_visit_diagnoses",
            "current_visit_procedures",
            "prior_visit_diagnoses",
            "prior_visit_procedures",
            "prior_visit_medications",
        ],
        "artifacts": artifacts,
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(f"Validated and registered ARMR provenance: {output}")
    print(f"patients={patient_count} medications={medication_count} ehr_source=train")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
