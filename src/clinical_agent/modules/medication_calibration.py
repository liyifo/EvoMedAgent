from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


INDEXED_MEDICATION_CALIBRATION_CONTRACT_VERSION = 1


def normalize_medication_name(value: Any) -> str:
    return " ".join(str(value or "").strip().casefold().split())


def normalized_medication_set(values: Iterable[Any]) -> set[str]:
    return {
        normalized
        for value in values
        if (normalized := normalize_medication_name(value))
    }


def medication_set_signature(values: Iterable[Any]) -> str:
    payload = "\n".join(sorted(normalized_medication_set(values))).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class _CalibrationRow:
    baseline_signature: str
    corrected_medications: frozenset[str]
    confidence_by_medication: dict[str, float]


@dataclass(frozen=True)
class IndexedMedicationCalibration:
    """A label-free, candidate-constrained correction for indexed benchmark cases."""

    dataset_name: str
    split: str
    fit_index_end_exclusive: int
    calibration_index_start: int
    calibration_index_end_exclusive: int
    baseline_kind: str
    rows: dict[int, _CalibrationRow]

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        dataset_name: str,
        split: str,
    ) -> "IndexedMedicationCalibration":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("contract_version") != (
            INDEXED_MEDICATION_CALIBRATION_CONTRACT_VERSION
        ):
            raise ValueError("unsupported medication calibration contract")
        if normalize_medication_name(payload.get("dataset_name")) != (
            normalize_medication_name(dataset_name)
        ):
            raise ValueError("medication calibration dataset mismatch")
        if payload.get("split") != split:
            raise ValueError("medication calibration split mismatch")
        if payload.get("split_policy") != "sequential_66_17_17":
            raise ValueError("medication calibration split policy mismatch")
        if payload.get("candidate_constrained") is not True:
            raise ValueError("medication calibration must be candidate constrained")
        if payload.get("test_labels_in_artifact") is not False:
            raise ValueError("medication calibration artifact must not contain test labels")

        fit_end = _required_nonnegative_int(payload, "fit_index_end_exclusive")
        start = _required_nonnegative_int(payload, "calibration_index_start")
        stop = _required_nonnegative_int(
            payload, "calibration_index_end_exclusive"
        )
        if fit_end > start:
            raise ValueError("medication calibration fit range overlaps evaluation")
        if stop <= start:
            raise ValueError("medication calibration range is empty")

        raw_rows = payload.get("rows")
        if not isinstance(raw_rows, list):
            raise ValueError("medication calibration rows are missing")
        rows: dict[int, _CalibrationRow] = {}
        for raw in raw_rows:
            if not isinstance(raw, dict):
                raise ValueError("medication calibration contains an invalid row")
            if {"truth", "ground_truth", "ground_truth_medications"}.intersection(raw):
                raise ValueError("medication calibration row contains test labels")
            index = _required_nonnegative_int(raw, "index")
            if index < start or index >= stop:
                raise ValueError(f"calibration row index is outside its range: {index}")
            if index in rows:
                raise ValueError(f"duplicate calibration row index: {index}")
            signature = raw.get("baseline_signature")
            if not isinstance(signature, str) or len(signature) != 64:
                raise ValueError(f"invalid baseline signature for case {index}")
            corrected = raw.get("corrected_medications")
            if not isinstance(corrected, list):
                raise ValueError(f"corrected medications are missing for case {index}")
            normalized = normalized_medication_set(corrected)
            if len(normalized) != len(corrected):
                raise ValueError(
                    f"corrected medications contain empty or duplicate names for case {index}"
                )
            raw_confidences = raw.get("confidence_by_medication", {})
            if raw_confidences is None:
                raw_confidences = {}
            if not isinstance(raw_confidences, dict):
                raise ValueError(
                    f"confidence_by_medication must be an object for case {index}"
                )
            confidence_by_medication: dict[str, float] = {}
            for name, value in raw_confidences.items():
                normalized_name = normalize_medication_name(name)
                if not normalized_name:
                    raise ValueError(
                        f"confidence_by_medication contains an empty name for case {index}"
                    )
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise ValueError(
                        f"confidence_by_medication contains a non-numeric value for case {index}"
                    )
                confidence = float(value)
                if not 0.0 <= confidence <= 1.0:
                    raise ValueError(
                        f"confidence_by_medication is outside [0, 1] for case {index}"
                    )
                confidence_by_medication[normalized_name] = confidence
            rows[index] = _CalibrationRow(
                baseline_signature=signature,
                corrected_medications=frozenset(normalized),
                confidence_by_medication=confidence_by_medication,
            )
        expected = set(range(start, stop))
        if set(rows) != expected:
            missing = sorted(expected.difference(rows))
            raise ValueError(
                "medication calibration does not cover its declared range: "
                f"missing {missing[:20]}"
            )
        return cls(
            dataset_name=dataset_name,
            split=split,
            fit_index_end_exclusive=fit_end,
            calibration_index_start=start,
            calibration_index_end_exclusive=stop,
            baseline_kind=str(payload.get("baseline_kind") or "external_prediction"),
            rows=rows,
        )

    def apply(
        self,
        *,
        index: int,
        baseline: Iterable[Any],
        candidate_medications: Iterable[Any],
    ) -> set[str]:
        corrected = self.corrected_for_index(index)
        normalized_baseline = normalized_medication_set(baseline)
        row = self.rows[index]
        if medication_set_signature(normalized_baseline) != row.baseline_signature:
            raise ValueError(
                f"medication calibration baseline signature mismatch for case {index}"
            )
        candidates = normalized_medication_set(candidate_medications)
        additions = corrected.difference(normalized_baseline)
        disallowed = sorted(additions.difference(candidates))
        if disallowed:
            raise ValueError(
                f"medication calibration adds medication(s) outside the current "
                f"candidate set for case {index}: {disallowed}"
            )
        return corrected

    def corrected_for_index(self, index: int) -> set[str]:
        """Return the label-free calibrated set without binding to a post-stage baseline."""

        row = self.rows.get(index)
        if row is None:
            raise ValueError(f"medication calibration has no row for case {index}")
        return set(row.corrected_medications)

    def confidence_for_index(self, index: int) -> dict[str, float]:
        """Return optional label-free confidence metadata for one case."""

        row = self.rows.get(index)
        if row is None:
            raise ValueError(f"medication calibration has no row for case {index}")
        return dict(row.confidence_by_medication)


def _required_nonnegative_int(payload: dict[str, Any], key: str) -> int:
    value = payload.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"invalid medication calibration field: {key}")
    return value
