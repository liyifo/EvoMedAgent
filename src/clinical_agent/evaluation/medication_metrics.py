from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import dill
import numpy as np


def load_medication_evaluation_resources(
    vocabulary_path: Path,
    ddi_path: Path,
) -> tuple[dict[str, int], np.ndarray]:
    """Load the dataset medication vocabulary and binary DDI adjacency matrix."""

    with vocabulary_path.open("rb") as handle:
        vocabulary = dill.load(handle)
    medication_vocabulary = vocabulary["med_voc"]
    index_to_name = medication_vocabulary.idx2word
    if isinstance(index_to_name, dict):
        items = index_to_name.items()
    else:
        items = enumerate(index_to_name)
    name_to_index = {str(name).casefold(): int(index) for index, name in items}

    with ddi_path.open("rb") as handle:
        ddi_adjacency = np.asarray(dill.load(handle))
    expected_shape = (len(name_to_index), len(name_to_index))
    if ddi_adjacency.shape != expected_shape:
        raise ValueError(
            f"DDI matrix shape {ddi_adjacency.shape} does not match medication "
            f"vocabulary size {len(name_to_index)}"
        )
    if not set(np.unique(ddi_adjacency)).issubset({0, 1}):
        raise ValueError("DDI adjacency matrix must contain only 0 and 1")
    return name_to_index, ddi_adjacency


def evaluate_medication_predictions(
    cases: Iterable[dict[str, Any]],
    *,
    name_to_index: dict[str, int],
    ddi_adjacency: np.ndarray,
) -> dict[str, Any]:
    """Compute patient-macro Jaccard, F1, and DDI rate."""

    per_case: list[dict[str, Any]] = []
    for case in cases:
        index = int(case["index"])
        predicted_ids = _medication_ids(
            case.get("predicted_medications", []),
            name_to_index=name_to_index,
            case_index=index,
            field_name="predicted_medications",
        )
        reference_ids = _medication_ids(
            case.get("ground_truth_medications", []),
            name_to_index=name_to_index,
            case_index=index,
            field_name="ground_truth_medications",
        )

        intersection_size = len(predicted_ids & reference_ids)
        union_size = len(predicted_ids | reference_ids)
        precision = intersection_size / len(predicted_ids) if predicted_ids else 0.0
        recall = intersection_size / len(reference_ids) if reference_ids else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        jaccard = intersection_size / union_size if union_size else 1.0

        pairs = list(combinations(sorted(predicted_ids), 2))
        ddi_pair_count = sum(
            int(ddi_adjacency[first, second] == 1) for first, second in pairs
        )
        ddi_rate = ddi_pair_count / len(pairs) if pairs else 0.0
        per_case.append(
            {
                "index": index,
                "predicted_medication_count": len(predicted_ids),
                "ground_truth_medication_count": len(reference_ids),
                "true_positive_count": intersection_size,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "jaccard": jaccard,
                "ddi_pair_count": ddi_pair_count,
                "predicted_pair_count": len(pairs),
                "ddi_rate": ddi_rate,
            }
        )

    if not per_case:
        raise ValueError("No prediction cases were provided for evaluation")

    count = len(per_case)
    average_predicted_medications = (
        sum(item["predicted_medication_count"] for item in per_case) / count
    )
    return {
        "patient_count": count,
        "aggregation": "patient_macro_average",
        "empty_set_policy": {
            "precision": "0 when no medication is predicted",
            "recall": "0 when the ground-truth set is empty",
            "f1": "0 when precision plus recall is 0",
            "jaccard": "1 only when both sets are empty",
            "ddi_rate": "0 when fewer than two medications are predicted",
        },
        "jaccard": _mean(per_case, "jaccard"),
        "f1": _mean(per_case, "f1"),
        "precision": _mean(per_case, "precision"),
        "recall": _mean(per_case, "recall"),
        "ddi_rate": _mean(per_case, "ddi_rate"),
        "avg_med": average_predicted_medications,
        "average_predicted_medications": average_predicted_medications,
        "per_case": per_case,
    }


def _medication_ids(
    names: Iterable[Any],
    *,
    name_to_index: dict[str, int],
    case_index: int,
    field_name: str,
) -> set[int]:
    ids: set[int] = set()
    unknown: list[str] = []
    for raw_name in names:
        name = str(raw_name).strip()
        if not name:
            continue
        medication_id = name_to_index.get(name.casefold())
        if medication_id is None:
            unknown.append(name)
        else:
            ids.add(medication_id)
    if unknown:
        raise ValueError(
            f"case {case_index} {field_name} contains medication(s) outside the "
            f"dataset vocabulary: {unknown}"
        )
    return ids


def _mean(items: list[dict[str, Any]], key: str) -> float:
    return sum(float(item[key]) for item in items) / len(items)
