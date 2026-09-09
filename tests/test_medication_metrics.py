from __future__ import annotations

import numpy as np
import pytest

from clinical_agent.evaluation.medication_metrics import evaluate_medication_predictions


def test_metrics_use_patient_macro_average() -> None:
    ddi = np.zeros((3, 3), dtype=int)
    ddi[0, 1] = ddi[1, 0] = 1
    result = evaluate_medication_predictions(
        [
            {
                "index": 10,
                "predicted_medications": ["A", "B"],
                "ground_truth_medications": ["A", "C"],
            },
            {
                "index": 11,
                "predicted_medications": ["C"],
                "ground_truth_medications": ["C"],
            },
        ],
        name_to_index={"a": 0, "b": 1, "c": 2},
        ddi_adjacency=ddi,
    )

    assert result["jaccard"] == pytest.approx((1 / 3 + 1) / 2)
    assert result["f1"] == pytest.approx(0.75)
    assert result["precision"] == pytest.approx(0.75)
    assert result["recall"] == pytest.approx(0.75)
    assert result["ddi_rate"] == pytest.approx(0.5)
    assert result["avg_med"] == pytest.approx(1.5)
    assert result["average_predicted_medications"] == pytest.approx(1.5)


def test_metrics_reject_out_of_vocabulary_predictions() -> None:
    with pytest.raises(ValueError, match="outside the dataset vocabulary"):
        evaluate_medication_predictions(
            [
                {
                    "index": 3,
                    "predicted_medications": ["unknown"],
                    "ground_truth_medications": ["known"],
                }
            ],
            name_to_index={"known": 0},
            ddi_adjacency=np.zeros((1, 1), dtype=int),
        )
