from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from clinical_agent.data.preprocess import Vocabulary


# Tests are hermetic by default; individual client tests opt into non-mock mode
# with explicit Settings objects and patched transports.
os.environ["USE_MOCK_LLM"] = "true"


@pytest.fixture(autouse=True)
def public_test_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the public test suite independent of restricted MIMIC artifacts."""

    from clinical_agent.data import loaders

    repository_root = Path(__file__).resolve().parents[1]
    records_path = repository_root / "data" / "examples" / "synthetic_records.jsonl"
    vocabulary_path = tmp_path / "voc_final.pkl"
    ddi_path = tmp_path / "ddi_A_final.pkl"
    medication_vocabulary = Vocabulary()
    medication_vocabulary.add_many(("Example drug A", "Example drug B"))
    with vocabulary_path.open("wb") as handle:
        pickle.dump({"med_voc": medication_vocabulary}, handle)
    with ddi_path.open("wb") as handle:
        pickle.dump(np.zeros((2, 2), dtype=np.int8), handle)

    original_resolver = loaders.resolve_records_path

    def resolve_public_fixture(path: str | Path) -> Path:
        requested = Path(path)
        if requested.name in {"records_final_final.jsonl", "records_final_with_summary.pkl"}:
            return records_path
        if requested.name == "voc_final.pkl":
            return vocabulary_path
        if requested.name == "ddi_A_final.pkl":
            return ddi_path
        return original_resolver(path)

    monkeypatch.setattr(loaders, "resolve_records_path", resolve_public_fixture)
