#!/usr/bin/env python3
"""Convert public EvoMedAgent artifacts into the JSON layout expected by ARMR."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np


def _vocabulary(value: Any) -> dict[str, Any]:
    if hasattr(value, "idx2word") and hasattr(value, "word2idx"):
        return {
            "idx2word": {str(key): item for key, item in value.idx2word.items()},
            "word2idx": {str(key): int(item) for key, item in value.word2idx.items()},
        }
    if isinstance(value, dict):
        return value
    raise TypeError(f"Unsupported vocabulary type: {type(value).__name__}")


def _load_records(path: Path) -> list[list[dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def _dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    records = _load_records(args.agent_input_dir / "records_final_final.jsonl")
    vocabularies = _load_pickle(args.agent_input_dir / "voc_final.pkl")
    vocab = {key: _vocabulary(vocabularies[key]) for key in ("diag_voc", "pro_voc", "med_voc")}
    converted: list[list[list[list[int]]]] = []
    for patient_index, patient in enumerate(records):
        converted_patient: list[list[list[int]]] = []
        for visit_index, visit in enumerate(patient):
            try:
                converted_patient.append(
                    [
                        [vocab["diag_voc"]["word2idx"][str(item[0])] for item in visit["diagnosis_codes"]],
                        [vocab["pro_voc"]["word2idx"][str(item[0])] for item in visit["procedure_codes"]],
                        [vocab["med_voc"]["word2idx"][str(item)] for item in visit["medications"]],
                    ]
                )
            except KeyError as exc:
                raise ValueError(
                    f"Vocabulary mismatch at patient {patient_index}, visit {visit_index}: {exc}"
                ) from exc
        converted.append(converted_patient)

    ddi = np.asarray(_load_pickle(args.agent_input_dir / "ddi_A_final.pkl"), dtype=int)
    ehr = np.asarray(_load_pickle(args.agent_input_dir / "ehr_adj_final.pkl"), dtype=int)
    _dump_json(args.output_dir / "records_final.json", converted)
    _dump_json(args.output_dir / "voc_final.json", vocab)
    _dump_json(args.output_dir / "ddi_A_final.json", ddi.tolist())
    _dump_json(args.output_dir / "ehr.json", ehr.tolist())
    print(f"Prepared ARMR input for {len(records):,} patients in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
