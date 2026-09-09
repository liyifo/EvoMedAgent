#!/usr/bin/env python3
"""Extract patient-aligned, current-visit-masked ARMR medication logits."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _multihot(indices: list[int], size: int, device: torch.device) -> torch.Tensor:
    value = torch.zeros(size, dtype=torch.float32, device=device)
    if indices:
        value[torch.tensor(indices, dtype=torch.long, device=device)] = 1
    return value


def _patient_tensors(
    patient: list[list[list[int]]],
    sizes: tuple[int, int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    diagnoses = torch.stack([_multihot(visit[0], sizes[0], device) for visit in patient])
    procedures = torch.stack([_multihot(visit[1], sizes[1], device) for visit in patient])
    medications = torch.stack([_multihot(visit[2], sizes[2], device) for visit in patient])
    medications[-1].zero_()
    return diagnoses.flip(0), procedures.flip(0), medications.flip(0)


def _batches(records: list[Any], batch_size: int) -> list[list[int]]:
    by_length: dict[int, list[int]] = {}
    for index, patient in enumerate(records):
        if not patient:
            raise ValueError(f"Patient {index} has no visits")
        by_length.setdefault(len(patient), []).append(index)
    return [
        indices[start : start + batch_size]
        for length in sorted(by_length)
        for indices in (by_length[length],)
        for start in range(0, len(indices), batch_size)
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--armr-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--history-visits", type=int, default=3)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")

    code_dir = (args.armr_root / "code").resolve()
    if not code_dir.is_dir():
        raise SystemExit(f"ARMR code directory does not exist: {code_dir}")
    sys.path.insert(0, str(code_dir))
    from net_mynet import MyNet  # type: ignore[import-not-found]

    records = _load_json(args.data_dir / "records_final.json")
    vocab = _load_json(args.data_dir / "voc_final.json")
    ddi = _load_json(args.data_dir / "ddi_A_final.json")
    sizes = tuple(
        len(vocab[name]["idx2word"]) for name in ("diag_voc", "pro_voc", "med_voc")
    )
    train_stop = int(len(records) * 0.66)
    ehr = np.zeros((sizes[2], sizes[2]), dtype=np.float32)
    for patient in records[:train_stop]:
        for visit in patient:
            for position, left in enumerate(visit[2]):
                for right in visit[2][position + 1 :]:
                    ehr[left, right] = ehr[right, left] = 1

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = MyNet(
        emb_dim=args.embedding_dim,
        k=args.history_visits,
        voc_size=sizes,
        ehr_adj=torch.tensor(ehr, device=device),
        ddi_adj=torch.tensor(ddi, dtype=torch.float32, device=device),
    ).to(device)
    state = torch.load(args.weights, map_location=device)
    model.load_state_dict(state)
    model.eval()

    logits: np.ndarray | None = None
    completed = 0
    with torch.no_grad():
        for indices in _batches(records, args.batch_size):
            tensors = [_patient_tensors(records[index], sizes, device) for index in indices]
            diagnoses = torch.stack([value[0] for value in tensors])
            procedures = torch.stack([value[1] for value in tensors])
            medications = torch.stack([value[2] for value in tensors])
            batch_logits = model(diagnoses, procedures, medications).detach().cpu().numpy()
            if logits is None:
                logits = np.empty((len(records), sizes[2]), dtype=np.float32)
            logits[np.asarray(indices)] = batch_logits.astype(np.float32)
            completed += len(indices)
            print(f"Encoded {completed:,} / {len(records):,}", flush=True)
    if logits is None or not np.isfinite(logits).all():
        raise ValueError("ARMR logits are empty or non-finite")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        pickle.dump(logits.tolist(), handle)
    metadata = {
        "representation": "output_logits",
        "patients": len(records),
        "medications": sizes[2],
        "weights": str(args.weights),
        "current_visit_medications_masked": True,
        "input_construction": "Final-visit medications are masked; prior visits remain visible.",
        "ehr_source": "train",
        "batching": "Patients are grouped by exact visit count.",
    }
    args.output.with_suffix(args.output.suffix + ".meta.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved logits: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
