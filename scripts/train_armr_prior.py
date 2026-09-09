#!/usr/bin/env python3
"""Train the ARMR prior on train patients and select its checkpoint on validation."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _multihot(indices: list[int], size: int, device: torch.device) -> torch.Tensor:
    value = torch.zeros(size, dtype=torch.float32, device=device)
    if indices:
        value[torch.tensor(indices, dtype=torch.long, device=device)] = 1
    return value


def _sample(
    patient: list[list[list[int]]],
    target: int,
    sizes: tuple[int, int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    history = patient[: target + 1]
    diagnosis = torch.stack([_multihot(visit[0], sizes[0], device) for visit in history]).flip(0)
    procedure = torch.stack([_multihot(visit[1], sizes[1], device) for visit in history]).flip(0)
    medication = torch.stack([_multihot(visit[2], sizes[2], device) for visit in history]).flip(0)
    label = medication[0].clone()
    medication[0].zero_()
    return diagnosis, procedure, medication, label


def _sample_specs(records: list[Any], indices: range, *, all_visits: bool) -> list[tuple[int, int]]:
    return [
        (patient_index, visit_index)
        for patient_index in indices
        for visit_index in (
            range(len(records[patient_index]))
            if all_visits
            else [len(records[patient_index]) - 1]
        )
    ]


def _batches(
    records: list[Any],
    specs: list[tuple[int, int]],
    sizes: tuple[int, int, int],
    device: torch.device,
    batch_size: int,
    *,
    shuffle: bool,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    grouped: dict[int, list[tuple[int, int]]] = {}
    for patient_index, visit_index in specs:
        grouped.setdefault(visit_index + 1, []).append((patient_index, visit_index))
    result = []
    for values in grouped.values():
        if shuffle:
            random.shuffle(values)
        for start in range(0, len(values), batch_size):
            samples = [
                _sample(records[patient], visit, sizes, device)
                for patient, visit in values[start : start + batch_size]
            ]
            result.append(tuple(torch.stack([sample[position] for sample in samples]) for position in range(4)))
    if shuffle:
        random.shuffle(result)
    return result


def _jaccard(model: torch.nn.Module, batches: list[Any], threshold: float) -> float:
    scores = []
    model.eval()
    with torch.no_grad():
        for diagnosis, procedure, medication, label in batches:
            prediction = torch.sigmoid(model(diagnosis, procedure, medication)) >= threshold
            truth = label.bool()
            intersection = (prediction & truth).sum(dim=1).float()
            union = (prediction | truth).sum(dim=1).clamp(min=1).float()
            scores.extend((intersection / union).cpu().tolist())
    return float(np.mean(scores)) if scores else 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--armr-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=56)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--history-visits", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--validation-threshold", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1203)
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    code_dir = (args.armr_root / "code").resolve()
    sys.path.insert(0, str(code_dir))
    from net_mynet import MyNet  # type: ignore[import-not-found]

    records = _load(args.data_dir / "records_final.json")
    vocab = _load(args.data_dir / "voc_final.json")
    ddi = np.asarray(_load(args.data_dir / "ddi_A_final.json"), dtype=np.float32)
    sizes = tuple(len(vocab[key]["idx2word"]) for key in ("diag_voc", "pro_voc", "med_voc"))
    train_stop, validation_stop = int(len(records) * 0.66), int(len(records) * 0.83)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    ehr = np.zeros((sizes[2], sizes[2]), dtype=np.float32)
    for patient in records[:train_stop]:
        for visit in patient:
            for position, left in enumerate(visit[2]):
                for right in visit[2][position + 1 :]:
                    ehr[left, right] = ehr[right, left] = 1
    model = MyNet(
        emb_dim=args.embedding_dim,
        k=args.history_visits,
        voc_size=sizes,
        ehr_adj=torch.tensor(ehr, device=device),
        ddi_adj=torch.tensor(ddi, device=device),
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, betas=(0.9, 0.999), weight_decay=1e-6
    )
    train_specs = _sample_specs(records, range(train_stop), all_visits=True)
    validation_specs = _sample_specs(
        records, range(train_stop, validation_stop), all_visits=False
    )
    validation_batches = _batches(
        records, validation_specs, sizes, device, 256, shuffle=False
    )

    best_score, best_state, stale = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for diagnosis, procedure, medication, label in _batches(
            records, train_specs, sizes, device, args.batch_size, shuffle=True
        ):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(diagnosis, procedure, medication), label
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        score = _jaccard(model, validation_batches, args.validation_threshold)
        print(
            f"epoch={epoch:03d} train_loss={np.mean(losses):.6f} val_jaccard={score:.6f}",
            flush=True,
        )
        if score > best_score:
            best_score, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if args.patience > 0 and stale >= args.patience:
                break
    if best_state is None:
        raise ValueError("Training produced no checkpoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.output)
    print(f"Saved train-only ARMR prior: {args.output} (val Jaccard={best_score:.6f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
