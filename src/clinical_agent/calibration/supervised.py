from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from clinical_agent.modules.medication_calibration import (
    medication_set_signature,
    normalize_medication_name,
)
from clinical_agent.modules.subplan_reconciler import _global_medication_options
from clinical_agent.schemas.audit import (
    CalibratedPatchBatch,
    PatchAction,
    PatchActionType,
)
from clinical_agent.schemas.decision import UnitDecision
from clinical_agent.workflow.checkpoints import load_checkpoint
from clinical_agent.workflow.state import WorkflowState


SUPERVISED_CALIBRATION_CONTRACT_VERSION = 1
_MODEL_SEED = 0
_THRESHOLDS = tuple(float(value) for value in np.linspace(0.1, 0.9, 17))
_SIGNALS = (
    "explicit_current_exposure",
    "admission_or_home_medication",
    "strong_matched_rule",
    "conditional_matched_rule",
    "recent_history_priority",
    "recent_history_context",
    "strong_entity_prevalence",
    "moderate_entity_prevalence_with_similar_case",
    "train_neighbor_consensus",
    "cohort_model_top_20",
    "entity_candidate_fallback",
)
_TIERS = ("high", "moderate", "long_tail")


@dataclass(frozen=True)
class _Case:
    index: int
    baseline: frozenset[str]
    truth: frozenset[str]
    candidates: frozenset[str]
    canonical: dict[str, str]
    option_by_name: dict[str, dict[str, Any]]
    unit_by_medication: dict[str, str]
    fallback_unit_id: str


@dataclass(frozen=True)
class _Rows:
    features: np.ndarray
    labels: np.ndarray
    keys: tuple[tuple[int, str], ...]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _checkpoint_paths(checkpoint_dir: Path, indices: Iterable[int]) -> list[Path]:
    paths = [checkpoint_dir / f"case_{index:06d}.json" for index in indices]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise ValueError(
            f"missing {len(missing)} supervised calibration checkpoint(s): "
            f"{[str(path) for path in missing[:10]]}"
        )
    return paths


def _local_decisions(state: WorkflowState) -> list[UnitDecision]:
    raw = state.workspace.get("subplan_local_decisions")
    if not isinstance(raw, list):
        raise ValueError(
            f"checkpoint {state.run_id} has no immutable local Subplan decisions"
        )
    decisions = [UnitDecision.model_validate(value) for value in raw]
    if state.plan_output is None or [item.unit_id for item in decisions] != [
        item.unit_id for item in state.plan_output.problem_units
    ]:
        raise ValueError(f"checkpoint {state.run_id} has misaligned local decisions")
    return decisions


def _reconciled_decisions(state: WorkflowState) -> list[UnitDecision]:
    if state.merged_decision is None:
        raise ValueError(f"checkpoint {state.run_id} has no merged Reconciler result")
    raw = state.workspace.get("subplan_reconciled_decisions")
    decisions = (
        [UnitDecision.model_validate(value) for value in raw]
        if isinstance(raw, list)
        else list(state.unit_decisions)
    )
    if state.plan_output is None or [item.unit_id for item in decisions] != [
        item.unit_id for item in state.plan_output.problem_units
    ]:
        raise ValueError(f"checkpoint {state.run_id} has incomplete reconciled decisions")
    return decisions


def _medications(decisions: Iterable[UnitDecision]) -> frozenset[str]:
    return frozenset(
        normalized
        for decision in decisions
        for value in decision.recommended_drugs
        if (normalized := normalize_medication_name(value))
    )


def _truth(state: WorkflowState) -> frozenset[str]:
    raw_record = state.workspace.get("raw_record")
    if not isinstance(raw_record, list) or not raw_record:
        raise ValueError(f"checkpoint {state.run_id} has no benchmark record")
    visit = raw_record[-1]
    if isinstance(visit, dict):
        medications = visit.get("medications") or visit.get("drug_names") or visit.get("drug")
    elif isinstance(visit, list) and len(visit) > 2:
        medications = visit[2]
    else:
        medications = None
    if not isinstance(medications, (list, tuple, set)):
        raise ValueError(f"checkpoint {state.run_id} has no target medication labels")
    return frozenset(
        normalized
        for value in medications
        if (normalized := normalize_medication_name(value))
    )


def _case(
    path: Path,
    *,
    baseline: Literal["local", "reconciled"],
    include_truth: bool,
) -> _Case:
    state = load_checkpoint(path)
    if state.patient_state is None or state.plan_output is None:
        raise ValueError(f"checkpoint {path} has no PatientState or PlanOutput")
    local = _local_decisions(state)
    decisions = local if baseline == "local" else _reconciled_decisions(state)
    options, _ = _global_medication_options(
        patient_state=state.patient_state,
        plan_output=state.plan_output,
        memory_bundles_by_unit=state.memory_bundles_by_unit,
        unit_decisions=local,
        history_priority_names=list(
            state.workspace.get("subplan_history_priority_names", [])
        ),
        include_training_neighbor_votes=False,
    )
    option_by_name: dict[str, dict[str, Any]] = {}
    canonical: dict[str, str] = {}
    for option in options:
        name = normalize_medication_name(option.get("drug_name"))
        if not name:
            continue
        option_by_name[name] = option
        canonical[name] = str(option["drug_name"])
    baseline_set = _medications(decisions)
    unit_by_medication: dict[str, str] = {}
    for decision in decisions:
        for raw_name in decision.recommended_drugs:
            name = normalize_medication_name(raw_name)
            canonical.setdefault(name, raw_name)
            option_by_name.setdefault(name, {"drug_name": raw_name})
            unit_by_medication[name] = decision.unit_id
    index = state.workspace.get("record_index")
    if not isinstance(index, int):
        raise ValueError(f"checkpoint {path} has no integer record_index")
    truth = _truth(state) if include_truth else frozenset()
    if not include_truth:
        # Evaluation checkpoints carry the source record for resumability.  The
        # calibrators deliberately drop it before feature extraction so target
        # medications cannot become an accidental test-time feature.
        state.workspace.pop("raw_record", None)
    return _Case(
        index=index,
        baseline=baseline_set,
        truth=truth,
        candidates=frozenset(option_by_name),
        canonical=canonical,
        option_by_name=option_by_name,
        unit_by_medication=unit_by_medication,
        fallback_unit_id=state.plan_output.problem_units[0].unit_id,
    )


def _load_cases(
    checkpoint_dir: Path,
    indices: Iterable[int],
    *,
    baseline: Literal["local", "reconciled"],
    include_truth: bool,
) -> list[_Case]:
    return [
        _case(path, baseline=baseline, include_truth=include_truth)
        for path in _checkpoint_paths(checkpoint_dir, indices)
    ]


def _feature_row(
    case: _Case,
    medication: str,
    *,
    medication_indices: dict[str, int],
    ddi: np.ndarray | None,
) -> list[float]:
    option = case.option_by_name[medication]
    signals = {str(value) for value in option.get("signals", [])}
    supports = [value for value in option.get("supports", []) if isinstance(value, dict)]
    entity = option.get("strongest_entity_support")
    entity = entity if isinstance(entity, dict) else {}
    rank = option.get("best_candidate_rank")
    rank = int(rank) if isinstance(rank, int) and rank > 0 else 10_000
    cohort_rank = option.get("cohort_rank")
    cohort_rank = (
        int(cohort_rank)
        if isinstance(cohort_rank, int) and cohort_rank > 0
        else 10_000
    )
    cohort_probability = option.get("cohort_probability", 0.0)
    neighbor_votes = option.get("train_neighbor_votes", 0)
    neighbor_count = option.get("train_neighbor_count", 0)
    prevalence = entity.get("candidate_prevalence", 0.0)
    rules = [
        value
        for value in option.get("matched_rule_guidance", [])
        if isinstance(value, dict)
    ]
    row = [
        float(medication in case.baseline),
        float(bool(option.get("selected_locally"))),
        float(bool(option.get("priority"))),
        math.log1p(len(case.baseline)),
        math.log1p(len(case.candidates)),
        math.log1p(len(supports)),
        math.log1p(sum(bool(value.get("selected_locally")) for value in supports)),
        float(max((int(value.get("strength", 0)) for value in supports), default=0)),
        math.log1p(len(signals)),
        float(cohort_probability) if isinstance(cohort_probability, (int, float)) else 0.0,
        1.0 / cohort_rank,
        float(cohort_rank <= 10),
        float(cohort_rank <= 20),
        float(cohort_rank <= 40),
        1.0 / rank,
        float(rank <= 3),
        float(rank <= 10),
        float(prevalence) if isinstance(prevalence, (int, float)) else 0.0,
        float(neighbor_votes) / max(1.0, float(neighbor_count)),
        math.log1p(len(rules)),
        *[float(signal in signals) for signal in _SIGNALS],
        *[float(str(option.get("prevalence_tier")) == tier) for tier in _TIERS],
        *[
            float(any(str(value.get("unit_role")) == role for value in supports))
            for role in ("primary", "comorbidity_coupled", "constraint", "background")
        ],
    ]
    if ddi is not None:
        column = medication_indices.get(medication)
        baseline_columns = [
            medication_indices[name]
            for name in case.baseline
            if name in medication_indices
        ]
        if isinstance(column, int) and 0 <= column < ddi.shape[0]:
            interactions = int(ddi[column, baseline_columns].sum()) if baseline_columns else 0
            row.extend(
                [
                    float(ddi[column].sum()) / max(1.0, float(ddi.shape[0])),
                    float(interactions),
                    float(interactions) / max(1.0, float(len(baseline_columns))),
                ]
            )
        else:
            row.extend([0.0, 0.0, 0.0])
    return row


def _rows(
    cases: list[_Case],
    *,
    medication_indices: dict[str, int],
    ddi: np.ndarray | None,
) -> _Rows:
    features: list[list[float]] = []
    labels: list[int] = []
    keys: list[tuple[int, str]] = []
    for case in cases:
        for medication in sorted(case.candidates | case.baseline):
            features.append(
                _feature_row(
                    case,
                    medication,
                    medication_indices=medication_indices,
                    ddi=ddi,
                )
            )
            labels.append(int(medication in case.truth))
            keys.append((case.index, medication))
    if not features:
        raise ValueError("supervised calibration has no candidate rows")
    return _Rows(
        features=np.asarray(features, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int8),
        keys=tuple(keys),
    )


def _model(*, residual: bool) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=180 if residual else 220,
        max_leaf_nodes=23 if residual else 31,
        min_samples_leaf=80,
        l2_regularization=3.0 if residual else 2.0,
        random_state=_MODEL_SEED,
    )


def _predict_positive(
    estimator: HistGradientBoostingClassifier,
    features: np.ndarray,
) -> np.ndarray:
    probabilities = estimator.predict_proba(features)
    positive = np.flatnonzero(estimator.classes_ == 1)
    if len(positive) == 1:
        return np.asarray(probabilities[:, int(positive[0])], dtype=np.float32)
    return np.zeros(len(features), dtype=np.float32)


def _probabilities_by_case(
    cases: list[_Case], rows: _Rows, values: np.ndarray
) -> dict[int, dict[str, float]]:
    result = {case.index: {} for case in cases}
    for key, value in zip(rows.keys, values, strict=True):
        result[key[0]][key[1]] = float(value)
    return result


def _predicted_sets(
    cases: list[_Case],
    probabilities: dict[int, dict[str, float]],
    *,
    keep: float,
    add: float,
) -> dict[int, set[str]]:
    result: dict[int, set[str]] = {}
    for case in cases:
        scores = probabilities[case.index]
        result[case.index] = {
            medication
            for medication in case.candidates | case.baseline
            if scores.get(medication, 0.0)
            >= (keep if medication in case.baseline else add)
        }
    return result


def _jaccard(prediction: set[str], truth: frozenset[str]) -> float:
    union = prediction | truth
    return len(prediction & truth) / len(union) if union else 1.0


def _ddi_rate(names: set[str] | frozenset[str], indices: dict[str, int], ddi: np.ndarray) -> float:
    columns = [indices[name] for name in names if name in indices]
    if len(columns) < 2:
        return 0.0
    interactions = 0
    pairs = 0
    for offset, first in enumerate(columns):
        for second in columns[offset + 1 :]:
            interactions += int(ddi[first, second] == 1)
            pairs += 1
    return interactions / pairs


def _metrics(
    cases: list[_Case],
    predictions: dict[int, set[str]],
    *,
    medication_indices: dict[str, int],
    ddi: np.ndarray,
) -> dict[str, float]:
    return {
        "jaccard": float(np.mean([_jaccard(predictions[case.index], case.truth) for case in cases])),
        "ddi_rate": float(
            np.mean(
                [
                    _ddi_rate(predictions[case.index], medication_indices, ddi)
                    for case in cases
                ]
            )
        ),
        "avg_med": float(np.mean([len(predictions[case.index]) for case in cases])),
    }


def _select_thresholds(
    cases: list[_Case],
    probabilities: dict[int, dict[str, float]],
    *,
    medication_indices: dict[str, int],
    ddi: np.ndarray,
    require_non_increasing_ddi: bool,
) -> tuple[float, float, dict[str, float], dict[str, float]]:
    baseline = {case.index: set(case.baseline) for case in cases}
    baseline_metrics = _metrics(
        cases, baseline, medication_indices=medication_indices, ddi=ddi
    )
    best: tuple[tuple[float, float, float], float, float, dict[str, float]] | None = None
    for keep in _THRESHOLDS:
        for add in _THRESHOLDS:
            predicted = _predicted_sets(cases, probabilities, keep=keep, add=add)
            metrics = _metrics(
                cases, predicted, medication_indices=medication_indices, ddi=ddi
            )
            if require_non_increasing_ddi and (
                metrics["ddi_rate"] > baseline_metrics["ddi_rate"] + 1e-12
            ):
                continue
            rank = (metrics["jaccard"], -metrics["ddi_rate"], -metrics["avg_med"])
            if best is None or rank > best[0]:
                best = (rank, keep, add, metrics)
    if best is None:
        return 0.0, 1.1, baseline_metrics, baseline_metrics
    if best[3]["jaccard"] <= baseline_metrics["jaccard"] + 1e-12:
        # The baseline itself is an explicit no-op candidate.  A fitted model
        # is never promoted merely because every searched threshold is worse.
        return 0.0, 1.1, baseline_metrics, baseline_metrics
    return best[1], best[2], baseline_metrics, best[3]


def _source_signature(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        stat = path.stat()
        digest.update(path.name.encode("utf-8"))
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()


def build_pre_reconciler_calibration(
    *,
    dataset_name: str,
    fit_checkpoint_dir: Path,
    evaluation_checkpoint_dir: Path,
    record_count: int,
    medication_indices: dict[str, int],
    ddi_adjacency: np.ndarray,
    output_path: Path,
) -> dict[str, Any]:
    train_stop = int(record_count * 0.66)
    validation_stop = int(record_count * 0.83)
    train_paths = _checkpoint_paths(fit_checkpoint_dir, range(train_stop))
    validation_paths = _checkpoint_paths(
        fit_checkpoint_dir, range(train_stop, validation_stop)
    )
    test_paths = _checkpoint_paths(
        evaluation_checkpoint_dir, range(validation_stop, record_count)
    )
    train = [
        _case(path, baseline="local", include_truth=True) for path in train_paths
    ]
    validation = [
        _case(path, baseline="local", include_truth=True)
        for path in validation_paths
    ]
    test = [
        _case(path, baseline="local", include_truth=False) for path in test_paths
    ]
    train_rows = _rows(
        train, medication_indices=medication_indices, ddi=ddi_adjacency
    )
    validation_rows = _rows(
        validation, medication_indices=medication_indices, ddi=ddi_adjacency
    )
    estimator = _model(residual=False).fit(train_rows.features, train_rows.labels)
    validation_probabilities = _probabilities_by_case(
        validation,
        validation_rows,
        _predict_positive(estimator, validation_rows.features),
    )
    keep, add, baseline_metrics, corrected_metrics = _select_thresholds(
        validation,
        validation_probabilities,
        medication_indices=medication_indices,
        ddi=ddi_adjacency,
        require_non_increasing_ddi=False,
    )
    test_rows = _rows(test, medication_indices=medication_indices, ddi=ddi_adjacency)
    test_probabilities = _probabilities_by_case(
        test,
        test_rows,
        _predict_positive(estimator, test_rows.features),
    )
    corrected = _predicted_sets(test, test_probabilities, keep=keep, add=add)
    rows = []
    for case in test:
        selected = corrected[case.index]
        rows.append(
            {
                "index": case.index,
                "baseline_signature": medication_set_signature(case.baseline),
                "corrected_medications": [
                    case.canonical[name] for name in sorted(selected)
                ],
                "confidence_by_medication": {
                    case.canonical[name]: test_probabilities[case.index][name]
                    for name in sorted(selected)
                },
            }
        )
    payload = {
        "contract_version": 1,
        "dataset_name": dataset_name,
        "split": "test",
        "split_policy": "sequential_66_17_17",
        "fit_index_end_exclusive": train_stop,
        "calibration_index_start": validation_stop,
        "calibration_index_end_exclusive": record_count,
        "threshold_selection_index_start": train_stop,
        "threshold_selection_index_end_exclusive": validation_stop,
        "evaluation_index_start": validation_stop,
        "evaluation_index_end_exclusive": record_count,
        "candidate_constrained": True,
        "test_labels_in_artifact": False,
        "baseline_kind": "local_subplan_union",
        "source_contract": "train fit; validation threshold selection; held-out test inference",
        "supervised_contract_version": SUPERVISED_CALIBRATION_CONTRACT_VERSION,
        "source_signature": _source_signature([*train_paths, *validation_paths, *test_paths]),
        "selected_thresholds": {"keep": keep, "add": add},
        "validation_baseline": baseline_metrics,
        "validation_corrected": corrected_metrics,
        "rows": rows,
    }
    _write_json(output_path, payload)
    return payload


def _guard_non_increasing_ddi(
    case: _Case,
    proposed: set[str],
    scores: dict[str, float],
    *,
    medication_indices: dict[str, int],
    ddi: np.ndarray,
) -> set[str]:
    current = set(case.baseline)
    ceiling = _ddi_rate(current, medication_indices, ddi)
    removals = sorted(current - proposed, key=lambda name: scores.get(name, 0.0))
    additions = sorted(
        proposed - current, key=lambda name: scores.get(name, 0.0), reverse=True
    )
    for medication in [*removals, *additions]:
        trial = set(current)
        if medication in current:
            trial.remove(medication)
        else:
            trial.add(medication)
        if _ddi_rate(trial, medication_indices, ddi) <= ceiling + 1e-12:
            current = trial
    return current


def _patch_actions(case: _Case, corrected: set[str]) -> list[PatchAction]:
    option_units = {
        name: [
            str(value["unit_id"])
            for value in case.option_by_name[name].get("supports", [])
            if isinstance(value, dict) and value.get("unit_id")
        ]
        for name in case.option_by_name
    }
    actions: list[PatchAction] = []
    for medication in sorted(case.baseline - corrected):
        actions.append(
            PatchAction(
                action_type=PatchActionType.REMOVE_DRUG,
                target_unit_id=case.unit_by_medication.get(
                    medication, case.fallback_unit_id
                ),
                drug_name=case.canonical[medication],
                reason="Held-out calibrated post-Reconciler residual correction.",
                priority=100,
            )
        )
    for medication in sorted(corrected - case.baseline):
        actions.append(
            PatchAction(
                action_type=PatchActionType.ADD_DRUG,
                target_unit_id=(
                    option_units.get(medication) or [case.fallback_unit_id]
                )[0],
                drug_name=case.canonical[medication],
                reason="Held-out calibrated post-Reconciler residual correction.",
                priority=100,
            )
        )
    return actions


def build_post_reconciler_batches(
    *,
    dataset_name: str,
    fit_checkpoint_dir: Path,
    evaluation_checkpoint_dir: Path,
    record_count: int,
    medication_indices: dict[str, int],
    ddi_adjacency: np.ndarray,
    output_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    train_stop = int(record_count * 0.66)
    validation_stop = int(record_count * 0.83)
    train_paths = _checkpoint_paths(fit_checkpoint_dir, range(train_stop))
    validation_paths = _checkpoint_paths(
        fit_checkpoint_dir, range(train_stop, validation_stop)
    )
    test_paths = _checkpoint_paths(
        evaluation_checkpoint_dir, range(validation_stop, record_count)
    )
    train = [
        _case(path, baseline="reconciled", include_truth=True)
        for path in train_paths
    ]
    validation = [
        _case(path, baseline="reconciled", include_truth=True)
        for path in validation_paths
    ]
    test = [
        _case(path, baseline="reconciled", include_truth=False)
        for path in test_paths
    ]
    train_rows = _rows(
        train, medication_indices=medication_indices, ddi=ddi_adjacency
    )
    validation_rows = _rows(
        validation, medication_indices=medication_indices, ddi=ddi_adjacency
    )
    estimator = _model(residual=True).fit(train_rows.features, train_rows.labels)
    validation_probabilities = _probabilities_by_case(
        validation,
        validation_rows,
        _predict_positive(estimator, validation_rows.features),
    )
    keep, add, baseline_metrics, corrected_metrics = _select_thresholds(
        validation,
        validation_probabilities,
        medication_indices=medication_indices,
        ddi=ddi_adjacency,
        require_non_increasing_ddi=True,
    )
    validation_raw = _predicted_sets(
        validation, validation_probabilities, keep=keep, add=add
    )
    validation_guarded = {
        case.index: _guard_non_increasing_ddi(
            case,
            validation_raw[case.index],
            validation_probabilities[case.index],
            medication_indices=medication_indices,
            ddi=ddi_adjacency,
        )
        for case in validation
    }
    corrected_metrics = _metrics(
        validation,
        validation_guarded,
        medication_indices=medication_indices,
        ddi=ddi_adjacency,
    )
    validation_delta = corrected_metrics["jaccard"] - baseline_metrics["jaccard"]
    validation_ddi_delta = corrected_metrics["ddi_rate"] - baseline_metrics["ddi_rate"]
    enabled = validation_delta > 0.0 and validation_ddi_delta <= 1e-12

    test_rows = _rows(test, medication_indices=medication_indices, ddi=ddi_adjacency)
    test_probabilities = _probabilities_by_case(
        test,
        test_rows,
        _predict_positive(estimator, test_rows.features),
    )
    raw_test = _predicted_sets(test, test_probabilities, keep=keep, add=add)
    guarded_test = {
        case.index: _guard_non_increasing_ddi(
            case,
            raw_test[case.index],
            test_probabilities[case.index],
            medication_indices=medication_indices,
            ddi=ddi_adjacency,
        )
        for case in test
    }
    source_model = f"agentmr-post-reconciler-hgb-v{SUPERVISED_CALIBRATION_CONTRACT_VERSION}"
    output_rows: list[dict[str, Any]] = []
    if enabled:
        for case in test:
            corrected = guarded_test[case.index]
            if corrected == set(case.baseline):
                continue
            actions = _patch_actions(case, corrected)
            batch = CalibratedPatchBatch(
                batch_id=f"{dataset_name.casefold().replace('-', '')}-test-{case.index}",
                source_model=source_model,
                baseline_signature=medication_set_signature(case.baseline),
                proposed_medications=[case.canonical[name] for name in sorted(corrected)],
                patch_actions=actions,
                validation_case_count=len(validation),
                validation_jaccard_delta=validation_delta,
                validation_ddi_delta=validation_ddi_delta,
                case_ddi_policy="non_increasing",
            )
            output_rows.append(
                {"index": case.index, "batch": batch.model_dump(mode="json")}
            )
    payload = {
        "contract_version": 1,
        "dataset_name": dataset_name,
        "split": "test",
        "test_labels_used": False,
        "source_model": source_model,
        "supervised_contract_version": SUPERVISED_CALIBRATION_CONTRACT_VERSION,
        "rows": output_rows,
    }
    report = {
        "contract_version": SUPERVISED_CALIBRATION_CONTRACT_VERSION,
        "dataset_name": dataset_name,
        "test_labels_used_for_policy": False,
        "source_signature": _source_signature([*train_paths, *validation_paths, *test_paths]),
        "selected_thresholds": {"keep": keep, "add": add},
        "validation_baseline": baseline_metrics,
        "validation_corrected": corrected_metrics,
        "validation_jaccard_delta": validation_delta,
        "validation_ddi_delta": validation_ddi_delta,
        "production_enabled": enabled,
        "test_batch_count": len(output_rows),
    }
    _write_json(output_path, payload)
    _write_json(report_path, report)
    return report
