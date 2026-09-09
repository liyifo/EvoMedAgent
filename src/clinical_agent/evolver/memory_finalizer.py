from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from clinical_agent.evolver.experiential_rule_evaluator import (
    ExperientialRuleEvaluator,
    _apply_rule_to_prediction,
    _f1,
    _index_case,
    _jaccard,
    _rule_applies,
)
from clinical_agent.memory.experiential_store import experiential_rule_signature
from clinical_agent.memory.experiential_policy import (
    is_tentative_rule,
)
from clinical_agent.schemas.evolve import CaseCard
from clinical_agent.schemas.memory import (
    ExperientialRule,
    RuleEvidenceTier,
    RuleStatus,
)


MEMORY_FINALIZATION_POLICY_VERSION = 5


def finalize_memory(
    *,
    memory_path: str | Path,
    case_dir: str | Path,
    output_path: str | Path,
    report_path: str | Path,
    min_jaccard_gain: float = 0.0,
    min_f1_gain: float = 0.0,
    min_support: int = 2,
    min_confidence: float = 0.5,
    max_case_index_exclusive: int | None = None,
    base_memory_path: str | Path | None = None,
) -> dict[str, Any]:
    """Create a compact runtime memory using rule-level metric replay."""

    started = time.monotonic()
    source = Path(memory_path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    cards = load_case_cards(
        case_dir,
        max_case_index_exclusive=max_case_index_exclusive,
    )
    if base_memory_path is not None:
        return _finalize_incremental_memory(
            payload=payload,
            source=source,
            base_memory_path=Path(base_memory_path),
            cards=cards,
            output_path=Path(output_path),
            report_path=Path(report_path),
            min_jaccard_gain=min_jaccard_gain,
            min_f1_gain=min_f1_gain,
            min_support=min_support,
            min_confidence=min_confidence,
            max_case_index_exclusive=max_case_index_exclusive,
            started=started,
        )
    evaluator = ExperientialRuleEvaluator()
    corpus = evaluator.build_corpus(cards)
    updated = copy.deepcopy(payload)
    store = updated.setdefault("experiential_store", {})

    input_count = 0
    kept_count = 0
    retired_count = 0
    metric_rejected_count = 0
    support_rejected_count = 0
    confidence_rejected_count = 0
    duplicate_count = 0
    tentative_rule_kept_count = 0
    tentative_rule_rejected_count = 0
    rejected: list[dict[str, Any]] = []
    for key_type, entries_by_key in list(store.items()):
        if not isinstance(entries_by_key, dict):
            continue
        for entity_name, entries in list(entries_by_key.items()):
            if not isinstance(entries, list):
                entries_by_key[entity_name] = []
                continue
            selected_by_signature: dict[str, tuple[ExperientialRule, dict[str, Any]]] = {}
            for raw in entries:
                input_count += 1
                rule = ExperientialRule.model_validate(raw)
                if rule.status != RuleStatus.ACTIVE:
                    retired_count += 1
                    continue
                statistics = evaluator.evaluate(rule, corpus)
                if statistics.support_count < min_support:
                    support_rejected_count += 1
                    tentative_rule_rejected_count += int(is_tentative_rule(rule))
                    continue
                if statistics.confidence < min_confidence:
                    confidence_rejected_count += 1
                    tentative_rule_rejected_count += int(is_tentative_rule(rule))
                    continue
                if (
                    statistics.mean_jaccard_gain <= min_jaccard_gain
                    or statistics.mean_f1_gain < min_f1_gain
                ):
                    metric_rejected_count += 1
                    tentative_rule_rejected_count += int(is_tentative_rule(rule))
                    if len(rejected) < 100:
                        rejected.append(
                            {
                                "key": f"{key_type}:{entity_name}",
                                "rule_id": rule.rule_id,
                                "mean_jaccard_gain": statistics.mean_jaccard_gain,
                                "mean_f1_gain": statistics.mean_f1_gain,
                            }
                        )
                    continue
                calibrated = rule.model_copy(
                    update={
                        "eligible_count": statistics.eligible_count,
                        "support_count": statistics.support_count,
                        "contradiction_count": statistics.contradiction_count,
                        "confidence": statistics.confidence,
                        "mean_jaccard_gain": statistics.mean_jaccard_gain,
                        "mean_f1_gain": statistics.mean_f1_gain,
                        "evidence_tier": RuleEvidenceTier.ROBUST,
                    }
                )
                signature = experiential_rule_signature(calibrated)
                rank = (
                    statistics.mean_jaccard_gain,
                    statistics.mean_f1_gain,
                    calibrated.confidence,
                    calibrated.support_count,
                )
                previous = selected_by_signature.get(signature)
                if previous is None or rank > previous[1]["rank"]:
                    if previous is not None:
                        duplicate_count += 1
                    selected_by_signature[signature] = (
                        calibrated,
                        {"rank": rank},
                    )
                else:
                    duplicate_count += 1
            selected = [item[0] for item in selected_by_signature.values()]
            selected.sort(
                key=lambda rule: (
                    rule.mean_jaccard_gain,
                    rule.mean_f1_gain,
                    rule.confidence,
                    rule.support_count,
                    rule.rule_id,
                ),
                reverse=True,
            )
            entries_by_key[entity_name] = [
                rule.model_dump(mode="json") for rule in selected
            ]
            kept_count += len(selected)
            tentative_rule_kept_count += sum(
                is_tentative_rule(rule) for rule in selected
            )

    report = {
        "finalization_policy_version": MEMORY_FINALIZATION_POLICY_VERSION,
        "source_memory": str(source),
        "case_dir": str(Path(case_dir)),
        "case_count": len(cards),
        "input_rule_count": input_count,
        "kept_rule_count": kept_count,
        "retired_rule_count": retired_count,
        "metric_rejected_count": metric_rejected_count,
        "support_rejected_count": support_rejected_count,
        "confidence_rejected_count": confidence_rejected_count,
        "semantic_duplicate_count": duplicate_count,
        "tentative_rule_kept_count": tentative_rule_kept_count,
        "tentative_rule_rejected_count": tentative_rule_rejected_count,
        "min_jaccard_gain": min_jaccard_gain,
        "min_f1_gain": min_f1_gain,
        "min_support": min_support,
        "min_confidence": min_confidence,
        "max_case_index_exclusive": max_case_index_exclusive,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "sample_rejected_rules": rejected,
    }
    _write_json_atomic(Path(output_path), updated)
    _write_json_atomic(Path(report_path), report)
    return report


def _finalize_incremental_memory(
    *,
    payload: dict[str, Any],
    source: Path,
    base_memory_path: Path,
    cards: list[CaseCard],
    output_path: Path,
    report_path: Path,
    min_jaccard_gain: float,
    min_f1_gain: float,
    min_support: int,
    min_confidence: float,
    max_case_index_exclusive: int | None,
    started: float,
) -> dict[str, Any]:
    """Freeze source rules and retain only jointly beneficial new rules."""

    base_payload = json.loads(base_memory_path.read_text(encoding="utf-8"))
    base_rules = _memory_rules(base_payload)
    base_by_id = {rule.rule_id: rule for _, _, rule in base_rules}
    base_signatures = {
        experiential_rule_signature(rule) for _, _, rule in base_rules
    }
    evaluator = ExperientialRuleEvaluator()
    corpus = evaluator.build_corpus(cards)
    candidates: list[tuple[str, str, ExperientialRule]] = []
    input_count = 0
    metric_rejected_count = 0
    support_rejected_count = 0
    confidence_rejected_count = 0
    duplicate_count = 0
    source_rule_refinement_count = 0
    tentative_rule_kept_count = 0
    tentative_rule_rejected_count = 0
    seen_new_signatures: set[str] = set()
    rejected: list[dict[str, Any]] = []

    for key_type, entity_name, raw_rule in _memory_rules(payload):
        input_count += 1
        if raw_rule.status != RuleStatus.ACTIVE:
            continue
        signature = experiential_rule_signature(raw_rule)
        source_rule = base_by_id.get(raw_rule.rule_id)
        if signature in base_signatures or (
            source_rule is not None
            and signature == experiential_rule_signature(source_rule)
        ):
            continue
        if source_rule is not None:
            # CaseCard predictions already include the source rule's influence.
            # Preserve that rule and evaluate the changed semantics as an
            # incremental exception with a stable, distinct identity.
            raw_rule = raw_rule.model_copy(
                update={"rule_id": _incremental_rule_id(raw_rule)}
            )
            source_rule_refinement_count += 1
        if signature in seen_new_signatures:
            duplicate_count += 1
            continue
        seen_new_signatures.add(signature)
        statistics = evaluator.evaluate(raw_rule, corpus)
        if statistics.support_count < min_support:
            support_rejected_count += 1
            tentative_rule_rejected_count += int(is_tentative_rule(raw_rule))
            continue
        if statistics.confidence < min_confidence:
            confidence_rejected_count += 1
            tentative_rule_rejected_count += int(is_tentative_rule(raw_rule))
            continue
        if (
            statistics.mean_jaccard_gain <= min_jaccard_gain
            or statistics.mean_f1_gain < min_f1_gain
        ):
            metric_rejected_count += 1
            tentative_rule_rejected_count += int(is_tentative_rule(raw_rule))
            continue
        candidates.append(
            (
                key_type,
                entity_name,
                raw_rule.model_copy(
                    update={
                        "eligible_count": statistics.eligible_count,
                        "support_count": statistics.support_count,
                        "contradiction_count": statistics.contradiction_count,
                        "confidence": statistics.confidence,
                        "mean_jaccard_gain": statistics.mean_jaccard_gain,
                        "mean_f1_gain": statistics.mean_f1_gain,
                        "evidence_tier": RuleEvidenceTier.ROBUST,
                    }
                ),
            )
        )
    candidates.sort(
        key=lambda item: (
            item[2].mean_jaccard_gain,
            item[2].mean_f1_gain,
            item[2].confidence,
            item[2].support_count,
            item[2].rule_id,
        ),
        reverse=True,
    )
    indexed_cases = [_index_case(card) for card in cards]
    predictions = [case.predicted_drugs for case in indexed_cases]
    selected: list[tuple[str, str, ExperientialRule]] = []
    joint_rejected = 0
    for key_type, entity_name, rule in candidates:
        updates: dict[int, frozenset[str]] = {}
        jaccard_gain = 0.0
        f1_gain = 0.0
        for index, case in enumerate(indexed_cases):
            if not _rule_applies(rule, case):
                continue
            updated_prediction = _apply_rule_to_prediction(rule, predictions[index])
            if updated_prediction == predictions[index]:
                continue
            updates[index] = updated_prediction
            jaccard_gain += _jaccard(updated_prediction, case.true_drugs) - _jaccard(
                predictions[index], case.true_drugs
            )
            f1_gain += _f1(updated_prediction, case.true_drugs) - _f1(
                predictions[index], case.true_drugs
            )
        mean_jaccard_gain = jaccard_gain / max(1, len(indexed_cases))
        mean_f1_gain = f1_gain / max(1, len(indexed_cases))
        if (
            mean_jaccard_gain <= min_jaccard_gain
            or mean_f1_gain < min_f1_gain
        ):
            joint_rejected += 1
            tentative_rule_rejected_count += int(is_tentative_rule(rule))
            if len(rejected) < 100:
                rejected.append(
                    {
                        "key": f"{key_type}:{entity_name}",
                        "rule_id": rule.rule_id,
                        "joint_mean_jaccard_gain": round(mean_jaccard_gain, 6),
                        "joint_mean_f1_gain": round(mean_f1_gain, 6),
                    }
                )
            continue
        for index, updated_prediction in updates.items():
            predictions[index] = updated_prediction
        selected.append((key_type, entity_name, rule))

    tentative_rule_kept_count = sum(
        is_tentative_rule(rule) for _, _, rule in selected
    )

    updated = copy.deepcopy(payload)
    updated["experiential_store"] = copy.deepcopy(
        base_payload.get("experiential_store", {})
    )
    for key_type, entity_name, rule in selected:
        _remove_rule_id(updated["experiential_store"], rule.rule_id)
        updated["experiential_store"].setdefault(key_type, {}).setdefault(
            entity_name, []
        ).append(rule.model_dump(mode="json"))

    baseline_metrics = _prediction_metrics(indexed_cases, [
        case.predicted_drugs for case in indexed_cases
    ])
    final_metrics = _prediction_metrics(indexed_cases, predictions)
    report = {
        "finalization_policy_version": MEMORY_FINALIZATION_POLICY_VERSION,
        "source_memory": str(source),
        "base_memory": str(base_memory_path),
        "case_count": len(cards),
        "input_rule_count": input_count,
        "source_rule_count": len(base_rules),
        "new_rule_candidate_count": len(candidates),
        "new_rule_kept_count": len(selected),
        "kept_rule_count": len(base_rules) + len(selected),
        "metric_rejected_count": metric_rejected_count,
        "support_rejected_count": support_rejected_count,
        "confidence_rejected_count": confidence_rejected_count,
        "joint_metric_rejected_count": joint_rejected,
        "semantic_duplicate_count": duplicate_count,
        "source_rule_refinement_count": source_rule_refinement_count,
        "tentative_rule_kept_count": tentative_rule_kept_count,
        "tentative_rule_rejected_count": tentative_rule_rejected_count,
        "min_jaccard_gain": min_jaccard_gain,
        "min_f1_gain": min_f1_gain,
        "min_support": min_support,
        "min_confidence": min_confidence,
        "max_case_index_exclusive": max_case_index_exclusive,
        "baseline_metrics": baseline_metrics,
        "joint_new_rule_metrics": final_metrics,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "sample_rejected_rules": rejected,
    }
    _write_json_atomic(output_path, updated)
    _write_json_atomic(report_path, report)
    return report


def _incremental_rule_id(rule: ExperientialRule) -> str:
    digest = hashlib.sha256(
        experiential_rule_signature(rule).encode("utf-8")
    ).hexdigest()[:16]
    return f"phase2-refinement-{digest}"


def _memory_rules(
    payload: dict[str, Any],
) -> list[tuple[str, str, ExperientialRule]]:
    result: list[tuple[str, str, ExperientialRule]] = []
    for key_type, entries_by_key in payload.get("experiential_store", {}).items():
        if not isinstance(entries_by_key, dict):
            continue
        for entity_name, entries in entries_by_key.items():
            if not isinstance(entries, list):
                continue
            result.extend(
                (str(key_type), str(entity_name), ExperientialRule.model_validate(raw))
                for raw in entries
            )
    return result


def _remove_rule_id(store: dict[str, Any], rule_id: str) -> None:
    for entries_by_key in store.values():
        if not isinstance(entries_by_key, dict):
            continue
        for entity_name, entries in entries_by_key.items():
            if isinstance(entries, list):
                entries_by_key[entity_name] = [
                    raw for raw in entries if raw.get("rule_id") != rule_id
                ]


def _prediction_metrics(cases: list[Any], predictions: list[frozenset[str]]) -> dict[str, float | int]:
    if not cases:
        return {"jaccard": 0.0, "f1": 0.0, "avg_med": 0.0}
    return {
        "jaccard": round(
            sum(_jaccard(prediction, case.true_drugs) for case, prediction in zip(cases, predictions, strict=True))
            / len(cases),
            6,
        ),
        "f1": round(
            sum(_f1(prediction, case.true_drugs) for case, prediction in zip(cases, predictions, strict=True))
            / len(cases),
            6,
        ),
        "avg_med": round(sum(len(prediction) for prediction in predictions) / len(cases), 4),
    }


def load_case_cards(
    case_dir: str | Path,
    *,
    max_case_index_exclusive: int | None = None,
) -> list[CaseCard]:
    cards: list[CaseCard] = []
    for path in sorted(Path(case_dir).glob("case_*.json")):
        if max_case_index_exclusive is not None:
            try:
                case_index = int(path.stem.removeprefix("case_"))
            except ValueError:
                continue
            if case_index >= max_case_index_exclusive:
                continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("state"), dict):
            payload = payload["state"].get("case_card")
        elif isinstance(payload, dict) and "case_card" in payload:
            payload = payload["case_card"]
        if payload:
            cards.append(CaseCard.model_validate(payload))
    if not cards:
        raise ValueError(f"No valid CaseCards found in {case_dir}")
    return cards


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)
