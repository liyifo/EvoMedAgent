from __future__ import annotations

import copy
import re
from collections import defaultdict
from typing import Any

from clinical_agent.evolver.evolution_groups import EvolutionGroup
from clinical_agent.evolver.experiential_rule_evaluator import (
    EvaluationCases,
    ExperientialRuleEvaluator,
    RuleEvaluationCorpus,
)
from clinical_agent.evolver.proposal_generator import _validate_selection_rule_direction
from clinical_agent.memory.experiential_store import experiential_rule_signature
from clinical_agent.schemas.evolve import (
    CaseCard,
    FailureCard,
    MemoryLayer,
    MemoryMutationAction,
    MemoryUpdateProposal,
    ProposalStatus,
)
from clinical_agent.schemas.memory import ExperientialRule, RuleStatus
_CASE_INDEX = re.compile(r"(\d+)$")


def recover_experiential_memory(
    *,
    memory_payload: dict[str, Any],
    proposals: list[MemoryUpdateProposal],
    failure_cards: list[FailureCard],
    evaluation_cases: EvaluationCases,
    max_source_case_index_exclusive: int,
    min_support: int = 2,
    min_jaccard_gain: float = 0.0,
    min_f1_gain: float = 0.0,
    min_confidence: float = 0.5,
    min_confidence_lift: float | None = None,
    min_lift_confidence: float = 0.0,
    include_committed_additions: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Rebuild experiential memory from train-grounded, objective-positive rules."""

    evaluator = ExperientialRuleEvaluator()
    corpus = (
        evaluation_cases
        if isinstance(evaluation_cases, RuleEvaluationCorpus)
        else evaluator.build_corpus(evaluation_cases)
    )
    failures_by_id = {failure.failure_id: failure for failure in failure_cards}
    candidate_names = _candidate_names(memory_payload)
    invalid_rule_ids: set[str] = set()
    recoverable_by_key: dict[str, list[ExperientialRule]] = defaultdict(list)
    skipped: dict[str, int] = defaultdict(int)

    for proposal in proposals:
        if proposal.target_layer != MemoryLayer.EXPERIENTIAL or proposal.mutation is None:
            continue
        rules = [
            ExperientialRule.model_validate(entry)
            for entry in proposal.mutation.entries
        ]
        source_failures = [
            failures_by_id[failure_id]
            for failure_id in proposal.source_failure_ids
            if failure_id in failures_by_id
        ]
        grounded = _rules_are_direction_grounded(rules, source_failures)
        vocabulary_grounded = all(
            _rule_uses_candidate_vocabulary(rule, candidate_names) for rule in rules
        )
        if not grounded or not vocabulary_grounded:
            invalid_rule_ids.update(rule.rule_id for rule in rules)
            skipped[
                "direction_mismatch" if not grounded else "outside_candidate_vocabulary"
            ] += len(rules)
            continue
        recoverable_statuses = {ProposalStatus.REJECTED, ProposalStatus.VALIDATED}
        if include_committed_additions:
            # Used when rebuilding from a clean bootstrap memory. These are
            # persisted LLM outputs, not rules inferred from a later memory.
            recoverable_statuses.add(ProposalStatus.COMMITTED)
        if (
            proposal.status not in recoverable_statuses
            or proposal.mutation.action != MemoryMutationAction.ADD
        ):
            continue
        if not _source_cases_are_training(
            proposal.source_case_ids,
            max_source_case_index_exclusive=max_source_case_index_exclusive,
        ):
            skipped["non_training_source"] += len(rules)
            continue
        recoverable_by_key[proposal.mutation.target_key].extend(rules)

    rebuilt = copy.deepcopy(memory_payload)
    store = rebuilt.setdefault("experiential_store", {})
    existing_by_key: dict[str, list[ExperientialRule]] = defaultdict(list)
    for key_type, entries_by_key in store.items():
        if not isinstance(entries_by_key, dict):
            continue
        for key, entries in entries_by_key.items():
            target_key = f"{key_type}:{key}"
            existing_by_key[target_key].extend(
                rule
                for entry in entries
                if (rule := ExperientialRule.model_validate(entry)).rule_id
                not in invalid_rule_ids
            )

    kept_by_key: dict[str, list[ExperientialRule]] = {}
    recovered_rule_ids = {
        rule.rule_id for rules in recoverable_by_key.values() for rule in rules
    }
    recovered_kept = 0
    lift_rescued = 0
    metric_rejected = 0
    duplicate_count = 0
    for target_key in sorted(set(existing_by_key) | set(recoverable_by_key)):
        selected: dict[str, tuple[ExperientialRule, tuple[float, ...]]] = {}
        for rule in [*existing_by_key[target_key], *recoverable_by_key[target_key]]:
            if rule.status != RuleStatus.ACTIVE:
                continue
            statistics = evaluator.evaluate(rule, corpus)
            baseline_confidence = _baseline_outcome_rate(rule, corpus)
            confidence_lift = (
                statistics.confidence / baseline_confidence
                if baseline_confidence > 0.0
                else 0.0
            )
            passes_absolute_confidence = statistics.confidence >= min_confidence
            passes_lift = (
                min_confidence_lift is not None
                and statistics.confidence >= min_lift_confidence
                and confidence_lift >= min_confidence_lift
            )
            if not _statistics_pass(
                rule,
                statistics,
                min_support=min_support,
                min_jaccard_gain=min_jaccard_gain,
                min_f1_gain=min_f1_gain,
                passes_confidence=passes_absolute_confidence or passes_lift,
            ):
                metric_rejected += 1
                continue
            lift_rescued += int(passes_lift and not passes_absolute_confidence)
            calibrated = rule.model_copy(
                update={
                    "eligible_count": statistics.eligible_count,
                    "support_count": statistics.support_count,
                    "contradiction_count": statistics.contradiction_count,
                    "confidence": statistics.confidence,
                    "mean_jaccard_gain": statistics.mean_jaccard_gain,
                    "mean_f1_gain": statistics.mean_f1_gain,
                }
            )
            signature = experiential_rule_signature(calibrated)
            rank = (
                calibrated.mean_jaccard_gain,
                calibrated.mean_f1_gain,
                calibrated.confidence,
                float(calibrated.support_count),
            )
            previous = selected.get(signature)
            if previous is None or rank > previous[1]:
                duplicate_count += int(previous is not None)
                selected[signature] = (calibrated, rank)
            else:
                duplicate_count += 1
        rules = sorted(
            (value[0] for value in selected.values()),
            key=lambda rule: (
                rule.mean_jaccard_gain,
                rule.mean_f1_gain,
                rule.confidence,
                rule.support_count,
                rule.rule_id,
            ),
            reverse=True,
        )
        kept_by_key[target_key] = rules
        recovered_kept += sum(rule.rule_id in recovered_rule_ids for rule in rules)

    new_store: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    for target_key, rules in kept_by_key.items():
        key_type, key = target_key.split(":", 1)
        new_store[key_type][key] = [rule.model_dump(mode="json") for rule in rules]
    rebuilt["experiential_store"] = dict(new_store)
    report = {
        "evaluation_case_count": len(corpus.cases),
        "max_source_case_index_exclusive": max_source_case_index_exclusive,
        "input_rule_count": sum(len(values) for values in existing_by_key.values()),
        "recoverable_uncommitted_add_count": sum(
            len(values) for values in recoverable_by_key.values()
        ),
        "recovered_kept_count": recovered_kept,
        "lift_rescued_count": lift_rescued,
        "invalid_direction_or_vocabulary_rule_count": len(invalid_rule_ids),
        "metric_rejected_count": metric_rejected,
        "semantic_duplicate_count": duplicate_count,
        "kept_rule_count": sum(len(values) for values in kept_by_key.values()),
        "skipped": dict(sorted(skipped.items())),
        "min_support": min_support,
        "min_jaccard_gain": min_jaccard_gain,
        "min_f1_gain": min_f1_gain,
        "min_confidence": min_confidence,
        "min_confidence_lift": min_confidence_lift,
        "min_lift_confidence": min_lift_confidence,
        "include_committed_additions": include_committed_additions,
    }
    return rebuilt, report


def _rules_are_direction_grounded(
    rules: list[ExperientialRule],
    failures: list[FailureCard],
) -> bool:
    if not failures:
        return False
    group = EvolutionGroup(
        group_key="recovery",
        failure_type=failures[0].failure_type,
        target_key=failures[0].target_key,
        failures=tuple(failures),
    )
    try:
        for rule in rules:
            _validate_selection_rule_direction(
                group,
                preference_action=rule.preference_action,
                source_regimen=rule.source_regimen,
                target_regimen=rule.target_regimen,
            )
    except ValueError:
        return False
    return True


def _candidate_names(memory_payload: dict[str, Any]) -> set[str]:
    values: set[str] = set()
    store = memory_payload.get("candidate_store", {})
    for source in ("source_a_data", "source_b_llm"):
        by_type = store.get(source, {}) if isinstance(store, dict) else {}
        if not isinstance(by_type, dict):
            continue
        for by_entity in by_type.values():
            if not isinstance(by_entity, dict):
                continue
            for medications in by_entity.values():
                if isinstance(medications, list):
                    values.update(_normalize(value) for value in medications)
    return values


def _rule_uses_candidate_vocabulary(
    rule: ExperientialRule,
    candidate_names: set[str],
) -> bool:
    return all(
        _normalize(name) in candidate_names
        for name in [*rule.source_regimen, *rule.target_regimen]
    )


def _source_cases_are_training(
    source_case_ids: list[str],
    *,
    max_source_case_index_exclusive: int,
) -> bool:
    if not source_case_ids:
        return False
    indexes = []
    for case_id in source_case_ids:
        match = _CASE_INDEX.search(case_id)
        if match is None:
            return False
        indexes.append(int(match.group(1)))
    return all(index < max_source_case_index_exclusive for index in indexes)


def _statistics_pass(
    rule: ExperientialRule,
    statistics: Any,
    *,
    min_support: int,
    min_jaccard_gain: float,
    min_f1_gain: float,
    passes_confidence: bool,
) -> bool:
    return (
        statistics.eligible_count > 0
        and statistics.support_count >= min_support
        and statistics.mean_jaccard_gain > min_jaccard_gain
        and statistics.mean_f1_gain >= min_f1_gain
        and passes_confidence
    )


def _baseline_outcome_rate(
    rule: ExperientialRule,
    corpus: RuleEvaluationCorpus,
) -> float:
    source = {_normalize(value) for value in rule.source_regimen}
    target = {_normalize(value) for value in rule.target_regimen}
    supporting = 0
    for case in corpus.cases:
        if rule.preference_action.value in {"prefer", "rank_up"}:
            matched = target <= case.true_drugs
        elif rule.preference_action.value in {"avoid", "rank_down"}:
            matched = source.isdisjoint(case.true_drugs)
        else:
            matched = (
                target <= case.true_drugs
                and (source - target).isdisjoint(case.true_drugs)
            )
        supporting += int(matched)
    return supporting / len(corpus.cases) if corpus.cases else 0.0


def _normalize(value: Any) -> str:
    return " ".join(str(value).strip().casefold().split())
