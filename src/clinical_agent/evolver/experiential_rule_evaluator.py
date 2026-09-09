from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable

from clinical_agent.evolver.memory_materializer import memory_slice
from clinical_agent.schemas.evolve import (
    CaseCard,
    MemoryLayer,
    MemoryMutationAction,
    MemoryUpdateProposal,
)
from clinical_agent.schemas.patient import (
    abnormal_lab_names,
    allergy_name_matches,
    explicit_allergy_text,
    historical_medication_names,
)
from clinical_agent.schemas.memory import (
    ExperientialRule,
    PreferenceAction,
    RuleDemographicCondition,
    RuleEntityCondition,
)
from clinical_agent.schemas.planning import problem_unit_entity_names


@dataclass(frozen=True)
class RuleStatistics:
    eligible_count: int
    support_count: int
    contradiction_count: int
    jaccard_gain_sum: float = 0.0
    f1_gain_sum: float = 0.0

    @property
    def confidence(self) -> float:
        if self.eligible_count == 0:
            return 0.0
        return round(self.support_count / self.eligible_count, 4)

    @property
    def mean_jaccard_gain(self) -> float:
        if self.eligible_count == 0:
            return 0.0
        return round(self.jaccard_gain_sum / self.eligible_count, 6)

    @property
    def mean_f1_gain(self) -> float:
        if self.eligible_count == 0:
            return 0.0
        return round(self.f1_gain_sum / self.eligible_count, 6)


@dataclass(frozen=True)
class RuleEvaluation:
    rule_id: str
    statistics: RuleStatistics
    source_excluded_statistics: RuleStatistics | None = None

    def prompt_payload(self) -> dict[str, Any]:
        payload = {
            "rule_id": self.rule_id,
            "eligible_count": self.statistics.eligible_count,
            "support_count": self.statistics.support_count,
            "contradiction_count": self.statistics.contradiction_count,
            "confidence": self.statistics.confidence,
            "mean_jaccard_gain": self.statistics.mean_jaccard_gain,
            "mean_f1_gain": self.statistics.mean_f1_gain,
        }
        if self.source_excluded_statistics is not None:
            external = self.source_excluded_statistics
            payload["source_excluded_validation"] = {
                "eligible_count": external.eligible_count,
                "support_count": external.support_count,
                "contradiction_count": external.contradiction_count,
                "confidence": external.confidence,
                "mean_jaccard_gain": external.mean_jaccard_gain,
                "mean_f1_gain": external.mean_f1_gain,
            }
        return payload


@dataclass(frozen=True)
class ExperientialProposalAssessment:
    requires_revision: bool
    reasons: tuple[str, ...]
    proposed_rules: tuple[RuleEvaluation, ...]
    replaced_rules: tuple[RuleEvaluation, ...]

    def prompt_payload(self) -> dict[str, Any]:
        return {
            "requires_revision": self.requires_revision,
            "reasons": list(self.reasons),
            "proposed_rules": [
                evaluation.prompt_payload() for evaluation in self.proposed_rules
            ],
            "replaced_rules": [
                evaluation.prompt_payload() for evaluation in self.replaced_rules
            ],
        }


@dataclass(frozen=True)
class _IndexedUnit:
    diagnoses: frozenset[str]
    procedures: frozenset[str]
    role: str


@dataclass(frozen=True)
class _IndexedCase:
    case_id: str
    units: tuple[_IndexedUnit, ...]
    demographics: dict[str, Any]
    abnormal_labs: frozenset[str]
    allergy_text: str
    historical_medications: frozenset[str]
    true_drugs: frozenset[str]
    predicted_drugs: frozenset[str]
    extra_drugs: frozenset[str]
    removed_drugs: frozenset[str]


@dataclass
class RuleEvaluationCorpus:
    """Pre-normalized cases and per-corpus rule statistics cache."""

    cases: tuple[_IndexedCase, ...]
    statistics_by_rule: dict[str, RuleStatistics] = field(default_factory=dict)


EvaluationCases = list[CaseCard] | RuleEvaluationCorpus


class ExperientialRuleEvaluator:
    """Recompute hidden experiential-rule statistics from labeled CaseCards."""

    def build_corpus(self, case_cards: Iterable[CaseCard]) -> RuleEvaluationCorpus:
        return RuleEvaluationCorpus(
            cases=tuple(_index_case(case_card) for case_card in case_cards)
        )

    def calibrate(
        self,
        proposal: MemoryUpdateProposal,
        case_cards: EvaluationCases,
    ) -> MemoryUpdateProposal:
        mutation = proposal.mutation
        if (
            proposal.target_layer != MemoryLayer.EXPERIENTIAL
            or mutation is None
            or not mutation.entries
        ):
            return proposal

        corpus = _as_corpus(self, case_cards)
        calibrated_entries: list[dict[str, Any]] = []
        for entry in mutation.entries:
            raw = dict(entry)
            raw.update(
                eligible_count=0,
                support_count=0,
                contradiction_count=0,
                confidence=0.0,
                mean_jaccard_gain=0.0,
                mean_f1_gain=0.0,
            )
            rule = ExperientialRule.model_validate(raw)
            statistics = self.evaluate(rule, corpus)
            calibrated_entries.append(
                rule.model_copy(
                    update={
                        "eligible_count": statistics.eligible_count,
                        "support_count": statistics.support_count,
                        "contradiction_count": statistics.contradiction_count,
                        "confidence": statistics.confidence,
                        "mean_jaccard_gain": statistics.mean_jaccard_gain,
                        "mean_f1_gain": statistics.mean_f1_gain,
                    }
                ).model_dump(mode="json")
            )

        calibrated_mutation = mutation.model_copy(update={"entries": calibrated_entries})
        payload = dict(proposal.proposed_payload)
        updates = dict(payload.get("updates", {}))
        updates["mutation"] = calibrated_mutation.model_dump(mode="json")
        payload["updates"] = updates
        return proposal.model_copy(
            update={
                "mutation": calibrated_mutation,
                "proposed_payload": payload,
            }
        )

    def assess(
        self,
        proposal: MemoryUpdateProposal,
        case_cards: EvaluationCases,
        *,
        memory_payload: dict[str, Any],
        min_support: int,
        min_confidence: float,
        min_jaccard_gain: float = 0.0,
        min_f1_gain: float = 0.0,
    ) -> ExperientialProposalAssessment:
        mutation = proposal.mutation
        if proposal.target_layer != MemoryLayer.EXPERIENTIAL or mutation is None:
            return ExperientialProposalAssessment(False, (), (), ())

        corpus = _as_corpus(self, case_cards)
        source_case_ids = frozenset(proposal.source_case_ids)
        proposed_rule_models = tuple(
            ExperientialRule.model_validate(entry) for entry in mutation.entries
        )
        proposed_rules = tuple(
            RuleEvaluation(
                rule_id=rule.rule_id,
                statistics=self.evaluate(rule, corpus),
                source_excluded_statistics=self.evaluate(
                    rule,
                    corpus,
                    exclude_case_ids=source_case_ids,
                ),
            )
            for rule in proposed_rule_models
        )
        target_ids = set(mutation.target_memory_ids)
        current_entries = memory_slice(
            memory_payload, proposal.target_key
        ).get("experiential_rules", [])
        replaced_rules = tuple(
            RuleEvaluation(
                rule_id=rule.rule_id,
                statistics=self.evaluate(rule, corpus),
            )
            for rule in (
                ExperientialRule.model_validate(entry) for entry in current_entries
            )
            if rule.rule_id in target_ids
        )

        reasons: list[str] = []
        if mutation.action in {
            MemoryMutationAction.ADD,
            MemoryMutationAction.REFINE,
            MemoryMutationAction.SPLIT,
            MemoryMutationAction.MERGE,
        } and not proposed_rules:
            reasons.append("experiential_entries_empty")
        if mutation.action in {
            MemoryMutationAction.REFINE,
            MemoryMutationAction.SPLIT,
            MemoryMutationAction.MERGE,
            MemoryMutationAction.DELETE,
            MemoryMutationAction.RETIRE,
        } and not target_ids:
            reasons.append("target_rule_ids_required")

        for rule, evaluation in zip(proposed_rule_models, proposed_rules, strict=True):
            statistics = evaluation.statistics
            if statistics.eligible_count == 0:
                reasons.append(f"zero_eligible_cases:{evaluation.rule_id}")
            elif statistics.support_count < min_support:
                reasons.append(
                    f"support_below_minimum:{evaluation.rule_id}:"
                    f"{statistics.support_count}<{min_support}"
                )
            # Set-level gain alone is insufficient: adding a false medication to a
            # case whose current Jaccard is already zero has no Jaccard penalty.
            # Confidence therefore remains an independent precision gate for every
            # preference direction.
            if statistics.confidence < min_confidence:
                reasons.append(
                    f"confidence_below_minimum:{evaluation.rule_id}:"
                    f"{statistics.confidence:.4f}<{min_confidence:.4f}"
                )
            if statistics.mean_jaccard_gain <= min_jaccard_gain:
                reasons.append(
                    f"jaccard_gain_not_positive:{evaluation.rule_id}:"
                    f"{statistics.mean_jaccard_gain:.6f}<={min_jaccard_gain:.6f}"
                )
            if statistics.mean_f1_gain < min_f1_gain:
                reasons.append(
                    f"f1_gain_below_minimum:{evaluation.rule_id}:"
                    f"{statistics.mean_f1_gain:.6f}<{min_f1_gain:.6f}"
                )

            # Full-corpus gain verifies that the proposal repairs its source
            # failures. Generalization is a separate question: exact source-case
            # conditions must not validate themselves. An external case that
            # already predicts the drug correctly is still useful label support,
            # so source-excluded gain is intentionally not required to be positive.
            external = evaluation.source_excluded_statistics
            if external is None or external.eligible_count == 0:
                reasons.append(
                    f"source_excluded_zero_eligible_cases:{evaluation.rule_id}"
                )
            elif external.support_count == 0:
                reasons.append(
                    f"source_excluded_zero_support:{evaluation.rule_id}"
                )
            if external is not None and external.confidence < min_confidence:
                reasons.append(
                    f"source_excluded_confidence_below_minimum:{evaluation.rule_id}:"
                    f"{external.confidence:.4f}<{min_confidence:.4f}"
                )

        if mutation.action in {
            MemoryMutationAction.REFINE,
            MemoryMutationAction.SPLIT,
            MemoryMutationAction.MERGE,
        }:
            if target_ids and not replaced_rules:
                reasons.append("target_rules_not_found")
            elif replaced_rules and proposed_rules:
                previous_jaccard = _aggregate_metric_gain(
                    replaced_rules, metric="jaccard"
                )
                proposed_jaccard = _aggregate_metric_gain(
                    proposed_rules, metric="jaccard"
                )
                previous_f1 = _aggregate_metric_gain(replaced_rules, metric="f1")
                proposed_f1 = _aggregate_metric_gain(proposed_rules, metric="f1")
                if proposed_jaccard < previous_jaccard:
                    reasons.append(
                        "jaccard_gain_regression:"
                        f"{proposed_jaccard:.6f}<{previous_jaccard:.6f}"
                    )
                if proposed_f1 < previous_f1:
                    reasons.append(
                        "f1_gain_regression:"
                        f"{proposed_f1:.6f}<{previous_f1:.6f}"
                    )

        if mutation.action in {
            MemoryMutationAction.DELETE,
            MemoryMutationAction.RETIRE,
        }:
            if target_ids and not replaced_rules:
                reasons.append("target_rules_not_found")
            for evaluation in replaced_rules:
                statistics = evaluation.statistics
                if (
                    statistics.mean_jaccard_gain > min_jaccard_gain
                    and statistics.mean_f1_gain >= min_f1_gain
                ):
                    reasons.append(
                        f"removes_performance_supported_rule:{evaluation.rule_id}:"
                        f"jaccard_gain={statistics.mean_jaccard_gain:.6f}:"
                        f"f1_gain={statistics.mean_f1_gain:.6f}"
                    )

        return ExperientialProposalAssessment(
            requires_revision=bool(reasons),
            reasons=tuple(dict.fromkeys(reasons)),
            proposed_rules=proposed_rules,
            replaced_rules=replaced_rules,
        )

    def evaluate(
        self,
        rule: ExperientialRule,
        case_cards: EvaluationCases,
        *,
        exclude_case_ids: frozenset[str] = frozenset(),
    ) -> RuleStatistics:
        corpus = _as_corpus(self, case_cards)
        signature = _rule_signature(rule)
        if exclude_case_ids:
            signature += "|exclude:" + json.dumps(sorted(exclude_case_ids))
        cached = corpus.statistics_by_rule.get(signature)
        if cached is not None:
            return cached

        eligible = [
            case
            for case in corpus.cases
            if case.case_id not in exclude_case_ids and _rule_applies(rule, case)
        ]
        support = 0
        contradiction = 0
        jaccard_gain_sum = 0.0
        f1_gain_sum = 0.0
        for case in eligible:
            outcome = _rule_outcome(rule, case)
            if outcome == "support":
                support += 1
            elif outcome == "contradiction":
                contradiction += 1
            updated = _apply_rule_to_prediction(rule, case.predicted_drugs)
            jaccard_gain_sum += (
                _jaccard(updated, case.true_drugs)
                - _jaccard(case.predicted_drugs, case.true_drugs)
            )
            f1_gain_sum += (
                _f1(updated, case.true_drugs)
                - _f1(case.predicted_drugs, case.true_drugs)
            )
        statistics = RuleStatistics(
            eligible_count=len(eligible),
            support_count=support,
            contradiction_count=contradiction,
            jaccard_gain_sum=jaccard_gain_sum,
            f1_gain_sum=f1_gain_sum,
        )
        corpus.statistics_by_rule[signature] = statistics
        return statistics

def _as_corpus(
    evaluator: ExperientialRuleEvaluator,
    values: EvaluationCases,
) -> RuleEvaluationCorpus:
    return values if isinstance(values, RuleEvaluationCorpus) else evaluator.build_corpus(values)


def _index_case(case_card: CaseCard) -> _IndexedCase:
    patient_context = case_card.input_summary.get("patient_context", {})
    diagnosis_names = (
        list(patient_context.get("diagnoses", []))
        if isinstance(patient_context, dict)
        else []
    )
    procedure_names = (
        list(patient_context.get("procedures", []))
        if isinstance(patient_context, dict)
        else []
    )
    units = tuple(
        _IndexedUnit(
            diagnoses=frozenset(
                _normalize(name)
                for name in problem_unit_entity_names(
                    unit,
                    "diagnosis",
                    diagnosis_names=diagnosis_names,
                    procedure_names=procedure_names,
                )
                if name
            ),
            procedures=frozenset(
                _normalize(name)
                for name in problem_unit_entity_names(
                    unit,
                    "procedure",
                    diagnosis_names=diagnosis_names,
                    procedure_names=procedure_names,
                )
                if name
            ),
            role=unit.role.value,
        )
        for unit in case_card.problem_units
    )
    demographics = (
        patient_context.get("demographics", {})
        if isinstance(patient_context, dict)
        else {}
    )
    labs = list(
        patient_context.get("labs", []) if isinstance(patient_context, dict) else []
    )
    for unit in case_card.problem_units:
        labs.extend(unit.relevant_labs)
    notes_summary = (
        patient_context.get("notes_summary") if isinstance(patient_context, dict) else None
    )
    history = (
        patient_context.get("visit_history", [])
        if isinstance(patient_context, dict)
        else []
    )
    return _IndexedCase(
        case_id=case_card.case_id,
        units=units or (_IndexedUnit(frozenset(), frozenset(), ""),),
        demographics=demographics if isinstance(demographics, dict) else {},
        abnormal_labs=frozenset(abnormal_lab_names(labs)),
        allergy_text=explicit_allergy_text(notes_summary),
        historical_medications=frozenset(historical_medication_names(history)),
        true_drugs=frozenset(_normalize(value) for value in case_card.true_medications),
        predicted_drugs=frozenset(
            _normalize(value) for value in case_card.predicted_medications
        ),
        extra_drugs=frozenset(
            _normalize(value) for value in case_card.extra_predicted_drugs
        ),
        removed_drugs=frozenset(
            _normalize(action.drug_name)
            for action in case_card.patch_actions
            if action.drug_name
        ),
    )


def _rule_applies(rule: ExperientialRule, case: _IndexedCase) -> bool:
    conditions = rule.conditions
    if not all(
        _demographic_condition_matches(condition, case.demographics)
        for condition in conditions.demographics
    ):
        return False
    if not _clinical_factors_match(rule, case):
        return False
    return any(
        (not conditions.unit_roles or unit.role in conditions.unit_roles)
        and all(
            _entity_condition_matches(condition, unit)
            for condition in conditions.all_of
        )
        and (
            not conditions.any_of
            or any(
                _entity_condition_matches(condition, unit)
                for condition in conditions.any_of
            )
        )
        and not any(
            _entity_condition_matches(condition, unit)
            for condition in conditions.none_of
        )
        for unit in case.units
    )


def _clinical_factors_match(rule: ExperientialRule, case: _IndexedCase) -> bool:
    factors = rule.conditions.clinical_factors
    return (
        all(_normalize(name) in case.abnormal_labs for name in factors.abnormal_labs)
        and all(
            allergy_name_matches(name, case.allergy_text)
            for name in factors.allergies
        )
        and all(
            _normalize(name) in case.historical_medications
            for name in factors.historical_medications
        )
    )


def _apply_rule_to_prediction(
    rule: ExperientialRule,
    predicted: frozenset[str],
) -> frozenset[str]:
    source = {_normalize(value) for value in rule.source_regimen}
    target = {_normalize(value) for value in rule.target_regimen}
    updated = set(predicted)
    if rule.preference_action in {PreferenceAction.PREFER, PreferenceAction.RANK_UP}:
        updated.update(target)
    elif rule.preference_action in {PreferenceAction.AVOID, PreferenceAction.RANK_DOWN}:
        updated.difference_update(source)
    elif rule.preference_action == PreferenceAction.REPLACE:
        updated.difference_update(source - target)
        updated.update(target)
    return frozenset(updated)


def _jaccard(predicted: frozenset[str], expected: frozenset[str]) -> float:
    union = predicted | expected
    return len(predicted & expected) / len(union) if union else 1.0


def _f1(predicted: frozenset[str], expected: frozenset[str]) -> float:
    intersection = len(predicted & expected)
    precision = intersection / len(predicted) if predicted else 0.0
    recall = intersection / len(expected) if expected else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _rule_outcome(rule: ExperientialRule, case: _IndexedCase) -> str:
    source = {_normalize(value) for value in rule.source_regimen}
    target = {_normalize(value) for value in rule.target_regimen}
    if rule.preference_action in {PreferenceAction.PREFER, PreferenceAction.RANK_UP}:
        return "support" if target <= case.true_drugs else "contradiction"

    if rule.preference_action in {PreferenceAction.AVOID, PreferenceAction.RANK_DOWN}:
        # Confidence measures whether the negative recommendation is correct for
        # every eligible case. The old pipeline's prediction only determines the
        # rule's realized metric gain; it must not turn a correct absence into a
        # neutral outcome and systematically depress negative-rule confidence.
        return "support" if source.isdisjoint(case.true_drugs) else "contradiction"

    if rule.preference_action == PreferenceAction.REPLACE:
        if target <= case.true_drugs and (source - target).isdisjoint(case.true_drugs):
            return "support"
        if source <= case.true_drugs and not target <= case.true_drugs:
            return "contradiction"
    return "neutral"


def _entity_condition_matches(
    condition: RuleEntityCondition,
    unit: _IndexedUnit,
) -> bool:
    values = unit.diagnoses if condition.entity_type == "diagnosis" else unit.procedures
    return _normalize(condition.name) in values


def _rule_signature(rule: ExperientialRule) -> str:
    return json.dumps(
        {
            "conditions": rule.conditions.model_dump(mode="json"),
            "preference_action": rule.preference_action.value,
            "source_regimen": rule.source_regimen,
            "target_regimen": rule.target_regimen,
        },
        ensure_ascii=True,
        sort_keys=True,
    )


def _demographic_condition_matches(
    condition: RuleDemographicCondition,
    demographics: dict[str, Any],
) -> bool:
    actual = demographics.get(condition.field)
    if actual is None:
        actual = next(
            (
                value
                for key, value in demographics.items()
                if str(key).casefold() == condition.field.casefold()
            ),
            None,
        )
    if actual is None:
        return False
    expected = condition.value
    if condition.operator == "eq":
        return _comparable(actual) == _comparable(expected)
    if condition.operator == "ne":
        return _comparable(actual) != _comparable(expected)
    if condition.operator in {"in", "not_in"}:
        values = expected if isinstance(expected, (list, tuple, set)) else [expected]
        found = _comparable(actual) in {_comparable(value) for value in values}
        return found if condition.operator == "in" else not found
    try:
        actual_number = float(actual)
        expected_number = float(expected)
    except (TypeError, ValueError):
        return False
    if condition.operator == "gte":
        return actual_number >= expected_number
    return actual_number <= expected_number


def _comparable(value: Any) -> Any:
    return value.strip().casefold() if isinstance(value, str) else value


def _normalize(value: str) -> str:
    return " ".join(str(value).strip().casefold().split())


def _aggregate_metric_gain(
    evaluations: tuple[RuleEvaluation, ...],
    *,
    metric: str,
) -> float:
    eligible = sum(item.statistics.eligible_count for item in evaluations)
    if eligible == 0:
        return 0.0
    total = sum(
        item.statistics.jaccard_gain_sum
        if metric == "jaccard"
        else item.statistics.f1_gain_sum
        for item in evaluations
    )
    return round(total / eligible, 6)
