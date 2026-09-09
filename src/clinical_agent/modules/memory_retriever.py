from __future__ import annotations


from clinical_agent.memory.experiential_store import experiential_rule_signature
from clinical_agent.memory.store import MemoryStore
from clinical_agent.schemas.memory import (
    CandidateMedication,
    EntityMemoryBundle,
    ExperientialRule,
    MemoryBundle,
    PreferenceAction,
    RuleEvidenceTier,
    RuleDemographicCondition,
    RuleEntityCondition,
    StrategicTemplate,
)
from clinical_agent.schemas.patient import (
    PatientState,
    abnormal_lab_names,
    allergy_name_matches,
    explicit_allergy_text,
    historical_medication_names,
)
from clinical_agent.schemas.planning import (
    ProblemUnit,
    parse_problem_unit_anchor,
    problem_unit_entity_names,
)


class MemoryRetriever:
    """Retrieve entity-preserving memory for one ProblemUnit."""

    def __init__(
        self,
        memory_store: MemoryStore,
        *,
        max_rules_per_entity: int = 6,
        max_rules_per_unit: int = 24,
        max_negative_rules_per_unit: int = 4,
        max_strategies_per_unit: int = 1,
        candidate_prevalence_smoothing: float = 2.0,
        strong_candidate_prevalence: float = 0.35,
        moderate_candidate_prevalence: float = 0.30,
        min_positive_rule_confidence: float = 0.50,
        min_negative_rule_confidence: float = 0.60,
    ) -> None:
        self.memory_store = memory_store
        self.max_rules_per_entity = max(1, max_rules_per_entity)
        self.max_rules_per_unit = max(1, max_rules_per_unit)
        self.max_negative_rules_per_unit = max(0, max_negative_rules_per_unit)
        self.max_strategies_per_unit = max(0, max_strategies_per_unit)
        self.candidate_prevalence_smoothing = max(
            0.0,
            candidate_prevalence_smoothing,
        )
        self.strong_candidate_prevalence = strong_candidate_prevalence
        self.moderate_candidate_prevalence = min(
            moderate_candidate_prevalence,
            strong_candidate_prevalence,
        )
        self.min_positive_rule_confidence = min_positive_rule_confidence
        self.min_negative_rule_confidence = min_negative_rule_confidence

    def retrieve(
        self,
        problem_unit: ProblemUnit,
        patient_state: PatientState | None = None,
        *,
        case_problem_units: list[ProblemUnit] | None = None,
    ) -> MemoryBundle:
        entity_memories = [
            self._retrieve_entity_memory(
                key_type=key_type,
                entity_name=entity_name,
                role_in_unit=role_in_unit,
                problem_unit=problem_unit,
                patient_state=patient_state,
                case_problem_units=case_problem_units,
            )
            for key_type, entity_name, role_in_unit in _lookup_specs(
                problem_unit,
                patient_state,
            )
        ]
        entity_memories = limit_entity_memory_rules(
            entity_memories,
            max_rules_per_entity=self.max_rules_per_entity,
            max_rules=self.max_rules_per_unit,
            max_negative_rules=self.max_negative_rules_per_unit,
            min_positive_confidence=self.min_positive_rule_confidence,
            min_negative_confidence=self.min_negative_rule_confidence,
        )
        return MemoryBundle(
            candidate_entries=_deduplicate_candidates(
                [
                    candidate
                    for memory in entity_memories
                    for candidate in memory.candidate_entries
                ]
            ),
            experiential_rules=_deduplicate_rules(
                [
                    rule
                    for memory in entity_memories
                    for rule in [
                        *memory.general_experiential_rules,
                        *memory.joint_experiential_rules,
                    ]
                ]
            ),
            strategic_templates=_deduplicate_strategies(
                [
                    template
                    for memory in entity_memories
                    for template in memory.strategic_templates
                ]
            ),
            general_heuristics=[],
            entity_memories=entity_memories,
        )

    def _retrieve_entity_memory(
        self,
        *,
        key_type: str,
        entity_name: str,
        role_in_unit: str,
        problem_unit: ProblemUnit,
        patient_state: PatientState | None,
        case_problem_units: list[ProblemUnit] | None,
    ) -> EntityMemoryBundle:
        candidates = self.memory_store.retrieve_candidates(key_type, entity_name)
        prevalence = self.memory_store.retrieve_candidate_prevalence(
            key_type,
            entity_name,
            denominator_smoothing=self.candidate_prevalence_smoothing,
        )
        rules = sorted(
            self.memory_store.retrieve_experiential_rules(key_type, entity_name),
            key=_rule_selection_key,
            reverse=True,
        )
        applicable = _deduplicate_rules(
            [
                rule
                for rule in rules
                if experiential_rule_applies(
                    rule,
                    problem_unit,
                    patient_state,
                    case_problem_units=case_problem_units,
                )
            ]
        )
        general_rules = [
            rule
            for rule in applicable
            if not _rule_depends_on_other_entity(rule, key_type, entity_name)
        ]
        joint_rules = (
            [
                rule
                for rule in applicable
                if _rule_depends_on_related_entity(rule, key_type, entity_name, problem_unit)
            ]
            if role_in_unit == "anchor_diagnosis"
            else []
        )
        strategies = (
            sorted(
                self.memory_store.retrieve_strategic_templates(key_type, entity_name),
                key=lambda template: template.confidence,
                reverse=True,
            )[: self.max_strategies_per_unit]
            if role_in_unit == "anchor_diagnosis"
            else []
        )
        return EntityMemoryBundle(
            entity_type=key_type,
            entity_name=entity_name,
            role_in_unit=role_in_unit,
            candidate_entries=_deduplicate_candidates(candidates),
            candidate_prevalence_tiers=_candidate_prevalence_tiers(
                candidates,
                prevalence,
                strong_threshold=self.strong_candidate_prevalence,
                moderate_threshold=self.moderate_candidate_prevalence,
            ),
            candidate_prevalence=_candidate_prevalence_values(
                candidates,
                prevalence,
            ),
            general_experiential_rules=_deduplicate_rules(general_rules),
            joint_experiential_rules=_deduplicate_rules(joint_rules),
            strategic_templates=_deduplicate_strategies(strategies),
        )


def _candidate_prevalence_tiers(
    candidates: list[CandidateMedication],
    prevalence: dict[str, float],
    *,
    strong_threshold: float,
    moderate_threshold: float,
) -> dict[str, str]:
    prevalence_by_key = {
        _normalize_entity(drug_name): value
        for drug_name, value in prevalence.items()
    }
    tiers: dict[str, str] = {}
    ranked_candidates = sorted(
        candidates,
        key=lambda candidate: prevalence_by_key.get(
            _normalize_entity(candidate.drug_name),
            0.0,
        ),
        reverse=True,
    )
    for candidate in ranked_candidates:
        value = prevalence_by_key.get(_normalize_entity(candidate.drug_name), 0.0)
        if value >= strong_threshold:
            tiers[candidate.drug_name] = "strong"
        elif value >= moderate_threshold:
            tiers[candidate.drug_name] = "moderate"
    return tiers


def _candidate_prevalence_values(
    candidates: list[CandidateMedication],
    prevalence: dict[str, float],
) -> dict[str, float]:
    prevalence_by_key = {
        _normalize_entity(drug_name): value
        for drug_name, value in prevalence.items()
    }
    return {
        candidate.drug_name: prevalence_by_key.get(
            _normalize_entity(candidate.drug_name),
            0.0,
        )
        for candidate in candidates
    }


_REMOVAL_ACTIONS = {
    PreferenceAction.AVOID,
    PreferenceAction.RANK_DOWN,
    PreferenceAction.REPLACE,
}
_MAX_TENTATIVE_RULES_PER_ENTITY = 2
_MAX_TENTATIVE_RULES_PER_UNIT = 6


def limit_entity_memory_rules(
    memories: list[EntityMemoryBundle],
    *,
    max_rules_per_entity: int,
    max_rules: int,
    max_negative_rules: int,
    min_positive_confidence: float,
    min_negative_confidence: float,
) -> list[EntityMemoryBundle]:
    memories = [
        memory.model_copy(
            update={
                "general_experiential_rules": [
                    rule
                    for rule in memory.general_experiential_rules
                    if _rule_meets_confidence(
                        rule,
                        min_positive_confidence=min_positive_confidence,
                        min_negative_confidence=min_negative_confidence,
                    )
                ],
                "joint_experiential_rules": [
                    rule
                    for rule in memory.joint_experiential_rules
                    if _rule_meets_confidence(
                        rule,
                        min_positive_confidence=min_positive_confidence,
                        min_negative_confidence=min_negative_confidence,
                    )
                ],
            }
        )
        for memory in memories
    ]
    memories = [
        memory.model_copy(
            update={
                "general_experiential_rules": _limit_rules_with_tentative_quota(
                    memory.general_experiential_rules,
                    limit=max_rules_per_entity,
                    tentative_limit=_MAX_TENTATIVE_RULES_PER_ENTITY,
                ),
                "joint_experiential_rules": _limit_rules_with_tentative_quota(
                    memory.joint_experiential_rules,
                    limit=max_rules_per_entity,
                    tentative_limit=_MAX_TENTATIVE_RULES_PER_ENTITY,
                ),
            }
        )
        for memory in memories
    ]
    preferred_robust: list[ExperientialRule] = []
    preferred_tentative: list[ExperientialRule] = []
    remaining: list[ExperientialRule] = []
    for memory in memories:
        general = memory.general_experiential_rules
        joint = memory.joint_experiential_rules
        if general:
            _split_preferred_rules(
                general,
                preferred_robust=preferred_robust,
                preferred_tentative=preferred_tentative,
                remaining=remaining,
            )
        if memory.role_in_unit == "anchor_diagnosis" and joint:
            _split_preferred_rules(
                joint,
                preferred_robust=preferred_robust,
                preferred_tentative=preferred_tentative,
                remaining=remaining,
            )

    remaining.sort(key=_rule_selection_key, reverse=True)
    selected_signatures: set[str] = set()
    negative_count = 0
    tentative_count = 0
    for rule in [*preferred_robust, *preferred_tentative, *remaining]:
        if len(selected_signatures) >= max_rules:
            break
        signature = experiential_rule_signature(rule)
        if signature in selected_signatures:
            continue
        is_negative = rule.preference_action in _REMOVAL_ACTIONS
        minimum_confidence = (
            min_negative_confidence if is_negative else min_positive_confidence
        )
        if rule.confidence < minimum_confidence:
            continue
        if is_negative and negative_count >= max_negative_rules:
            continue
        if (
            rule.evidence_tier == RuleEvidenceTier.TENTATIVE
            and tentative_count >= _MAX_TENTATIVE_RULES_PER_UNIT
        ):
            continue
        selected_signatures.add(signature)
        negative_count += int(is_negative)
        tentative_count += int(
            rule.evidence_tier == RuleEvidenceTier.TENTATIVE
        )

    return [
        memory.model_copy(
            update={
                "general_experiential_rules": [
                    rule
                    for rule in memory.general_experiential_rules
                    if experiential_rule_signature(rule) in selected_signatures
                ],
                "joint_experiential_rules": [
                    rule
                    for rule in memory.joint_experiential_rules
                    if experiential_rule_signature(rule) in selected_signatures
                ],
            }
        )
        for memory in memories
    ]


def _limit_rules_with_tentative_quota(
    rules: list[ExperientialRule],
    *,
    limit: int,
    tentative_limit: int,
) -> list[ExperientialRule]:
    ordered = sorted(rules, key=_rule_selection_key, reverse=True)
    robust = [
        rule for rule in ordered
        if rule.evidence_tier == RuleEvidenceTier.ROBUST
    ]
    tentative = [
        rule for rule in ordered
        if rule.evidence_tier == RuleEvidenceTier.TENTATIVE
    ]
    maximum_tentative = limit - 1 if robust and limit > 0 else limit
    tentative_slots = min(
        tentative_limit,
        len(tentative),
        maximum_tentative,
    )
    robust_slots = min(len(robust), limit - tentative_slots)
    tentative_slots = min(len(tentative), limit - robust_slots)
    return [*robust[:robust_slots], *tentative[:tentative_slots]]


def _split_preferred_rules(
    rules: list[ExperientialRule],
    *,
    preferred_robust: list[ExperientialRule],
    preferred_tentative: list[ExperientialRule],
    remaining: list[ExperientialRule],
) -> None:
    robust = [
        rule for rule in rules
        if rule.evidence_tier == RuleEvidenceTier.ROBUST
    ]
    tentative = [
        rule for rule in rules
        if rule.evidence_tier == RuleEvidenceTier.TENTATIVE
    ]
    if robust:
        preferred_robust.append(robust[0])
        remaining.extend(robust[1:])
    if tentative:
        preferred_tentative.append(tentative[0])
        remaining.extend(tentative[1:])


def _rule_meets_confidence(
    rule: ExperientialRule,
    *,
    min_positive_confidence: float,
    min_negative_confidence: float,
) -> bool:
    minimum = (
        min_negative_confidence
        if rule.preference_action in _REMOVAL_ACTIONS
        else min_positive_confidence
    )
    return rule.confidence >= minimum


def _rule_selection_key(
    rule: ExperientialRule,
) -> tuple[int, float, float, float, int, int]:
    positive = rule.preference_action not in _REMOVAL_ACTIONS
    return (
        int(rule.evidence_tier == RuleEvidenceTier.ROBUST),
        rule.mean_jaccard_gain,
        rule.mean_f1_gain,
        rule.confidence,
        rule.support_count,
        int(positive),
    )


def _lookup_specs(
    problem_unit: ProblemUnit,
    patient_state: PatientState | None = None,
) -> list[tuple[str, str, str]]:
    anchor_type, anchor_name = parse_problem_unit_anchor(
        problem_unit.anchor_diagnosis,
        diagnosis_names=patient_state.diagnosis_names if patient_state else None,
        procedure_names=patient_state.procedure_names if patient_state else None,
    )
    specs = [
        (anchor_type, anchor_name, "anchor_diagnosis"),
        *(
            ("diagnosis", diagnosis, "related_diagnosis")
            for diagnosis in problem_unit.related_diagnoses
        ),
        *(
            ("procedure", procedure, "related_procedure")
            for procedure in problem_unit.related_procedures
        ),
    ]
    result: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for spec in specs:
        key = (spec[0], _normalize_entity(spec[1]))
        if key in seen:
            continue
        seen.add(key)
        result.append(spec)
    return result


def _rule_depends_on_other_entity(
    rule: ExperientialRule,
    owner_type: str,
    owner_name: str,
) -> bool:
    owner = (owner_type, _normalize_entity(owner_name))
    return any(
        (condition.entity_type, _normalize_entity(condition.name)) != owner
        for condition in _rule_entity_conditions(rule)
    )


def _rule_depends_on_related_entity(
    rule: ExperientialRule,
    owner_type: str,
    owner_name: str,
    problem_unit: ProblemUnit,
) -> bool:
    owner = (owner_type, _normalize_entity(owner_name))
    related = {
        *(('diagnosis', _normalize_entity(name)) for name in problem_unit.related_diagnoses),
        *(('procedure', _normalize_entity(name)) for name in problem_unit.related_procedures),
    }
    positive_conditions = [*rule.conditions.all_of, *rule.conditions.any_of]
    return any(
        (condition.entity_type, _normalize_entity(condition.name)) != owner
        and (condition.entity_type, _normalize_entity(condition.name)) in related
        for condition in positive_conditions
    )


def _rule_entity_conditions(rule: ExperientialRule) -> list[RuleEntityCondition]:
    return [
        *rule.conditions.all_of,
        *rule.conditions.any_of,
        *rule.conditions.none_of,
    ]


def _deduplicate_candidates(items: list[CandidateMedication]) -> list[CandidateMedication]:
    seen: set[str] = set()
    deduped: list[CandidateMedication] = []
    for item in items:
        key = _normalize_drug_name(item.drug_name)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _deduplicate_rules(items: list[ExperientialRule]) -> list[ExperientialRule]:
    seen_ids: set[str] = set()
    seen_signatures: set[str] = set()
    deduped: list[ExperientialRule] = []
    for item in items:
        signature = experiential_rule_signature(item)
        if item.rule_id in seen_ids or signature in seen_signatures:
            continue
        seen_ids.add(item.rule_id)
        seen_signatures.add(signature)
        deduped.append(item)
    return deduped


def _deduplicate_strategies(items: list[StrategicTemplate]) -> list[StrategicTemplate]:
    seen: set[str] = set()
    deduped: list[StrategicTemplate] = []
    for item in items:
        if item.strategy_id in seen:
            continue
        seen.add(item.strategy_id)
        deduped.append(item)
    return deduped


def experiential_rule_applies(
    rule: ExperientialRule,
    problem_unit: ProblemUnit,
    patient_state: PatientState | None = None,
    *,
    case_problem_units: list[ProblemUnit] | None = None,
) -> bool:
    diagnoses = {
        _normalize_entity(value)
        for value in problem_unit_entity_names(
            problem_unit,
            "diagnosis",
            diagnosis_names=patient_state.diagnosis_names if patient_state else None,
            procedure_names=patient_state.procedure_names if patient_state else None,
        )
    }
    procedures = {
        _normalize_entity(value)
        for value in problem_unit_entity_names(
            problem_unit,
            "procedure",
            diagnosis_names=patient_state.diagnosis_names if patient_state else None,
            procedure_names=patient_state.procedure_names if patient_state else None,
        )
    }

    conditions = rule.conditions
    if conditions.unit_roles and problem_unit.role.value not in conditions.unit_roles:
        return False
    if not all(_entity_condition_matches(item, diagnoses, procedures) for item in conditions.all_of):
        return False
    if conditions.any_of and not any(
        _entity_condition_matches(item, diagnoses, procedures) for item in conditions.any_of
    ):
        return False
    if any(_entity_condition_matches(item, diagnoses, procedures) for item in conditions.none_of):
        return False
    if conditions.demographics:
        if patient_state is None:
            return False
        if not all(
            _demographic_condition_matches(item, patient_state.demographics)
            for item in conditions.demographics
        ):
            return False
    factors = conditions.clinical_factors
    if factors.abnormal_labs or factors.allergies or factors.historical_medications:
        if patient_state is None:
            return False
        lab_values = list(patient_state.labs)
        for unit in case_problem_units or [problem_unit]:
            lab_values.extend(unit.relevant_labs)
        labs = abnormal_lab_names(lab_values)
        allergies = explicit_allergy_text(patient_state.notes_summary)
        history_medications = historical_medication_names(patient_state.medication_history)
        if not all(_normalize_entity(name) in labs for name in factors.abnormal_labs):
            return False
        if not all(allergy_name_matches(name, allergies) for name in factors.allergies):
            return False
        if not all(
            _normalize_drug_name(name) in history_medications
            for name in factors.historical_medications
        ):
            return False
    return True


def _entity_condition_matches(
    condition: RuleEntityCondition,
    diagnoses: set[str],
    procedures: set[str],
) -> bool:
    values = diagnoses if condition.entity_type == "diagnosis" else procedures
    return _normalize_entity(condition.name) in values


def _demographic_condition_matches(
    condition: RuleDemographicCondition,
    demographics: dict[str, object],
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
        expected_values = expected if isinstance(expected, (list, tuple, set)) else [expected]
        found = _comparable(actual) in {_comparable(value) for value in expected_values}
        return found if condition.operator == "in" else not found
    try:
        actual_number = float(actual)
        expected_number = float(expected)
    except (TypeError, ValueError):
        return False
    return actual_number >= expected_number if condition.operator == "gte" else actual_number <= expected_number


def _comparable(value: object) -> object:
    return value.strip().casefold() if isinstance(value, str) else value


def _normalize_entity(value: str) -> str:
    return " ".join(str(value).strip().casefold().split())


def _normalize_drug_name(value: str) -> str:
    return " ".join(str(value).strip().casefold().split())
