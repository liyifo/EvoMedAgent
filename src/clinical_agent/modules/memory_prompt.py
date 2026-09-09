from __future__ import annotations

from typing import Any

from clinical_agent.modules.memory_retriever import limit_entity_memory_rules
from clinical_agent.schemas.memory import (
    EntityMemoryBundle,
    ExperientialRule,
    MemoryBundle,
    PreferenceAction,
    RuleEvidenceTier,
    StrategicTemplate,
)
from clinical_agent.schemas.planning import ProblemUnit, parse_problem_unit_anchor


_STRONG_POSITIVE_RULE_CONFIDENCE = 0.65
_STRONG_POSITIVE_RULE_JACCARD_GAIN: float | None = None


def project_memory_bundle(
    memory_bundle: MemoryBundle,
    problem_unit: ProblemUnit | None = None,
    *,
    max_rules_per_entity: int | None = None,
    max_rules_per_unit: int | None = None,
    max_negative_rules_per_unit: int = 4,
    min_positive_confidence: float = 0.5,
    min_negative_confidence: float = 0.6,
) -> dict[str, Any]:
    entity_memories = memory_bundle.entity_memories or _legacy_entity_memories(
        memory_bundle,
        problem_unit,
    )
    if max_rules_per_entity is not None and max_rules_per_unit is not None:
        entity_memories = limit_entity_memory_rules(
            entity_memories,
            max_rules_per_entity=max_rules_per_entity,
            max_rules=max_rules_per_unit,
            max_negative_rules=max_negative_rules_per_unit,
            min_positive_confidence=min_positive_confidence,
            min_negative_confidence=min_negative_confidence,
        )
    return {
        "entities": [_project_entity_memory(memory) for memory in entity_memories],
        "decision_hints": _project_decision_hints(
            entity_memories,
            memory_bundle.patient_conditioned_replay_enabled,
            memory_bundle.patient_conditioned_references,
        ),
    }


def project_experiential_rule(rule: ExperientialRule) -> dict[str, Any]:
    return {
        "rule_id": rule.rule_id,
        "conditions": rule.conditions.model_dump(mode="json"),
        "preference_action": rule.preference_action.value,
        "source_regimen": list(rule.source_regimen),
        "target_regimen": list(rule.target_regimen),
        "reliability": _rule_reliability(rule),
        "confidence": round(rule.confidence, 4),
        "support_count": rule.support_count,
        "eligible_count": rule.eligible_count,
        "mean_jaccard_gain": round(rule.mean_jaccard_gain, 6),
        "mean_f1_gain": round(rule.mean_f1_gain, 6),
        "rationale": rule.rationale,
    }


def _rule_reliability(rule: ExperientialRule) -> str:
    """Expose a compact evidence grade while keeping evaluator counts hidden."""

    if rule.evidence_tier == RuleEvidenceTier.TENTATIVE:
        return "case_specific"
    if _strong_positive(rule):
        return "high"
    return "supported"


def _project_decision_hints(
    memories: list[EntityMemoryBundle],
    patient_conditioned_replay_enabled: bool,
    patient_conditioned_references: list[Any],
) -> dict[str, Any]:
    rules = [
        rule
        for memory in memories
        for rule in [
            *memory.general_experiential_rules,
            *memory.joint_experiential_rules,
        ]
    ]
    favor: list[str] = []
    conditional_favor: list[str] = []
    tentative_favor: list[str] = []
    disfavor: list[str] = []
    replacements: list[dict[str, Any]] = []
    for rule in rules:
        if rule.preference_action in {
            PreferenceAction.PREFER,
            PreferenceAction.RANK_UP,
        }:
            target = (
                tentative_favor
                if rule.evidence_tier == RuleEvidenceTier.TENTATIVE
                else favor
                if _strong_positive(rule)
                else conditional_favor
            )
            target.extend(rule.target_regimen)
        elif rule.preference_action in {
            PreferenceAction.AVOID,
            PreferenceAction.RANK_DOWN,
        }:
            disfavor.extend(rule.source_regimen)
        else:
            target = (
                tentative_favor
                if rule.evidence_tier == RuleEvidenceTier.TENTATIVE
                else favor
                if _strong_positive(rule)
                else conditional_favor
            )
            target.extend(rule.target_regimen)
            target_keys = {_normalized_name(name) for name in rule.target_regimen}
            disfavor.extend(
                name
                for name in rule.source_regimen
                if _normalized_name(name) not in target_keys
            )
            replacements.append(
                {
                    "source_regimen": list(rule.source_regimen),
                    "target_regimen": list(rule.target_regimen),
                    "confidence": round(rule.confidence, 4),
                    "reliability": _rule_reliability(rule),
                }
            )
    recurrent_candidates = _dedupe_names(
        [
            drug_name
            for memory in memories
            for drug_name, tier in memory.candidate_prevalence_tiers.items()
            if tier == "strong"
        ]
    )
    contextual_candidates = _dedupe_names(
        [
            drug_name
            for memory in memories
            for drug_name, tier in memory.candidate_prevalence_tiers.items()
            if tier == "moderate"
        ]
    )
    favor = _dedupe_names(favor)
    favor_keys = {_normalized_name(value) for value in favor}
    conditional_favor = [
        value
        for value in _dedupe_names(conditional_favor)
        if _normalized_name(value) not in favor_keys
    ]
    tentative_favor = [
        value
        for value in _dedupe_names(tentative_favor)
        if _normalized_name(value) not in favor_keys
    ]
    disfavor = _dedupe_names(disfavor)
    disfavor_keys = {_normalized_name(value) for value in disfavor}
    conflicts = [
        value for value in favor if _normalized_name(value) in disfavor_keys
    ]
    hints = {
        "rule_favored": favor,
        "conditional_rule_candidates": conditional_favor,
        "recurrent_candidates": recurrent_candidates,
        "contextual_candidates": contextual_candidates,
        "disfavor": disfavor,
        "replacements": replacements,
        "conflicts": conflicts,
    }
    if tentative_favor:
        hints["tentative_rule_candidates"] = tentative_favor
    if patient_conditioned_replay_enabled:
        hints["patient_replay_mode"] = True
        hints["patient_replay_options"] = [
            reference.model_dump(mode="json")
            for reference in patient_conditioned_references
        ]
    return hints


def _strong_positive(rule: ExperientialRule) -> bool:
    return (
        rule.evidence_tier == RuleEvidenceTier.ROBUST
        and (
            rule.confidence >= _STRONG_POSITIVE_RULE_CONFIDENCE
            or _objective_strong_positive(rule)
        )
    )


def _objective_strong_positive(rule: ExperientialRule) -> bool:
    threshold = _STRONG_POSITIVE_RULE_JACCARD_GAIN
    return (
        threshold is not None
        and rule.mean_jaccard_gain >= threshold
        and rule.mean_f1_gain >= 0.0
    )


def _dedupe_names(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = _normalized_name(value)
        if key and key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _normalized_name(value: str) -> str:
    return " ".join(value.strip().casefold().split())


def _project_entity_memory(memory: EntityMemoryBundle) -> dict[str, Any]:
    return {
        "entity_type": memory.entity_type,
        "entity_name": memory.entity_name,
        "role_in_unit": memory.role_in_unit,
        "general_memory": {
            "candidate_layer": [item.drug_name for item in memory.candidate_entries],
            "candidate_prevalence_tiers": dict(
                memory.candidate_prevalence_tiers
            ),
            "candidate_prevalence": {
                name: round(value, 4)
                for name, value in memory.candidate_prevalence.items()
            },
            "experiential_layer": [
                project_experiential_rule(rule)
                for rule in memory.general_experiential_rules
            ],
            "strategic_layer": [
                _project_strategy(template)
                for template in memory.strategic_templates
            ],
        },
        "joint_memory": {
            "experiential_layer": [
                project_experiential_rule(rule)
                for rule in memory.joint_experiential_rules
            ]
        },
    }


def _project_strategy(template: StrategicTemplate) -> dict[str, Any]:
    return {
        "anchor_diagnosis": template.anchor_diagnosis,
        "reasoning_steps": list(template.reasoning_steps),
        "required_checks": list(template.required_checks),
        "tool_triggers": list(template.tool_triggers),
    }


def _legacy_entity_memories(
    memory_bundle: MemoryBundle,
    problem_unit: ProblemUnit | None,
) -> list[EntityMemoryBundle]:
    if problem_unit is None:
        return [
            EntityMemoryBundle(
                entity_type="diagnosis",
                entity_name="legacy_unit_memory",
                role_in_unit="anchor_diagnosis",
                candidate_entries=memory_bundle.candidate_entries,
                general_experiential_rules=memory_bundle.experiential_rules,
                strategic_templates=memory_bundle.strategic_templates,
            )
        ]

    anchor_type, anchor_name = parse_problem_unit_anchor(
        problem_unit.anchor_diagnosis
    )
    specs = [
        (anchor_type, anchor_name, "anchor_diagnosis"),
        *(
            ("diagnosis", name, "related_diagnosis")
            for name in problem_unit.related_diagnoses
        ),
        *(
            ("procedure", name, "related_procedure")
            for name in problem_unit.related_procedures
        ),
    ]
    memories: list[EntityMemoryBundle] = []
    for entity_type, entity_name, role in specs:
        general_rules = [
            rule
            for rule in memory_bundle.experiential_rules
            if _rule_is_general_for_entity(rule, entity_type, entity_name)
        ]
        joint_rules = (
            [
                rule
                for rule in memory_bundle.experiential_rules
                if _rule_is_joint_for_anchor(rule, entity_type, entity_name)
            ]
            if role == "anchor_diagnosis"
            else []
        )
        strategies = [
            template
            for template in memory_bundle.strategic_templates
            if _same_text(template.anchor_diagnosis, entity_name)
        ]
        memories.append(
            EntityMemoryBundle(
                entity_type=entity_type,
                entity_name=entity_name,
                role_in_unit=role,
                candidate_entries=(
                    memory_bundle.candidate_entries if role == "anchor_diagnosis" else []
                ),
                general_experiential_rules=general_rules,
                joint_experiential_rules=joint_rules,
                strategic_templates=strategies,
            )
        )
    return memories


def _rule_is_general_for_entity(
    rule: ExperientialRule,
    entity_type: str,
    entity_name: str,
) -> bool:
    conditions = [
        *rule.conditions.all_of,
        *rule.conditions.any_of,
        *rule.conditions.none_of,
    ]
    positive = [*rule.conditions.all_of, *rule.conditions.any_of]
    return (
        (not positive or any(_condition_matches(item, entity_type, entity_name) for item in positive))
        and all(_condition_matches(item, entity_type, entity_name) for item in conditions)
    )


def _rule_is_joint_for_anchor(
    rule: ExperientialRule,
    entity_type: str,
    entity_name: str,
) -> bool:
    positive = [*rule.conditions.all_of, *rule.conditions.any_of]
    return any(_condition_matches(item, entity_type, entity_name) for item in positive) and any(
        not _condition_matches(item, entity_type, entity_name)
        for item in positive
    )


def _condition_matches(condition: Any, entity_type: str, entity_name: str) -> bool:
    return condition.entity_type == entity_type and _same_text(condition.name, entity_name)


def _same_text(left: str, right: str) -> bool:
    return " ".join(left.casefold().split()) == " ".join(right.casefold().split())
