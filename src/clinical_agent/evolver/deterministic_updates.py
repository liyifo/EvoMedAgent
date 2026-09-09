from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any

from clinical_agent.evolver.evolution_groups import EvolutionGroup
from clinical_agent.evolver.memory_materializer import memory_slice
from clinical_agent.schemas.evolve import (
    CaseCard,
    FailureCard,
    FailureConditions,
    FailureType,
    ExperientialMemoryScope,
    MemoryLayer,
    MemoryMutation,
    MemoryMutationAction,
    MemoryUpdateProposal,
    ProposalActionType,
)
from clinical_agent.schemas.memory import (
    ExperientialConditions,
    ExperientialRule,
    PreferenceAction,
    RuleClinicalFactors,
    RuleEntityCondition,
)
from clinical_agent.schemas.planning import problem_unit_entity_names


def candidate_proposals(
    failures: list[FailureCard], *, case_cards: list[CaseCard]
) -> list[MemoryUpdateProposal]:
    grouped: dict[tuple[str, str], list[FailureCard]] = defaultdict(list)
    names: dict[tuple[str, str], str] = {}
    for failure in failures:
        if failure.failure_type != FailureType.CANDIDATE_MISS:
            continue
        drug = failure.effective_context.get("missing_drug")
        if not isinstance(drug, str) or not drug:
            continue
        key = (failure.target_key, _normalize(drug))
        grouped[key].append(failure)
        names.setdefault(key, drug)

    return [
        _candidate_proposal(
            target_key,
            names[(target_key, drug_key)],
            cards,
            denominator=_candidate_denominator(target_key, case_cards),
        )
        for (target_key, drug_key), cards in sorted(grouped.items())
    ]


def experiential_candidate_prerequisites(
    proposals: list[MemoryUpdateProposal],
    *,
    failures: list[FailureCard],
    case_cards: list[CaseCard],
    memory_payload: dict[str, Any],
) -> tuple[list[MemoryUpdateProposal], dict[str, list[str]]]:
    """Create label-supported candidate prerequisites for experiential targets."""

    failures_by_id = {failure.failure_id: failure for failure in failures}
    cases_by_id = {case.case_id: case for case in case_cards}
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    blocked: dict[str, list[str]] = {}

    for proposal in proposals:
        mutation = proposal.mutation
        if proposal.target_layer != MemoryLayer.EXPERIENTIAL or mutation is None:
            continue
        source_failures = [
            failures_by_id[failure_id]
            for failure_id in proposal.source_failure_ids
            if failure_id in failures_by_id
        ]
        source_cases = [
            cases_by_id[case_id]
            for case_id in proposal.source_case_ids
            if case_id in cases_by_id
        ]
        available = _candidate_names_for_target(
            source_failures,
            source_cases=source_cases,
            target_key=mutation.target_key,
            memory_payload=memory_payload,
        )
        for entry in mutation.entries:
            rule = ExperientialRule.model_validate(entry)
            for drug in rule.target_regimen:
                drug_key = _normalize(drug)
                if drug_key in available:
                    continue
                supporting_cases = [
                    case
                    for case in source_cases
                    if drug_key
                    in {_normalize(value) for value in case.true_medications}
                ]
                if not supporting_cases:
                    blocked.setdefault(proposal.proposal_id, []).append(
                        f"target_regimen_drug_not_candidate_or_source_label:{drug}"
                    )
                    continue
                if not mutation.target_key.startswith(("diagnosis:", "procedure:")):
                    blocked.setdefault(proposal.proposal_id, []).append(
                        f"candidate_owner_unresolved:{drug}:{mutation.target_key}"
                    )
                    continue
                key = (mutation.target_key, drug_key)
                record = grouped.setdefault(
                    key,
                    {
                        "drug": drug,
                        "failures": {},
                        "cases": {},
                    },
                )
                record["failures"].update(
                    {failure.failure_id: failure for failure in source_failures}
                )
                record["cases"].update(
                    {case.case_id: case for case in supporting_cases}
                )
                available.add(drug_key)

    prerequisites = []
    for (target_key, _), record in sorted(grouped.items()):
        cards = sorted(record["failures"].values(), key=lambda item: item.failure_id)
        proposal = _candidate_proposal(
            target_key,
            record["drug"],
            cards,
            denominator=_candidate_denominator(target_key, case_cards),
        )
        source_case_ids = sorted(record["cases"])
        proposal.source_case_ids = source_case_ids
        proposal.proposed_payload["deterministic_kind"] = (
            "experiential_candidate_prerequisite"
        )
        proposal.validation_requirements = [
            "source_label_membership",
            "structural_validation",
        ]
        prerequisites.append(proposal)
    return prerequisites, {
        proposal_id: list(dict.fromkeys(reasons))
        for proposal_id, reasons in blocked.items()
    }


def _candidate_names_for_target(
    failures: list[FailureCard],
    *,
    source_cases: list[CaseCard],
    target_key: str,
    memory_payload: dict[str, Any],
) -> set[str]:
    names = {
        name
        for entry in memory_slice(memory_payload, target_key).get("candidate_entries", [])
        if (name := _candidate_entry_name(entry))
    }
    affected_unit_ids = {
        failure.affected_unit_id
        for failure in failures
        if failure.affected_unit_id
    }
    failure_target_keys = {
        failure.target_key
        for failure in failures
        if failure.target_key.startswith(("diagnosis:", "procedure:"))
    }
    names.update(
        _normalize(drug)
        for case in source_cases
        for unit_id, entity_candidates in case.entity_candidate_sets.items()
        if not affected_unit_ids or unit_id in affected_unit_ids
        for failure_target_key in failure_target_keys
        for drug in entity_candidates.get(failure_target_key, [])
    )
    if target_key.startswith(("diagnosis:", "procedure:")):
        names.update(
            _normalize(drug)
            for case in source_cases
            for unit_id, entity_candidates in case.entity_candidate_sets.items()
            if not affected_unit_ids or unit_id in affected_unit_ids
            for drug in entity_candidates.get(target_key, [])
        )
        return names

    names.update(
        _normalize(drug)
        for case in source_cases
        for unit_id, drugs in case.candidate_sets.items()
        if not affected_unit_ids or unit_id in affected_unit_ids
        for drug in drugs
    )
    return names


def _candidate_entry_name(entry: Any) -> str:
    value = entry.get("drug_name") if isinstance(entry, dict) else entry
    return _normalize(str(value)) if value not in (None, "") else ""


def decomposition_proposals(
    failures: list[FailureCard],
) -> list[MemoryUpdateProposal]:
    grouped: dict[str, list[FailureCard]] = defaultdict(list)
    for failure in failures:
        if failure.failure_type == FailureType.DECOMPOSITION_MISS:
            grouped[failure.target_key].append(failure)

    proposals: list[MemoryUpdateProposal] = []
    for target_key, cards in sorted(grouped.items()):
        entity_type, entity_name = _decomposition_entity(target_key)
        mutation = MemoryMutation(
            target_layer=MemoryLayer.GENERAL_HEURISTIC,
            action=MemoryMutationAction.ADD,
            target_key=target_key,
            entries=[
                {
                    "text": (
                        f"Ensure {entity_type} '{entity_name}' is assigned to at least "
                        "one clinically appropriate problem unit; uncertain supplemental "
                        "entities may appear in more than one relevant unit."
                    )
                }
            ],
            rationale="Prevent repeated omission of a supplied diagnosis/procedure during planning.",
        )
        proposals.append(
            _proposal(
                group_key=f"decomposition-direct|{target_key}",
                failures=cards,
                mutation=mutation,
                action_type=ProposalActionType.ADD_GENERAL_HEURISTIC,
                expected_effect="Improve complete and clinically coherent entity assignment.",
                deterministic_kind="decomposition_miss",
            )
        )
    return proposals


def _decomposition_entity(target_key: str) -> tuple[str, str]:
    prefix = "general_heuristic:planner:"
    scoped = target_key[len(prefix):] if target_key.startswith(prefix) else target_key
    if ":" not in scoped:
        return "entity", scoped
    return tuple(scoped.split(":", 1))  # type: ignore[return-value]


def simple_selection_proposal(
    group: EvolutionGroup,
    *,
    memory_payload: dict[str, Any],
    min_support: int,
    allow_existing_memory: bool = False,
    deterministic_kind: str = "simple_selection",
) -> MemoryUpdateProposal | None:
    if group.failure_type != FailureType.SELECTION_MISS:
        return None
    failures = list(group.failures)
    distinct_case_count = len({failure.case_id for failure in failures})
    if distinct_case_count < min_support:
        return None
    if any(
        failure.effective_context.get("selection_direction") != "missing"
        for failure in failures
    ):
        return None
    if any(_selection_requires_clinical_review(failure) for failure in failures):
        return None
    drugs = {
        str(failure.effective_context.get("missed_selected_drug", ""))
        for failure in failures
    }
    if not drugs or any(not drug for drug in drugs):
        return None
    regimens = {
        tuple(
            sorted(
                _normalize(str(drug))
                for drug in failure.effective_context.get("affected_regimen", [])
            )
        )
        for failure in failures
        if failure.effective_context.get("affected_regimen")
    }
    if regimens:
        if len(regimens) != 1 or any(
            not failure.effective_context.get("affected_regimen")
            for failure in failures
        ):
            return None
        first_regimen = failures[0].effective_context.get("affected_regimen", [])
        target_regimen = [str(drug) for drug in first_regimen]
        if {_normalize(drug) for drug in drugs} - {
            _normalize(drug) for drug in target_regimen
        }:
            return None
    elif len(drugs) == 1:
        target_regimen = [next(iter(drugs))]
    else:
        return None
    mutation_target_key = group.target_key
    existing_rules = memory_slice(memory_payload, mutation_target_key).get(
        "experiential_rules", []
    )
    if existing_rules and not allow_existing_memory:
        return None

    conditions = [
        experiential_conditions_from_failure(
            failure,
            group.target_key,
            include_full_unit_context=False,
        )
        for failure in failures
    ]
    signatures = {
        json.dumps(value.model_dump(mode="json"), sort_keys=True)
        for value in conditions
    }
    if len(signatures) != 1:
        return None

    drug_key = "|".join(sorted(target_regimen))
    rule = ExperientialRule(
        rule_id=_stable_id("exp-direct", group.group_key, drug_key),
        conditions=conditions[0],
        preference_action=PreferenceAction.RANK_UP,
        source_regimen=[],
        target_regimen=target_regimen,
        rationale=(
            "A labeled omission under one consistent clinical context; full-corpus "
            "validation determines its evidence tier and applicability."
        ),
    )
    if _experiential_rule_signature(rule) in {
        _experiential_rule_signature(ExperientialRule.model_validate(entry))
        for entry in existing_rules
    }:
        return None
    mutation = MemoryMutation(
        target_layer=MemoryLayer.EXPERIENTIAL,
        action=MemoryMutationAction.ADD,
        target_key=mutation_target_key,
        entries=[rule.model_dump(mode="json")],
        metadata={
            "experiential_memory_scope": _deterministic_memory_scope(
                rule,
                mutation_target_key,
                anchor_key=_anchor_memory_key(failures[0].anchor_diagnosis),
            ).value
        },
        rationale="Add one directly supported rank-up rule.",
    )
    return _proposal(
        group_key=group.group_key,
        failures=failures,
        mutation=mutation,
        action_type=ProposalActionType.ADD_EXPERIENTIAL_RULE,
        expected_effect="Recover a repeatedly omitted candidate medication.",
        deterministic_kind=deterministic_kind,
    )


def _anchor_memory_key(anchor_diagnosis: str) -> str:
    return (
        anchor_diagnosis
        if anchor_diagnosis.startswith("procedure:")
        else f"diagnosis:{anchor_diagnosis}"
    )


def _deterministic_memory_scope(
    rule: ExperientialRule,
    owner_key: str,
    *,
    anchor_key: str,
) -> ExperientialMemoryScope:
    if _normalize(owner_key) != _normalize(anchor_key):
        return ExperientialMemoryScope.TARGET_GENERAL
    owner_type, owner_name = owner_key.split(":", 1)
    owner = (owner_type, _normalize(owner_name))
    positive = {
        (condition.entity_type, _normalize(condition.name))
        for condition in [
            *rule.conditions.all_of,
            *rule.conditions.any_of,
        ]
    }
    return (
        ExperientialMemoryScope.ANCHOR_JOINT_FOR_TARGET
        if any(value != owner for value in positive)
        else ExperientialMemoryScope.ANCHOR_GENERAL
    )


def _experiential_rule_signature(rule: ExperientialRule) -> str:
    return json.dumps(
        {
            "conditions": rule.conditions.model_dump(mode="json"),
            "preference_action": rule.preference_action.value,
            "source_regimen": sorted(_normalize(value) for value in rule.source_regimen),
            "target_regimen": sorted(_normalize(value) for value in rule.target_regimen),
        },
        sort_keys=True,
    )


def _selection_requires_clinical_review(failure: FailureCard) -> bool:
    """Keep safety-, patch-, and evidence-sensitive omissions out of direct evolution."""

    drug_key = _normalize(
        str(failure.effective_context.get("missed_selected_drug", ""))
    )
    if not drug_key:
        return True
    if failure.audit_critiques:
        return True
    return any(
        action.action_type.value in {"remove_drug", "replace_drug"}
        and _normalize(action.drug_name or "") == drug_key
        for action in failure.patch_actions
    )


def _candidate_proposal(
    target_key: str,
    drug: str,
    failures: list[FailureCard],
    *,
    denominator: int,
) -> MemoryUpdateProposal:
    mutation = MemoryMutation(
        target_layer=MemoryLayer.CANDIDATE,
        action=MemoryMutationAction.ADD,
        target_key=target_key,
        entries=[{"drug_name": drug}],
        metadata={
            "candidate_statistics": {
                drug: {
                    "support": len({failure.case_id for failure in failures}),
                    "denominator": denominator,
                }
            }
        },
        rationale="Add a labeled medication missing from this entity candidate set.",
    )
    return _proposal(
        group_key=f"candidate-direct|{target_key}|{_normalize(drug)}",
        failures=failures,
        mutation=mutation,
        action_type=ProposalActionType.ADD_CANDIDATE,
        expected_effect="Increase candidate recall for a supplied ground-truth medication.",
        deterministic_kind="candidate_miss",
    )


def _proposal(
    *,
    group_key: str,
    failures: list[FailureCard],
    mutation: MemoryMutation,
    action_type: ProposalActionType,
    expected_effect: str,
    deterministic_kind: str,
) -> MemoryUpdateProposal:
    source_failure_ids = sorted({failure.failure_id for failure in failures})
    source_case_ids = sorted({failure.case_id for failure in failures})
    proposal_id = _stable_id(
        "proposal",
        group_key,
        deterministic_kind,
        json.dumps(
            mutation.model_dump(mode="json"),
            ensure_ascii=True,
            sort_keys=True,
        ),
        *source_failure_ids,
    )
    return MemoryUpdateProposal(
        proposal_id=proposal_id,
        source_failure_ids=source_failure_ids,
        source_case_ids=source_case_ids,
        target_layer=mutation.target_layer,
        target_key=mutation.target_key,
        action_type=action_type,
        rationale=mutation.rationale,
        proposed_payload={
            "deterministic_kind": deterministic_kind,
            "updates": {"mutation": mutation.model_dump(mode="json")},
        },
        expected_effect=expected_effect,
        validation_requirements=[
            "semantic_failure_attribution",
            "structural_validation",
            "layer_specific_validation",
        ],
        mutation=mutation,
    )


def _candidate_denominator(
    target_key: str, case_cards: list[CaseCard]
) -> int:
    if ":" not in target_key:
        return 0
    entity_type, entity_name = target_key.split(":", 1)
    target = _normalize(entity_name)
    count = 0
    for case in case_cards:
        if entity_type == "diagnosis":
            entities = {
                _normalize(name)
                for unit in case.problem_units
                for name in problem_unit_entity_names(unit, "diagnosis")
            }
        elif entity_type == "procedure":
            entities = {
                _normalize(name)
                for unit in case.problem_units
                for name in problem_unit_entity_names(unit, "procedure")
            }
        else:
            continue
        if target in entities:
            count += 1
    return count


def experiential_conditions_from_failure(
    failure: FailureCard,
    target_key: str,
    *,
    include_full_unit_context: bool = False,
) -> ExperientialConditions:
    """Convert detailed attribution context into coarse retrievable conditions."""

    raw = failure.effective_context.get("conditions")
    conditions = (
        FailureConditions.model_validate(raw)
        if isinstance(raw, dict)
        else FailureConditions()
    )
    all_of = list(conditions.all_of)
    any_of = list(conditions.any_of)
    none_of = list(conditions.none_of)
    if not all_of and not any_of and ":" in target_key:
        entity_type, entity_name = target_key.split(":", 1)
        if entity_type in {"diagnosis", "procedure"}:
            all_of.append(
                RuleEntityCondition(entity_type=entity_type, name=entity_name)
            )
    if include_full_unit_context:
        supplied_entities = [
            _anchor_entity_condition(failure.anchor_diagnosis),
            *(
                RuleEntityCondition(entity_type="diagnosis", name=name)
                for name in failure.related_diagnoses
            ),
            *(
                RuleEntityCondition(entity_type="procedure", name=name)
                for name in failure.related_procedures
            ),
        ]
        seen = {
            (condition.entity_type, _normalize(condition.name))
            for condition in all_of
        }
        for condition in supplied_entities:
            identity = (condition.entity_type, _normalize(condition.name))
            if condition.name.strip() and identity not in seen:
                all_of.append(condition)
                seen.add(identity)
    factors = conditions.clinical_factors
    unit_role = str(failure.effective_context.get("unit_role") or "")
    unit_roles = (
        [unit_role]
        if unit_role
        in {"primary", "comorbidity_coupled", "constraint", "background"}
        else []
    )
    return ExperientialConditions(
        all_of=all_of,
        any_of=any_of,
        none_of=none_of,
        unit_roles=unit_roles,
        clinical_factors=RuleClinicalFactors(
            abnormal_labs=_observation_names(factors.abnormal_labs),
            allergies=_observation_names(factors.allergies),
            historical_medications=_observation_names(
                factors.historical_medications
            ),
        ),
    )


def _anchor_entity_condition(anchor_diagnosis: str) -> RuleEntityCondition:
    if anchor_diagnosis.startswith("procedure:"):
        return RuleEntityCondition(
            entity_type="procedure",
            name=anchor_diagnosis.split(":", 1)[1],
        )
    return RuleEntityCondition(entity_type="diagnosis", name=anchor_diagnosis)


def _observation_names(observations: list[Any]) -> list[str]:
    return list(
        dict.fromkeys(
            observation.name.strip()
            for observation in observations
            if observation.name.strip()
        )
    )


def _normalize(value: str) -> str:
    return " ".join(str(value).strip().casefold().split())


def _stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}-{digest}"
