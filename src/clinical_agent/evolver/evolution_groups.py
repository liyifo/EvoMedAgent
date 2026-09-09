from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from clinical_agent.schemas.evolve import CaseCard, FailureCard, FailureType
from clinical_agent.schemas.memory import ExperientialRule, RuleStatus


@dataclass(frozen=True)
class EvolutionGroup:
    """FailureCards that must be analyzed together before one memory update decision."""

    group_key: str
    failure_type: FailureType
    target_key: str
    failures: tuple[FailureCard, ...]
    group_kind: str = "failure"
    anchor_diagnosis: str | None = None
    supporting_case_ids: tuple[str, ...] = ()

    def prompt_summary(self, *, max_examples: int) -> dict[str, Any]:
        ordered = sorted(self.failures, key=lambda failure: failure.failure_id)
        anchor_diagnosis = (
            self.anchor_diagnosis
            or (ordered[0].anchor_diagnosis if ordered else None)
        )
        if not anchor_diagnosis:
            raise ValueError(f"EvolutionGroup {self.group_key} has no anchor diagnosis")
        representatives = _representative_failures(
            ordered,
            max_examples=max_examples,
        )
        examples = [
            {
                "observed_gap": failure.observed_gap,
                "context": _prompt_context(failure),
                "related_diagnoses": failure.related_diagnoses,
                "related_procedures": failure.related_procedures,
                "audit_issues": [critique.issue_type for critique in failure.audit_critiques],
            }
            for failure in representatives
        ]
        payload = {
            "group_key": self.group_key,
            "group_kind": self.group_kind,
            "target_key": self.target_key,
            "anchor_diagnosis": anchor_diagnosis,
            "failure_count": len(ordered),
            "distinct_case_count": len(
                {
                    *self.supporting_case_ids,
                    *(failure.case_id for failure in ordered),
                }
            ),
            "group_profile": _group_profile(ordered),
            "representative_failures": examples,
        }
        if self.group_kind == "failure":
            payload["failure_type"] = self.failure_type.value
        elif self.group_kind == "strategy":
            payload["reasoning_failure_count"] = payload.pop("failure_count")
            payload["representative_reasoning_failures"] = payload.pop(
                "representative_failures"
            )
        return payload


def _group_profile(failures: list[FailureCard]) -> dict[str, dict[str, int]]:
    """Summarize every card so representative examples do not hide rare patterns."""
    directions: Counter[str] = Counter()
    condition_patterns: Counter[str] = Counter()
    regimens: Counter[str] = Counter()
    audit_issues: Counter[str] = Counter()
    unit_roles: Counter[str] = Counter()
    for failure in failures:
        context = failure.effective_context
        if context.get("unit_role"):
            unit_roles[str(context["unit_role"])] += 1
        direction = str(context.get("selection_direction") or "not_applicable")
        if direction != "not_applicable":
            directions[direction] += 1
        conditions = context.get("conditions")
        if isinstance(conditions, dict):
            condition_group = _condition_group_signature(conditions)
            if condition_group:
                condition_patterns[condition_group] += 1
        regimen = context.get("affected_regimen")
        if isinstance(regimen, list) and regimen:
            regimens[" + ".join(sorted(str(value) for value in regimen))] += 1
        elif context.get("affected_drug"):
            regimens[str(context["affected_drug"])] += 1
        audit_issues.update(
            critique.issue_type for critique in failure.audit_critiques
        )
    return {
        key: _bounded_counts(counter)
        for key, counter in (
            ("selection_directions", directions),
            ("condition_groups", condition_patterns),
            ("drug_or_regimen", regimens),
            ("audit_issues", audit_issues),
            ("unit_roles", unit_roles),
        )
        if counter
    }


def _condition_group_signature(
    conditions: dict[str, Any],
) -> str:
    """Group by condition identity while retaining case-specific values in examples."""
    identities: list[str] = []
    for relation in ("all_of", "any_of", "none_of"):
        values = conditions.get(relation)
        if not isinstance(values, list):
            continue
        for item in values:
            if not isinstance(item, dict):
                continue
            entity_type = _normalize(str(item.get("entity_type", "")))
            name = _normalize(str(item.get("name", "")))
            if entity_type and name:
                identities.append(f"{relation}:{entity_type}:{name}")
    factors = conditions.get("clinical_factors")
    if isinstance(factors, dict):
        for category in ("abnormal_labs", "allergies", "historical_medications"):
            values = factors.get(category)
            if not isinstance(values, list):
                continue
            for item in values:
                if not isinstance(item, dict):
                    continue
                name = _normalize(str(item.get("name", "")))
                if name:
                    identities.append(f"factor:{category}:{name}")
    return "|".join(sorted(set(identities)))


def _bounded_counts(counter: Counter[str], *, limit: int = 12) -> dict[str, int]:
    ordered = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    result = dict(ordered[:limit])
    remainder = sum(count for _, count in ordered[limit:])
    if remainder:
        result["__other__"] = remainder
    return result


def _representative_failures(
    failures: list[FailureCard],
    *,
    max_examples: int,
) -> list[FailureCard]:
    """Select a common pattern first, then cover distinct clinical contexts."""
    if max_examples <= 0 or not failures:
        return []
    if len(failures) <= max_examples:
        return failures

    by_pattern: dict[tuple[str, ...], list[FailureCard]] = defaultdict(list)
    for failure in failures:
        by_pattern[_representation_tokens(failure)].append(failure)
    pattern_order = sorted(
        by_pattern,
        key=lambda pattern: (-len(by_pattern[pattern]), pattern),
    )

    selected: list[FailureCard] = []
    next_index = {pattern: 0 for pattern in pattern_order}
    covered: set[str] = set()

    first_pattern = pattern_order[0]
    selected.append(by_pattern[first_pattern][0])
    next_index[first_pattern] = 1
    covered.update(first_pattern)

    remaining_patterns = set(pattern_order[1:])
    while remaining_patterns and len(selected) < max_examples:
        pattern = min(
            remaining_patterns,
            key=lambda value: (
                -len(set(value) - covered),
                -len(by_pattern[value]),
                value,
            ),
        )
        selected.append(by_pattern[pattern][0])
        next_index[pattern] = 1
        covered.update(pattern)
        remaining_patterns.remove(pattern)

    while len(selected) < max_examples:
        added = False
        for pattern in pattern_order:
            index = next_index[pattern]
            if index >= len(by_pattern[pattern]):
                continue
            selected.append(by_pattern[pattern][index])
            next_index[pattern] = index + 1
            added = True
            if len(selected) == max_examples:
                break
        if not added:
            break
    return selected


def _representation_tokens(failure: FailureCard) -> tuple[str, ...]:
    tokens = {
        *(f"diagnosis:{_normalize(name)}" for name in failure.related_diagnoses),
        *(f"procedure:{_normalize(name)}" for name in failure.related_procedures),
        *(
            f"audit:{_normalize(critique.issue_type)}"
            for critique in failure.audit_critiques
        ),
    }
    for key in (
        "selection_direction",
        "affected_regimen",
        "conditions",
        "unit_role",
        "evidence_issue_type",
        "adequacy_failure",
    ):
        if key in failure.effective_context:
            tokens.add(
                f"context:{key}:"
                + json.dumps(
                    failure.effective_context[key],
                    ensure_ascii=True,
                    sort_keys=True,
                    default=str,
                )
            )
    return tuple(sorted(tokens))


def _prompt_context(failure: FailureCard) -> dict[str, Any]:
    context = dict(failure.effective_context)
    drug = (
        context.get("affected_drug")
        or context.get("missing_drug")
        or context.get("missed_selected_drug")
        or context.get("extra_selected_drug")
    )
    if drug:
        context["affected_drug"] = drug
    if "selection_direction" not in context:
        if context.get("extra_selected_drug"):
            context["selection_direction"] = "extra"
        elif context.get("missing_drug") or context.get("missed_selected_drug"):
            context["selection_direction"] = "missing"
    for key in (
        "critique_ids",
        "missing_drug",
        "missed_selected_drug",
        "extra_selected_drug",
    ):
        context.pop(key, None)
    return context


def build_evolution_groups(failures: list[FailureCard]) -> list[EvolutionGroup]:
    grouped: dict[str, list[FailureCard]] = defaultdict(list)
    for failure in failures:
        grouped[evolution_key(failure)].append(failure)
    return [
        EvolutionGroup(
            group_key=key,
            failure_type=cards[0].failure_type,
            target_key=cards[0].target_key,
            failures=tuple(sorted(cards, key=lambda failure: failure.failure_id)),
        )
        for key, cards in sorted(grouped.items())
    ]


def evolution_key(failure: FailureCard) -> str:
    """Stable key for one medication decision across its observed contexts."""
    parts = [
        failure.failure_type.value,
        _normalize(failure.anchor_diagnosis),
        failure.target_key,
    ]
    context = failure.effective_context
    if failure.failure_type == FailureType.CANDIDATE_MISS:
        parts.append(_value(context, "missing_drug"))
    elif failure.failure_type == FailureType.SELECTION_MISS:
        parts.append(_medication_gap_key(context))
        conditions = context.get("conditions")
        if isinstance(conditions, dict):
            factor_group = _clinical_factor_group_signature(conditions)
            if factor_group:
                parts.append(f"clinical_factors:{factor_group}")
    elif failure.failure_type == FailureType.REASONING_MISS:
        parts.append(_value(context, "evidence_issue_type"))
        parts.append(_value(context, "adequacy_failure"))
    return "|".join(parts)


def _medication_gap_key(context: dict[str, Any]) -> str:
    regimen = context.get("affected_regimen")
    if isinstance(regimen, list) and regimen:
        return "regimen:" + "|".join(sorted(_normalize(value) for value in regimen))
    return (
        _value(context, "missed_selected_drug")
        + "|"
        + _value(context, "extra_selected_drug")
    )


def _clinical_factor_group_signature(conditions: dict[str, Any]) -> str:
    """Keep coarse observable factor identity without keying on all co-entities."""
    factors = conditions.get("clinical_factors")
    if not isinstance(factors, dict):
        return ""
    identities: list[str] = []
    for category in ("abnormal_labs", "allergies", "historical_medications"):
        values = factors.get(category)
        if not isinstance(values, list):
            continue
        for item in values:
            name = item.get("name") if isinstance(item, dict) else item
            normalized = _normalize(str(name or ""))
            if normalized:
                identities.append(f"{category}:{normalized}")
    return "|".join(sorted(set(identities)))


def _value(context: dict[str, Any], key: str) -> str:
    value = context.get(key)
    if isinstance(value, str):
        return " ".join(value.strip().casefold().split())
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=True, sort_keys=True, default=str)


def build_strategy_groups(
    case_cards: list[CaseCard],
    failures: list[FailureCard],
    memory_payload: dict[str, Any],
) -> list[EvolutionGroup]:
    """Build strategy groups for anchors with experience or reasoning failures."""
    reasoning_by_anchor: dict[str, list[FailureCard]] = defaultdict(list)
    names: dict[str, str] = {}
    case_ids_by_anchor: dict[str, set[str]] = defaultdict(set)
    for case_card in case_cards:
        for problem_unit in case_card.problem_units:
            anchor_key = _normalize(problem_unit.anchor_diagnosis)
            if not anchor_key:
                continue
            names.setdefault(anchor_key, problem_unit.anchor_diagnosis)
            case_ids_by_anchor[anchor_key].add(case_card.case_id)
    for failure in failures:
        if failure.failure_type != FailureType.REASONING_MISS:
            continue
        anchor_key = _normalize(failure.anchor_diagnosis)
        reasoning_by_anchor[anchor_key].append(failure)
        names.setdefault(anchor_key, failure.anchor_diagnosis)
        case_ids_by_anchor[anchor_key].add(failure.case_id)
    eligible_anchors = (
        _anchors_with_experience(memory_payload) | set(reasoning_by_anchor)
    )
    return [
        EvolutionGroup(
            group_key=f"strategy|{anchor_key}",
            failure_type=FailureType.REASONING_MISS,
            target_key=f"strategy:{names[anchor_key]}",
            failures=tuple(
                sorted(
                    reasoning_by_anchor.get(anchor_key, []),
                    key=lambda failure: failure.failure_id,
                )
            ),
            group_kind="strategy",
            anchor_diagnosis=names[anchor_key],
            supporting_case_ids=tuple(sorted(case_ids_by_anchor[anchor_key])),
        )
        for anchor_key in sorted(names)
        if anchor_key in eligible_anchors
    ]


def _anchors_with_experience(memory_payload: dict[str, Any]) -> set[str]:
    eligible = set()
    experiential_store = memory_payload.get("experiential_store", {})
    for key_type in ("diagnosis", "procedure"):
        rules_by_anchor = experiential_store.get(key_type, {})
        if not isinstance(rules_by_anchor, dict):
            continue
        for anchor_name, payloads in rules_by_anchor.items():
            if any(
                ExperientialRule.model_validate(payload).status
                != RuleStatus.RETIRED
                for payload in payloads
            ):
                runtime_anchor = (
                    f"procedure:{anchor_name}"
                    if key_type == "procedure"
                    else str(anchor_name)
                )
                eligible.add(_normalize(runtime_anchor))
    return eligible


def _normalize(value: str) -> str:
    return " ".join(str(value).strip().casefold().split())
