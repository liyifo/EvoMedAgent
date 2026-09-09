from __future__ import annotations

from collections import defaultdict

from clinical_agent.schemas.decision import DecisionConflict, MergedDecision, UnitDecision


class GlobalMerger:
    """Deterministically merge local UnitDecision objects into a MergedDecision."""

    def merge(self, unit_decisions: list[UnitDecision]) -> MergedDecision:
        drug_to_unit_ids: dict[str, list[str]] = defaultdict(list)
        avoided_drug_to_unit_ids: dict[str, list[str]] = defaultdict(list)
        final_candidate_drugs: list[str] = []
        avoided_drugs: list[str] = []
        for decision in unit_decisions:
            for drug in decision.recommended_drugs:
                if drug not in final_candidate_drugs:
                    final_candidate_drugs.append(drug)
                if decision.unit_id not in drug_to_unit_ids[drug]:
                    drug_to_unit_ids[drug].append(decision.unit_id)

            for drug in decision.avoided_drugs:
                if drug not in avoided_drugs:
                    avoided_drugs.append(drug)
                if decision.unit_id not in avoided_drug_to_unit_ids[drug]:
                    avoided_drug_to_unit_ids[drug].append(decision.unit_id)

        conflicts = _detect_conflicts(
            drug_to_unit_ids=dict(drug_to_unit_ids),
            avoided_drug_to_unit_ids=dict(avoided_drug_to_unit_ids),
        )

        return MergedDecision(
            final_candidate_drugs=final_candidate_drugs,
            avoided_drugs=avoided_drugs,
            conflicts=conflicts,
        )


def merge_unit_decisions(unit_decisions: list[UnitDecision]) -> MergedDecision:
    return GlobalMerger().merge(unit_decisions)


def _detect_conflicts(
    *,
    drug_to_unit_ids: dict[str, list[str]],
    avoided_drug_to_unit_ids: dict[str, list[str]],
) -> list[DecisionConflict]:
    conflicts: list[DecisionConflict] = []
    conflict_index = 1

    for drug in sorted(set(drug_to_unit_ids) & set(avoided_drug_to_unit_ids)):
        recommended_by = drug_to_unit_ids[drug]
        avoided_by = avoided_drug_to_unit_ids[drug]
        conflicts.append(
            DecisionConflict(
                conflict_id=f"conflict-{conflict_index}",
                involved_unit_ids=_dedupe_preserve_order([*recommended_by, *avoided_by]),
                drug_names=[drug],
                description=f"Drug {drug} is both recommended and avoided.",
                resolution=None,
            )
        )
        conflict_index += 1

    return conflicts


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped
