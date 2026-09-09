from __future__ import annotations

from typing import Any

from clinical_agent.memory.experiential_store import experiential_rule_signature
from clinical_agent.memory.general_heuristic_store import heuristic_is_usable
from clinical_agent.evolver.memory_materializer import memory_slice
from clinical_agent.schemas.evolve import (
    MemoryLayer,
    MemoryMutation,
    MemoryMutationAction,
    MemoryUpdateProposal,
    ProposalValidationResult,
)
from clinical_agent.schemas.memory import StrategicTemplate


_TEXT_MEMORY_LAYERS = {MemoryLayer.STRATEGIC, MemoryLayer.GENERAL_HEURISTIC}


class ProposalValidator:
    """Perform structural and conservative mutation checks before commit."""

    def validate(
        self,
        proposal: MemoryUpdateProposal,
        *,
        memory_payload: dict[str, Any] | None = None,
    ) -> ProposalValidationResult:
        reasons: list[str] = []
        payload = proposal.proposed_payload
        if (
            not proposal.source_failure_ids
            and proposal.target_layer != MemoryLayer.STRATEGIC
        ):
            reasons.append("source_failure_ids is empty")
        if not proposal.source_case_ids:
            reasons.append("source_case_ids is empty")
        if not isinstance(payload.get("updates"), dict) or not any(
            payload.get("updates", {}).values()
        ):
            reasons.append("proposed updates are empty")
        safety_risk = bool(payload.get("safety_risk", False))
        if safety_risk:
            reasons.append("proposal payload declares safety_risk=True")
        if _contains_unresolved_condition(payload.get("updates")):
            reasons.append("proposal still requires structured condition extraction")
        if proposal.mutation is not None:
            reasons.extend(
                _validate_mutation_identity(proposal, proposal.mutation)
            )
            if proposal.mutation.target_layer == MemoryLayer.EXPERIENTIAL:
                reasons.extend(
                    _validate_experiential_memory_mutation(
                        proposal.mutation,
                        memory_payload=memory_payload,
                    )
                )
            if proposal.mutation.target_layer in _TEXT_MEMORY_LAYERS:
                reasons.extend(
                    _validate_text_memory_mutation(
                        proposal.mutation,
                        memory_payload=memory_payload,
                    )
                )

        return ProposalValidationResult(
            proposal_id=proposal.proposal_id,
            passed=not reasons,
            safety_risk=safety_risk,
            validator_name="structural",
            reasons=list(dict.fromkeys(reasons)),
        )

    def validate_many(
        self,
        proposals: list[MemoryUpdateProposal],
        *,
        memory_payload: dict[str, Any] | None = None,
    ) -> list[ProposalValidationResult]:
        return [
            self.validate(proposal, memory_payload=memory_payload)
            for proposal in proposals
        ]


def _validate_mutation_identity(
    proposal: MemoryUpdateProposal,
    mutation: MemoryMutation,
) -> list[str]:
    reasons = []
    if mutation.target_layer != proposal.target_layer:
        reasons.append("mutation_target_layer_mismatch")
    if mutation.target_key != proposal.target_key:
        reasons.append("mutation_target_key_mismatch")
    return reasons


def _validate_experiential_memory_mutation(
    mutation: MemoryMutation,
    *,
    memory_payload: dict[str, Any] | None,
) -> list[str]:
    signatures = [experiential_rule_signature(entry) for entry in mutation.entries]
    reasons: list[str] = []
    if len(signatures) != len(set(signatures)):
        reasons.append("experiential_entries_contain_semantic_duplicates")
    if memory_payload is None or mutation.action != MemoryMutationAction.ADD:
        return reasons
    existing = memory_slice(memory_payload, mutation.target_key).get(
        "experiential_rules", []
    )
    existing_signatures = {experiential_rule_signature(entry) for entry in existing}
    if any(signature in existing_signatures for signature in signatures):
        reasons.append("experiential_add_duplicates_existing_rule")
    return reasons


def _validate_text_memory_mutation(
    mutation: MemoryMutation,
    *,
    memory_payload: dict[str, Any] | None,
) -> list[str]:
    action = mutation.action
    target_ids = mutation.target_memory_ids
    entries = mutation.entries
    reasons: list[str] = []

    if len(set(target_ids)) != len(target_ids):
        reasons.append("target_memory_ids_contains_duplicates")
    if action in {MemoryMutationAction.DELETE, MemoryMutationAction.RETIRE}:
        reasons.append("destructive_text_memory_mutation_not_allowed")
        return reasons
    if action == MemoryMutationAction.ADD:
        if target_ids:
            reasons.append("add_requires_empty_target_memory_ids")
        if not entries:
            reasons.append("add_requires_entries")
    elif action == MemoryMutationAction.REFINE:
        if not target_ids:
            reasons.append("refine_requires_target_memory_ids")
        if not entries:
            reasons.append("refine_requires_entries")
    elif action == MemoryMutationAction.SPLIT:
        if not target_ids:
            reasons.append("split_requires_target_memory_ids")
        if len(entries) < 2:
            reasons.append("split_requires_at_least_two_entries")
    elif action == MemoryMutationAction.MERGE:
        if len(target_ids) < 2:
            reasons.append("merge_requires_at_least_two_target_memory_ids")
        if not entries:
            reasons.append("merge_requires_entries")

    if target_ids:
        if memory_payload is None:
            reasons.append("memory_payload_required_for_text_memory_mutation")
        else:
            existing_ids = _text_memory_ids(mutation, memory_payload)
            missing = [value for value in target_ids if value not in existing_ids]
            if missing:
                reasons.append(
                    "target_memory_ids_not_found:" + ",".join(sorted(missing))
                )

    if mutation.target_layer == MemoryLayer.STRATEGIC:
        expected_anchor = mutation.target_key.split(":", 1)[-1]
        for entry in entries:
            template = StrategicTemplate.model_validate(entry)
            if _normalize(template.anchor_diagnosis) != _normalize(expected_anchor):
                reasons.append(
                    f"strategic_anchor_mismatch:{template.anchor_diagnosis}"
                )
            if _uses_unavailable_target_medication_evidence(
                [
                    *template.reasoning_steps,
                    *template.required_checks,
                    *template.tool_triggers,
                ]
            ):
                reasons.append(
                    "strategic_template_requires_future_target_medication_evidence"
                )
    elif mutation.target_layer == MemoryLayer.GENERAL_HEURISTIC:
        scope = mutation.target_key.split(":", 1)[-1]
        for entry in entries:
            text = str(entry.get("text", "")).strip()
            if not heuristic_is_usable(scope, text):
                reasons.append("general_heuristic_is_incomplete_or_conflicts_with_policy")
            if _uses_unavailable_target_medication_evidence([text]):
                reasons.append(
                    "general_heuristic_requires_future_target_medication_evidence"
                )
    return reasons


_TARGET_STAY_TERMS = (
    "target hospitalization",
    "target-hospitalization",
    "current hospitalization",
    "this hospitalization",
    "during the hospitalization",
    "during hospitalization",
    "hospitalization administration",
)
_TARGET_MEDICATION_EVENT_TERMS = (
    "hospitalization administration",
    "medication administration",
    "medication continuation",
    "medication exposure",
    "hospitalization medication evidence",
    "target-hospitalization medication evidence",
    "medication order",
    "medication prescription",
    "medication use",
    "administered medication",
    "continued medication",
    "ordered medication",
    "prescribed medication",
    "administration or continuation",
)
def _uses_unavailable_target_medication_evidence(values: list[str]) -> bool:
    """Reject text that turns the unknown target medication set into an input."""

    for value in values:
        text = _normalize(value)
        if any(term in text for term in _TARGET_STAY_TERMS) and any(
            term in text for term in _TARGET_MEDICATION_EVENT_TERMS
        ):
            return True
    return False


def _text_memory_ids(
    mutation: MemoryMutation,
    memory_payload: dict[str, Any],
) -> set[str]:
    if mutation.target_layer == MemoryLayer.STRATEGIC:
        return {
            StrategicTemplate.model_validate(entry).strategy_id
            for entry in memory_slice(
                memory_payload, mutation.target_key
            ).get("strategic_templates", [])
        }
    key = mutation.target_key.split(":", 1)[-1]
    heuristics = memory_payload.get("general_heuristics", {})
    values = heuristics.get(key, []) if isinstance(heuristics, dict) else []
    return {str(value) for value in values}


def _contains_unresolved_condition(value: Any) -> bool:
    if isinstance(value, dict):
        if value.get("requires_condition_extraction") is True:
            return True
        return any(_contains_unresolved_condition(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_unresolved_condition(item) for item in value)
    return False


def _normalize(value: str) -> str:
    return " ".join(str(value).strip().casefold().split())
