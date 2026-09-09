from __future__ import annotations

import hashlib
import json
from typing import Any

from clinical_agent.evolver.settings import EvolverSettings, get_evolver_settings
from clinical_agent.llm.client import LLMClient
from clinical_agent.llm.prompt_catalog import load_prompt
from clinical_agent.modules.prompt_context import ENCOUNTER_MEDICATION_TARGET_POLICY
from clinical_agent.schemas.evolve import (
    CaseCard,
    FailureAttributionItem,
    FailureAttributionOutput,
    FailureCard,
    FailureType,
    ModuleObservationItem,
    ModuleObservationCard,
)
from clinical_agent.schemas.patient import (
    abnormal_lab_names,
    allergy_name_matches,
    explicit_allergy_text,
    historical_medication_names,
)
from clinical_agent.schemas.planning import (
    ProblemUnit,
    ProblemUnitRole,
    parse_problem_unit_anchor,
    problem_unit_entity_names,
)


FAILURE_ATTRIBUTOR_SYSTEM_PROMPT = load_prompt("evolution/failure_attribution.md").replace("{ENCOUNTER_MEDICATION_TARGET_POLICY}", ENCOUNTER_MEDICATION_TARGET_POLICY)


class FailureAttributionError(ValueError):
    """Raised when semantic validation of a case-level attribution fails."""


class FailureAttributor:
    """Use one structured Backbone call to attribute all failures in one CaseCard."""

    def __init__(
        self,
        *,
        settings: EvolverSettings | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.settings = settings or get_evolver_settings()
        self.llm_client = llm_client or LLMClient()
        if (
            self.llm_client.use_mock
            and self.llm_client.structured_mock_factory is None
        ):
            self.llm_client.structured_mock_factory = (
                lambda _system, user, _schema: _mock_attribution_from_prompt(user)
            )

    def attribute(self, case_card: CaseCard) -> list[FailureCard]:
        failures, _ = self.attribute_case(case_card)
        return failures

    def attribute_case(
        self, case_card: CaseCard
    ) -> tuple[list[FailureCard], list[ModuleObservationCard]]:
        prompt = _attribution_prompt(case_card)
        errors: list[str] = []
        previous_output: FailureAttributionOutput | None = None
        attempts = self.settings.batch_attribution_validation_retries + 1
        for _ in range(attempts):
            request = dict(prompt)
            if errors:
                request["previous_output"] = previous_output.model_dump(
                    mode="json"
                ) if previous_output is not None else None
                request["previous_validation_errors"] = errors
                request["retry_instruction"] = (
                    "Return a complete corrected output based on previous_output. "
                    "Fix every listed semantic error and preserve every valid prior item."
                )
            raw = self.llm_client.generate_structured(
                FAILURE_ATTRIBUTOR_SYSTEM_PROMPT,
                json.dumps(request, ensure_ascii=True, default=str),
                FailureAttributionOutput,
            )
            output = FailureAttributionOutput.model_validate(raw)
            errors = _validate_attribution(case_card, output)
            if not errors:
                failures = _to_failure_cards(case_card, output)
                observations = _to_module_observation_cards(case_card, output)
                validate_attributed_cards(case_card, failures, observations)
                return failures, observations
            previous_output = output
        raise FailureAttributionError(
            f"Case {case_card.case_id} failure attribution was invalid: "
            + "; ".join(errors)
        )


def _attribution_prompt(case_card: CaseCard) -> dict[str, Any]:
    decisions = {decision.unit_id: decision for decision in case_card.unit_decisions}
    unit_ids = {unit.unit_id for unit in case_card.problem_units}

    critiques_by_unit: dict[str, list[dict[str, Any]]] = {}
    unassigned_critiques: list[dict[str, Any]] = []
    for critique in case_card.audit_critiques:
        payload = critique.model_dump(mode="json", exclude_none=True)
        if critique.target_unit_id in unit_ids:
            critiques_by_unit.setdefault(critique.target_unit_id, []).append(payload)
        else:
            unassigned_critiques.append(payload)

    patches_by_unit: dict[str, list[dict[str, Any]]] = {}
    unassigned_patches: list[dict[str, Any]] = []
    for action in case_card.patch_actions:
        payload = action.model_dump(
            mode="json",
            exclude={"priority"},
            exclude_none=True,
        )
        if action.target_unit_id in unit_ids:
            patches_by_unit.setdefault(action.target_unit_id, []).append(payload)
        else:
            unassigned_patches.append(payload)

    units = []
    for unit in case_card.problem_units:
        item = unit.model_dump(mode="json", exclude_none=True)
        decision = decisions.get(unit.unit_id)
        if decision is not None:
            decision_payload = decision.model_dump(
                mode="json",
                exclude={"unit_id", "unit_rationale", "original_subplan_rationale"},
                exclude_none=True,
            )
            decision_payload["original_subplan_rationale"] = (
                decision.original_subplan_rationale
                or _original_subplan_rationale(decision.unit_rationale)
            )
            decision_payload["current_unit_rationale"] = decision.unit_rationale
            item["final_unit_decision"] = decision_payload
        item["audit_critiques"] = critiques_by_unit.get(unit.unit_id, [])
        item["applied_patch_actions"] = patches_by_unit.get(unit.unit_id, [])
        units.append(item)

    prompt = {
        "patient_context": _compact_patient_context(
            case_card.input_summary.get("patient_context", case_card.input_summary)
        ),
        "problem_units_and_decisions": units,
        "label_comparison": {
            "missing_ground_truth_medications": _missing_drug_prompt_items(case_card),
            "extra_predicted_medications": _extra_drug_prompt_items(case_card),
        },
    }
    if unassigned_critiques:
        prompt["unassigned_audit_critiques"] = unassigned_critiques
    if unassigned_patches:
        prompt["unassigned_patch_actions"] = unassigned_patches
    return prompt


def _original_subplan_rationale(unit_rationale: str) -> str:
    return unit_rationale.split("Patch action (", maxsplit=1)[0].strip()


def _missing_drug_prompt_items(case_card: CaseCard) -> list[dict[str, Any]]:
    attributions = _bootstrap_attributions_by_drug(case_card)
    return [
        {
            "drug_name": drug,
            "available_candidate_unit_ids": [
                unit.unit_id
                for unit in case_card.problem_units
                if _normalize(drug)
                in {
                    _normalize(candidate)
                    for candidate in case_card.candidate_sets.get(unit.unit_id, [])
                }
            ],
            "available_candidate_entities": [
                {
                    "unit_id": unit_id,
                    "entity_keys": [
                        entity_key
                        for entity_key, candidates in entity_candidates.items()
                        if _normalize(drug)
                        in {_normalize(candidate) for candidate in candidates}
                    ],
                }
                for unit_id, entity_candidates in case_card.entity_candidate_sets.items()
                if any(
                    _normalize(drug)
                    in {_normalize(candidate) for candidate in candidates}
                    for candidates in entity_candidates.values()
                )
            ],
            "bootstrap_entity_attributions": [
                {
                    "entity_type": item.get("entity_type"),
                    "entity_name": item.get("entity_name"),
                    "confidence": item.get("attribution_confidence"),
                    "rationale": item.get("rationale", ""),
                    "uncertainty_reasons": item.get("uncertainty_reasons", []),
                }
                for item in attributions.get(_normalize(drug), [])
            ],
        }
        for drug in case_card.missing_true_drugs
    ]


def _extra_drug_prompt_items(case_card: CaseCard) -> list[dict[str, Any]]:
    decisions = {decision.unit_id: decision for decision in case_card.unit_decisions}
    return [
        {
            "drug_name": drug,
            "selected_unit_ids": [
                unit.unit_id
                for unit in case_card.problem_units
                if _normalize(drug)
                in {
                    _normalize(value)
                    for value in (
                        decisions[unit.unit_id].recommended_drugs
                        if unit.unit_id in decisions
                        else []
                    )
                }
            ],
        }
        for drug in case_card.extra_predicted_drugs
    ]


def _bootstrap_attributions_by_drug(
    case_card: CaseCard,
) -> dict[str, list[dict[str, Any]]]:
    values = case_card.input_summary.get("label_drug_attributions", [])
    if not isinstance(values, list):
        return {}
    result: dict[str, list[dict[str, Any]]] = {}
    for value in values:
        if not isinstance(value, dict) or not value.get("drug_name"):
            continue
        items = value.get("attributions", [])
        result[_normalize(value["drug_name"])] = [
            item for item in items if isinstance(item, dict)
        ]
    return result


def _unit_contains_attributed_entity(
    unit: ProblemUnit | dict[str, Any],
    attribution: dict[str, Any],
) -> bool:
    entity_type = attribution.get("entity_type")
    entity_name = _normalize(attribution.get("entity_name", ""))
    if isinstance(unit, ProblemUnit):
        anchor = unit.anchor_diagnosis
        diagnoses = unit.related_diagnoses
        procedures = unit.related_procedures
    else:
        anchor = str(unit.get("anchor_diagnosis", ""))
        diagnoses = [str(value) for value in unit.get("related_diagnoses", [])]
        procedures = [str(value) for value in unit.get("related_procedures", [])]
    anchor_type, anchor_name = parse_problem_unit_anchor(anchor)
    if entity_type == "diagnosis":
        return entity_name in {
            *(
                [_normalize(anchor_name)]
                if anchor_type == "diagnosis"
                else []
            ),
            *(_normalize(value) for value in diagnoses),
        }
    if entity_type == "procedure":
        return entity_name in {
            *(
                [_normalize(anchor_name)]
                if anchor_type == "procedure"
                else []
            ),
            *(_normalize(value) for value in procedures),
        }
    return False


def _compact_patient_context(context: Any) -> dict[str, Any]:
    """Keep only the patient facts useful for case-level failure attribution."""

    data = context if isinstance(context, dict) else {}
    history = data.get("visit_history", [])
    return {
        "demographics": data.get("demographics", {}),
        "diagnoses": _entity_names(data.get("diagnoses", []), limit=12),
        "procedures": _entity_names(data.get("procedures", []), limit=8),
        "labs": _entity_names(data.get("labs", []), limit=30),
        "notes_summary": _compact_notes(data.get("notes_summary")),
        "history": {
            "prior_visit_count": len(history) if isinstance(history, list) else 0,
            "recent_visits": [
                _compact_history_visit(visit)
                for visit in (history[-2:] if isinstance(history, list) else [])
                if isinstance(visit, dict)
            ],
        },
    }


def _compact_notes(value: Any) -> Any:
    if not isinstance(value, dict):
        return _truncate_text(value, max_chars=1200)
    return {
        str(key): _truncate_text(item, max_chars=700)
        for key, item in value.items()
        if item not in (None, "")
    }


def _truncate_text(value: Any, *, max_chars: int) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    return text if len(text) <= max_chars else text[: max_chars - 3].rstrip() + "..."


def _compact_history_visit(visit: dict[str, Any]) -> dict[str, Any]:
    return {
        "visit_index": visit.get("visit_index"),
        "diagnoses": _entity_names(visit.get("diagnoses", []), limit=12),
        "procedures": _entity_names(visit.get("procedures", []), limit=8),
        "medications": _entity_names(visit.get("medications", []), limit=20),
    }


def _entity_names(values: Any, *, limit: int) -> list[str]:
    if not isinstance(values, list):
        return []
    names: list[str] = []
    for item in values[:limit]:
        data = item.model_dump(mode="json") if hasattr(item, "model_dump") else item
        if isinstance(data, dict):
            value = data.get("description") or data.get("name") or data.get("text")
        else:
            value = data
        if value not in (None, ""):
            names.append(str(value))
    return names


def _validate_attribution(
    case_card: CaseCard,
    output: FailureAttributionOutput,
) -> list[str]:
    errors: list[str] = []
    units = {unit.unit_id: unit for unit in case_card.problem_units}
    missing = {_normalize(value): value for value in case_card.missing_true_drugs}
    extra = {_normalize(value): value for value in case_card.extra_predicted_drugs}
    known_drugs = {
        *(_normalize(value) for value in case_card.true_medications),
        *(_normalize(value) for value in case_card.predicted_medications),
        *(
            _normalize(value)
            for values in case_card.candidate_sets.values()
            for value in values
        ),
    }
    critique_ids = {
        critique.critique_id for critique in case_card.audit_critiques
    }
    covered_gaps: set[tuple[str, str]] = set()
    fingerprints: set[tuple[Any, ...]] = set()

    for index, item in enumerate(output.failures):
        prefix = f"failures[{index}]"
        unit = units.get(item.affected_unit_id) if item.affected_unit_id else None
        if item.failure_type == FailureType.DECOMPOSITION_MISS:
            if item.target_entity_type not in {"diagnosis", "procedure"}:
                errors.append(
                    f"{prefix}: decomposition_miss must target a diagnosis/procedure"
                )
            elif not _decomposition_entity_is_supplied(case_card, item):
                errors.append(
                    f"{prefix}: decomposition target is not present in patient_context"
                )
        elif unit is None:
            errors.append(f"{prefix}: affected_unit_id must name a supplied unit")

        if item.failure_type == FailureType.REASONING_MISS and unit is not None:
            diagnosis_names, procedure_names = _case_card_entity_names(case_card)
            expected_type, expected_name = parse_problem_unit_anchor(
                unit.anchor_diagnosis,
                diagnosis_names=diagnosis_names,
                procedure_names=procedure_names,
            )
            if (
                item.target_entity_type != expected_type
                or _normalize(item.target_entity_name) != _normalize(expected_name)
            ):
                errors.append(
                    f"{prefix}: reasoning_miss must target the affected unit anchor"
                )

        if (
            item.failure_type != FailureType.DECOMPOSITION_MISS
            and unit is not None
            and not _target_belongs_to_unit(item, unit, case_card=case_card)
        ):
            errors.append(f"{prefix}: target entity is not present in the affected unit")

        unknown_critiques = set(item.critique_ids) - critique_ids
        if unknown_critiques:
            errors.append(f"{prefix}: unknown critique IDs {sorted(unknown_critiques)}")

        if item.failure_type in {
            FailureType.CANDIDATE_MISS,
            FailureType.SELECTION_MISS,
        }:
            if not item.affected_drug:
                errors.append(f"{prefix}: medication failure requires affected_drug")
                continue
            drug_key = _normalize(item.affected_drug)
            if drug_key not in known_drugs:
                errors.append(f"{prefix}: affected_drug was not supplied")
            regimen_keys = [_normalize(drug) for drug in item.affected_regimen]
            if regimen_keys:
                if drug_key not in regimen_keys:
                    errors.append(f"{prefix}: affected_regimen must include affected_drug")
                if len(set(regimen_keys)) != len(regimen_keys):
                    errors.append(f"{prefix}: affected_regimen contains duplicate drugs")
                unknown_regimen = set(regimen_keys) - known_drugs
                if unknown_regimen:
                    errors.append(
                        f"{prefix}: affected_regimen contains unsupplied drugs "
                        f"{sorted(unknown_regimen)}"
                    )
            if item.selection_direction == "missing":
                if drug_key not in missing:
                    errors.append(f"{prefix}: missing direction requires a missing ground-truth drug")
                else:
                    gap = ("missing", drug_key)
                    covered_gaps.add(gap)
                unit_candidates = {
                    _normalize(value)
                    for value in case_card.candidate_sets.get(item.affected_unit_id or "", [])
                }
                if drug_key not in unit_candidates and item.failure_type != FailureType.CANDIDATE_MISS:
                    errors.append(
                        f"{prefix}: unavailable candidate requires candidate_miss"
                    )
                elif drug_key in unit_candidates and item.failure_type == FailureType.CANDIDATE_MISS:
                    errors.append(
                        f"{prefix}: available candidate requires selection_miss"
                    )
            elif item.selection_direction == "extra":
                if drug_key not in extra:
                    errors.append(f"{prefix}: extra direction requires an extra predicted drug")
                else:
                    gap = ("extra", drug_key)
                    covered_gaps.add(gap)
                if item.failure_type == FailureType.CANDIDATE_MISS:
                    errors.append(
                        f"{prefix}: extra predictions require selection_miss"
                    )
                selected_unit_ids = {
                    decision.unit_id
                    for decision in case_card.unit_decisions
                    if drug_key
                    in {_normalize(value) for value in decision.recommended_drugs}
                }
                if item.affected_unit_id not in selected_unit_ids:
                    errors.append(
                        f"{prefix}: extra drug was not selected by affected_unit_id"
                    )
            else:
                errors.append(f"{prefix}: medication failure requires missing or extra direction")
        elif item.selection_direction != "not_applicable":
            errors.append(f"{prefix}: non-selection failure must use not_applicable direction")
        elif item.affected_regimen:
            errors.append(f"{prefix}: affected_regimen is only valid for medication failures")

        if (
            item.failure_type != FailureType.SELECTION_MISS
            and _has_failure_conditions(item.conditions)
        ):
            errors.append(
                f"{prefix}: conditions are only valid for selection_miss"
            )
        errors.extend(_clinical_factor_errors(case_card, item, prefix))

        if item.failure_type == FailureType.SAFETY_MISS:
            if not item.critique_ids:
                errors.append(f"{prefix}: safety_miss requires an auditor critique")
            if item.target_entity_type != "drug_pair":
                errors.append(f"{prefix}: safety_miss must target a drug_pair")
            pair = [
                _normalize(value)
                for value in item.target_entity_name.split("|")
                if value.strip()
            ]
            if len(pair) != 2 or len(set(pair)) != 2:
                errors.append(
                    f"{prefix}: safety_miss requires exactly two distinct drugs"
                )
            elif not set(pair).issubset(
                {_normalize(value) for value in case_card.predicted_medications}
            ):
                errors.append(
                    f"{prefix}: safety_miss pair must contain currently recommended drugs"
                )

        fingerprint = (
            item.affected_unit_id,
            item.failure_type.value,
            item.target_entity_type,
            _normalize(item.target_entity_name),
            _normalize(item.affected_drug or ""),
            tuple(sorted(_normalize(drug) for drug in item.affected_regimen)),
            item.selection_direction,
            json.dumps(item.conditions.model_dump(mode="json"), sort_keys=True),
            tuple(sorted(item.critique_ids)),
        )
        if fingerprint in fingerprints:
            errors.append(f"{prefix}: duplicate failure attribution")
        fingerprints.add(fingerprint)

    expected_gaps = {
        *({("missing", key) for key in missing}),
        *({("extra", key) for key in extra}),
    }
    if expected_gaps - covered_gaps:
        errors.append(
            "uncovered medication gaps: "
            + ", ".join(f"{kind}:{name}" for kind, name in sorted(expected_gaps - covered_gaps))
        )

    observed_modules: set[str] = set()
    supplied_entities = _supplied_entity_names(case_card)
    for index, observation in enumerate(output.module_observations):
        prefix = f"module_observations[{index}]"
        if observation.module.value in observed_modules:
            errors.append(f"{prefix}: at most one observation is allowed per module")
        observed_modules.add(observation.module.value)
        unknown_units = set(observation.affected_unit_ids) - set(units)
        if unknown_units:
            errors.append(f"{prefix}: unknown unit IDs {sorted(unknown_units)}")
        unknown_critiques = set(observation.supporting_critique_ids) - critique_ids
        if unknown_critiques:
            errors.append(f"{prefix}: unknown critique IDs {sorted(unknown_critiques)}")
        unknown_entities = {
            value for value in observation.related_entities
            if _normalize(value) not in supplied_entities
        }
        if unknown_entities:
            errors.append(f"{prefix}: unknown related entities {sorted(unknown_entities)}")
        if not (
            observation.affected_unit_ids
            or observation.supporting_critique_ids
            or observation.related_entities
        ):
            errors.append(f"{prefix}: concrete supplied evidence is required")
    return errors


def validate_attributed_cards(
    case_card: CaseCard,
    failures: list[FailureCard],
    observations: list[ModuleObservationCard],
) -> None:
    """Validate persisted attribution artifacts against their labeled CaseCard."""

    errors: list[str] = []
    units = {unit.unit_id: unit for unit in case_card.problem_units}
    known_critiques = {critique.critique_id for critique in case_card.audit_critiques}
    failure_ids: set[str] = set()
    reconstructed: list[FailureAttributionItem] = []

    for index, failure in enumerate(failures):
        prefix = f"failure_cards[{index}]"
        if failure.failure_id in failure_ids:
            errors.append(f"{prefix}: duplicate failure_id {failure.failure_id!r}")
        failure_ids.add(failure.failure_id)
        if failure.case_id != case_card.case_id:
            errors.append(f"{prefix}: case_id does not match CaseCard")
        try:
            reconstructed.append(
                _attribution_item_from_failure(
                    failure,
                    units=units,
                    case_card=case_card,
                )
            )
        except (TypeError, ValueError) as exc:
            errors.append(f"{prefix}: cannot reconstruct attribution semantics: {exc}")
        if any(
            critique.critique_id not in known_critiques
            for critique in failure.audit_critiques
        ):
            errors.append(f"{prefix}: audit_critiques contain unknown IDs")

    observation_items: list[ModuleObservationItem] = []
    for index, observation in enumerate(observations):
        if observation.case_id != case_card.case_id:
            errors.append(
                f"module_observations[{index}]: case_id does not match CaseCard"
            )
        observation_items.append(
            ModuleObservationItem.model_validate(
                observation.model_dump(mode="json", exclude={"case_id"})
            )
        )

    if len(reconstructed) == len(failures):
        errors.extend(
            _validate_attribution(
                case_card,
                FailureAttributionOutput(
                    failures=reconstructed,
                    module_observations=observation_items,
                ),
            )
        )

    if errors:
        raise FailureAttributionError(
            f"Persisted attribution for {case_card.case_id} is invalid: "
            + "; ".join(errors)
        )


def normalize_failure_card_anchors(
    case_card: CaseCard,
    failures: list[FailureCard],
) -> list[FailureCard]:
    """Canonicalize legacy bare procedure anchors for downstream grouping."""

    units = {unit.unit_id: unit for unit in case_card.problem_units}
    normalized: list[FailureCard] = []
    for failure in failures:
        unit = units.get(failure.affected_unit_id or "")
        if unit is None:
            normalized.append(failure)
            continue
        anchor = _canonical_failure_anchor(case_card, unit)
        update: dict[str, Any] = {"anchor_diagnosis": anchor}
        if failure.failure_type == FailureType.REASONING_MISS:
            update["target_key"] = f"strategy:{anchor}"
        normalized.append(failure.model_copy(update=update))
    return normalized


def _attribution_item_from_failure(
    failure: FailureCard,
    *,
    units: dict[str, ProblemUnit],
    case_card: CaseCard,
) -> FailureAttributionItem:
    context = failure.effective_context
    unit = units.get(failure.affected_unit_id or "")
    target_type: str
    target_name: str
    if failure.failure_type == FailureType.DECOMPOSITION_MISS:
        parts = failure.target_key.split(":", 3)
        if len(parts) != 4 or parts[:2] != ["general_heuristic", "planner"]:
            raise ValueError("invalid decomposition target_key")
        target_type, target_name = parts[2], parts[3]
    elif failure.failure_type == FailureType.REASONING_MISS:
        if unit is None:
            raise ValueError("reasoning_miss requires a supplied unit")
        diagnosis_names, procedure_names = _case_card_entity_names(case_card)
        target_type, target_name = parse_problem_unit_anchor(
            unit.anchor_diagnosis,
            diagnosis_names=diagnosis_names,
            procedure_names=procedure_names,
        )
    elif failure.failure_type == FailureType.SAFETY_MISS:
        if not failure.target_key.startswith("drug_pair:"):
            raise ValueError("safety_miss requires a drug_pair target_key")
        target_type, target_name = "drug_pair", failure.target_key.split(":", 1)[1]
    else:
        if not failure.target_key.startswith(("diagnosis:", "procedure:")):
            raise ValueError("medication failure requires an entity target_key")
        target_type, target_name = failure.target_key.split(":", 1)

    return FailureAttributionItem(
        affected_unit_id=failure.affected_unit_id,
        failure_type=failure.failure_type,
        target_entity_type=target_type,
        target_entity_name=target_name,
        affected_drug=context.get("affected_drug"),
        affected_regimen=context.get("affected_regimen", []),
        selection_direction=context.get("selection_direction", "not_applicable"),
        conditions=context.get("conditions", {}),
        critique_ids=context.get("critique_ids", []),
        observed_gap=failure.observed_gap,
        relevant_context=context.get("relevant_patient_context", ""),
    )


def _supplied_entity_names(case_card: CaseCard) -> set[str]:
    patient_context = case_card.input_summary.get("patient_context", {})
    if not isinstance(patient_context, dict):
        return set()
    supplied = {
        _normalize(value)
        for key in ("diagnoses", "procedures")
        for value in patient_context.get(key, [])
        if value
    }
    for unit in case_card.problem_units:
        supplied.add(_normalize(unit.anchor_diagnosis.removeprefix("procedure:")))
        supplied.update(_normalize(value) for value in unit.related_diagnoses)
        supplied.update(_normalize(value) for value in unit.related_procedures)
    return supplied


def _decomposition_entity_is_supplied(
    case_card: CaseCard, item: FailureAttributionItem
) -> bool:
    patient_context = case_card.input_summary.get("patient_context", {})
    key = "diagnoses" if item.target_entity_type == "diagnosis" else "procedures"
    supplied = patient_context.get(key, []) if isinstance(patient_context, dict) else []
    return _normalize(item.target_entity_name) in {
        _normalize(value) for value in supplied if value
    }


def _target_belongs_to_unit(
    item: FailureAttributionItem,
    unit: ProblemUnit,
    *,
    case_card: CaseCard | None = None,
) -> bool:
    target = _normalize(item.target_entity_name)
    diagnosis_names, procedure_names = (
        _case_card_entity_names(case_card) if case_card is not None else ([], [])
    )
    if item.target_entity_type == "diagnosis":
        return target in {
            _normalize(value)
            for value in problem_unit_entity_names(
                unit,
                "diagnosis",
                diagnosis_names=diagnosis_names,
                procedure_names=procedure_names,
            )
        }
    if item.target_entity_type == "procedure":
        return target in {
            _normalize(value)
            for value in problem_unit_entity_names(
                unit,
                "procedure",
                diagnosis_names=diagnosis_names,
                procedure_names=procedure_names,
            )
        }
    if item.target_entity_type == "drug_pair":
        return item.failure_type == FailureType.SAFETY_MISS
    return False


def _case_card_entity_names(case_card: CaseCard) -> tuple[list[str], list[str]]:
    patient_context = case_card.input_summary.get("patient_context", {})
    if not isinstance(patient_context, dict):
        return [], []
    return (
        [str(value) for value in patient_context.get("diagnoses", [])],
        [str(value) for value in patient_context.get("procedures", [])],
    )


def _clinical_factor_errors(
    case_card: CaseCard,
    item: FailureAttributionItem,
    prefix: str,
) -> list[str]:
    factors = item.conditions.clinical_factors
    if not (
        factors.abnormal_labs
        or factors.allergies
        or factors.historical_medications
    ):
        return []
    patient_context = case_card.input_summary.get("patient_context", {})
    if not isinstance(patient_context, dict):
        return [f"{prefix}: clinical factors require supplied patient_context"]
    supplied_lab_values = list(patient_context.get("labs", []))
    for problem_unit in case_card.problem_units:
        supplied_lab_values.extend(problem_unit.relevant_labs)
    supplied_labs = abnormal_lab_names(supplied_lab_values)
    allergy_text = explicit_allergy_text(patient_context.get("notes_summary"))
    history_medications = historical_medication_names(
        patient_context.get("visit_history", [])
    )
    errors: list[str] = []
    for observation in factors.abnormal_labs:
        if _normalize(observation.name) not in supplied_labs:
            errors.append(
                f"{prefix}: unknown abnormal lab factor {observation.name!r}"
            )
    for observation in factors.allergies:
        if not allergy_name_matches(observation.name, allergy_text):
            errors.append(
                f"{prefix}: unknown allergy factor {observation.name!r}"
            )
    for observation in factors.historical_medications:
        if _normalize(observation.name) not in history_medications:
            errors.append(
                f"{prefix}: unknown historical medication factor {observation.name!r}"
            )
    return errors


def _has_failure_conditions(conditions: Any) -> bool:
    factors = conditions.clinical_factors
    return bool(
        conditions.all_of
        or conditions.any_of
        or conditions.none_of
        or factors.abnormal_labs
        or factors.allergies
        or factors.historical_medications
    )


def _to_failure_cards(
    case_card: CaseCard,
    output: FailureAttributionOutput,
) -> list[FailureCard]:
    units = {unit.unit_id: unit for unit in case_card.problem_units}
    critiques = {
        critique.critique_id: critique for critique in case_card.audit_critiques
    }
    cards: list[FailureCard] = []
    for item in output.failures:
        unit = units.get(item.affected_unit_id) if item.affected_unit_id else None
        target_key = _target_key(item, unit, case_card=case_card)
        selected_critiques = [
            critiques[critique_id]
            for critique_id in item.critique_ids
            if critique_id in critiques
        ]
        context = {
            "affected_drug": item.affected_drug,
            "affected_regimen": item.affected_regimen,
            "selection_direction": item.selection_direction,
            "unit_role": unit.role.value if unit is not None else None,
            "conditions": item.conditions.model_dump(mode="json"),
            "critique_ids": item.critique_ids,
            "relevant_patient_context": item.relevant_context,
        }
        if item.failure_type == FailureType.CANDIDATE_MISS:
            context["missing_drug"] = item.affected_drug
        elif item.failure_type == FailureType.SELECTION_MISS:
            context[
                "missed_selected_drug" if item.selection_direction == "missing" else "extra_selected_drug"
            ] = item.affected_drug

        fingerprint = "|".join(
            [
                case_card.case_id,
                item.affected_unit_id or "",
                item.failure_type.value,
                target_key,
                item.affected_drug or "",
                *sorted(item.affected_regimen, key=str.casefold),
                item.selection_direction,
                json.dumps(item.conditions.model_dump(mode="json"), sort_keys=True),
                *sorted(item.critique_ids),
            ]
        )
        suffix = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:16]
        cards.append(
            FailureCard(
                failure_id=f"failure-{case_card.case_id}-{suffix}",
                case_id=case_card.case_id,
                affected_unit_id=item.affected_unit_id,
                anchor_diagnosis=(
                    _canonical_failure_anchor(case_card, unit)
                    if unit
                    else item.target_entity_name
                ),
                related_diagnoses=unit.related_diagnoses if unit else [],
                related_procedures=unit.related_procedures if unit else [],
                effective_context=context,
                failure_type=item.failure_type,
                target_key=target_key,
                observed_gap=item.observed_gap,
                audit_critiques=selected_critiques,
                patch_actions=[
                    action
                    for action in case_card.patch_actions
                    if item.affected_unit_id is None
                    or action.target_unit_id == item.affected_unit_id
                ],
                evidence_refs=_evidence_ref_strings(selected_critiques),
                suggested_update_targets=_suggested_targets(item, target_key),
            )
        )
    return sorted(cards, key=lambda card: card.failure_id)


def _to_module_observation_cards(
    case_card: CaseCard, output: FailureAttributionOutput
) -> list[ModuleObservationCard]:
    return [
        ModuleObservationCard(
            case_id=case_card.case_id,
            **observation.model_dump(mode="json"),
        )
        for observation in output.module_observations
    ]


def _target_key(
    item: FailureAttributionItem,
    unit: ProblemUnit | None,
    *,
    case_card: CaseCard | None = None,
) -> str:
    if item.failure_type == FailureType.DECOMPOSITION_MISS:
        return (
            f"general_heuristic:planner:{item.target_entity_type}:"
            f"{item.target_entity_name}"
        )
    if item.failure_type == FailureType.REASONING_MISS:
        anchor = (
            _canonical_failure_anchor(case_card, unit)
            if unit is not None and case_card is not None
            else unit.anchor_diagnosis
            if unit is not None
            else item.target_entity_name
        )
        return f"strategy:{anchor}"
    if item.target_entity_type == "drug_pair":
        names = sorted(
            (value.strip() for value in item.target_entity_name.split("|") if value.strip()),
            key=str.casefold,
        )
        return "drug_pair:" + "|".join(names)
    entity_name = _canonical_unit_entity_name(item, unit)
    return f"{item.target_entity_type}:{entity_name}"


def _canonical_failure_anchor(case_card: CaseCard, unit: ProblemUnit) -> str:
    diagnosis_names, procedure_names = _case_card_entity_names(case_card)
    anchor_type, anchor_name = parse_problem_unit_anchor(
        unit.anchor_diagnosis,
        diagnosis_names=diagnosis_names,
        procedure_names=procedure_names,
    )
    return f"procedure:{anchor_name}" if anchor_type == "procedure" else anchor_name


def _canonical_unit_entity_name(
    item: FailureAttributionItem, unit: ProblemUnit | None
) -> str:
    if unit is None:
        return item.target_entity_name
    names = problem_unit_entity_names(unit, item.target_entity_type)
    target = _normalize(item.target_entity_name)
    return next(
        (name for name in names if _normalize(name) == target),
        item.target_entity_name,
    )


def _suggested_targets(item: FailureAttributionItem, target_key: str) -> list[str]:
    if item.failure_type == FailureType.DECOMPOSITION_MISS:
        return [target_key]
    if item.failure_type == FailureType.CANDIDATE_MISS:
        return [f"candidate:{target_key}"]
    if item.failure_type in {
        FailureType.SELECTION_MISS,
        FailureType.SAFETY_MISS,
    }:
        return [f"experiential:{target_key}"]
    return [target_key]


def _evidence_ref_strings(critiques: list[Any]) -> list[str]:
    refs: list[str] = []
    for critique in critiques:
        for item in critique.evidence:
            if item.source and item.summary:
                refs.append(f"{item.source}: {item.summary}")
    return list(dict.fromkeys(refs))


def _mock_attribution_from_prompt(user_prompt: str) -> FailureAttributionOutput:
    payload = json.loads(user_prompt)
    units = payload["problem_units_and_decisions"]
    label = payload["label_comparison"]
    items: list[FailureAttributionItem] = []
    primary = next((unit for unit in units if unit.get("role") == "primary"), units[0] if units else None)

    for missing_item in label["missing_ground_truth_medications"]:
        if isinstance(missing_item, dict):
            drug = str(missing_item.get("drug_name", ""))
            available_candidate_unit_ids = {
                str(value)
                for value in missing_item.get("available_candidate_unit_ids", [])
            }
            bootstrap_attributions = missing_item.get(
                "bootstrap_entity_attributions", []
            )
        else:
            drug = str(missing_item)
            available_candidate_unit_ids = set()
            bootstrap_attributions = []
        matching = [
            unit
            for unit in units
            if unit["unit_id"] in available_candidate_unit_ids
        ]
        rank = {"low": 1, "medium": 2, "high": 3}
        strongest = max(
            (
                rank.get(str(item.get("confidence", "")).casefold(), 0)
                for item in bootstrap_attributions
            ),
            default=0,
        )
        attributed = [
            (unit, attribution)
            for attribution in bootstrap_attributions
            if strongest >= 2
            and rank.get(str(attribution.get("confidence", "")).casefold(), 0)
            == strongest
            for unit in units
            if _unit_contains_attributed_entity(unit, attribution)
        ]
        if attributed:
            targets = [attributed[0]]
        else:
            targets = [
                (unit, None)
                for unit in (matching[:1] or ([primary] if primary else []))
            ]
        for unit, attribution in targets:
            is_candidate = unit in matching
            items.append(
                _mock_item(
                    unit,
                    FailureType.SELECTION_MISS if is_candidate else FailureType.CANDIDATE_MISS,
                    drug=drug,
                    direction="missing",
                    target_entity_type=(
                        attribution.get("entity_type")
                        if attribution
                        else "diagnosis"
                    ),
                    target_entity_name=(
                        attribution.get("entity_name")
                        if attribution
                        else unit["anchor_diagnosis"]
                    ),
                    gap=(
                        f"Ground-truth drug {drug} was available but not selected."
                        if is_candidate
                        else f"Ground-truth drug {drug} was unavailable in the relevant candidate set."
                    ),
                )
            )

    for extra_item in label["extra_predicted_medications"]:
        if isinstance(extra_item, dict):
            drug = str(extra_item.get("drug_name", ""))
            selected_unit_ids = {
                str(value) for value in extra_item.get("selected_unit_ids", [])
            }
        else:
            drug = str(extra_item)
            selected_unit_ids = {
                unit["unit_id"]
                for unit in units
                if _normalize(drug)
                in {
                    _normalize(value)
                    for value in (unit.get("final_unit_decision") or {}).get(
                        "recommended_drugs", []
                    )
                }
            }
        matching = [unit for unit in units if unit["unit_id"] in selected_unit_ids]
        for unit in matching:
            items.append(
                _mock_item(
                    unit,
                    FailureType.SELECTION_MISS,
                    drug=drug,
                    direction="extra",
                    gap=f"Predicted drug {drug} was absent from the ground-truth labels.",
                )
            )

    assigned_diagnoses: set[str] = set()
    assigned_procedures: set[str] = set()
    for unit in units:
        anchor_type, anchor_name = parse_problem_unit_anchor(
            str(unit.get("anchor_diagnosis") or "")
        )
        target = (
            assigned_procedures
            if anchor_type == "procedure"
            else assigned_diagnoses
        )
        if anchor_name:
            target.add(_normalize(anchor_name))
        assigned_diagnoses.update(
            _normalize(name)
            for name in unit.get("related_diagnoses", [])
            if name
        )
        assigned_procedures.update(
            _normalize(name)
            for name in unit.get("related_procedures", [])
            if name
        )
    patient_context = payload.get("patient_context", {})
    supplied_diagnoses = patient_context.get("diagnoses", [])
    supplied_procedures = patient_context.get("procedures", [])
    diagnosis_count = len(supplied_diagnoses)
    procedure_count = len(supplied_procedures)
    missing_entities = [
        *(
            ("diagnosis", name)
            for name in supplied_diagnoses
            if _normalize(name) not in assigned_diagnoses
        ),
        *(
            ("procedure", name)
            for name in supplied_procedures
            if _normalize(name) not in assigned_procedures
        ),
    ]
    if not missing_entities and units and not any(
        unit.get("role") == "primary" for unit in units
    ):
        fallback_name = next(iter(supplied_diagnoses), None)
        if fallback_name:
            missing_entities.append(("diagnosis", fallback_name))

    for entity_type, entity_name in missing_entities:
        items.append(
            FailureAttributionItem(
                affected_unit_id=None,
                failure_type=FailureType.DECOMPOSITION_MISS,
                target_entity_type=entity_type,
                target_entity_name=entity_name,
                selection_direction="not_applicable",
                observed_gap=(
                    f"Planner decomposition did not correctly assign {entity_type} "
                    f"{entity_name}."
                ),
                relevant_context=json.dumps(
                    {
                        "expected_diagnosis_count": diagnosis_count,
                        "assigned_diagnosis_count": len(assigned_diagnoses),
                        "expected_procedure_count": procedure_count,
                        "assigned_procedure_count": len(assigned_procedures),
                    }
                ),
            )
        )
    return FailureAttributionOutput(failures=items)


def _mock_item(
    unit: dict[str, Any],
    failure_type: FailureType,
    *,
    drug: str | None = None,
    direction: str = "not_applicable",
    critique_ids: list[str] | None = None,
    target_entity_type: str = "diagnosis",
    target_entity_name: str | None = None,
    gap: str,
) -> FailureAttributionItem:
    anchor_type, anchor_name = parse_problem_unit_anchor(
        unit["anchor_diagnosis"]
    )
    return FailureAttributionItem(
        affected_unit_id=unit["unit_id"],
        failure_type=failure_type,
        target_entity_type=(
            anchor_type if target_entity_name is None else target_entity_type
        ),
        target_entity_name=target_entity_name or anchor_name,
        affected_drug=drug,
        selection_direction=direction,
        conditions=(
            {
                "all_of": [
                    {"entity_type": anchor_type, "name": anchor_name}
                ],
                "any_of": [],
                "none_of": [],
                "clinical_factors": {
                    "abnormal_labs": [],
                    "allergies": [],
                    "historical_medications": [],
                },
            }
            if failure_type == FailureType.SELECTION_MISS
            else {}
        ),
        critique_ids=critique_ids or [],
        observed_gap=gap,
        relevant_context=json.dumps(
            {
                "unit_rationale": (unit.get("final_unit_decision") or {}).get(
                    "original_subplan_rationale", ""
                ),
                "unit_evidence": (unit.get("final_unit_decision") or {}).get("evidence", []),
            }
        ),
    )


def _normalize(value: str) -> str:
    return " ".join(str(value).strip().casefold().split())
