from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from clinical_agent.memory.experiential_store import experiential_rule_signature
from clinical_agent.schemas.evolve import MemoryMutation, MemoryMutationAction, MemoryLayer
from clinical_agent.schemas.memory import CandidateMedication, ExperientialRule, RuleStatus, StrategicTemplate


def memory_slice(payload: dict[str, Any], target_key: str) -> dict[str, Any]:
    if target_key.startswith("general_heuristic:"):
        return {
            "candidate_entries": [],
            "experiential_rules": [],
            "strategic_templates": [],
            "general_heuristics": _relevant_heuristics(payload, target_key),
        }
    key_type, key = _memory_key(target_key)
    return {
        "candidate_entries": _candidate_entries(payload, key_type, key),
        "experiential_rules": payload.get("experiential_store", {}).get(key_type, {}).get(key, []),
        "strategic_templates": payload.get("strategic_store", {}).get(key_type, {}).get(key, []),
        "general_heuristics": {},
    }


def materialize_memory(
    memory_path: str | Path, mutations: list[MemoryMutation], output_path: str | Path
) -> Path:
    source = Path(memory_path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    updated = apply_mutations(payload, mutations)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(updated, ensure_ascii=True, indent=2), encoding="utf-8")
    temporary.replace(destination)
    return destination


def apply_mutations(
    payload: dict[str, Any], mutations: list[MemoryMutation]
) -> dict[str, Any]:
    updated = copy.deepcopy(payload)
    for mutation in mutations:
        _apply(updated, mutation)
    return updated


def _apply(payload: dict[str, Any], mutation: MemoryMutation) -> None:
    key_type, key = _memory_key(mutation.target_key)
    if mutation.target_layer == MemoryLayer.CANDIDATE:
        _apply_candidates(payload, key_type, key, mutation)
    elif mutation.target_layer == MemoryLayer.EXPERIENTIAL:
        _apply_models(payload.setdefault("experiential_store", {}).setdefault(key_type, {}).setdefault(key, []), mutation, ExperientialRule, "rule_id")
    elif mutation.target_layer == MemoryLayer.STRATEGIC:
        _apply_models(payload.setdefault("strategic_store", {}).setdefault(key_type, {}).setdefault(key, []), mutation, StrategicTemplate, "strategy_id")
    elif mutation.target_layer == MemoryLayer.GENERAL_HEURISTIC:
        heuristic_key = mutation.target_key.split(":", 1)[-1]
        _apply_heuristics(payload.setdefault("general_heuristics", {}).setdefault(heuristic_key, []), mutation)


def _apply_candidates(payload: dict[str, Any], key_type: str, key: str, mutation: MemoryMutation) -> None:
    values = payload.setdefault("candidate_store", {}).setdefault("source_a_data", {}).setdefault(key_type, {}).setdefault(key, [])
    names = [CandidateMedication.model_validate(entry).drug_name for entry in mutation.entries]
    targets = {value.casefold() for value in mutation.target_memory_ids}
    if mutation.action in {MemoryMutationAction.DELETE, MemoryMutationAction.RETIRE}:
        values[:] = [value for value in values if str(value).casefold() not in targets]
    else:
        values[:] = [value for value in values if str(value).casefold() not in targets]
        values.extend(name for name in names if name.casefold() not in {str(value).casefold() for value in values})
        statistics = mutation.metadata.get("candidate_statistics", {})
        if isinstance(statistics, dict):
            metadata = (
                payload.setdefault("candidate_store", {})
                .setdefault("metadata", {})
                .setdefault("source_a_data", {})
                .setdefault(key_type, {})
                .setdefault(key, {})
            )
            for drug_name, raw in statistics.items():
                if not isinstance(raw, dict):
                    continue
                current = metadata.get(drug_name, {})
                metadata[drug_name] = {
                    "support": max(
                        int(current.get("support", 0)),
                        int(raw.get("support", 0)),
                    ),
                    "denominator": max(
                        int(current.get("denominator", 0)),
                        int(raw.get("denominator", 0)),
                    ),
                }


def _apply_models(values: list[dict[str, Any]], mutation: MemoryMutation, model, id_field: str) -> None:
    targets = set(mutation.target_memory_ids)
    if mutation.action == MemoryMutationAction.RETIRE:
        if model is not ExperientialRule:
            values[:] = [value for value in values if value.get(id_field) not in targets]
            return
        for value in values:
            if value.get(id_field) in targets:
                value["status"] = RuleStatus.RETIRED.value
        return
    if mutation.action == MemoryMutationAction.DELETE:
        values[:] = [value for value in values if value.get(id_field) not in targets]
        return
    entries = [model.model_validate(entry).model_dump(mode="json") for entry in mutation.entries]
    if mutation.action in {MemoryMutationAction.REFINE, MemoryMutationAction.SPLIT, MemoryMutationAction.MERGE}:
        values[:] = [value for value in values if value.get(id_field) not in targets]
    if model is ExperientialRule:
        existing_signatures = {
            experiential_rule_signature(value) for value in values
        }
        for entry in entries:
            signature = experiential_rule_signature(entry)
            if signature not in existing_signatures:
                values.append(entry)
                existing_signatures.add(signature)
    else:
        values.extend(entries)


def _apply_heuristics(values: list[str], mutation: MemoryMutation) -> None:
    targets = set(mutation.target_memory_ids)
    if mutation.action in {MemoryMutationAction.DELETE, MemoryMutationAction.RETIRE}:
        values[:] = [value for value in values if value not in targets]
    else:
        values[:] = [value for value in values if value not in targets]
        existing = {value.strip().casefold() for value in values}
        for entry in mutation.entries:
            text = str(entry.get("text", "")).strip()
            if text and text.casefold() not in existing:
                values.append(text)
                existing.add(text.casefold())


def _memory_key(target_key: str) -> tuple[str, str]:
    if target_key.startswith("drug_pair:"):
        return "drug_pair", target_key.split(":", 1)[1]
    if target_key.startswith("procedure:"):
        return "procedure", target_key.split(":", 1)[1]
    if target_key.startswith("diagnosis:"):
        return "diagnosis", target_key.split(":", 1)[1]
    if target_key.startswith("strategy:"):
        return "diagnosis", target_key.split(":", 1)[1]
    if target_key.startswith("diagnosis_constraint:"):
        return "diagnosis", target_key.split(":", 1)[1].split("|", 1)[0]
    return "diagnosis", "__global__"


def _candidate_entries(payload: dict[str, Any], key_type: str, key: str) -> list[Any]:
    return payload.get("candidate_store", {}).get("source_a_data", {}).get(key_type, {}).get(key, [])


def _relevant_heuristics(
    payload: dict[str, Any], target_key: str
) -> dict[str, list[str]]:
    heuristics = payload.get("general_heuristics", {})
    if not isinstance(heuristics, dict):
        return {}
    scoped_key = target_key.split(":", 1)[1]
    module = scoped_key.split(":", 1)[0]
    relevant_keys = (module, scoped_key)
    return {
        key: [str(item) for item in heuristics.get(key, [])]
        for key in relevant_keys
        if isinstance(heuristics.get(key), list) and heuristics.get(key)
    }
