from __future__ import annotations

import csv
import json
import linecache
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from clinical_agent.config.settings import Settings, get_settings
from clinical_agent.schemas.tools import ToolResult
from clinical_agent.tools.base import BaseTool
from clinical_agent.tools.online_cache import cached_online_text


class DDIConflictCheckerInput(BaseModel):
    """Input for DDInter/DrugBank pairwise DDI lookup."""

    model_config = ConfigDict(extra="forbid")

    drug_names: list[str] = Field(
        min_length=0,
        description="Medication names to check pairwise against the DDInter table.",
    )


class MedicalEntity(BaseModel):
    """Drug or diagnosis entity to resolve."""

    model_config = ConfigDict(extra="forbid")

    entity_type: Literal["drug", "diagnosis"] = Field(description="Entity type.")
    name: str | None = Field(default=None, description="Drug or diagnosis display name.")
    code: str | None = Field(default=None, description="ICD code for diagnosis lookup.")
    coding_version: int | None = Field(
        default=None,
        description="ICD version, usually 9 or 10 for diagnosis lookup.",
    )


class MedicalEntityResolverInput(BaseModel):
    """Input for resolving drugs from DrugBank and diagnoses from MedlinePlus."""

    model_config = ConfigDict(extra="forbid")

    entities: list[MedicalEntity] = Field(
        min_length=1,
        max_length=8,
        description="Small batch of drug or diagnosis entities to resolve.",
    )


class SimilarCaseRetrieverInput(BaseModel):
    """Input for retrieving precomputed similar MIMIC cases."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: Literal["MIMIC-III", "MIMIC-IV"] = Field(description="Dataset name.")
    patient_index: int = Field(ge=0, description="Current patient index in records_final_final.jsonl.")
    top_k: int = Field(default=3, ge=1, le=3, description="Number of neighbors to return.")


class BiomedicalKnowledgeRetrieverInput(BaseModel):
    """Input for targeted PubMed/Wikipedia biomedical lookup."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=2,
        description=(
            "Focused biomedical search expression. PubMed can use multiple keywords or "
            "Boolean terms; Wikipedia should usually use one clear concept name."
        ),
    )
    sources: list[Literal["pubmed", "wikipedia"]] = Field(
        default_factory=lambda: ["pubmed"],
        min_length=1,
        max_length=1,
        description=(
            "Exactly one knowledge source to query. PubMed supports evidence searches with "
            "combined keywords; Wikipedia is best for one concise concept background lookup."
        ),
    )
    top_k: int = Field(default=3, ge=1, le=5, description="Maximum results per source.")


class DDInterConflictCheckerTool(BaseTool):
    name = "ddi_conflict_checker"
    description = (
        "Checks pairwise drug-drug interaction risk for a proposed medication list "
        "using local DDInter/DrugBank data. Use for safety audit or error attribution, "
        "not for discovering new treatments."
    )
    input_schema = DDIConflictCheckerInput
    output_schema = ToolResult

    def __init__(self, *, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def _run(self, input_data: BaseModel) -> ToolResult:
        parsed = DDIConflictCheckerInput.model_validate(input_data)
        drugs = _dedupe(parsed.drug_names)
        checked_pairs = list(combinations(drugs, 2))
        ddi_index = _ddi_index(_resolve_path(self.settings.ddi_info_path))
        conflicts: list[dict[str, Any]] = []

        for drug_a, drug_b in checked_pairs:
            rows = ddi_index.get(_pair_key(drug_a, drug_b), [])
            for row in rows:
                conflicts.append(
                    {
                        "input_drug_1": drug_a,
                        "input_drug_2": drug_b,
                        "matched_drug_1": row.get("drug1_name", ""),
                        "matched_drug_2": row.get("drug2_name", ""),
                        "drugbank_description": _compact(row.get("description", "")),
                        "ddinter_interaction": _compact(row.get("Interaction", "")),
                        "management": _compact(row.get("Management", "")),
                        "alternative_drug1": _split_semicolon(row.get("Alternative_drug1", "")),
                        "alternative_drug2": _split_semicolon(row.get("Alternative_drug2", "")),
                        "drug1_id": row.get("drug1_id", ""),
                        "drug2_id": row.get("drug2_id", ""),
                        "ddinter_id_1": row.get("DDInterID_A", ""),
                        "ddinter_id_2": row.get("DDInterID_B", ""),
                    }
                )

        pair_count = len(checked_pairs)
        conflict_pair_keys = {
            _pair_key(item["input_drug_1"], item["input_drug_2"])
            for item in conflicts
        }
        ddi_rate = len(conflict_pair_keys) / pair_count if pair_count else 0.0
        return ToolResult(
            tool_name=self.name,
            success=True,
            content={
                "drug_count": len(drugs),
                "checked_pair_count": pair_count,
                "interaction_pair_count": len(conflict_pair_keys),
                "ddi_rate": round(ddi_rate, 4),
                "interaction_pairs": conflicts,
                "interpretation_note": (
                    "DDInter/DrugBank knowledge is supplemental and may not reflect "
                    "the full patient-specific risk, dose, timing, or local formulary."
                ),
            },
            references=["DDInter", "DrugBank"],
            warnings=[] if conflicts else ["No matching adverse pair found in local DDInter table."],
        )


class MedicalEntityResolverTool(BaseTool):
    name = "medical_entity_resolver"
    description = (
        "Resolves uncertain drug names or ICD-coded diagnoses into concise background "
        "information. Drug results may include DrugBank description, indication, "
        "mechanism, toxicity, metabolism, and elimination. Diagnosis results may "
        "include MedlinePlus overview and treatment-related summaries. Use focused "
        "small batches for unclear or rare entities. Request at most 8 total "
        "entities per call."
    )
    input_schema = MedicalEntityResolverInput
    output_schema = ToolResult

    def __init__(self, *, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def prompt_input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "drug_names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Drug names to resolve. Total drug_names plus diagnosis_names must be at most 8.",
                },
                "diagnosis_names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Diagnosis names to resolve; ICD codes are filled from patient "
                        "context when available. Total drug_names plus diagnosis_names "
                        "must be at most 8."
                    ),
                },
            },
            "description": "Provide a small focused list of drug_names and/or diagnosis_names; total count must be <= 8.",
        }

    def _run(self, input_data: BaseModel) -> ToolResult:
        parsed = MedicalEntityResolverInput.model_validate(input_data)
        drug_index = _drug_index(_resolve_path(self.settings.drug_info_path))
        results = []
        warnings = []
        for entity in parsed.entities:
            if entity.entity_type == "drug":
                resolved = _resolve_drug(entity.name or "", drug_index)
            else:
                resolved = _resolve_diagnosis(entity, self.settings)
            if not resolved.get("found"):
                warnings.append(f"No information found for {entity.entity_type}: {entity.name or entity.code}")
            results.append(resolved)

        return ToolResult(
            tool_name=self.name,
            success=True,
            content={
                "results": results,
                "interpretation_note": (
                    "Entity resolver output is background context. It should not override "
                    "patient-specific evidence, local guidelines, or memory-supported decisions."
                ),
            },
            references=["DrugBank", "MedlinePlus Connect"],
            warnings=warnings,
        )


class SimilarCaseRetrieverTool(BaseTool):
    name = "similar_case_retriever"
    description = (
        "Retrieves top similar training-split MIMIC patients from local neighbor indexes. "
        "Returns only recent diagnosis, procedure, and medication name lists. Use when "
        "similar case medication patterns may help a sub-plan; treat as weak evidence."
    )
    input_schema = SimilarCaseRetrieverInput
    output_schema = ToolResult

    def __init__(self, *, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def prompt_input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {},
            "description": (
                "No arguments. The current dataset, patient index, and top_k are filled "
                "by the executor from the current patient context."
            ),
        }

    def _run(self, input_data: BaseModel) -> ToolResult:
        parsed = SimilarCaseRetrieverInput.model_validate(input_data)
        dataset_slug = "mimic-iii" if parsed.dataset_name == "MIMIC-III" else "mimic-iv"
        root = _resolve_path(self.settings.case_retriever_root)
        neighbor_path = root / f"{dataset_slug}_final" / "case_neighbors_top10_armr_soft_text_gate.jsonl"
        records_path = _workspace_root() / "data" / dataset_slug / "agent_input" / "records_final_final.jsonl"
        neighbor_record = _jsonl_line_by_patient_index(neighbor_path, parsed.patient_index)
        neighbors = _training_split_neighbors(
            neighbor_record.get("neighbors", []),
            record_count=_jsonl_record_count(records_path),
            limit=parsed.top_k,
        )
        cases = []
        for neighbor in neighbors:
            neighbor_index = int(neighbor["index"])
            patient_record = _jsonl_line(records_path, neighbor_index + 1)
            visits = patient_record if isinstance(patient_record, list) else [patient_record]
            cases.append(
                {
                    "last_three_visits": [_compact_visit(visit, include_context=False) for visit in visits[-3:]],
                }
            )
        return ToolResult(
            tool_name=self.name,
            success=True,
            content={
                "neighbors": cases,
                "interpretation_note": (
                    "Similar cases are restricted to the training split but can still be biased. "
                    "Use medication patterns as weak contextual evidence, not ground-truth recommendations."
                ),
            },
            references=[
                f"similar_case:rank_{index + 1}"
                for index, _case in enumerate(cases)
            ],
        )


class BiomedicalKnowledgeRetrieverTool(BaseTool):
    name = "biomedical_knowledge_retriever"
    description = (
        "Retrieves targeted biomedical background. Use PubMed for focused evidence "
        "queries with combined keywords such as 'diabetes AND aspirin AND cardiovascular "
        "prevention'. Use Wikipedia mainly for one clear concept, mechanism, drug class, "
        "pathogen, or adverse effect. Choose exactly one source per request; do not call "
        "PubMed and Wikipedia together. Not for broad patient-specific treatment planning."
    )
    input_schema = BiomedicalKnowledgeRetrieverInput
    output_schema = ToolResult

    def __init__(self, *, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def prompt_input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Focused query. PubMed may use multiple keywords or Boolean terms; "
                        "Wikipedia should usually be one clear concept name."
                    ),
                },
                "sources": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 1,
                    "items": {"enum": ["pubmed", "wikipedia"], "type": "string"},
                    "description": (
                        "Exactly one source. Use pubmed for evidence searches with combined "
                        "keywords, or wikipedia for a concise single-concept background lookup."
                    ),
                },
            },
            "required": ["query"],
        }

    def _run(self, input_data: BaseModel) -> ToolResult:
        parsed = BiomedicalKnowledgeRetrieverInput.model_validate(input_data)
        results: dict[str, Any] = {}
        warnings: list[str] = []
        for source in parsed.sources:
            try:
                if source == "pubmed":
                    results[source] = _run_pubmed(parsed.query, parsed.top_k, self.settings)
                elif source == "wikipedia":
                    results[source] = _run_wikipedia(parsed.query, parsed.top_k, self.settings)
            except Exception as exc:
                results[source] = None
                warnings.append(f"{source} lookup failed: {exc}")
        return ToolResult(
            tool_name=self.name,
            success=not all(value is None for value in results.values()) if results else False,
            content={
                "query": parsed.query,
                "sources": results,
                "interpretation_note": (
                    "Online biomedical retrieval is supplemental background. Prefer precise "
                    "queries and cross-check important clinical claims."
                ),
            },
            references=[source for source, value in results.items() if value],
            warnings=warnings,
            error="All requested sources failed." if results and all(value is None for value in results.values()) else None,
        )


def default_clinical_tool_registry() -> "ToolRegistry":
    from clinical_agent.tools.registry import ToolRegistry

    registry = ToolRegistry()
    registry.register(DDInterConflictCheckerTool())
    registry.register(MedicalEntityResolverTool())
    registry.register(SimilarCaseRetrieverTool())
    registry.register(BiomedicalKnowledgeRetrieverTool())
    return registry


def _workspace_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    workspace_path = _workspace_root() / path
    if workspace_path.exists():
        return workspace_path
    return Path.cwd() / path


@lru_cache(maxsize=2)
def _ddi_index(path: Path) -> dict[tuple[str, str], list[dict[str, str]]]:
    index: dict[tuple[str, str], list[dict[str, str]]] = {}
    with path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            key = _pair_key(row.get("drug1_name", ""), row.get("drug2_name", ""))
            index.setdefault(key, []).append(row)
    return index


@lru_cache(maxsize=2)
def _drug_index(path: Path) -> dict[str, dict[str, str]]:
    index: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            index[_normalize_name(row.get("name", ""))] = row
    return index


def _resolve_drug(name: str, drug_index: dict[str, dict[str, str]]) -> dict[str, Any]:
    normalized = _normalize_name(name)
    row = drug_index.get(normalized)
    match_type = "exact"
    if row is None:
        match_type = "contains"
        row = next(
            (
                item
                for key, item in drug_index.items()
                if normalized and (_contains_phrase(key, normalized) or _contains_phrase(normalized, key))
            ),
            None,
        )
    if row is None:
        return {"entity_type": "drug", "query": name, "found": False}
    return {
        "entity_type": "drug",
        "query": name,
        "found": True,
        "match_type": match_type,
        "drugbank_id": row.get("drugbank-id", ""),
        "name": row.get("name", ""),
        "drug_type": row.get("drug-type", ""),
        "description": _compact(row.get("description", "")),
        "indication": _compact(row.get("indication", "")),
        "mechanism_of_action": _compact(row.get("mechanism-of-action", "")),
        "toxicity": _compact(row.get("toxicity", "")),
        "metabolism": _compact(row.get("metabolism", "")),
        "route_of_elimination": _compact(row.get("route-of-elimination", "")),
    }


def _resolve_diagnosis(entity: MedicalEntity, settings: Settings) -> dict[str, Any]:
    if not entity.code or entity.coding_version not in {9, 10}:
        return {
            "entity_type": "diagnosis",
            "query": entity.name or entity.code,
            "found": False,
            "warning": "Diagnosis lookup requires ICD-9-CM or ICD-10-CM code.",
        }
    oid = "2.16.840.1.113883.6.103" if entity.coding_version == 9 else "2.16.840.1.113883.6.90"
    params = urllib.parse.urlencode(
        {
            "mainSearchCriteria.v.cs": oid,
            "mainSearchCriteria.v.c": entity.code,
        }
    )
    url = f"https://connect.medlineplus.gov/service?{params}"
    try:
        xml_text = cached_online_text(
            source="medlineplus",
            key_data={"url": url},
            settings=settings,
            fetch=lambda: _fetch_url_text(url, timeout=8),
        )
    except Exception as exc:
        return {
            "entity_type": "diagnosis",
            "query": entity.name or entity.code,
            "code": entity.code,
            "coding_version": entity.coding_version,
            "found": False,
            "error": str(exc),
        }
    entries = _parse_medlineplus_entries(xml_text)
    return {
        "entity_type": "diagnosis",
        "query": entity.name or entity.code,
        "code": entity.code,
        "coding_version": entity.coding_version,
        "found": bool(entries),
        "source_url": url,
        "entries": entries,
    }


def _parse_medlineplus_entries(xml_text: str) -> list[dict[str, Any]]:
    root = ET.fromstring(xml_text)
    entries = []
    for entry in [node for node in root.iter() if _local_name(node.tag) == "entry"]:
        title = _child_text(entry, "title")
        summary = _child_text(entry, "summary")
        links = [
            child.attrib.get("href", "")
            for child in entry
            if _local_name(child.tag) == "link" and child.attrib.get("href")
        ]
        entries.append(
            {
                "title": title,
                "summary": _compact(summary),
                "links": links,
            }
        )
    return entries


def _run_pubmed(query: str, top_k: int, settings: Settings) -> str:
    from langchain_community.utilities import PubMedAPIWrapper

    def fetch() -> str:
        kwargs: dict[str, Any] = {
            "top_k_results": top_k,
            "doc_content_chars_max": settings.pubmed_doc_content_chars_max,
        }
        if settings.pubmed_email:
            kwargs["email"] = settings.pubmed_email
        if settings.pubmed_api_key:
            kwargs["api_key"] = settings.pubmed_api_key
        return PubMedAPIWrapper(**kwargs).run(query)

    return cached_online_text(
        source="pubmed",
        key_data={
            "query": query,
            "top_k": top_k,
            "doc_content_chars_max": settings.pubmed_doc_content_chars_max,
            "api_key_configured": bool(settings.pubmed_api_key),
        },
        settings=settings,
        fetch=fetch,
    )


def _run_wikipedia(query: str, top_k: int, settings: Settings) -> str:
    from langchain_community.utilities import WikipediaAPIWrapper

    def fetch() -> str:
        return WikipediaAPIWrapper(
            top_k_results=top_k,
            doc_content_chars_max=settings.wikipedia_doc_content_chars_max,
        ).run(query)

    return cached_online_text(
        source="wikipedia",
        key_data={
            "query": query,
            "top_k": top_k,
            "doc_content_chars_max": settings.wikipedia_doc_content_chars_max,
        },
        settings=settings,
        fetch=fetch,
    )


def _fetch_url_text(url: str, *, timeout: int) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def _training_split_neighbors(
    neighbors: list[dict[str, Any]],
    *,
    record_count: int,
    limit: int,
) -> list[dict[str, Any]]:
    train_end = int(record_count * 0.66)
    return [
        neighbor
        for neighbor in neighbors
        if int(neighbor.get("index", -1)) < train_end
    ][:limit]


@lru_cache(maxsize=4)
def _jsonl_record_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as file:
        return sum(1 for line in file if line.strip())


def _jsonl_line_by_patient_index(path: Path, patient_index: int) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            if record.get("patient_index") == patient_index:
                return record
    raise KeyError(f"patient_index not found in neighbor index: {patient_index}")


def _jsonl_line(path: Path, line_number: int) -> Any:
    line = linecache.getline(str(path), line_number)
    if not line:
        raise IndexError(f"No line {line_number} in {path}")
    return json.loads(line)


def _compact_visit(visit: Any, *, include_context: bool) -> dict[str, Any]:
    if not isinstance(visit, dict):
        return {"raw_preview": _compact(str(visit), limit=800)}
    return {
        "diagnoses": visit.get("diagnosis_descriptions", [])[:12],
        "procedures": visit.get("procedure_descriptions", [])[:8],
        "medications": visit.get("drug_names", [])[:40],
    }


def _pair_key(first: str, second: str) -> tuple[str, str]:
    return tuple(sorted((_normalize_name(first), _normalize_name(second))))


def _normalize_name(value: str) -> str:
    return " ".join(str(value).casefold().replace("-", " ").split())


def _contains_phrase(text: str, phrase: str) -> bool:
    text_tokens = text.split()
    phrase_tokens = phrase.split()
    if not text_tokens or not phrase_tokens or len(phrase_tokens) > len(text_tokens):
        return False
    window_size = len(phrase_tokens)
    return any(
        text_tokens[index : index + window_size] == phrase_tokens
        for index in range(len(text_tokens) - window_size + 1)
    )


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result = []
    for value in values:
        normalized = _normalize_name(value)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(value)
    return result


def _split_semicolon(value: str) -> list[str]:
    return [item.strip() for item in value.split(";") if item.strip()]


def _compact(value: str, *, limit: int = 1200) -> str:
    compact = " ".join(str(value).split())
    return compact if len(compact) <= limit else compact[:limit] + "..."


def _child_text(entry: ET.Element, local_name: str) -> str:
    for child in entry:
        if _local_name(child.tag) == local_name:
            return "".join(child.itertext()).strip()
    return ""


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag
