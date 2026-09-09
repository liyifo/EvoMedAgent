from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CodedClinicalEntity(BaseModel):
    """Diagnosis or procedure mention with optional source coding metadata."""

    model_config = ConfigDict(extra="forbid")

    description: str = Field(description="Human-readable clinical description.")
    code: str | None = Field(
        default=None,
        description="Source diagnosis or procedure code when available.",
    )
    coding_system: str | None = Field(
        default=None,
        description="Coding system name, such as ICD-9-CM or ICD-10-CM.",
    )
    coding_version: int | None = Field(
        default=None,
        description="Coding version when available, such as 9 or 10.",
    )


class PatientState(BaseModel):
    """Standardized patient state consumed by downstream workflow modules."""

    model_config = ConfigDict(extra="forbid")

    patient_id: str = Field(description="Stable patient identifier within the dataset.")
    visit_id: str = Field(description="Identifier for the current target visit.")
    dataset_name: str = Field(description="Dataset name, such as MIMIC-III or MIMIC-IV.")
    demographics: dict[str, Any] = Field(
        default_factory=dict,
        description="Patient demographic attributes available in the source record.",
    )
    diagnoses: list[CodedClinicalEntity] = Field(
        default_factory=list,
        description="Diagnoses for the current target visit with optional source codes.",
    )
    procedures: list[CodedClinicalEntity] = Field(
        default_factory=list,
        description="Procedures for the current target visit with optional source codes.",
    )
    labs: list[str] = Field(
        default_factory=list,
        description="Compact lab observation strings available in the source record.",
    )
    notes_summary: str | dict[str, Any] | None = Field(
        default=None,
        description=(
            "Leakage-safe target-visit context read from source-bounded segmented "
            "complaint, history, allergy, family, and social-history sections."
        ),
    )
    admission_medication_text: str = Field(
        default="",
        description=(
            "Bounded medication-on-admission or home-medication note section for the "
            "target visit. This field never includes the discharge-medication section."
        ),
    )
    medication_history: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Medication information from historical visits before the target visit.",
    )
    current_medications: list[str] = Field(
        default_factory=list,
        description="Medication labels for the current target visit.",
    )
    raw_source_refs: dict[str, Any] = Field(
        default_factory=dict,
        description="References back to raw source positions, indices, or dataset fields.",
    )

    @field_validator("diagnoses", "procedures", mode="before")
    @classmethod
    def _coerce_entities(cls, value: Any) -> list[Any]:
        if value is None:
            return []
        if isinstance(value, str):
            return [{"description": value}]
        if isinstance(value, list):
            entities: list[Any] = []
            for item in value:
                if isinstance(item, str):
                    entities.append({"description": item})
                elif isinstance(item, dict):
                    cleaned = dict(item)
                    cleaned.pop("type", None)
                    entities.append(cleaned)
                else:
                    entities.append({"description": str(item)})
            return entities
        return [{"description": str(value)}]

    @field_validator("labs", mode="before")
    @classmethod
    def _coerce_labs(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [_lab_to_string(item) for item in value if item is not None]
        return [_lab_to_string(value)]

    @field_validator("notes_summary", mode="before")
    @classmethod
    def _strip_raw_radiology_note(cls, value: Any) -> Any:
        return _strip_radiology_note(value)

    @field_validator("medication_history", mode="before")
    @classmethod
    def _strip_history_raw_radiology_note(cls, value: Any) -> Any:
        return _strip_radiology_note(value)

    @field_validator("raw_source_refs", mode="before")
    @classmethod
    def _strip_refs_raw_radiology_note(cls, value: Any) -> Any:
        return _strip_radiology_note(value)

    @property
    def diagnosis_details(self) -> list[dict[str, Any]]:
        """Backward-compatible detail view for modules that expect dicts."""

        return [entity.model_dump(mode="json") for entity in self.diagnoses]

    @property
    def procedure_details(self) -> list[dict[str, Any]]:
        """Backward-compatible detail view for modules that expect dicts."""

        return [entity.model_dump(mode="json") for entity in self.procedures]

    @property
    def diagnosis_names(self) -> list[str]:
        return [entity.description for entity in self.diagnoses]

    @property
    def procedure_names(self) -> list[str]:
        return [entity.description for entity in self.procedures]


def _lab_to_string(value: Any) -> str:
    if isinstance(value, dict):
        if isinstance(value.get("text"), str):
            return value["text"]
        name = value.get("name") or value.get("label") or value.get("item")
        measured = value.get("value")
        unit = value.get("unit") or value.get("valueuom")
        abnormal = value.get("abnormal")
        if name is not None and measured is not None:
            suffix = f" {unit}" if unit else ""
            abnormal_suffix = " (abnormal)" if abnormal is True else ""
            return f"{name}: {measured}{suffix}{abnormal_suffix}"
        return json.dumps(value, ensure_ascii=True, sort_keys=True, default=str)
    return str(value)


def normalize_clinical_name(value: Any) -> str:
    return " ".join(str(value).strip().casefold().split())


def abnormal_lab_names(values: Any) -> set[str]:
    if not isinstance(values, list):
        return set()
    names: set[str] = set()
    for value in values:
        if isinstance(value, dict):
            explicit_name = value.get("name") or value.get("label") or value.get("item")
            if explicit_name:
                names.add(normalize_clinical_name(explicit_name))
            text = value.get("text")
            if isinstance(text, str) and text.strip():
                names.add(normalize_clinical_name(text.split(":", 1)[0]))
            metadata_keys = {
                "abnormal",
                "description",
                "name",
                "label",
                "item",
                "source",
                "text",
                "timing",
                "unit",
                "units",
                "value",
                "valueuom",
            }
            for key, measured in value.items():
                if (
                    normalize_clinical_name(key) not in metadata_keys
                    and measured is not None
                    and not isinstance(measured, (dict, list))
                ):
                    names.add(normalize_clinical_name(key))
            continue
        text = _lab_to_string(value)
        name = text.split(":", 1)[0].strip()
        if name:
            names.add(normalize_clinical_name(name))
    return names


def explicit_allergy_text(notes_summary: Any) -> str:
    if not isinstance(notes_summary, dict):
        return ""
    value = next(
        (
            item
            for key, item in notes_summary.items()
            if normalize_clinical_name(key) in {"allergy", "allergies"}
        ),
        "",
    )
    text = normalize_clinical_name(value)
    if text.strip(" :") in {
        "",
        "none",
        "nka",
        "nkda",
        "no known allergies",
        "no known drug allergies",
    }:
        return ""
    return text


def allergy_name_matches(name: str, allergy_text: str) -> bool:
    expected = normalize_clinical_name(name)
    if not expected or not allergy_text:
        return False
    return re.search(
        rf"(?<!\w){re.escape(expected)}(?!\w)",
        allergy_text,
    ) is not None


def historical_medication_names(history: Any) -> set[str]:
    if not isinstance(history, list):
        return set()
    names: set[str] = set()
    for visit in history:
        if not isinstance(visit, dict):
            continue
        medications = visit.get("medications", [])
        if not isinstance(medications, list):
            continue
        for medication in medications:
            if isinstance(medication, dict):
                value = (
                    medication.get("name")
                    or medication.get("description")
                    or medication.get("drug_name")
                )
            else:
                value = medication
            if value not in (None, ""):
                names.add(normalize_clinical_name(value))
    return names


def _strip_radiology_note(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned = {
            key: _strip_radiology_note(item)
            for key, item in value.items()
            if key != "radiology_note"
        }
        if isinstance(cleaned.get("keys"), list):
            cleaned["keys"] = [
                key for key in cleaned["keys"] if key != "radiology_note"
            ]
        return cleaned
    if isinstance(value, list):
        return [
            _strip_radiology_note(item)
            for item in value
            if item != "radiology_note"
        ]
    return value
