from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any

from clinical_agent.schemas.patient import PatientState


PATIENT_CONTEXT_POLICY_VERSION = 4


@dataclass(frozen=True)
class ParsedVisit:
    diagnoses: list[dict[str, Any]]
    procedures: list[dict[str, Any]]
    medications: list[str]
    demographics: dict[str, Any]
    labs: list[str]
    notes_summary: str | dict[str, Any] | None
    target_notes_summary: dict[str, Any] | None
    admission_medication_text: str
    raw_source_refs: dict[str, Any]


class PatientStateConstructor:
    """Deterministically map one raw record into a PatientState."""

    def __init__(self, dataset_name: str = "MIMIC-III") -> None:
        self.dataset_name = dataset_name

    def build(
        self,
        raw_record: Any,
        *,
        patient_id: str | None = None,
        record_index: int | str | None = None,
        visit_index: int | None = None,
    ) -> PatientState:
        visits = _coerce_visits(raw_record)
        target_visit_index = _target_visit_index(visits, visit_index)
        target_visit = visits[target_visit_index] if visits else []
        parsed_target = self._parse_visit(target_visit, visit_index=target_visit_index)

        resolved_patient_id = patient_id or _default_patient_id(record_index)
        resolved_visit_id = f"{resolved_patient_id}:visit-{target_visit_index}"

        return PatientState(
            patient_id=resolved_patient_id,
            visit_id=resolved_visit_id,
            dataset_name=self.dataset_name,
            demographics=parsed_target.demographics,
            diagnoses=parsed_target.diagnoses,
            procedures=parsed_target.procedures,
            labs=parsed_target.labs,
            notes_summary=parsed_target.target_notes_summary,
            admission_medication_text=parsed_target.admission_medication_text,
            medication_history=[
                self._history_entry(visit, visit_index=index)
                for index, visit in enumerate(visits[:target_visit_index])
            ],
            current_medications=parsed_target.medications,
            raw_source_refs={
                "record_index": record_index,
                "target_visit_index": target_visit_index,
                "visit_count": len(visits),
                "target_visit_field_map": parsed_target.raw_source_refs,
            },
        )

    def _history_entry(self, visit: Any, *, visit_index: int) -> dict[str, Any]:
        parsed_visit = self._parse_visit(visit, visit_index=visit_index)
        return {
            "visit_index": visit_index,
            "diagnoses": parsed_visit.diagnoses,
            "procedures": parsed_visit.procedures,
            "medications": parsed_visit.medications,
            "demographics": parsed_visit.demographics,
            "notes_summary": parsed_visit.notes_summary,
        }

    def _parse_visit(self, visit: Any, *, visit_index: int) -> ParsedVisit:
        if isinstance(visit, Mapping):
            return _parse_mapping_visit(visit, visit_index=visit_index)
        if _is_sequence(visit):
            return _parse_sequence_visit(
                visit,
                dataset_name=self.dataset_name,
                visit_index=visit_index,
            )
        return ParsedVisit(
            diagnoses=[],
            procedures=[],
            medications=[],
            demographics={},
            labs=[],
            notes_summary=None,
            target_notes_summary=None,
            admission_medication_text="",
            raw_source_refs={"visit_index": visit_index, "format": type(visit).__name__},
        )


def construct_patient_state(
    raw_record: Any,
    *,
    dataset_name: str = "MIMIC-III",
    patient_id: str | None = None,
    record_index: int | str | None = None,
    visit_index: int | None = None,
) -> PatientState:
    """Convenience wrapper for deterministic PatientState construction."""

    constructor = PatientStateConstructor(dataset_name=dataset_name)
    return constructor.build(
        raw_record,
        patient_id=patient_id,
        record_index=record_index,
        visit_index=visit_index,
    )


def patient_state_source_signature(patient_state: PatientState) -> str:
    """Hash the complete parsed record so stale labels or context cannot resume."""

    serialized = json.dumps(
        patient_state.model_dump(mode="json"),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _parse_sequence_visit(
    visit: Sequence[Any],
    *,
    dataset_name: str,
    visit_index: int,
) -> ParsedVisit:
    dataset_family = _infer_dataset_family(visit, dataset_name)
    diagnoses = _description_entities(_get_index(visit, 0, default=[]))
    procedures = _description_entities(_get_index(visit, 1, default=[]))
    medications = _as_string_list(_get_index(visit, 2, default=[]))

    demographics: dict[str, Any] = {}
    notes_summary: str | dict[str, Any] | None = None
    target_notes_summary = _extract_target_note_context(
        _get_index(visit, 3, default="")
    )
    field_map: dict[str, Any] = {
        "visit_index": visit_index,
        "format": "sequence",
        "dataset_family": dataset_family,
        "diagnoses": 0,
        "procedures": 1,
        "medications": 2,
        "original_note": 3,
        "segmented_note": 4,
    }

    if dataset_family == "mimic_iv":
        demographics = {
            "gender": _get_index(visit, 6),
            "age": _get_index(visit, 7),
        }
        field_map.update({"gender": 6, "age": 7})
        notes_summary = _summary_from_values(
            primary_summary=_get_index(visit, 8),
            summary_radiology=_get_index(visit, 9),
        )
        if len(visit) > 8:
            field_map["summary_note"] = 8
        if len(visit) > 9:
            field_map["summary_radiology"] = 9
    else:
        demographics = {
            "gender": _get_index(visit, 5),
            "age": _get_index(visit, 6),
        }
        field_map.update({"gender": 5, "age": 6})
        notes_summary = _summary_from_values(primary_summary=_get_index(visit, 7))
        if len(visit) > 7:
            field_map["summary_note"] = 7

    return ParsedVisit(
        diagnoses=diagnoses,
        procedures=procedures,
        medications=medications,
        demographics={key: value for key, value in demographics.items() if value is not None},
        labs=[],
        notes_summary=notes_summary,
        target_notes_summary=target_notes_summary,
        admission_medication_text=_extract_admission_medication_text(
            _get_index(visit, 3, default="")
        ),
        raw_source_refs=field_map,
    )


def _parse_mapping_visit(visit: Mapping[str, Any], *, visit_index: int) -> ParsedVisit:
    demographics = _as_dict(visit.get("demographics"))
    gender = visit.get("gender")
    age = visit.get("age")
    if gender is not None:
        demographics.setdefault("gender", gender)
    if age is not None:
        demographics.setdefault("age", age)

    notes_summary = _summary_from_values(
        primary_summary=visit.get("summary")
        or visit.get("summary_note")
        or visit.get("notes_summary"),
        summary_radiology=visit.get("summary_radiology"),
    )
    target_notes_summary = _extract_target_note_context(
        visit.get("original_note") or ""
    )
    diagnoses = _coded_descriptions(
        descriptions=visit.get("diagnosis_descriptions")
        or visit.get("diagnoses")
        or visit.get("diag")
        or [],
        codes=visit.get("diagnosis_codes") or [],
        entity_type="diagnosis",
    )
    procedures = _coded_descriptions(
        descriptions=visit.get("procedure_descriptions")
        or visit.get("procedures")
        or visit.get("proc")
        or [],
        codes=visit.get("procedure_codes") or [],
        entity_type="procedure",
    )

    return ParsedVisit(
        diagnoses=diagnoses or _description_entities(visit.get("diagnoses") or visit.get("diag") or []),
        procedures=procedures or _description_entities(visit.get("procedures") or visit.get("proc") or []),
        medications=_as_string_list(
            visit.get("drug_names")
            or visit.get("medications")
            or visit.get("drug")
            or []
        ),
        demographics=demographics,
        labs=_lab_events(visit.get("lab_events") or visit.get("labs") or []),
        notes_summary=notes_summary,
        target_notes_summary=target_notes_summary,
        admission_medication_text=_extract_admission_medication_text(
            visit.get("original_note") or ""
        ),
        raw_source_refs={
            "visit_index": visit_index,
            "format": "mapping",
            "keys": [key for key in visit.keys() if key != "radiology_note"],
        },
    )


_ADMISSION_MEDICATION_HEADING = re.compile(
    r"(?im)^[ \t]*(?:medications on admission|admission medications|"
    r"home medications|medications prior to admission)[ \t]*:[ \t]*(?:\n|$)"
)
_ADMISSION_MEDICATION_STOP = re.compile(
    r"(?im)^[ \t]*(?:discharge medications|medications on discharge|"
    r"discharge disposition|discharge diagnosis|discharge status|"
    r"condition at discharge|brief hospital course|hospital course(?: from[^:]*)?|"
    r"allergies|history of present illness|past medical history|"
    r"physical exam(?:ination)?|exam(?:ination)? on admission|"
    r"social history|family history|major surgical or invasive procedure|"
    r"follow-?up instructions|followup instructions|discharge instructions)"
    r"[ \t]*:"
)
_ADMISSION_MEDICATION_TEXT_MAX_CHARS = 6000


def _extract_admission_medication_text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    heading = _ADMISSION_MEDICATION_HEADING.search(value)
    if heading is None:
        return ""
    discharge_heading = re.search(
        r"(?im)^[ \t]*(?:discharge medications|medications on discharge)"
        r"[ \t]*:",
        value,
    )
    if discharge_heading is not None and discharge_heading.start() < heading.start():
        return ""
    stop = _ADMISSION_MEDICATION_STOP.search(value, heading.end())
    if stop is None:
        return ""
    text = value[heading.end() : stop.start()].strip()
    return text[:_ADMISSION_MEDICATION_TEXT_MAX_CHARS].rstrip()


def _summary_from_values(
    *,
    primary_summary: Any = None,
    summary_radiology: Any = None,
) -> str | dict[str, Any] | None:
    primary = _json_friendly(primary_summary)
    radiology = _json_friendly(summary_radiology)

    if primary in (None, "", {}, []):
        if radiology in (None, "", {}, []):
            return None
        return {"summary_radiology": radiology}

    if radiology in (None, "", {}, []):
        return primary

    if isinstance(primary, dict):
        return {**primary, "summary_radiology": radiology}
    return {"summary_note": primary, "summary_radiology": radiology}


_TARGET_NOTE_SECTION_ALIASES = {
    "chief complaint": {
        "chief complaint",
        "reason for admission",
    },
    "history of present illness": {
        "history of present illness",
        "history of the present illness",
        "history of presenting illness",
        "history of the presenting illness",
    },
    "past medical history": {
        "past medical history",
        "previous medical history",
        "prior medical history",
    },
    "family history": {"family history"},
    "allergies": {"allergies", "allergy"},
}
TARGET_NOTE_SAFE_SECTIONS = frozenset(_TARGET_NOTE_SECTION_ALIASES)
_TARGET_NOTE_ALIAS_TO_SECTION = {
    alias: section
    for section, aliases in _TARGET_NOTE_SECTION_ALIASES.items()
    for alias in aliases
}
_NOTE_SECTION_HEADING = re.compile(
    r"(?m)^[ \t]*(?P<title>[A-Za-z][A-Za-z0-9 /&()#,_'.-]{1,80})"
    r"[ \t]*:[ \t]*"
)
_TARGET_NOTE_SECTION_MAX_CHARS = 8000


def _extract_target_note_context(value: Any) -> dict[str, Any] | None:
    """Extract target context from explicit note headings, never substring hits."""

    if not isinstance(value, str) or not value.strip():
        return None
    headings = list(_NOTE_SECTION_HEADING.finditer(value))
    result: dict[str, Any] = {}
    for index, heading in enumerate(headings):
        normalized_title = " ".join(heading.group("title").casefold().split())
        section = _TARGET_NOTE_ALIAS_TO_SECTION.get(normalized_title)
        if section is None or section in result:
            continue
        stop = headings[index + 1].start() if index + 1 < len(headings) else len(value)
        text = " ".join(value[heading.end() : stop].split()).strip()
        if text:
            result[section] = text[:_TARGET_NOTE_SECTION_MAX_CHARS].rstrip()
    return result or None


def _infer_dataset_family(visit: Sequence[Any], dataset_name: str) -> str:
    normalized_name = dataset_name.lower()
    if "iv" in normalized_name or len(visit) >= 9:
        return "mimic_iv"
    if len(visit) >= 8 and isinstance(_get_index(visit, 6), str) and isinstance(_get_index(visit, 7), int):
        return "mimic_iv"
    return "mimic_iii"


def _coerce_visits(raw_record: Any) -> list[Any]:
    if raw_record is None:
        return []
    if isinstance(raw_record, Mapping):
        visits = raw_record.get("visits") or raw_record.get("records") or raw_record.get("admissions")
        if _is_sequence(visits):
            return list(visits)
        return [raw_record]
    if _is_sequence(raw_record):
        return list(raw_record)
    return [raw_record]


def _target_visit_index(visits: list[Any], visit_index: int | None) -> int:
    if not visits:
        return 0
    if visit_index is None:
        return len(visits) - 1
    return max(0, min(visit_index, len(visits) - 1))


def _default_patient_id(record_index: int | str | None) -> str:
    if record_index is None:
        return "patient-unknown"
    return f"patient-{record_index}"


def _get_index(values: Sequence[Any], index: int, default: Any = None) -> Any:
    if index < len(values):
        return values[index]
    return default


def _as_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if _is_sequence(value):
        return [str(item) for item in value if item is not None]
    return [str(value)]


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return {str(key): _json_friendly(item) for key, item in value.items()}
    return {}


def _as_dict_list(value: Any) -> list[dict[str, Any]]:
    if not _is_sequence(value):
        return []
    return [_as_dict(item) for item in value if isinstance(item, Mapping)]


def _description_entities(values: Any) -> list[dict[str, Any]]:
    return [{"description": value} for value in _as_string_list(values)]


def _coded_descriptions(*, descriptions: Any, codes: Any, entity_type: str) -> list[dict[str, Any]]:
    description_values = _as_string_list(descriptions)
    code_values = list(codes) if _is_sequence(codes) else []
    details: list[dict[str, Any]] = []
    for index, description in enumerate(description_values):
        raw_code = code_values[index] if index < len(code_values) else None
        code, version = _code_and_version(raw_code)
        details.append(
            {
                "description": description,
                "code": code,
                "coding_system": _coding_system(version),
                "coding_version": version,
            }
        )
    return details


def _code_and_version(value: Any) -> tuple[str | None, int | None]:
    if _is_sequence(value) and value:
        code = str(value[0]) if value[0] is not None else None
        version = int(value[1]) if len(value) > 1 and value[1] is not None else None
        return code, version
    if value is None:
        return None, None
    return str(value), None


def _coding_system(version: int | None) -> str | None:
    if version == 9:
        return "ICD-9-CM"
    if version == 10:
        return "ICD-10-CM"
    return None


def _lab_events(value: Any) -> list[str]:
    if not _is_sequence(value):
        return []
    labs: list[str] = []
    for item in value:
        if isinstance(item, Mapping):
            labs.append(_lab_event_to_string(item))
        elif item is not None:
            labs.append(str(item))
    return labs


def _lab_event_to_string(value: Mapping[str, Any]) -> str:
    text = value.get("text")
    if isinstance(text, str):
        return text
    name = value.get("name") or value.get("label") or value.get("item")
    measured = value.get("value")
    unit = value.get("unit") or value.get("valueuom")
    abnormal = value.get("abnormal")
    if name is not None and measured is not None:
        unit_text = f" {unit}" if unit else ""
        abnormal_text = " (abnormal)" if abnormal is True else ""
        return f"{name}: {measured}{unit_text}{abnormal_text}"
    return str(_as_dict(value))


def _truncate_text(value: str, limit: int) -> str:
    return value if len(value) <= limit else value[:limit] + "..."


def _json_friendly(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_friendly(item) for key, item in value.items()}
    if _is_sequence(value):
        return [_json_friendly(item) for item in value]
    return value


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))
