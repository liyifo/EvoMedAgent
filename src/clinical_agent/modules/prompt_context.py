from __future__ import annotations

from typing import Any

from clinical_agent.schemas.patient import PatientState


ENCOUNTER_MEDICATION_TARGET_POLICY = (
    "The prediction target is the set of medications used at any time during the "
    "target hospitalization, not only the discharge regimen or medications taken "
    "concurrently. Acute, peri-procedural, transitional, and maintenance medications "
    "may all belong in the set. A potential DDI justifies removing a medication only "
    "when the supplied context supports clinically meaningful overlapping exposure or "
    "shows that the medication is inappropriate throughout the hospitalization."
)

_NOTE_FIELD_MAX_CHARS = {
    "history of present illness": 2400,
}
_DEFAULT_NOTE_FIELD_MAX_CHARS = 700


def build_patient_prompt_context(
    patient_state: PatientState,
    *,
    include_current_clinical_facts: bool = False,
) -> dict[str, Any]:
    """Build the shared, label-free patient context used after planning."""

    context: dict[str, Any] = {
        "demographics": patient_state.demographics,
        "notes_summary": _compact_notes(patient_state.notes_summary),
        "visit_history": _compact_history(patient_state.medication_history),
    }
    if include_current_clinical_facts:
        context.update(
            {
                "diagnoses": patient_state.diagnosis_names[:12],
                "procedures": patient_state.procedure_names[:8],
                "labs": patient_state.labs[:30],
            }
        )
    return context


def _compact_notes(notes_summary: Any) -> Any:
    if not isinstance(notes_summary, dict):
        return _truncate_text(notes_summary, max_chars=2400)
    return {
        str(key): _truncate_text(
            value,
            max_chars=_NOTE_FIELD_MAX_CHARS.get(
                " ".join(str(key).casefold().replace("_", " ").split()),
                _DEFAULT_NOTE_FIELD_MAX_CHARS,
            ),
        )
        for key, value in notes_summary.items()
        if value not in (None, "")
    }


def _compact_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "visit_index": visit.get("visit_index"),
            "diagnoses": _entity_names(visit.get("diagnoses"), limit=12),
            "procedures": _entity_names(visit.get("procedures"), limit=8),
            "medications": _entity_names(visit.get("medications"), limit=20),
        }
        for visit in history[-3:]
    ]


def _entity_names(value: Any, *, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    names: list[str] = []
    for item in value[:limit]:
        data = item.model_dump(mode="json") if hasattr(item, "model_dump") else item
        if isinstance(data, dict):
            name = data.get("description") or data.get("name")
            if name is not None:
                names.append(str(name))
        else:
            names.append(str(data))
    return names


def _truncate_text(value: Any, *, max_chars: int) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."
