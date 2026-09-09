from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from clinical_agent.schemas.strict import JsonEncodedObjectOrText, JsonEncodedValue


class ProblemUnitRole(str, Enum):
    PRIMARY = "primary"
    COMORBIDITY_COUPLED = "comorbidity_coupled"
    CONSTRAINT = "constraint"
    BACKGROUND = "background"


class ProblemUnit(BaseModel):
    """A local clinical problem unit used for medication decision scheduling."""

    model_config = ConfigDict(extra="forbid")

    unit_id: str = Field(description="Unique identifier for this problem unit.")
    anchor_diagnosis: str = Field(
        description=(
            "Main diagnosis or procedure anchoring this problem unit. Use an exact "
            "diagnosis name, or procedure:<exact name> for a procedure anchor."
        )
    )
    related_diagnoses: list[str] = Field(
        default_factory=list,
        description="Diagnoses related to the anchor diagnosis for local decision making.",
    )
    related_procedures: list[str] = Field(
        default_factory=list,
        description="Procedures related to this problem unit.",
    )
    relevant_labs: list[JsonEncodedValue] = Field(
        default_factory=list,
        description="Lab evidence relevant to this problem unit.",
    )
    relevant_notes: JsonEncodedObjectOrText | None = Field(
        default=None,
        description="Note evidence relevant to this problem unit.",
    )
    historical_context: JsonEncodedObjectOrText | None = Field(
        default=None,
        description="Historical context needed for this problem unit.",
    )

    role: ProblemUnitRole = Field(description="Functional role assigned during planning.")


class PlanOutput(BaseModel):
    """Planner output containing decomposed problem units and role assignment."""

    model_config = ConfigDict(extra="forbid")

    problem_units: list[ProblemUnit] = Field(
        default_factory=list,
        description="Problem units extracted from the current patient state.",
    )
    planning_rationale_summary: str = Field(
        default="",
        description="Concise summary of why the units and roles were assigned.",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Planning warnings, uncertainty notes, or contract caveats.",
    )


def parse_problem_unit_anchor(
    anchor: str,
    *,
    diagnosis_names: list[str] | None = None,
    procedure_names: list[str] | None = None,
) -> tuple[str, str]:
    """Return the canonical entity type and name encoded by a unit anchor."""

    if anchor.startswith("procedure:"):
        return "procedure", anchor.split(":", 1)[1]
    normalized = " ".join(anchor.strip().casefold().split())
    diagnoses = {
        " ".join(value.strip().casefold().split())
        for value in diagnosis_names or []
    }
    procedures = {
        " ".join(value.strip().casefold().split())
        for value in procedure_names or []
    }
    if normalized in procedures and normalized not in diagnoses:
        return "procedure", anchor
    return "diagnosis", anchor


def problem_unit_entity_names(
    unit: ProblemUnit,
    entity_type: str,
    *,
    diagnosis_names: list[str] | None = None,
    procedure_names: list[str] | None = None,
) -> list[str]:
    anchor_type, anchor_name = parse_problem_unit_anchor(
        unit.anchor_diagnosis,
        diagnosis_names=diagnosis_names,
        procedure_names=procedure_names,
    )
    if entity_type == "diagnosis":
        values = list(unit.related_diagnoses)
    elif entity_type == "procedure":
        values = list(unit.related_procedures)
    else:
        return []
    if anchor_type == entity_type:
        values.insert(0, anchor_name)
    return list(dict.fromkeys(value for value in values if value))
