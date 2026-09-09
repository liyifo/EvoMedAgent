from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from clinical_agent.schemas.evidence import EvidenceItem


class DrugLevelRationale(BaseModel):
    """Brief explanation for one final medication."""

    model_config = ConfigDict(extra="forbid")

    drug_name: str = Field(description="Medication from the final medication set.")
    rationale: str = Field(description="Brief medication-specific rationale grounded in the supplied context.")


class SummaryDraft(BaseModel):
    """Constrained LLM output for the final clinical summary."""

    model_config = ConfigDict(extra="forbid")

    final_medication_set: list[str] = Field(
        default_factory=list,
        description="Exact echo of the supplied patch-adjusted final medication set; do not change it.",
    )
    decision_rationale: str = Field(
        default="",
        description="Integrated final decision explanation grounded in the supplied context.",
    )
    drug_level_rationale: list[DrugLevelRationale] = Field(
        default_factory=list,
        description="One brief rationale for every final medication.",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Short unresolved uncertainties or clinically relevant cautions grounded in the supplied context.",
    )
    evidence: list[EvidenceItem] = Field(
        default_factory=list,
        description="Evidence copied from supplied patch-adjusted unit decisions to support the rationale.",
    )


class FinalRecommendation(BaseModel):
    """Final recommendation with an LLM-written rationale and evidence selection."""

    model_config = ConfigDict(extra="forbid")

    final_medication_set: list[str] = Field(
        default_factory=list,
        description="Patch-adjusted final medication set determined by the workflow.",
    )
    decision_rationale: str = Field(
        default="",
        description="Integrated final decision explanation grounded in the supplied context.",
    )
    drug_level_rationale: list[DrugLevelRationale] = Field(
        default_factory=list,
        description="One brief rationale for every final medication.",
    )
    evidence: list[EvidenceItem] = Field(
        default_factory=list,
        description="Evidence selected by the summarizer from patch-adjusted unit evidence.",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Unresolved uncertainties, audit cautions, or evidence gaps.",
    )
