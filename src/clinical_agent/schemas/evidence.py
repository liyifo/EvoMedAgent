from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class EvidenceItem(BaseModel):
    """A concise, decision-relevant statement and its source."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(
        description=(
            "Evidence source, for example patient_context, history, candidate_memory, "
            "experiential_memory, strategic_memory, similar_case_retriever, "
            "medical_entity_resolver, biomedical_knowledge_retriever, or ddi_conflict_checker."
        )
    )
    summary: str = Field(
        description="Short factual summary of what this source contributed to the decision."
    )
