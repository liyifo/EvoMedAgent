from __future__ import annotations

from itertools import combinations

from pydantic import BaseModel, ConfigDict, Field

from clinical_agent.schemas.tools import ToolResult
from clinical_agent.tools.base import BaseTool


class DDIConflictCheckInput(BaseModel):
    """Input for the deterministic mock DDI checker."""

    model_config = ConfigDict(extra="forbid")

    drug_names: list[str] = Field(description="Medication names to check for pairwise interactions.")


class DDIConflictCheckerTool(BaseTool):
    """Mock checker for configured severe drug-drug interaction pairs."""

    name = "ddi_conflict_checker"
    description = "Mock checker for severe drug-drug interaction pairs."
    input_schema = DDIConflictCheckInput
    output_schema = ToolResult

    def __init__(self, severe_interaction_pairs: set[tuple[str, str]] | None = None) -> None:
        self.severe_interaction_pairs = {
            _normalize_pair(pair) for pair in (severe_interaction_pairs or set())
        }

    def _run(self, input_data: BaseModel) -> ToolResult:
        parsed_input = DDIConflictCheckInput.model_validate(input_data)
        checked_pairs = [_normalize_pair(pair) for pair in combinations(parsed_input.drug_names, 2)]
        severe_conflicts = [
            {"drug_a": pair[0], "drug_b": pair[1], "severity": "severe"}
            for pair in checked_pairs
            if pair in self.severe_interaction_pairs
        ]
        checked_pair_count = len(checked_pairs)
        conflict_pair_count = len(severe_conflicts)
        return ToolResult(
            tool_name=self.name,
            success=True,
            content={
                "drug_count": len({drug.strip().casefold() for drug in parsed_input.drug_names}),
                "checked_pair_count": checked_pair_count,
                "interaction_pair_count": conflict_pair_count,
                "ddi_rate": round(conflict_pair_count / checked_pair_count, 4) if checked_pair_count else 0.0,
                "interaction_pairs": severe_conflicts,
                "severe_conflicts": severe_conflicts,
                "has_severe_conflict": bool(severe_conflicts),
            },
            warnings=["Severe DDI conflict detected."] if severe_conflicts else [],
        )


def default_mock_tool_registry() -> "ToolRegistry":
    from clinical_agent.tools.registry import ToolRegistry

    registry = ToolRegistry()
    registry.register(DDIConflictCheckerTool())
    return registry


def _normalize_pair(pair: tuple[str, str]) -> tuple[str, str]:
    first, second = (item.strip().lower() for item in pair)
    return tuple(sorted((first, second)))
