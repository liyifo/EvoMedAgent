from __future__ import annotations

from clinical_agent.schemas.memory import (
    ExperientialRule,
    RuleEvidenceTier,
)


def is_tentative_rule(rule: ExperientialRule) -> bool:
    return rule.evidence_tier == RuleEvidenceTier.TENTATIVE
