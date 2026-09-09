from __future__ import annotations

import json
from pathlib import Path

from clinical_agent.schemas.evolve import (
    MemoryCommitRecord,
    MemoryUpdateProposal,
    ProposalStatus,
    ProposalValidationResult,
)


class MemoryCommitter:
    """Commit validated multi-case proposals to a memory changelog."""

    def __init__(self, *, min_cases_to_commit: int = 2) -> None:
        self.min_cases_to_commit = max(1, min_cases_to_commit)

    def commit(
        self,
        proposals: list[MemoryUpdateProposal],
        validation_results: list[ProposalValidationResult],
        *,
        changelog_path: str | Path | None = None,
        persist: bool = True,
    ) -> list[MemoryCommitRecord]:
        validations_by_id = {
            validation.proposal_id: validation for validation in validation_results
        }
        committed: list[MemoryCommitRecord] = []
        for proposal in proposals:
            validation = validations_by_id.get(proposal.proposal_id)
            if validation is None or not validation.passed:
                continue
            corpus_validated_experience = (
                proposal.target_layer.value == "experiential"
                and validation.validator_name == "full_dataset_rule_evaluator"
            )
            if (
                len(set(proposal.source_case_ids)) < self.min_cases_to_commit
                and not corpus_validated_experience
            ):
                continue
            proposal.status = ProposalStatus.COMMITTED
            committed.append(
                MemoryCommitRecord(
                    proposal_id=proposal.proposal_id,
                    target_layer=proposal.target_layer,
                    target_key=proposal.target_key,
                    action_type=proposal.action_type,
                    source_failure_ids=proposal.source_failure_ids,
                    source_case_ids=proposal.source_case_ids,
                    payload=proposal.proposed_payload,
                    mutation=proposal.mutation,
                )
            )

        if persist:
            if changelog_path is None:
                raise ValueError("changelog_path is required when persist=True")
            append_changelog(changelog_path, committed)
        return committed


def append_changelog(
    path: str | Path, records: list[MemoryCommitRecord]
) -> None:
    """Atomically append a complete commit set under a process-level lock."""

    import fcntl

    if not records:
        return
    changelog_path = Path(path)
    changelog_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = changelog_path.with_suffix(changelog_path.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            existing = (
                changelog_path.read_text(encoding="utf-8")
                if changelog_path.exists()
                else ""
            )
            if existing and not existing.endswith("\n"):
                existing += "\n"
            existing_ids = {
                str(json.loads(line).get("proposal_id"))
                for line in existing.splitlines()
                if line.strip()
            }
            pending = [
                record for record in records if record.proposal_id not in existing_ids
            ]
            if not pending:
                return
            appended = "".join(
                json.dumps(record.model_dump(mode="json"), ensure_ascii=True) + "\n"
                for record in pending
            )
            temporary = changelog_path.with_suffix(changelog_path.suffix + ".tmp")
            temporary.write_text(existing + appended, encoding="utf-8")
            temporary.replace(changelog_path)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
