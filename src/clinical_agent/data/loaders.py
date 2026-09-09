from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any


def load_records(path: str | Path) -> Any:
    """Load a records file without assuming its internal schema."""

    resolved_path = resolve_records_path(path)
    if resolved_path.suffix == ".jsonl":
        return _load_jsonl_records(resolved_path)
    if resolved_path.suffix == ".json":
        return json.loads(resolved_path.read_text(encoding="utf-8"))
    with resolved_path.open("rb") as file:
        return pickle.load(file)


def resolve_records_path(path: str | Path) -> Path:
    """Resolve an input records path, including a local repo data fallback."""

    requested_path = Path(path).expanduser()
    candidates = [requested_path]

    workspace_root = Path(__file__).resolve().parents[3]
    if requested_path.is_absolute() and len(requested_path.parts) > 1:
        if requested_path.parts[1] == "data":
            suffix = requested_path.parts[2:]
            candidates.extend(_workspace_data_candidates(workspace_root, suffix))
            candidates.extend(_dataset_agent_input_candidates(workspace_root, suffix))
    else:
        candidates.append(Path.cwd() / requested_path)
        candidates.append(workspace_root / requested_path)
        parts = requested_path.parts
        if "data" in parts:
            data_index = parts.index("data")
            candidates.append(workspace_root / Path(*parts[data_index:]))

    for candidate in candidates:
        if candidate.exists():
            return candidate

    tried = "\n".join(f"- {candidate}" for candidate in candidates)
    raise FileNotFoundError(f"Could not find records file. Tried:\n{tried}")


def _workspace_data_candidates(workspace_root: Path, suffix: tuple[str, ...]) -> list[Path]:
    if not suffix:
        return []

    candidates = [workspace_root / "data" / Path(*suffix)]
    normalized_suffix = (suffix[0].lower(), *suffix[1:])
    if normalized_suffix != suffix:
        candidates.append(workspace_root / "data" / Path(*normalized_suffix))
    return candidates


def _dataset_agent_input_candidates(workspace_root: Path, suffix: tuple[str, ...]) -> list[Path]:
    if len(suffix) < 2 or suffix[0] != "agent_input":
        return []
    return [
        workspace_root / "data" / dataset_name / Path(*suffix)
        for dataset_name in ("mimic-iii", "mimic-iv")
    ]


def _load_jsonl_records(path: Path) -> list[Any]:
    records: list[Any] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    return records
