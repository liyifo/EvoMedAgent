from __future__ import annotations

from pathlib import Path
from typing import Any

from clinical_agent.memory.store import MemoryStore


def module_heuristics_from_workspace(
    workspace: dict[str, Any],
    module: str,
    specialization: str | None = None,
) -> list[str]:
    """Read one module scope, lazily supporting checkpoints created before scope caching."""

    scope = module if specialization is None else f"{module}:{specialization}"
    cache = workspace.setdefault("general_heuristics_by_scope", {})
    cached = cache.get(scope)
    if isinstance(cached, list):
        return [str(item) for item in cached]

    memory_path_value = workspace.get("memory_path")
    if not memory_path_value:
        cache[scope] = []
        return []
    memory_path = Path(str(memory_path_value))
    if not memory_path.exists():
        cache[scope] = []
        return []

    values = MemoryStore.from_json(memory_path).retrieve_module_heuristics(
        module,
        specialization,
    )
    cache[scope] = values
    return values
