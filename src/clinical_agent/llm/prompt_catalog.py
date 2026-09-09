from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=None)
def load_prompt(relative_path: str) -> str:
    """Load one version-controlled role contract from the public prompt catalog."""

    configured_root = os.getenv("EVOMED_PROMPT_ROOT")
    root = (
        Path(configured_root).expanduser()
        if configured_root
        else Path(__file__).resolve().parents[1] / "prompts"
    )
    path = (root / relative_path).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"Prompt path escapes EVOMED_PROMPT_ROOT: {relative_path}") from exc
    if not path.is_file():
        raise FileNotFoundError(f"Prompt contract is missing: {path}")
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"Prompt contract is empty: {path}")
    return content
