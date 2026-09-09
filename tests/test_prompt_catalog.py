from __future__ import annotations

from pathlib import Path

import pytest

from clinical_agent.llm.prompt_catalog import load_prompt


def test_prompt_catalog_loads_from_configured_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt = tmp_path / "pipeline" / "role.md"
    prompt.parent.mkdir()
    prompt.write_text("  Public role contract.\n", encoding="utf-8")
    monkeypatch.setenv("EVOMED_PROMPT_ROOT", str(tmp_path))
    load_prompt.cache_clear()

    assert load_prompt("pipeline/role.md") == "Public role contract."
    load_prompt.cache_clear()


def test_prompt_catalog_rejects_path_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVOMED_PROMPT_ROOT", str(tmp_path))
    load_prompt.cache_clear()

    with pytest.raises(ValueError, match="escapes"):
        load_prompt("../private.txt")
    load_prompt.cache_clear()
