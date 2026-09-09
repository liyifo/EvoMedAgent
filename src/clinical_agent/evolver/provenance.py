from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Mapping


PROVENANCE_CONTRACT_VERSION = 2
MEMORY_PROVENANCE_FILENAME = "memory_provenance.json"
FINAL_MEMORY_KINDS = {"final_training", "final_training_metrics"}
BOOTSTRAP_MEMORY_KINDS = {"bootstrap", "bootstrap_train"}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_provenance(
    artifacts: Mapping[str, str | Path],
    *,
    allow_missing: bool = False,
) -> dict[str, dict[str, str]]:
    """Fingerprint runtime input files that affect a pipeline result."""

    result: dict[str, dict[str, str]] = {}
    for name, raw_path in sorted(artifacts.items()):
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            if allow_missing:
                continue
            raise FileNotFoundError(f"provenance artifact does not exist: {path}")
        result[str(name)] = {
            "path": str(path),
            "sha256": sha256_file(path),
        }
    return result


def _source_files(repo_root: Path) -> list[Path]:
    roots = (repo_root / "src", repo_root / "scripts")
    files: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for directory, dirnames, names in os.walk(root):
            dirnames[:] = [name for name in dirnames if name not in {"__pycache__", ".pytest_cache"}]
            for name in names:
                path = Path(directory) / name
                if path.is_file():
                    files.append(path)
    return sorted(files)


def source_tree_provenance(repo_root: str | Path | None = None) -> dict[str, Any]:
    root = Path(repo_root or Path.cwd()).resolve()
    digest = hashlib.sha256()
    for path in _source_files(root):
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        head = None
        status = "unavailable"
    return {
        "provenance_contract_version": PROVENANCE_CONTRACT_VERSION,
        "git_head": head,
        "git_dirty": bool(status.strip()) if status != "unavailable" else None,
        "source_tree_sha256": digest.hexdigest(),
        "source_tree_scope": "src+scripts",
    }


def memory_provenance_path(memory_path: str | Path) -> Path:
    return Path(memory_path).parent / MEMORY_PROVENANCE_FILENAME


def write_memory_provenance(
    memory_path: str | Path,
    *,
    kind: str,
    dataset_name: str,
    split: str,
    source_memory_path: str | Path | None = None,
    source_memory_sha256: str | None = None,
    patient_context_policy_version: int | None = None,
    finalization_policy_version: int | None = None,
    case_count: int | None = None,
    input_provenance: Mapping[str, Mapping[str, str]] | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    if kind not in FINAL_MEMORY_KINDS | BOOTSTRAP_MEMORY_KINDS:
        raise ValueError(f"unsupported memory provenance kind: {kind}")
    path = Path(memory_path).resolve()
    payload: dict[str, Any] = {
        **source_tree_provenance(repo_root),
        "memory_path": str(path),
        "memory_sha256": sha256_file(path),
        "memory_kind": kind,
        "dataset_name": dataset_name,
        "split": split,
    }
    if source_memory_path is not None:
        payload["source_memory_path"] = str(Path(source_memory_path).resolve())
    if source_memory_sha256 is not None:
        payload["source_memory_sha256"] = source_memory_sha256
    if patient_context_policy_version is not None:
        payload["patient_context_policy_version"] = patient_context_policy_version
    if finalization_policy_version is not None:
        payload["finalization_policy_version"] = finalization_policy_version
    if case_count is not None:
        payload["case_count"] = case_count
    if input_provenance is not None:
        payload["input_provenance"] = dict(input_provenance)
    destination = memory_provenance_path(path)
    destination.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
    return payload


def validate_memory_provenance(
    memory_path: str | Path,
    *,
    dataset_name: str,
    allowed_kinds: set[str],
    split: str | None = None,
    repo_root: str | Path | None = None,
    require_current_source: bool = True,
) -> dict[str, Any]:
    path = Path(memory_path).resolve()
    if "stages" in path.parts or path.name == "memory.json":
        raise ValueError(
            "intermediate stage memory cannot be used as runtime memory; use a "
            "finalized memory artifact"
        )
    manifest_path = memory_provenance_path(path)
    if not manifest_path.is_file():
        raise ValueError(f"memory provenance manifest does not exist: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("memory_kind") not in allowed_kinds:
        raise ValueError(
            f"memory kind {payload.get('memory_kind')!r} is not allowed; "
            f"expected one of {sorted(allowed_kinds)}"
        )
    if payload.get("memory_path") != str(path):
        raise ValueError("memory provenance path does not match the requested file")
    if payload.get("memory_sha256") != sha256_file(path):
        raise ValueError("memory provenance SHA-256 does not match the memory file")
    if payload.get("dataset_name") != dataset_name:
        raise ValueError("memory provenance dataset does not match the run")
    if split is not None and payload.get("split") != split:
        raise ValueError("memory provenance split does not match the run")
    if require_current_source:
        current = source_tree_provenance(repo_root)
        if payload.get("source_tree_sha256") != current["source_tree_sha256"]:
            raise ValueError(
                "memory was produced by a different source tree; regenerate the "
                "memory or run with an explicitly versioned compatible artifact"
            )
    return payload


def validate_training_memory_manifest(
    memory_path: str | Path,
    *,
    dataset_name: str,
    total_record_count: int,
    bootstrap_case_output_dir: str | Path | None = None,
    records_path: str | Path | None = None,
    require_manifest: bool = False,
) -> dict[str, Any] | None:
    """Validate the train-only bootstrap artifact used by a split run."""

    memory = Path(memory_path)
    manifest_path = memory.parent / "build_manifest.json"
    if not manifest_path.exists():
        if require_manifest:
            raise ValueError(
                f"train-only memory manifest does not exist: {manifest_path}"
            )
        return None

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_end = int(total_record_count * 0.66)
    expected = {
        "dataset_name": dataset_name,
        "split": "train",
        "split_policy": "sequential_66_17_17",
        "record_count_total": total_record_count,
        "included_index_start": 0,
        "included_index_end_exclusive": train_end,
        "included_case_count": train_end,
    }
    mismatches = [
        f"{key}={payload.get(key)!r} expected {value!r}"
        for key, value in expected.items()
        if payload.get(key) != value
    ]
    expected_sha256 = _sha256(memory)
    if payload.get("memory_sha256") != expected_sha256:
        mismatches.append(
            "memory_sha256 does not match the current memory file"
        )
    if bootstrap_case_output_dir is not None:
        recorded_case_dir = payload.get("source_case_output_dir")
        if not recorded_case_dir:
            mismatches.append("source_case_output_dir is missing")
        elif Path(str(recorded_case_dir)).resolve() != Path(
            bootstrap_case_output_dir
        ).resolve():
            mismatches.append(
                "source_case_output_dir does not match the configured bootstrap "
                "case-output directory"
            )
    if records_path is not None:
        expected_input = artifact_provenance({"records": records_path})
        if payload.get("input_provenance") != expected_input:
            mismatches.append("input_provenance does not match the records file")
    if mismatches:
        raise ValueError(
            f"invalid train-only memory manifest {manifest_path}: "
            + "; ".join(mismatches)
        )
    return payload


def _sha256(path: Path) -> str:
    return sha256_file(path)
