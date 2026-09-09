from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any, Iterable

import dill
import numpy as np

from clinical_agent.config.settings import get_settings
from clinical_agent.schemas.patient import PatientState


PRIOR_PROVENANCE_CONTRACT_VERSION = 1
_REQUIRED_PROVENANCE_ARTIFACTS = (
    "logits",
    "metadata",
    "weights",
    "armr_records",
    "vocabulary",
    "pipeline_records",
)
_TRAINING_NEIGHBOR_RESOURCE_LOCK = Lock()


def medication_prior_provenance_path(logits_path: str | Path) -> Path:
    path = Path(logits_path)
    return path.with_suffix(path.suffix + ".provenance.json")


def validate_medication_prior_provenance(
    manifest_path: str | Path,
    *,
    dataset_name: str,
    pipeline_records_path: str | Path,
    total_record_count: int,
    expected_logits_path: str | Path,
) -> dict[str, Any]:
    """Fail closed when an indexed medication prior cannot be reproduced."""

    manifest_file = Path(manifest_path).resolve()
    payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    if payload.get("contract_version") != PRIOR_PROVENANCE_CONTRACT_VERSION:
        raise ValueError("unsupported medication-prior provenance contract")
    if _normalized_dataset_name(payload.get("dataset_name")) != _normalized_dataset_name(
        dataset_name
    ):
        raise ValueError("medication-prior dataset mismatch")
    if payload.get("split_policy") != "sequential_66_17_17":
        raise ValueError("medication prior must use sequential_66_17_17")
    if int(payload.get("patient_count", -1)) != total_record_count:
        raise ValueError("medication-prior patient count mismatch")
    if int(payload.get("training_index_start", -1)) != 0:
        raise ValueError("medication-prior training range must start at zero")
    expected_train_end = int(total_record_count * 0.66)
    if int(payload.get("training_index_end_exclusive", -1)) != expected_train_end:
        raise ValueError("medication-prior training boundary mismatch")
    if payload.get("current_visit_medications_masked") is not True:
        raise ValueError("medication prior must mask current-visit medications")

    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("medication-prior artifacts are missing")
    for artifact_name in _REQUIRED_PROVENANCE_ARTIFACTS:
        if artifact_name not in artifacts:
            raise ValueError(f"medication-prior artifact is missing: {artifact_name}")
    resolved = {
        name: _validate_provenance_artifact(manifest_file, name, artifacts[name])
        for name in _REQUIRED_PROVENANCE_ARTIFACTS
    }
    if resolved["logits"] != Path(expected_logits_path).resolve():
        raise ValueError("medication-prior logits path mismatch")
    if resolved["pipeline_records"] != Path(pipeline_records_path).resolve():
        raise ValueError("medication-prior pipeline records path mismatch")
    return payload


def _validate_provenance_artifact(
    manifest_path: Path,
    artifact_name: str,
    value: Any,
) -> Path:
    if not isinstance(value, dict) or not value.get("path") or not value.get("sha256"):
        raise ValueError(f"invalid medication-prior artifact: {artifact_name}")
    path = Path(str(value["path"])).expanduser()
    if not path.is_absolute():
        path = manifest_path.parent / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"medication-prior artifact does not exist: {artifact_name}")
    actual = _file_sha256(path)
    if actual != str(value["sha256"]):
        raise ValueError(f"{artifact_name} sha256 mismatch")
    return path


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_dataset_name(value: Any) -> str:
    return " ".join(str(value).casefold().replace("-", " ").split())


def patient_medication_prior(
    patient_state: PatientState,
    medication_names: Iterable[str],
) -> dict[str, dict[str, float | int]]:
    """Return leakage-free ARMR medication ranks for one indexed patient."""

    patient_resources = _patient_prior_resources(patient_state)
    if patient_resources is None:
        return {}
    patient_logits, name_to_index = patient_resources
    order = np.argsort(-patient_logits, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(order) + 1)
    result: dict[str, dict[str, float | int]] = {}
    for raw_name in medication_names:
        name = str(raw_name).strip()
        medication_index = name_to_index.get(name.casefold())
        if medication_index is None:
            continue
        logit = float(patient_logits[medication_index])
        result[name.casefold()] = {
            "rank": int(ranks[medication_index]),
            "probability": round(_sigmoid(logit), 4),
        }
    return result


def patient_expected_medication_count(
    patient_state: PatientState,
) -> float | None:
    """Return the ARMR probability sum over the full medication vocabulary."""

    patient_resources = _patient_prior_resources(patient_state)
    if patient_resources is None:
        return None
    patient_logits, _ = patient_resources
    return round(sum(_sigmoid(float(value)) for value in patient_logits), 2)


def patient_medication_prior_signature(
    patient_state: PatientState,
) -> str | None:
    """Hash the exact patient prior row and vocabulary mapping used at inference."""

    resources = _patient_prior_resources(patient_state)
    if resources is None:
        return None
    patient_logits, name_to_index = resources
    digest = hashlib.sha256()
    digest.update(np.asarray(patient_logits, dtype=np.float32).tobytes())
    for name, index in sorted(name_to_index.items(), key=lambda item: item[1]):
        digest.update(str(index).encode("ascii"))
        digest.update(b"\0")
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def patient_training_neighbor_votes(
    patient_state: PatientState,
    medication_names: Iterable[str],
    *,
    top_k: int = 10,
) -> dict[str, dict[str, int]]:
    """Return train-only medication votes from label-safe ARMR neighbors.

    Neighbor retrieval uses the same current-visit-masked ARMR logits as the
    cohort prior. Medication labels are read only from the training partition.
    """

    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    record_index = patient_state.raw_source_refs.get("record_index")
    if not isinstance(record_index, int) or record_index < 0:
        return {}
    dataset_slug = _dataset_slug(patient_state.dataset_name)
    if dataset_slug is None:
        return {}
    settings = get_settings()
    root = Path(settings.case_retriever_root).expanduser()
    configured_logits = settings.medication_prior_logits_path
    resources = _load_training_neighbor_resources(
        str(root),
        dataset_slug,
        str(Path(configured_logits).expanduser()) if configured_logits else None,
    )
    if resources is None:
        return {}
    probabilities, training_medications, training_end = resources
    if record_index >= probabilities.shape[0] or training_end < 1:
        return {}

    query = probabilities[record_index]
    training = probabilities[:training_end]
    intersection = training @ query
    union = training.sum(axis=1) + float(query.sum()) - intersection
    similarities = np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0,
    )
    if record_index < training_end:
        similarities[record_index] = -np.inf
    neighbor_count = min(top_k, training_end - int(record_index < training_end))
    if neighbor_count < 1:
        return {}
    neighbor_indices = np.argsort(-similarities, kind="stable")[:neighbor_count]
    votes = Counter(
        medication
        for index in neighbor_indices
        for medication in training_medications[int(index)]
    )
    return {
        name.casefold(): {
            "votes": int(votes.get(name.casefold(), 0)),
            "neighbor_count": neighbor_count,
        }
        for raw_name in medication_names
        if (name := str(raw_name).strip())
    }


def _patient_prior_resources(
    patient_state: PatientState,
) -> tuple[np.ndarray, dict[str, int]] | None:
    record_index = patient_state.raw_source_refs.get("record_index")
    if not isinstance(record_index, int) or record_index < 0:
        return None
    dataset_slug = _dataset_slug(patient_state.dataset_name)
    if dataset_slug is None:
        return None
    settings = get_settings()
    root = Path(settings.case_retriever_root).expanduser()
    configured_logits = settings.medication_prior_logits_path
    resources = _load_prior_resources(
        str(root),
        dataset_slug,
        str(Path(configured_logits).expanduser()) if configured_logits else None,
    )
    if resources is None:
        return None
    logits, name_to_index = resources
    if record_index >= logits.shape[0]:
        return None
    return logits[record_index], name_to_index


def _dataset_slug(dataset_name: str) -> str | None:
    normalized = " ".join(str(dataset_name).casefold().replace("-", " ").split())
    return {
        "mimic iii": "mimic-iii",
        "mimic iv": "mimic-iv",
    }.get(normalized)


@lru_cache(maxsize=4)
def _load_prior_resources(
    root_value: str,
    dataset_slug: str,
    configured_logits_path: str | None = None,
) -> tuple[np.ndarray, dict[str, int]] | None:
    root = Path(root_value)
    armr_root = root / "armr2"
    logits_path = Path(configured_logits_path) if configured_logits_path else (
        armr_root
        / "patient_representations"
        / f"{dataset_slug}_armr_patient_representations_output_logits.pkl"
    )
    if not medication_prior_provenance_path(logits_path).is_file():
        return None
    vocabulary_path = (
        armr_root / "data_agent_input" / dataset_slug / "voc_final.json"
    )
    if not logits_path.exists() or not vocabulary_path.exists():
        return None
    try:
        with logits_path.open("rb") as handle:
            logits = np.asarray(dill.load(handle), dtype=np.float32)
        vocabulary = json.loads(vocabulary_path.read_text(encoding="utf-8"))
        index_to_name = vocabulary["med_voc"]["idx2word"]
        if isinstance(index_to_name, dict):
            items = index_to_name.items()
        else:
            items = enumerate(index_to_name)
        name_to_index = {
            str(name).casefold(): int(index) for index, name in items
        }
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None
    if logits.ndim != 2 or logits.shape[1] != len(name_to_index):
        return None
    return logits, name_to_index


def _load_training_neighbor_resources(
    root_value: str,
    dataset_slug: str,
    configured_logits_path: str | None = None,
) -> tuple[np.ndarray, list[set[str]], int] | None:
    with _TRAINING_NEIGHBOR_RESOURCE_LOCK:
        return _load_training_neighbor_resources_cached(
            root_value,
            dataset_slug,
            configured_logits_path,
        )


@lru_cache(maxsize=4)
def _load_training_neighbor_resources_cached(
    root_value: str,
    dataset_slug: str,
    configured_logits_path: str | None = None,
) -> tuple[np.ndarray, list[set[str]], int] | None:
    root = Path(root_value)
    logits_path = Path(configured_logits_path) if configured_logits_path else (
        root
        / "armr2"
        / "patient_representations"
        / f"{dataset_slug}_armr_patient_representations_output_logits.pkl"
    )
    manifest_path = medication_prior_provenance_path(logits_path)
    resources = _load_prior_resources(
        root_value,
        dataset_slug,
        configured_logits_path,
    )
    if resources is None or not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("current_visit_medications_masked") is not True:
            return None
        training_end = int(manifest["training_index_end_exclusive"])
        artifact = manifest["artifacts"]["pipeline_records"]
        records_path = Path(str(artifact["path"])).expanduser()
        if not records_path.is_absolute():
            records_path = (manifest_path.parent / records_path).resolve()
        training_medications: list[set[str]] = []
        with records_path.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if index >= training_end:
                    break
                patient = json.loads(line)
                visits = patient if isinstance(patient, list) else [patient]
                target = visits[-1] if visits else {}
                names = target.get("drug_names", []) if isinstance(target, dict) else []
                training_medications.append(
                    {
                        str(name).strip().casefold()
                        for name in names
                        if str(name).strip()
                    }
                )
        logits, _ = resources
        if len(training_medications) != training_end or training_end > logits.shape[0]:
            return None
        clipped = np.clip(logits, -40.0, 40.0)
        probabilities = 1.0 / (1.0 + np.exp(-clipped))
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None
    return probabilities.astype(np.float32, copy=False), training_medications, training_end


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)
