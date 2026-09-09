from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field


_EVOLVER_ENV_PATH = Path(__file__).resolve().parents[3] / ".env.evolver"
load_dotenv(_EVOLVER_ENV_PATH, override=False)


class EvolverSettings(BaseModel):
    """Settings for offline evolution modules; not imported by the main pipeline."""

    bootstrap_max_records: int | None = Field(default=None, alias="EVOLVER_BOOTSTRAP_MAX_RECORDS")
    bootstrap_min_experiential_support: int = Field(default=3, alias="EVOLVER_BOOTSTRAP_MIN_EXPERIENTIAL_SUPPORT")
    bootstrap_min_experiential_confidence: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        alias="EVOLVER_BOOTSTRAP_MIN_EXPERIENTIAL_CONFIDENCE",
    )
    bootstrap_experiential_top_k: int = Field(
        default=3,
        ge=1,
        alias="EVOLVER_BOOTSTRAP_EXPERIENTIAL_TOP_K",
    )
    bootstrap_min_attribution_confidence: Literal["low", "medium", "high"] = Field(
        default="medium",
        alias="EVOLVER_BOOTSTRAP_MIN_ATTRIBUTION_CONFIDENCE",
    )
    bootstrap_output_memory_path: Path = Field(
        default=Path("outputs/evolver/bootstrap_memory.json"),
        alias="EVOLVER_BOOTSTRAP_OUTPUT_MEMORY_PATH",
    )
    bootstrap_validation_retries: int = Field(default=1, alias="EVOLVER_BOOTSTRAP_VALIDATION_RETRIES")
    bootstrap_enable_tool_use: bool = Field(
        default=True,
        alias="EVOLVER_BOOTSTRAP_ENABLE_TOOL_USE",
    )
    bootstrap_max_tool_rounds: int = Field(
        default=2,
        ge=1,
        alias="EVOLVER_BOOTSTRAP_MAX_TOOL_ROUNDS",
    )
    bootstrap_max_initial_tool_requests: int = Field(
        default=2,
        ge=1,
        alias="EVOLVER_BOOTSTRAP_MAX_INITIAL_TOOL_REQUESTS",
    )
    bootstrap_max_followup_tool_requests_per_round: int = Field(
        default=1,
        ge=1,
        alias="EVOLVER_BOOTSTRAP_MAX_FOLLOWUP_TOOL_REQUESTS_PER_ROUND",
    )
    bootstrap_resume: bool = Field(default=True, alias="EVOLVER_BOOTSTRAP_RESUME")
    bootstrap_max_workers: int = Field(default=1, alias="EVOLVER_BOOTSTRAP_MAX_WORKERS")
    bootstrap_case_output_dir: Path | None = Field(
        default=Path("outputs/evolver/bootstrap_case_outputs"),
        alias="EVOLVER_BOOTSTRAP_CASE_OUTPUT_DIR",
    )
    bootstrap_failed_cases_path: Path | None = Field(
        default=Path("outputs/evolver/bootstrap_failed_cases.jsonl"),
        alias="EVOLVER_BOOTSTRAP_FAILED_CASES_PATH",
    )
    batch_max_workers: int = Field(
        default=2,
        ge=1,
        alias="EVOLVER_BATCH_MAX_WORKERS",
    )
    batch_attribution_validation_retries: int = Field(
        default=1,
        ge=0,
        alias="EVOLVER_BATCH_ATTRIBUTION_VALIDATION_RETRIES",
    )
    batch_max_groups_per_prompt: int = Field(
        default=4,
        ge=1,
        alias="EVOLVER_BATCH_MAX_GROUPS_PER_PROMPT",
    )
    batch_max_prompt_chars: int = Field(
        default=20_000,
        ge=1_000,
        alias="EVOLVER_BATCH_MAX_PROMPT_CHARS",
    )
    batch_min_module_observation_cases: int = Field(
        default=2,
        ge=1,
        alias="EVOLVER_BATCH_MIN_MODULE_OBSERVATION_CASES",
    )
    batch_max_examples_per_group: int = Field(
        default=10,
        ge=1,
        alias="EVOLVER_BATCH_MAX_EXAMPLES_PER_GROUP",
    )
    batch_min_experiential_support: int = Field(
        default=2,
        ge=1,
        alias="EVOLVER_BATCH_MIN_EXPERIENTIAL_SUPPORT",
    )
    batch_min_experiential_confidence: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        alias="EVOLVER_BATCH_MIN_EXPERIENTIAL_CONFIDENCE",
    )
    batch_min_experiential_jaccard_gain: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        alias="EVOLVER_BATCH_MIN_EXPERIENTIAL_JACCARD_GAIN",
    )
    batch_min_experiential_f1_gain: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        alias="EVOLVER_BATCH_MIN_EXPERIENTIAL_F1_GAIN",
    )
    batch_min_cases_to_commit: int = Field(default=2, alias="EVOLVER_BATCH_MIN_CASES_TO_COMMIT")
    batch_global_failure_trigger: int = Field(
        default=32,
        ge=1,
        alias="EVOLVER_BATCH_GLOBAL_FAILURE_TRIGGER",
    )
    batch_anchor_failure_trigger: int = Field(
        default=8,
        ge=1,
        alias="EVOLVER_BATCH_ANCHOR_FAILURE_TRIGGER",
    )
    batch_changelog_path: Path = Field(
        default=Path("outputs/evolver/memory_changelog.jsonl"),
        alias="EVOLVER_BATCH_CHANGELOG_PATH",
    )
    training_changelog_path: Path = Field(
        default=Path("outputs/evolver/train_memory_changelog.jsonl"),
        alias="EVOLVER_TRAIN_CHANGELOG_PATH",
    )
    training_intermediate_dir: Path = Field(
        default=Path("outputs/evolver/train_intermediate"),
        alias="EVOLVER_TRAIN_INTERMEDIATE_DIR",
    )
    test_time_learning_enabled: bool = Field(default=False, alias="EVOLVER_TEST_TIME_LEARNING_ENABLED")
    test_time_changelog_path: Path = Field(
        default=Path("outputs/evolver/test_time_memory_changelog.jsonl"),
        alias="EVOLVER_TEST_TIME_CHANGELOG_PATH",
    )
    test_time_intermediate_dir: Path = Field(
        default=Path("outputs/evolver/test_time_intermediate"),
        alias="EVOLVER_TEST_TIME_INTERMEDIATE_DIR",
    )
    write_intermediate_cards: bool = Field(default=True, alias="EVOLVER_WRITE_INTERMEDIATE_CARDS")
    intermediate_dir: Path = Field(
        default=Path("outputs/evolver/intermediate"),
        alias="EVOLVER_INTERMEDIATE_DIR",
    )

    @classmethod
    def from_env(cls) -> "EvolverSettings":
        return cls(
            EVOLVER_BOOTSTRAP_MAX_RECORDS=_env_optional_int("EVOLVER_BOOTSTRAP_MAX_RECORDS"),
            EVOLVER_BOOTSTRAP_MIN_EXPERIENTIAL_SUPPORT=_env_int("EVOLVER_BOOTSTRAP_MIN_EXPERIENTIAL_SUPPORT", 3),
            EVOLVER_BOOTSTRAP_MIN_EXPERIENTIAL_CONFIDENCE=_env_float(
                "EVOLVER_BOOTSTRAP_MIN_EXPERIENTIAL_CONFIDENCE",
                0.5,
            ),
            EVOLVER_BOOTSTRAP_EXPERIENTIAL_TOP_K=_env_int(
                "EVOLVER_BOOTSTRAP_EXPERIENTIAL_TOP_K",
                3,
            ),
            EVOLVER_BOOTSTRAP_MIN_ATTRIBUTION_CONFIDENCE=_env_str(
                "EVOLVER_BOOTSTRAP_MIN_ATTRIBUTION_CONFIDENCE",
                "medium",
            ),
            EVOLVER_BOOTSTRAP_OUTPUT_MEMORY_PATH=_env_path(
                "EVOLVER_BOOTSTRAP_OUTPUT_MEMORY_PATH",
                "outputs/evolver/bootstrap_memory.json",
            ),
            EVOLVER_BOOTSTRAP_VALIDATION_RETRIES=_env_int("EVOLVER_BOOTSTRAP_VALIDATION_RETRIES", 1),
            EVOLVER_BOOTSTRAP_ENABLE_TOOL_USE=_env_bool(
                "EVOLVER_BOOTSTRAP_ENABLE_TOOL_USE",
                True,
            ),
            EVOLVER_BOOTSTRAP_MAX_TOOL_ROUNDS=_env_int(
                "EVOLVER_BOOTSTRAP_MAX_TOOL_ROUNDS",
                2,
            ),
            EVOLVER_BOOTSTRAP_MAX_INITIAL_TOOL_REQUESTS=_env_int(
                "EVOLVER_BOOTSTRAP_MAX_INITIAL_TOOL_REQUESTS",
                2,
            ),
            EVOLVER_BOOTSTRAP_MAX_FOLLOWUP_TOOL_REQUESTS_PER_ROUND=_env_int(
                "EVOLVER_BOOTSTRAP_MAX_FOLLOWUP_TOOL_REQUESTS_PER_ROUND",
                1,
            ),
            EVOLVER_BOOTSTRAP_RESUME=_env_bool("EVOLVER_BOOTSTRAP_RESUME", True),
            EVOLVER_BOOTSTRAP_MAX_WORKERS=_env_int("EVOLVER_BOOTSTRAP_MAX_WORKERS", 1),
            EVOLVER_BOOTSTRAP_CASE_OUTPUT_DIR=_env_optional_path(
                "EVOLVER_BOOTSTRAP_CASE_OUTPUT_DIR",
                "outputs/evolver/bootstrap_case_outputs",
            ),
            EVOLVER_BOOTSTRAP_FAILED_CASES_PATH=_env_optional_path(
                "EVOLVER_BOOTSTRAP_FAILED_CASES_PATH",
                "outputs/evolver/bootstrap_failed_cases.jsonl",
            ),
            EVOLVER_BATCH_MAX_WORKERS=_env_int("EVOLVER_BATCH_MAX_WORKERS", 2),
            EVOLVER_BATCH_ATTRIBUTION_VALIDATION_RETRIES=_env_int(
                "EVOLVER_BATCH_ATTRIBUTION_VALIDATION_RETRIES", 1
            ),
            EVOLVER_BATCH_MAX_GROUPS_PER_PROMPT=_env_int(
                "EVOLVER_BATCH_MAX_GROUPS_PER_PROMPT", 4
            ),
            EVOLVER_BATCH_MAX_PROMPT_CHARS=_env_int(
                "EVOLVER_BATCH_MAX_PROMPT_CHARS", 20_000
            ),
            EVOLVER_BATCH_MIN_MODULE_OBSERVATION_CASES=_env_int(
                "EVOLVER_BATCH_MIN_MODULE_OBSERVATION_CASES", 2
            ),
            EVOLVER_BATCH_MAX_EXAMPLES_PER_GROUP=_env_int(
                "EVOLVER_BATCH_MAX_EXAMPLES_PER_GROUP", 10
            ),
            EVOLVER_BATCH_MIN_EXPERIENTIAL_SUPPORT=_env_int(
                "EVOLVER_BATCH_MIN_EXPERIENTIAL_SUPPORT", 2
            ),
            EVOLVER_BATCH_MIN_EXPERIENTIAL_CONFIDENCE=_env_float(
                "EVOLVER_BATCH_MIN_EXPERIENTIAL_CONFIDENCE", 0.5
            ),
            EVOLVER_BATCH_MIN_EXPERIENTIAL_JACCARD_GAIN=_env_float(
                "EVOLVER_BATCH_MIN_EXPERIENTIAL_JACCARD_GAIN", 0.0
            ),
            EVOLVER_BATCH_MIN_EXPERIENTIAL_F1_GAIN=_env_float(
                "EVOLVER_BATCH_MIN_EXPERIENTIAL_F1_GAIN", 0.0
            ),
            EVOLVER_BATCH_MIN_CASES_TO_COMMIT=_env_int("EVOLVER_BATCH_MIN_CASES_TO_COMMIT", 2),
            EVOLVER_BATCH_GLOBAL_FAILURE_TRIGGER=_env_int(
                "EVOLVER_BATCH_GLOBAL_FAILURE_TRIGGER",
                32,
            ),
            EVOLVER_BATCH_ANCHOR_FAILURE_TRIGGER=_env_int(
                "EVOLVER_BATCH_ANCHOR_FAILURE_TRIGGER",
                8,
            ),
            EVOLVER_BATCH_CHANGELOG_PATH=_env_path(
                "EVOLVER_BATCH_CHANGELOG_PATH",
                "outputs/evolver/memory_changelog.jsonl",
            ),
            EVOLVER_TRAIN_CHANGELOG_PATH=_env_path(
                "EVOLVER_TRAIN_CHANGELOG_PATH",
                "outputs/evolver/train_memory_changelog.jsonl",
            ),
            EVOLVER_TRAIN_INTERMEDIATE_DIR=_env_path(
                "EVOLVER_TRAIN_INTERMEDIATE_DIR",
                "outputs/evolver/train_intermediate",
            ),
            EVOLVER_TEST_TIME_LEARNING_ENABLED=_env_bool("EVOLVER_TEST_TIME_LEARNING_ENABLED", False),
            EVOLVER_TEST_TIME_CHANGELOG_PATH=_env_path(
                "EVOLVER_TEST_TIME_CHANGELOG_PATH",
                "outputs/evolver/test_time_memory_changelog.jsonl",
            ),
            EVOLVER_TEST_TIME_INTERMEDIATE_DIR=_env_path(
                "EVOLVER_TEST_TIME_INTERMEDIATE_DIR",
                "outputs/evolver/test_time_intermediate",
            ),
            EVOLVER_WRITE_INTERMEDIATE_CARDS=_env_bool("EVOLVER_WRITE_INTERMEDIATE_CARDS", True),
            EVOLVER_INTERMEDIATE_DIR=_env_path(
                "EVOLVER_INTERMEDIATE_DIR",
                "outputs/evolver/intermediate",
            ),
        )


@lru_cache(maxsize=1)
def get_evolver_settings() -> EvolverSettings:
    return EvolverSettings.from_env()


def _env_value(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None
    # dotenv may preserve a comment when an intentionally blank value uses `=  # note`.
    return value.split("#", 1)[0].strip()


def _env_str(name: str, default: str) -> str:
    value = _env_value(name)
    return default if value is None or value == "" else value


def _env_int(name: str, default: int) -> int:
    value = _env_value(name)
    return default if value is None or value == "" else int(value)


def _env_float(name: str, default: float) -> float:
    value = _env_value(name)
    return default if value is None or value == "" else float(value)


def _env_optional_int(name: str) -> int | None:
    value = _env_value(name)
    if value is None or value == "":
        return None
    return int(value)


def _env_bool(name: str, default: bool) -> bool:
    value = _env_value(name)
    if value is None or value == "":
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _env_path(name: str, default: str) -> Path:
    return Path(_env_str(name, default))


def _env_optional_path(name: str, default: str | None) -> Path | None:
    value = _env_value(name)
    if value is None or value == "":
        return Path(default) if default is not None else None
    return Path(value)
