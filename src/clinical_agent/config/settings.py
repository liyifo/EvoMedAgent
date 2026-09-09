from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator


load_dotenv()


_AGENT_ROOT = Path(__file__).resolve().parents[3]
_PROFILE_FIELDS = {
    "model",
    "base_url",
    "api_key",
    "api_key_env",
    "timeout_seconds",
    "max_retries",
    "stream",
    "structured_output_mode",
    "request_start_interval_seconds",
    "request_end_cooldown_seconds",
    "max_concurrent_requests",
    "proxy_url",
    "reasoning_effort",
    "extra_body",
}


class Settings(BaseModel):
    """Runtime settings for the staged clinical agent implementation."""

    data_root: Path = Field(default=Path("data"), alias="DATA_ROOT")
    dataset: str = Field(default="MIMIC-III", alias="DATASET")
    agent_input_path: str = Field(
        default="{dataset}/agent_input/records_final_final.jsonl",
        alias="AGENT_INPUT_PATH",
    )

    use_mock_llm: bool = Field(default=True, alias="USE_MOCK_LLM")
    use_mock_tools: bool = Field(default=True, alias="USE_MOCK_TOOLS")

    openai_api_profile: str | None = Field(default=None, alias="OPENAI_API_PROFILE")
    openai_api_profiles_path: Path = Field(
        default=Path("api_profiles.json"),
        alias="OPENAI_API_PROFILES_PATH",
    )
    openai_model: str = Field(default="gpt-5.1", alias="OPENAI_MODEL")
    openai_base_url: str | None = Field(default=None, alias="OPENAI_BASE_URL")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_timeout_seconds: float = Field(default=60.0, alias="OPENAI_TIMEOUT_SECONDS")
    openai_max_retries: int = Field(default=2, alias="OPENAI_MAX_RETRIES")
    openai_stream: bool = Field(default=False, alias="OPENAI_STREAM")
    openai_request_start_interval_seconds: float = Field(
        default=0.0,
        ge=0.0,
        alias="OPENAI_REQUEST_START_INTERVAL_SECONDS",
    )
    openai_max_concurrent_requests: int = Field(
        default=0,
        ge=0,
        alias="OPENAI_MAX_CONCURRENT_REQUESTS",
        description="Maximum in-flight LLM HTTP requests; 0 leaves concurrency unrestricted.",
    )
    openai_request_end_cooldown_seconds: float = Field(
        default=0.0,
        ge=0.0,
        alias="OPENAI_REQUEST_END_COOLDOWN_SECONDS",
        description="Minimum cooldown after one successful LLM HTTP response.",
    )
    openai_proxy_url: str | None = Field(default=None, alias="OPENAI_PROXY_URL")
    openai_structured_output_mode: str = Field(
        default="auto",
        alias="OPENAI_STRUCTURED_OUTPUT_MODE",
    )
    openai_reasoning_effort: str | None = Field(
        default=None,
        alias="OPENAI_REASONING_EFFORT",
    )
    openai_extra_body: dict[str, Any] | None = Field(
        default=None,
        alias="OPENAI_EXTRA_BODY",
    )
    structured_validation_retries: int = Field(default=2, alias="STRUCTURED_VALIDATION_RETRIES")
    llm_error_dir: Path = Field(default=Path("outputs/llm_errors"), alias="LLM_ERROR_DIR")

    max_patch_loops: int = Field(default=1, alias="MAX_PATCH_LOOPS")
    retrieval_top_k: int = Field(default=8, alias="RETRIEVAL_TOP_K")
    max_tool_rounds: int = Field(default=3, alias="MAX_TOOL_ROUNDS")
    max_initial_tool_requests: int = Field(default=3, alias="MAX_INITIAL_TOOL_REQUESTS")
    max_followup_tool_requests_per_round: int = Field(
        default=1,
        alias="MAX_FOLLOWUP_TOOL_REQUESTS_PER_ROUND",
    )
    memory_max_experiential_rules_per_entity: int = Field(
        default=16,
        ge=1,
        alias="MEMORY_MAX_EXPERIENTIAL_RULES_PER_ENTITY",
    )
    memory_max_experiential_rules_per_unit: int = Field(
        default=64,
        ge=1,
        alias="MEMORY_MAX_EXPERIENTIAL_RULES_PER_UNIT",
    )
    subplan_max_experiential_rules_per_entity: int = Field(
        default=6,
        ge=1,
        alias="SUBPLAN_MAX_EXPERIENTIAL_RULES_PER_ENTITY",
    )
    subplan_max_experiential_rules_per_unit: int = Field(
        default=24,
        ge=1,
        alias="SUBPLAN_MAX_EXPERIENTIAL_RULES_PER_UNIT",
    )
    memory_max_negative_rules_per_unit: int = Field(
        default=4,
        ge=0,
        alias="MEMORY_MAX_NEGATIVE_RULES_PER_UNIT",
    )
    memory_max_strategic_templates_per_unit: int = Field(
        default=1,
        ge=0,
        alias="MEMORY_MAX_STRATEGIC_TEMPLATES_PER_UNIT",
    )
    memory_strong_candidate_prevalence: float = Field(
        default=0.40,
        ge=0.0,
        le=1.0,
        alias="MEMORY_STRONG_CANDIDATE_PREVALENCE",
    )
    memory_candidate_prevalence_smoothing: float = Field(
        default=2.0,
        ge=0.0,
        alias="MEMORY_CANDIDATE_PREVALENCE_SMOOTHING",
    )
    memory_moderate_candidate_prevalence: float = Field(
        default=0.30,
        ge=0.0,
        le=1.0,
        alias="MEMORY_MODERATE_CANDIDATE_PREVALENCE",
    )
    memory_min_positive_rule_confidence: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        alias="MEMORY_MIN_POSITIVE_RULE_CONFIDENCE",
    )
    memory_min_negative_rule_confidence: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        alias="MEMORY_MIN_NEGATIVE_RULE_CONFIDENCE",
    )
    enable_bootstrap_replay: bool = Field(
        default=False,
        alias="ENABLE_BOOTSTRAP_REPLAY",
        description="Enable the known-label bootstrap replay upper-bound experiment.",
    )
    auditor_max_tool_rounds: int = Field(default=3, alias="AUDITOR_MAX_TOOL_ROUNDS")
    auditor_max_initial_tool_requests: int = Field(
        default=2,
        alias="AUDITOR_MAX_INITIAL_TOOL_REQUESTS",
    )
    auditor_max_followup_tool_requests_per_round: int = Field(
        default=1,
        alias="AUDITOR_MAX_FOLLOWUP_TOOL_REQUESTS_PER_ROUND",
    )
    patch_max_tool_rounds: int = Field(default=3, alias="PATCH_MAX_TOOL_ROUNDS")
    patch_max_initial_tool_requests: int = Field(
        default=2,
        alias="PATCH_MAX_INITIAL_TOOL_REQUESTS",
    )
    patch_max_followup_tool_requests_per_round: int = Field(
        default=1,
        alias="PATCH_MAX_FOLLOWUP_TOOL_REQUESTS_PER_ROUND",
    )
    enable_parallel_subplans: bool = Field(default=True, alias="ENABLE_PARALLEL_SUBPLANS")
    max_parallel_subplans: int = Field(default=4, alias="MAX_PARALLEL_SUBPLANS")
    enable_agent_tool_llm: bool = Field(default=False, alias="ENABLE_AGENT_TOOL_LLM")
    enable_audit_medication_patches: bool = Field(
        default=False,
        alias="ENABLE_AUDIT_MEDICATION_PATCHES",
        description=(
            "Allow post-reconciliation audit critiques to mutate the predicted "
            "hospitalization medication set."
        ),
    )
    knowledge_root: Path = Field(default=Path("data/knowledge"), alias="KNOWLEDGE_ROOT")
    ddi_info_path: Path = Field(
        default=Path("data/knowledge/ddi_info-ddinter.csv"),
        alias="DDI_INFO_PATH",
    )
    drug_info_path: Path = Field(
        default=Path("data/knowledge/drugs_info-drugbank.csv"),
        alias="DRUG_INFO_PATH",
    )
    case_retriever_root: Path = Field(
        default=Path("data/knowledge/case_retriever"),
        alias="CASE_RETRIEVER_ROOT",
    )
    medication_prior_logits_path: Path | None = Field(
        default=None,
        alias="MEDICATION_PRIOR_LOGITS_PATH",
    )
    pubmed_api_key: str | None = Field(default=None, alias="PUBMED_API_KEY")
    pubmed_email: str | None = Field(default=None, alias="PUBMED_EMAIL")
    pubmed_doc_content_chars_max: int = Field(
        default=10000,
        alias="PUBMED_DOC_CONTENT_CHARS_MAX",
    )
    wikipedia_doc_content_chars_max: int = Field(
        default=1200,
        alias="WIKIPEDIA_DOC_CONTENT_CHARS_MAX",
    )
    enable_online_tool_cache: bool = Field(default=True, alias="ENABLE_ONLINE_TOOL_CACHE")
    online_tool_cache_path: Path = Field(
        default=Path("outputs/online_tool_cache.sqlite"),
        alias="ONLINE_TOOL_CACHE_PATH",
    )
    force_refresh_online_tool_cache: bool = Field(
        default=False,
        alias="FORCE_REFRESH_ONLINE_TOOL_CACHE",
    )
    wikipedia_max_concurrent_requests: int = Field(
        default=3,
        alias="WIKIPEDIA_MAX_CONCURRENT_REQUESTS",
    )
    pubmed_no_api_requests_per_second: float = Field(
        default=3.0,
        alias="PUBMED_NO_API_REQUESTS_PER_SECOND",
    )
    pubmed_api_requests_per_second: float = Field(
        default=10.0,
        alias="PUBMED_API_REQUESTS_PER_SECOND",
    )
    pubmed_daily_request_limit_without_api: int = Field(
        default=10000,
        alias="PUBMED_DAILY_REQUEST_LIMIT_WITHOUT_API",
    )
    medlineplus_requests_per_minute: int = Field(
        default=85,
        alias="MEDLINEPLUS_REQUESTS_PER_MINUTE",
    )

    @classmethod
    def from_env(cls) -> "Settings":
        profile_name = _env_optional_str("OPENAI_API_PROFILE")
        profiles_path = _api_profiles_path()
        profile = _load_api_profile(profile_name, profiles_path)
        return cls(
            DATA_ROOT=_env_path("DATA_ROOT", default="data"),
            DATASET=_env_str("DATASET", default="MIMIC-III"),
            AGENT_INPUT_PATH=_env_str(
                "AGENT_INPUT_PATH",
                default="{dataset}/agent_input/records_final_final.jsonl",
            ),
            USE_MOCK_LLM=_env_bool("USE_MOCK_LLM", default=True),
            USE_MOCK_TOOLS=_env_bool("USE_MOCK_TOOLS", default=True),
            OPENAI_API_PROFILE=profile_name,
            OPENAI_API_PROFILES_PATH=profiles_path,
            OPENAI_MODEL=_profile_value(profile, "model", _env_str("OPENAI_MODEL", default="gpt-5.1")),
            OPENAI_BASE_URL=_profile_value(profile, "base_url", _env_optional_str("OPENAI_BASE_URL")),
            OPENAI_API_KEY=_profile_api_key(profile, _env_optional_str("OPENAI_API_KEY")),
            OPENAI_TIMEOUT_SECONDS=_profile_value(
                profile, "timeout_seconds", _env_float("OPENAI_TIMEOUT_SECONDS", default=60.0)
            ),
            OPENAI_MAX_RETRIES=_profile_value(
                profile, "max_retries", _env_int("OPENAI_MAX_RETRIES", default=2)
            ),
            OPENAI_STREAM=_profile_value(profile, "stream", _env_bool("OPENAI_STREAM", default=False)),
            OPENAI_REQUEST_START_INTERVAL_SECONDS=_profile_value(
                profile,
                "request_start_interval_seconds",
                _env_float("OPENAI_REQUEST_START_INTERVAL_SECONDS", default=0.0),
            ),
            OPENAI_MAX_CONCURRENT_REQUESTS=_profile_value(
                profile,
                "max_concurrent_requests",
                _env_int("OPENAI_MAX_CONCURRENT_REQUESTS", default=0),
            ),
            OPENAI_REQUEST_END_COOLDOWN_SECONDS=_profile_value(
                profile,
                "request_end_cooldown_seconds",
                _env_float("OPENAI_REQUEST_END_COOLDOWN_SECONDS", default=0.0),
            ),
            OPENAI_PROXY_URL=_profile_value(
                profile,
                "proxy_url",
                _env_optional_str("OPENAI_PROXY_URL"),
            ),
            OPENAI_STRUCTURED_OUTPUT_MODE=_profile_value(
                profile,
                "structured_output_mode",
                _env_str("OPENAI_STRUCTURED_OUTPUT_MODE", default="auto"),
            ),
            OPENAI_REASONING_EFFORT=_profile_value(profile, "reasoning_effort", None),
            OPENAI_EXTRA_BODY=_profile_extra_body(profile),
            STRUCTURED_VALIDATION_RETRIES=_env_int("STRUCTURED_VALIDATION_RETRIES", default=2),
            LLM_ERROR_DIR=_env_path("LLM_ERROR_DIR", default="outputs/llm_errors"),
            MAX_PATCH_LOOPS=_env_int("MAX_PATCH_LOOPS", default=1),
            RETRIEVAL_TOP_K=_env_int("RETRIEVAL_TOP_K", default=8),
            MAX_TOOL_ROUNDS=_env_int("MAX_TOOL_ROUNDS", default=3),
            MAX_INITIAL_TOOL_REQUESTS=_env_int("MAX_INITIAL_TOOL_REQUESTS", default=3),
            MAX_FOLLOWUP_TOOL_REQUESTS_PER_ROUND=_env_int(
                "MAX_FOLLOWUP_TOOL_REQUESTS_PER_ROUND",
                default=1,
            ),
            MEMORY_MAX_EXPERIENTIAL_RULES_PER_ENTITY=_env_int(
                "MEMORY_MAX_EXPERIENTIAL_RULES_PER_ENTITY",
                default=6,
            ),
            MEMORY_MAX_EXPERIENTIAL_RULES_PER_UNIT=_env_int(
                "MEMORY_MAX_EXPERIENTIAL_RULES_PER_UNIT",
                default=24,
            ),
            SUBPLAN_MAX_EXPERIENTIAL_RULES_PER_ENTITY=_env_int(
                "SUBPLAN_MAX_EXPERIENTIAL_RULES_PER_ENTITY",
                default=6,
            ),
            SUBPLAN_MAX_EXPERIENTIAL_RULES_PER_UNIT=_env_int(
                "SUBPLAN_MAX_EXPERIENTIAL_RULES_PER_UNIT",
                default=24,
            ),
            MEMORY_MAX_NEGATIVE_RULES_PER_UNIT=_env_int(
                "MEMORY_MAX_NEGATIVE_RULES_PER_UNIT",
                default=4,
            ),
            MEMORY_MAX_STRATEGIC_TEMPLATES_PER_UNIT=_env_int(
                "MEMORY_MAX_STRATEGIC_TEMPLATES_PER_UNIT",
                default=1,
            ),
            MEMORY_STRONG_CANDIDATE_PREVALENCE=_env_float(
                "MEMORY_STRONG_CANDIDATE_PREVALENCE",
                default=0.40,
            ),
            MEMORY_CANDIDATE_PREVALENCE_SMOOTHING=_env_float(
                "MEMORY_CANDIDATE_PREVALENCE_SMOOTHING",
                default=2.0,
            ),
            MEMORY_MODERATE_CANDIDATE_PREVALENCE=_env_float(
                "MEMORY_MODERATE_CANDIDATE_PREVALENCE",
                default=0.30,
            ),
            MEMORY_MIN_POSITIVE_RULE_CONFIDENCE=_env_float(
                "MEMORY_MIN_POSITIVE_RULE_CONFIDENCE",
                default=0.50,
            ),
            MEMORY_MIN_NEGATIVE_RULE_CONFIDENCE=_env_float(
                "MEMORY_MIN_NEGATIVE_RULE_CONFIDENCE",
                default=0.60,
            ),
            ENABLE_BOOTSTRAP_REPLAY=_env_bool("ENABLE_BOOTSTRAP_REPLAY", default=False),
            AUDITOR_MAX_TOOL_ROUNDS=_env_int("AUDITOR_MAX_TOOL_ROUNDS", default=3),
            AUDITOR_MAX_INITIAL_TOOL_REQUESTS=_env_int(
                "AUDITOR_MAX_INITIAL_TOOL_REQUESTS",
                default=2,
            ),
            AUDITOR_MAX_FOLLOWUP_TOOL_REQUESTS_PER_ROUND=_env_int(
                "AUDITOR_MAX_FOLLOWUP_TOOL_REQUESTS_PER_ROUND",
                default=1,
            ),
            PATCH_MAX_TOOL_ROUNDS=_env_int("PATCH_MAX_TOOL_ROUNDS", default=3),
            PATCH_MAX_INITIAL_TOOL_REQUESTS=_env_int(
                "PATCH_MAX_INITIAL_TOOL_REQUESTS",
                default=2,
            ),
            PATCH_MAX_FOLLOWUP_TOOL_REQUESTS_PER_ROUND=_env_int(
                "PATCH_MAX_FOLLOWUP_TOOL_REQUESTS_PER_ROUND",
                default=1,
            ),
            ENABLE_PARALLEL_SUBPLANS=_env_bool("ENABLE_PARALLEL_SUBPLANS", default=True),
            MAX_PARALLEL_SUBPLANS=_env_int("MAX_PARALLEL_SUBPLANS", default=4),
            ENABLE_AGENT_TOOL_LLM=_env_bool("ENABLE_AGENT_TOOL_LLM", default=False),
            ENABLE_AUDIT_MEDICATION_PATCHES=_env_bool(
                "ENABLE_AUDIT_MEDICATION_PATCHES",
                default=False,
            ),
            KNOWLEDGE_ROOT=_env_path("KNOWLEDGE_ROOT", default="data/knowledge"),
            DDI_INFO_PATH=_env_path(
                "DDI_INFO_PATH",
                default="data/knowledge/ddi_info-ddinter.csv",
            ),
            DRUG_INFO_PATH=_env_path(
                "DRUG_INFO_PATH",
                default="data/knowledge/drugs_info-drugbank.csv",
            ),
            CASE_RETRIEVER_ROOT=_env_path(
                "CASE_RETRIEVER_ROOT",
                default="data/knowledge/case_retriever",
            ),
            MEDICATION_PRIOR_LOGITS_PATH=(
                Path(value)
                if (value := _env_optional_str("MEDICATION_PRIOR_LOGITS_PATH"))
                else None
            ),
            PUBMED_API_KEY=_env_optional_str("PUBMED_API_KEY"),
            PUBMED_EMAIL=_env_optional_str("PUBMED_EMAIL"),
            PUBMED_DOC_CONTENT_CHARS_MAX=_env_int(
                "PUBMED_DOC_CONTENT_CHARS_MAX",
                default=10000,
            ),
            WIKIPEDIA_DOC_CONTENT_CHARS_MAX=_env_int(
                "WIKIPEDIA_DOC_CONTENT_CHARS_MAX",
                default=1200,
            ),
            ENABLE_ONLINE_TOOL_CACHE=_env_bool("ENABLE_ONLINE_TOOL_CACHE", default=True),
            ONLINE_TOOL_CACHE_PATH=_env_path(
                "ONLINE_TOOL_CACHE_PATH",
                default="outputs/online_tool_cache.sqlite",
            ),
            FORCE_REFRESH_ONLINE_TOOL_CACHE=_env_bool(
                "FORCE_REFRESH_ONLINE_TOOL_CACHE",
                default=False,
            ),
            WIKIPEDIA_MAX_CONCURRENT_REQUESTS=_env_int(
                "WIKIPEDIA_MAX_CONCURRENT_REQUESTS",
                default=3,
            ),
            PUBMED_NO_API_REQUESTS_PER_SECOND=_env_float(
                "PUBMED_NO_API_REQUESTS_PER_SECOND",
                default=3.0,
            ),
            PUBMED_API_REQUESTS_PER_SECOND=_env_float(
                "PUBMED_API_REQUESTS_PER_SECOND",
                default=10.0,
            ),
            PUBMED_DAILY_REQUEST_LIMIT_WITHOUT_API=_env_int(
                "PUBMED_DAILY_REQUEST_LIMIT_WITHOUT_API",
                default=10000,
            ),
            MEDLINEPLUS_REQUESTS_PER_MINUTE=_env_int(
                "MEDLINEPLUS_REQUESTS_PER_MINUTE",
                default=85,
            ),
        )

    @field_validator("dataset")
    @classmethod
    def validate_dataset(cls, value: str) -> str:
        allowed = {"MIMIC-III", "MIMIC-IV", "eICU"}
        if value not in allowed:
            raise ValueError(f"DATASET must be one of {sorted(allowed)}")
        return value

    @property
    def resolved_agent_input_path(self) -> Path:
        dataset_path_name = self.dataset.casefold()
        if not Path(self.agent_input_path).is_absolute():
            return self.data_root / self.agent_input_path.format(dataset=dataset_path_name)
        return Path(self.agent_input_path.format(dataset=dataset_path_name))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()


def _api_profiles_path() -> Path:
    configured = _env_str("OPENAI_API_PROFILES_PATH", default="api_profiles.json")
    path = Path(configured)
    if path.is_absolute():
        return path
    cwd_path = Path.cwd() / path
    return cwd_path if cwd_path.exists() else _AGENT_ROOT / path


def _load_api_profile(name: str | None, path: Path) -> dict[str, Any] | None:
    if name is None:
        return None
    if not path.is_file():
        raise ValueError(
            f"OPENAI_API_PROFILE={name!r} was selected, but profile file does not exist: {path}"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"API profile file is not valid JSON: {path}") from exc

    profiles = payload.get("profiles") if isinstance(payload, dict) else None
    if not isinstance(profiles, dict):
        raise ValueError(f"API profile file must contain an object named 'profiles': {path}")
    profile = profiles.get(name)
    if not isinstance(profile, dict):
        available = ", ".join(sorted(str(key) for key in profiles)) or "(none)"
        raise ValueError(
            f"API profile {name!r} was not found in {path}; available profiles: {available}"
        )
    unknown = set(profile) - _PROFILE_FIELDS
    if unknown:
        raise ValueError(
            f"API profile {name!r} contains unsupported fields: {', '.join(sorted(unknown))}"
        )
    if "api_key" in profile and "api_key_env" in profile:
        raise ValueError(f"API profile {name!r} cannot set both api_key and api_key_env.")
    if "proxy_url" in profile and not isinstance(profile["proxy_url"], str):
        raise ValueError(f"API profile {name!r} field proxy_url must be a string.")
    if "reasoning_effort" in profile and not isinstance(profile["reasoning_effort"], str):
        raise ValueError(f"API profile {name!r} field reasoning_effort must be a string.")
    if "extra_body" in profile and not isinstance(profile["extra_body"], dict):
        raise ValueError(f"API profile {name!r} field extra_body must be an object.")
    return profile


def _profile_value(profile: dict[str, Any] | None, key: str, fallback: Any) -> Any:
    if profile is None or key not in profile or profile[key] is None:
        return fallback
    return profile[key]


def _profile_extra_body(profile: dict[str, Any] | None) -> dict[str, Any] | None:
    value = _profile_value(profile, "extra_body", None)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("extra_body must be an object.")
    return value


def _profile_api_key(profile: dict[str, Any] | None, fallback: str | None) -> str | None:
    if profile is None:
        return fallback
    if "api_key_env" in profile:
        env_name = profile["api_key_env"]
        if not isinstance(env_name, str) or not env_name.strip():
            raise ValueError("api_key_env must be a non-empty environment variable name.")
        key = _env_optional_str(env_name)
        if key is None:
            raise ValueError(f"API profile references empty environment variable: {env_name}")
        return key
    value = _profile_value(profile, "api_key", fallback)
    if value is not None and not isinstance(value, str):
        raise ValueError("api_key must be a string.")
    return value


def _env_raw(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None
    stripped = value.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if " #" in stripped:
        stripped = stripped.split(" #", 1)[0].rstrip()
    return stripped or None


def _env_str(name: str, *, default: str) -> str:
    value = _env_raw(name)
    return default if value is None else value


def _env_optional_str(name: str) -> str | None:
    return _env_raw(name)


def _env_bool(name: str, *, default: bool) -> bool:
    value = _env_raw(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, *, default: int) -> int:
    value = _env_raw(name)
    if value is None:
        return default
    return int(value)


def _env_float(name: str, *, default: float) -> float:
    value = _env_raw(name)
    if value is None:
        return default
    return float(value)


def _env_path(name: str, *, default: str) -> Path:
    value = _env_raw(name)
    if value is None:
        return Path(default)
    return Path(value)


settings = get_settings()


DATA_ROOT = settings.data_root
DATASET = settings.dataset
AGENT_INPUT_PATH = os.fspath(settings.resolved_agent_input_path)
USE_MOCK_LLM = settings.use_mock_llm
USE_MOCK_TOOLS = settings.use_mock_tools
OPENAI_MODEL = settings.openai_model
OPENAI_BASE_URL = settings.openai_base_url
OPENAI_TIMEOUT_SECONDS = settings.openai_timeout_seconds
OPENAI_MAX_RETRIES = settings.openai_max_retries
OPENAI_STRUCTURED_OUTPUT_MODE = settings.openai_structured_output_mode
OPENAI_REASONING_EFFORT = settings.openai_reasoning_effort
STRUCTURED_VALIDATION_RETRIES = settings.structured_validation_retries
MAX_TOOL_ROUNDS = settings.max_tool_rounds
MAX_INITIAL_TOOL_REQUESTS = settings.max_initial_tool_requests
MAX_FOLLOWUP_TOOL_REQUESTS_PER_ROUND = settings.max_followup_tool_requests_per_round
AUDITOR_MAX_TOOL_ROUNDS = settings.auditor_max_tool_rounds
AUDITOR_MAX_INITIAL_TOOL_REQUESTS = settings.auditor_max_initial_tool_requests
AUDITOR_MAX_FOLLOWUP_TOOL_REQUESTS_PER_ROUND = settings.auditor_max_followup_tool_requests_per_round
ENABLE_PARALLEL_SUBPLANS = settings.enable_parallel_subplans
MAX_PARALLEL_SUBPLANS = settings.max_parallel_subplans
PUBMED_API_KEY = settings.pubmed_api_key
PUBMED_EMAIL = settings.pubmed_email
PUBMED_DOC_CONTENT_CHARS_MAX = settings.pubmed_doc_content_chars_max
WIKIPEDIA_DOC_CONTENT_CHARS_MAX = settings.wikipedia_doc_content_chars_max
ENABLE_ONLINE_TOOL_CACHE = settings.enable_online_tool_cache
ONLINE_TOOL_CACHE_PATH = settings.online_tool_cache_path
WIKIPEDIA_MAX_CONCURRENT_REQUESTS = settings.wikipedia_max_concurrent_requests
PUBMED_DAILY_REQUEST_LIMIT_WITHOUT_API = settings.pubmed_daily_request_limit_without_api
MEDLINEPLUS_REQUESTS_PER_MINUTE = settings.medlineplus_requests_per_minute
