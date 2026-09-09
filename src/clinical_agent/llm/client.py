from __future__ import annotations

import json
import logging
import time
from threading import Event, Lock, Semaphore, local
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from clinical_agent.config.settings import Settings, get_settings
from clinical_agent.llm.structured import (
    chat_json_schema_response_format,
    parse_structured_response,
)


LOGGER = logging.getLogger(__name__)

StructuredMockFactory = Callable[[str, str, type[BaseModel]], BaseModel]
TextMockFactory = Callable[[str, str], str]


class _RequestStartPacer:
    """Space request starts and share gateway cooldowns across one process."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._next_start_at = 0.0
        self._blocked_until = 0.0

    def wait(self, interval_seconds: float, *, cancelled: Event) -> None:
        interval_seconds = max(0.0, interval_seconds)
        while True:
            if cancelled.is_set():
                raise LLMRequestCancelled("LLM request cancelled before it started.")
            with self._lock:
                now = time.monotonic()
                scheduled_start = max(
                    now,
                    self._next_start_at,
                    self._blocked_until,
                )
                delay = scheduled_start - now
                if delay <= 0:
                    self._next_start_at = now + interval_seconds
                    return
            # Recheck shared cooldowns while waiting. A gateway failure in another
            # thread may move blocked_until after this request first queued.
            if cancelled.wait(min(delay, 0.25)):
                raise LLMRequestCancelled("LLM request cancelled before it started.")

    def defer(self, seconds: float) -> None:
        if seconds <= 0:
            return
        with self._lock:
            blocked_until = time.monotonic() + seconds
            self._blocked_until = max(self._blocked_until, blocked_until)
            self._next_start_at = max(self._next_start_at, self._blocked_until)


_REQUEST_START_PACER = _RequestStartPacer()
_REQUEST_CANCELLATION = Event()
_REQUEST_LIMITERS_LOCK = Lock()
_REQUEST_LIMITERS: dict[int, Semaphore] = {}


class _RequestStats:
    """Thread-safe transport request counts for one Python process."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._total = 0
        self._failed = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._total_tokens = 0
        self._usage_recorded_requests = 0
        self._usage_missing_requests = 0

    def record_started(self) -> None:
        with self._lock:
            self._total += 1

    def record_failed(self) -> None:
        with self._lock:
            self._failed += 1

    def snapshot(self) -> tuple[int, int]:
        with self._lock:
            return self._total, self._failed

    def record_usage(self, usage: dict[str, Any]) -> None:
        with self._lock:
            if usage.get("usage_available"):
                self._usage_recorded_requests += 1
                self._prompt_tokens += int(usage.get("prompt_tokens", 0))
                self._completion_tokens += int(usage.get("completion_tokens", 0))
                self._total_tokens += int(usage.get("total_tokens", 0))
            else:
                self._usage_missing_requests += 1

    def snapshot_usage(self) -> dict[str, int]:
        with self._lock:
            return {
                "usage_recorded_requests": self._usage_recorded_requests,
                "usage_missing_requests": self._usage_missing_requests,
                "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens,
                "total_tokens": self._total_tokens,
            }


_REQUEST_STATS = _RequestStats()


def get_llm_request_stats() -> tuple[int, int]:
    """Return (actual HTTP requests started, requests that raised an exception)."""
    return _REQUEST_STATS.snapshot()


def get_llm_token_usage_stats() -> dict[str, int]:
    """Return process-level token usage reported by providers."""

    return _REQUEST_STATS.snapshot_usage()


def request_llm_cancellation() -> None:
    """Prevent new transport attempts in the current process."""
    _REQUEST_CANCELLATION.set()


def clear_llm_cancellation() -> None:
    """Allow transport attempts for a newly started pipeline run."""
    _REQUEST_CANCELLATION.clear()


class LLMClientError(RuntimeError):
    """Raised when the LLM client cannot complete a request."""


class LLMRequestCancelled(LLMClientError):
    """Raised when a pipeline interruption prevents a new LLM request."""


class LLMStructuredOutputError(LLMClientError):
    """Raised when structured output cannot be parsed into the target schema."""


class LLMClient:
    """Thin OpenAI SDK wrapper with a deterministic mock mode."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        use_mock: bool | None = None,
        text_mock_factory: TextMockFactory | None = None,
        structured_mock_factory: StructuredMockFactory | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.use_mock = self.settings.use_mock_llm if use_mock is None else use_mock
        self.text_mock_factory = text_mock_factory
        self.structured_mock_factory = structured_mock_factory
        self.logger = logger or LOGGER
        self._client: Any | None = None
        self._usage_local = local()

    def _begin_usage_window(self) -> None:
        self._usage_local.events = []

    def _record_response_usage(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        values = _normalize_token_usage(usage)
        self._usage_local.events.append(values)
        _REQUEST_STATS.record_usage(values)

    def get_last_token_usage(self) -> dict[str, Any]:
        """Return usage for the last logical call on this thread.

        A logical call may contain transport retries or structured-output retries.
        Missing provider usage is reported explicitly instead of estimated.
        """

        events = list(getattr(self._usage_local, "events", []))
        prompt_tokens = sum(item.get("prompt_tokens", 0) for item in events)
        completion_tokens = sum(item.get("completion_tokens", 0) for item in events)
        total_tokens = sum(item.get("total_tokens", 0) for item in events)
        recorded = sum(1 for item in events if item.get("usage_available"))
        return {
            "request_count": len(events),
            "usage_available": recorded == len(events) and bool(events),
            "usage_recorded_requests": recorded,
            "usage_missing_requests": len(events) - recorded,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        self._begin_usage_window()
        if self.use_mock:
            self.logger.debug("Returning mock LLM text response.")
            if self.text_mock_factory is not None:
                return self.text_mock_factory(system_prompt, user_prompt)
            return "MOCK_LLM_RESPONSE"

        return self._with_retry(
            lambda: self._generate_text_once(system_prompt, user_prompt),
            operation="generate_text",
        )

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[BaseModel],
    ) -> BaseModel:
        self._begin_usage_window()
        if self.use_mock:
            self.logger.debug("Returning mock structured LLM response for %s.", output_schema.__name__)
            if self.structured_mock_factory is not None:
                return self.structured_mock_factory(system_prompt, user_prompt, output_schema)
            try:
                return output_schema.model_validate({})
            except ValidationError as exc:
                raise LLMStructuredOutputError(
                    f"Mock structured response for {output_schema.__name__} requires a "
                    "structured_mock_factory because the schema has required fields."
                ) from exc

        validation_attempts = max(1, self.settings.structured_validation_retries + 1)
        last_error: Exception | None = None
        last_raw_text = ""
        effective_user_prompt = self._structured_user_prompt(user_prompt, output_schema)

        for attempt in range(1, validation_attempts + 1):
            raw_text = self._with_retry(
                lambda: self._generate_structured_text_once(
                    system_prompt,
                    effective_user_prompt,
                    output_schema,
                ),
                operation=f"generate_structured:{output_schema.__name__}",
            )
            last_raw_text = raw_text
            try:
                return parse_structured_response(raw_text, output_schema)
            except ValidationError as exc:
                last_error = exc
                self.logger.warning(
                    "LLM structured validation for %s failed on attempt %s/%s: %s",
                    output_schema.__name__,
                    attempt,
                    validation_attempts,
                    exc,
                )
                effective_user_prompt = self._retry_structured_user_prompt(
                    user_prompt=user_prompt,
                    output_schema=output_schema,
                    raw_text=raw_text,
                    validation_error=exc,
                )

        error_path = self._save_structured_error(
            output_schema=output_schema,
            raw_text=last_raw_text,
            error=last_error,
        )
        raise LLMStructuredOutputError(
            f"LLM response did not match {output_schema.__name__}; raw output saved to {error_path}."
        ) from last_error

    def _generate_text_once(self, system_prompt: str, user_prompt: str) -> str:
        kwargs = {
            "model": self.settings.openai_model,
            "messages": _messages(system_prompt, user_prompt),
        }
        kwargs.update(self._request_extras())
        if self.settings.openai_stream:
            return _collect_chat_stream(self._openai_client().chat.completions.create(**kwargs, stream=True))
        response = self._openai_client().chat.completions.create(**kwargs)
        self._record_response_usage(response)
        return _extract_text(response)

    def _generate_structured_text_once(
        self,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[BaseModel],
    ) -> str:
        kwargs = {
            "model": self.settings.openai_model,
            "messages": _messages(system_prompt, user_prompt),
        }
        if self._structured_output_mode() == "json_schema":
            kwargs["response_format"] = chat_json_schema_response_format(output_schema)
        elif self._structured_output_mode() == "json_object":
            kwargs["response_format"] = {"type": "json_object"}
        kwargs.update(self._request_extras())
        if self.settings.openai_stream:
            return _collect_chat_stream(self._openai_client().chat.completions.create(**kwargs, stream=True))
        response = self._openai_client().chat.completions.create(**kwargs)
        self._record_response_usage(response)
        return _extract_text(response)

    def _openai_client(self) -> Any:
        if self._client is None:
            import httpx
            from openai import OpenAI

            kwargs: dict[str, Any] = {
                "api_key": self.settings.openai_api_key,
                "timeout": self.settings.openai_timeout_seconds,
                "max_retries": 0,
                # This client is used only by the OpenAI SDK; clinical tools keep
                # their own environment-proxy behavior.
                "http_client": httpx.Client(
                    trust_env=False,
                    **(
                        {"proxy": self.settings.openai_proxy_url}
                        if self.settings.openai_proxy_url
                        else {}
                    ),
                ),
                "default_headers": {
                    "User-Agent": "Mozilla/5.0",
                }
            }
            if self.settings.openai_base_url:
                kwargs["base_url"] = self.settings.openai_base_url
            self._client = OpenAI(**kwargs)
        return self._client

    def _with_retry(self, call: Callable[[], str], *, operation: str) -> str:
        attempts = max(1, self.settings.openai_max_retries + 1)
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            limiter: Semaphore | None = None
            try:
                limiter = self._acquire_request_limiter()
                self._wait_for_request_slot()
                _REQUEST_STATS.record_started()
                self.logger.info("LLM %s attempt %s/%s", operation, attempt, attempts)
                result = call()
                completion_cooldown = (
                    self.settings.openai_request_end_cooldown_seconds
                )
                if completion_cooldown > 0:
                    _REQUEST_START_PACER.defer(completion_cooldown)
                return result
            except LLMRequestCancelled:
                raise
            except Exception as exc:
                _REQUEST_STATS.record_failed()
                last_error = exc
                self.logger.warning(
                    "LLM %s attempt %s/%s failed:\n%s",
                    operation,
                    attempt,
                    attempts,
                    _format_http_error(exc),
                )
                gateway_delay = _gateway_retry_delay(exc, attempt=attempt)
                if gateway_delay > 0:
                    _REQUEST_START_PACER.defer(gateway_delay)
                if attempt < attempts:
                    retry_delay = (
                        0.0
                        if gateway_delay > 0
                        else min(2 ** (attempt - 1), 8)
                    )
                    if _REQUEST_CANCELLATION.wait(retry_delay):
                        raise LLMRequestCancelled(
                            "LLM retry cancelled after pipeline interruption."
                        ) from exc
            finally:
                if limiter is not None:
                    limiter.release()
        raise LLMClientError(f"LLM {operation} failed after {attempts} attempts.") from last_error

    def _acquire_request_limiter(self) -> Semaphore | None:
        capacity = self.settings.openai_max_concurrent_requests
        if capacity <= 0:
            return None
        with _REQUEST_LIMITERS_LOCK:
            limiter = _REQUEST_LIMITERS.setdefault(capacity, Semaphore(capacity))
        while not limiter.acquire(timeout=0.25):
            if _REQUEST_CANCELLATION.is_set():
                raise LLMRequestCancelled(
                    "LLM request cancelled while waiting for concurrency capacity."
                )
        return limiter

    def _wait_for_request_slot(self) -> None:
        if _REQUEST_CANCELLATION.is_set():
            raise LLMRequestCancelled("LLM request cancelled before it started.")
        _REQUEST_START_PACER.wait(
            self.settings.openai_request_start_interval_seconds,
            cancelled=_REQUEST_CANCELLATION,
        )

    def _structured_output_mode(self) -> str:
        configured = self.settings.openai_structured_output_mode.strip().lower()
        supported_modes = {"auto", "json_schema", "json_object", "prompt_json"}
        if configured not in supported_modes:
            raise LLMClientError(
                "OPENAI_STRUCTURED_OUTPUT_MODE must be one of auto, json_schema, "
                "json_object, or prompt_json."
            )
        if configured != "auto":
            return configured
        if _is_deepseek_model(self.settings.openai_model):
            return "prompt_json"
        return "json_schema"

    def _request_extras(self) -> dict[str, Any]:
        extras: dict[str, Any] = {}
        if self.settings.openai_reasoning_effort:
            extras["reasoning_effort"] = self.settings.openai_reasoning_effort
        if self.settings.openai_extra_body is not None:
            extras["extra_body"] = self.settings.openai_extra_body
        return extras

    def _structured_user_prompt(self, user_prompt: str, output_schema: type[BaseModel]) -> str:
        if self._structured_output_mode() == "json_schema":
            return (
                f"{user_prompt}\n\n"
                "Return only one valid JSON value matching the supplied response schema."
            )
        return (
            f"{user_prompt}\n\n"
            "Return only one valid JSON value. The JSON must match this schema exactly:\n"
            f"{json.dumps(output_schema.model_json_schema(), ensure_ascii=True)}"
        )

    def _retry_structured_user_prompt(
        self,
        *,
        user_prompt: str,
        output_schema: type[BaseModel],
        raw_text: str,
        validation_error: Exception,
    ) -> str:
        return (
            self._structured_user_prompt(user_prompt, output_schema)
            + "\n\nThe previous response failed Pydantic validation. "
            "Correct the shape and return only valid JSON.\n"
            f"Validation error:\n{validation_error}\n"
            f"Previous response:\n{raw_text[:4000]}"
        )

    def _save_structured_error(
        self,
        *,
        output_schema: type[BaseModel],
        raw_text: str,
        error: Exception | None,
    ) -> Path:
        error_dir = self.settings.llm_error_dir
        error_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        path = error_dir / f"{timestamp}_{output_schema.__name__}.json"
        payload = {
            "schema": output_schema.__name__,
            "model": self.settings.openai_model,
            "structured_output_mode": self._structured_output_mode(),
            "error_type": type(error).__name__ if error is not None else None,
            "error": str(error) if error is not None else None,
            "raw_output": raw_text,
        }
        path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
        return path


def _format_http_error(exc: BaseException) -> str:
    """Return a compact HTTP status/message summary for retry logs."""
    response = getattr(exc, "response", None)
    status_code = getattr(exc, "status_code", None)
    if response is not None:
        status_code = status_code or getattr(response, "status_code", None)
    if status_code is None:
        return f"no HTTP response: {exc}"

    message = ""
    if response is not None:
        try:
            payload = response.json()
        except Exception:
            payload = None
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                message = str(error.get("message") or error)
            else:
                message = str(payload.get("message") or payload)
        if not message:
            try:
                message = str(response.text)
            except Exception:
                message = ""
    return f"HTTP {status_code}: {message[:1000] or str(exc)}"


def _gateway_retry_delay(exc: BaseException, *, attempt: int) -> float:
    """Return a shared cooldown for transient gateway/rate-limit responses."""
    response = getattr(exc, "response", None)
    status_code = getattr(exc, "status_code", None)
    if response is not None:
        status_code = status_code or getattr(response, "status_code", None)
    transient_statuses = {
        403,
        408,
        429,
        500,
        502,
        503,
        504,
        520,
        521,
        522,
        524,
    }
    transient_transport_names = {
        "APIConnectionError",
        "APITimeoutError",
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
    }
    if (
        status_code not in transient_statuses
        and type(exc).__name__ not in transient_transport_names
    ):
        return 0.0
    return min(15.0 * (2 ** max(0, attempt - 1)), 120.0)


def _messages(system_prompt: str, user_prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _normalize_token_usage(usage: Any) -> dict[str, Any]:
    """Normalize Chat Completions and OpenAI-compatible usage field names."""

    def value(*names: str) -> int | None:
        for name in names:
            raw = getattr(usage, name, None)
            if raw is None and isinstance(usage, dict):
                raw = usage.get(name)
            if isinstance(raw, int) and raw >= 0:
                return raw
        return None

    prompt_tokens = value("prompt_tokens", "input_tokens")
    completion_tokens = value("completion_tokens", "output_tokens")
    total_tokens = value("total_tokens")
    if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
        total_tokens = prompt_tokens + completion_tokens
    return {
        "usage_available": any(
            item is not None for item in (prompt_tokens, completion_tokens, total_tokens)
        ),
        "prompt_tokens": prompt_tokens or 0,
        "completion_tokens": completion_tokens or 0,
        "total_tokens": total_tokens or 0,
    }


def _extract_text(response: Any) -> str:
    try:
        message = response.choices[0].message
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            if parts:
                return "".join(parts)
    except (AttributeError, IndexError, TypeError):
        pass

    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str):
        return output_text

    try:
        output = response.output[0]
        content = output.content[0]
        text = getattr(content, "text", None)
        if isinstance(text, str):
            return text
    except (AttributeError, IndexError, TypeError):
        pass

    raise LLMClientError("OpenAI response did not contain text output.")


def _collect_chat_stream(stream: Any) -> str:
    """Collect Chat Completions chunks while allowing the HTTP response to stream."""
    parts: list[str] = []
    for chunk in stream:
        try:
            delta = chunk.choices[0].delta
            content = getattr(delta, "content", None)
        except (AttributeError, IndexError, TypeError):
            continue
        if isinstance(content, str):
            parts.append(content)
    text = "".join(parts)
    if not text:
        raise LLMClientError("OpenAI streaming response did not contain text output.")
    return text


def _is_deepseek_model(model: str) -> bool:
    return model.lower().startswith("deepseek")
