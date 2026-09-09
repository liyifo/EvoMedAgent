from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from clinical_agent.config.settings import Settings


FetchFn = Callable[[], str]

_cache_lock = threading.Lock()
_source_locks: dict[str, threading.Lock] = {}
_source_last_call: dict[str, float] = {}
_semaphores: dict[str, threading.Semaphore] = {}


def cached_online_text(
    *,
    source: str,
    key_data: dict[str, Any],
    settings: Settings,
    fetch: FetchFn,
) -> str:
    """Return cached online text, or fetch with source-specific throttling."""
    cache_key = _cache_key(key_data)
    if settings.enable_online_tool_cache and not settings.force_refresh_online_tool_cache:
        cached = _cache_get(settings.online_tool_cache_path, source, cache_key)
        if cached is not None:
            return cached

    with _source_semaphore(source, settings):
        _throttle(source, settings)
        if source == "pubmed" and not settings.pubmed_api_key:
            _enforce_daily_limit(source, settings)
        value = fetch()
        if settings.enable_online_tool_cache:
            _cache_set(settings.online_tool_cache_path, source, cache_key, key_data, value)
        else:
            _record_request(settings.online_tool_cache_path, source)
        return value


def _cache_key(key_data: dict[str, Any]) -> str:
    return json.dumps(key_data, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _cache_get(path: Path, source: str, cache_key: str) -> str | None:
    path = _ensure_cache(path)
    now = _now()
    with _cache_lock, sqlite3.connect(path) as connection:
        row = connection.execute(
            "SELECT response_text FROM online_cache WHERE source = ? AND cache_key = ?",
            (source, cache_key),
        ).fetchone()
        if row is None:
            return None
        connection.execute(
            "UPDATE online_cache SET accessed_at = ? WHERE source = ? AND cache_key = ?",
            (now, source, cache_key),
        )
        return str(row[0])


def _cache_set(
    path: Path,
    source: str,
    cache_key: str,
    key_data: dict[str, Any],
    response_text: str,
) -> None:
    path = _ensure_cache(path)
    now = _now()
    with _cache_lock, sqlite3.connect(path) as connection:
        existing = connection.execute(
            "SELECT created_at FROM online_cache WHERE source = ? AND cache_key = ?",
            (source, cache_key),
        ).fetchone()
        created_at = str(existing[0]) if existing else now
        connection.execute(
            """
            INSERT OR REPLACE INTO online_cache
            (source, cache_key, request_json, response_text, created_at, updated_at, accessed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source,
                cache_key,
                json.dumps(key_data, ensure_ascii=True, sort_keys=True),
                response_text,
                created_at,
                now,
                now,
            ),
        )
        connection.execute(
            "INSERT INTO online_request_log (source, requested_at) VALUES (?, ?)",
            (source, now),
        )


def _record_request(path: Path, source: str) -> None:
    path = _ensure_cache(path)
    with _cache_lock, sqlite3.connect(path) as connection:
        connection.execute(
            "INSERT INTO online_request_log (source, requested_at) VALUES (?, ?)",
            (source, _now()),
        )


def _ensure_cache(path: Path) -> Path:
    resolved = _resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    path = resolved
    with _cache_lock, sqlite3.connect(path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS online_cache (
                source TEXT NOT NULL,
                cache_key TEXT NOT NULL,
                request_json TEXT NOT NULL,
                response_text TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                accessed_at TEXT NOT NULL,
                PRIMARY KEY (source, cache_key)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS online_request_log (
                source TEXT NOT NULL,
                requested_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_online_request_log_source_time "
            "ON online_request_log(source, requested_at)"
        )
    return path


def _source_semaphore(source: str, settings: Settings) -> threading.Semaphore:
    if source != "wikipedia":
        return _NullSemaphore()
    max_concurrent = max(1, settings.wikipedia_max_concurrent_requests)
    key = f"{source}:{max_concurrent}"
    with _cache_lock:
        semaphore = _semaphores.get(key)
        if semaphore is None:
            semaphore = threading.Semaphore(max_concurrent)
            _semaphores[key] = semaphore
        return semaphore


def _throttle(source: str, settings: Settings) -> None:
    min_interval = _min_interval_seconds(source, settings)
    if min_interval <= 0:
        return
    lock = _source_lock(source)
    with lock:
        now = time.monotonic()
        last_call = _source_last_call.get(source)
        if last_call is not None:
            sleep_for = min_interval - (now - last_call)
            if sleep_for > 0:
                time.sleep(sleep_for)
        _source_last_call[source] = time.monotonic()


def _min_interval_seconds(source: str, settings: Settings) -> float:
    if source == "pubmed":
        rate = (
            settings.pubmed_api_requests_per_second
            if settings.pubmed_api_key
            else settings.pubmed_no_api_requests_per_second
        )
        return 1.0 / max(rate, 0.001)
    if source == "medlineplus":
        return 60.0 / max(settings.medlineplus_requests_per_minute, 1)
    return 0.0


def _enforce_daily_limit(source: str, settings: Settings) -> None:
    limit = settings.pubmed_daily_request_limit_without_api
    if limit <= 0:
        return
    path = _resolve_path(settings.online_tool_cache_path)
    _ensure_cache(path)
    today_prefix = datetime.now(UTC).date().isoformat()
    with _cache_lock, sqlite3.connect(path) as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM online_request_log WHERE source = ? AND requested_at >= ?",
            (source, f"{today_prefix}T00:00:00"),
        ).fetchone()[0]
        if int(count) >= limit:
            raise RuntimeError(
                f"{source} daily request limit reached for unauthenticated calls: {limit}"
            )


def _source_lock(source: str) -> threading.Lock:
    with _cache_lock:
        lock = _source_locks.get(source)
        if lock is None:
            lock = threading.Lock()
            _source_locks[source] = lock
        return lock


def _resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return Path.cwd() / path


def _now() -> str:
    return datetime.now(UTC).isoformat()


class _NullSemaphore(threading.Semaphore):
    def __init__(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        return None
