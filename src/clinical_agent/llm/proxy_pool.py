from __future__ import annotations

import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from threading import Lock, Thread
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import ProxyHandler, Request, build_opener

from clinical_agent.config.settings import Settings


_MANAGER_PATH = os.getenv("EVOMED_PROXY_MANAGER", "")
_CONTROLLER_URL = "http://127.0.0.1:9092"
_POOL_NAME = "LLM-Pool"
_HEALTH_URL = "http://www.gstatic.com/generate_204"
_NON_NODE_TYPES = {"Direct", "Reject", "Selector", "URLTest", "Fallback", "Pass"}


@dataclass(frozen=True)
class ProxyPoolStatus:
    enabled: bool = False
    available_nodes: int = 0
    excluded_nodes: int = 0
    total_nodes: int = 0
    active_node: str | None = None
    message: str | None = None


class ManagedProxyPool:
    """Health telemetry for the isolated 7892 load-balanced LLM proxy.

    Mihomo distributes connections across all subscription nodes and maintains
    routing health. This class only measures node reachability for the terminal
    dashboard; it never evicts nodes based on an individual LLM request.
    """

    def __init__(
        self,
        *,
        controller_url: str = _CONTROLLER_URL,
        pool_name: str = _POOL_NAME,
        health_url: str = _HEALTH_URL,
        health_timeout_ms: int = 5000,
        health_workers: int = 8,
        health_refresh_seconds: float = 90.0,
    ) -> None:
        self.controller_url = controller_url.rstrip("/")
        self.pool_name = pool_name
        self.health_url = health_url
        self.health_timeout_ms = max(1, health_timeout_ms)
        self.health_workers = max(1, health_workers)
        self.health_refresh_seconds = max(1.0, health_refresh_seconds)
        self._lock = Lock()
        self._nodes: list[str] = []
        self._healthy: set[str] = set()
        self._unhealthy: set[str] = set()
        self._active_node: str | None = None
        self._last_health_check = 0.0
        self._health_refreshing = False
        self._message: str | None = None

    def refresh(self, *, manager_path: str = _MANAGER_PATH) -> ProxyPoolStatus:
        if not manager_path:
            raise RuntimeError(
                "Managed proxy mode requires EVOMED_PROXY_MANAGER to point to an "
                "executable proxy-management command."
            )
        result = subprocess.run(
            [manager_path, "refresh"],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if result.returncode:
            detail = (result.stderr or result.stdout).strip().replace("\n", " ")
            raise RuntimeError(f"LLM proxy refresh failed: {detail or result.returncode}")
        self.reload_from_controller()
        self.refresh_health()
        return self.status()

    def reload_from_controller(self) -> None:
        payload = self._request("GET", "/proxies")
        proxies = payload.get("proxies")
        if not isinstance(proxies, dict):
            raise RuntimeError("LLM proxy controller returned no proxy list.")
        group = proxies.get(self.pool_name)
        if not isinstance(group, dict):
            raise RuntimeError(f"LLM proxy group is missing: {self.pool_name}")
        members = group.get("all")
        if not isinstance(members, list):
            raise RuntimeError("LLM proxy group returned no members.")
        nodes = [
            name
            for name in members
            if isinstance(name, str)
            and isinstance(proxies.get(name), dict)
            and str(proxies[name].get("type") or "") not in _NON_NODE_TYPES
        ]
        if not nodes:
            raise RuntimeError("LLM proxy subscription contains no usable nodes.")
        active = group.get("now")
        with self._lock:
            self._nodes = nodes
            self._healthy = set(nodes)
            self._unhealthy.clear()
            self._active_node = active if isinstance(active, str) else None
            self._last_health_check = 0.0
            self._message = "subscription refreshed; probing node health"

    def refresh_health(self) -> None:
        with self._lock:
            nodes = list(self._nodes)
            if self._health_refreshing or not nodes:
                return
            self._health_refreshing = True
        try:
            healthy = self._probe_nodes(nodes)
            with self._lock:
                self._healthy = healthy
                self._unhealthy = set(nodes) - healthy
                self._last_health_check = time.monotonic()
                self._message = "node health checked"
        finally:
            with self._lock:
                self._health_refreshing = False

    def refresh_health_if_due(self) -> None:
        with self._lock:
            due = (
                bool(self._nodes)
                and not self._health_refreshing
                and time.monotonic() - self._last_health_check >= self.health_refresh_seconds
            )
            if due:
                self._health_refreshing = True
        if not due:
            return

        def run() -> None:
            # refresh_health sees the flag set by the scheduler, so perform the
            # check inline while preserving the same state-transition contract.
            try:
                with self._lock:
                    nodes = list(self._nodes)
                healthy = self._probe_nodes(nodes)
                with self._lock:
                    self._healthy = healthy
                    self._unhealthy = set(nodes) - healthy
                    self._last_health_check = time.monotonic()
                    self._message = "node health checked"
            finally:
                with self._lock:
                    self._health_refreshing = False

        Thread(target=run, name="llm-proxy-health", daemon=True).start()

    def status(self) -> ProxyPoolStatus:
        with self._lock:
            total = len(self._nodes)
            healthy = len(self._healthy)
            return ProxyPoolStatus(
                enabled=bool(total),
                available_nodes=healthy,
                excluded_nodes=len(self._unhealthy),
                total_nodes=total,
                active_node=self._active_node,
                message=self._message,
            )

    def _probe_nodes(self, nodes: list[str]) -> set[str]:
        healthy: set[str] = set()
        with ThreadPoolExecutor(max_workers=min(self.health_workers, len(nodes))) as executor:
            futures = {executor.submit(self._probe_node, node): node for node in nodes}
            for future in as_completed(futures):
                node = futures[future]
                try:
                    if future.result():
                        healthy.add(node)
                except Exception:
                    pass
        return healthy

    def _probe_node(self, node_name: str) -> bool:
        query = urlencode({"url": self.health_url, "timeout": self.health_timeout_ms})
        try:
            payload = self._request(
                "GET", f"/proxies/{quote(node_name, safe='')}/delay?{query}"
            )
        except RuntimeError:
            return False
        delay = payload.get("delay")
        return isinstance(delay, int) and delay >= 0

    def _request(self, method: str, path: str) -> dict[str, Any]:
        request = Request(f"{self.controller_url}{path}", method=method)
        opener = build_opener(ProxyHandler({}))
        try:
            with opener.open(request, timeout=15) as response:
                raw = response.read()
        except (HTTPError, URLError) as exc:
            raise RuntimeError(f"controller request failed: {exc}") from exc
        if not raw:
            return {}
        decoded = json.loads(raw.decode("utf-8"))
        return decoded if isinstance(decoded, dict) else {}


_POOL: ManagedProxyPool | None = None


def uses_managed_llm_proxy(settings: Settings) -> bool:
    url = settings.openai_proxy_url
    if not url:
        return False
    parsed = urlparse(url)
    return parsed.hostname in {"127.0.0.1", "localhost"} and parsed.port == 7892


def prepare_managed_llm_proxy(settings: Settings) -> ProxyPoolStatus | None:
    global _POOL
    if not uses_managed_llm_proxy(settings):
        _POOL = None
        return None
    _POOL = ManagedProxyPool()
    return _POOL.refresh()


def get_managed_proxy_pool_status() -> ProxyPoolStatus | None:
    if _POOL is None:
        return None
    _POOL.refresh_health_if_due()
    return _POOL.status()
