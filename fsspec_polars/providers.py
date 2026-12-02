"""Protocol-specific Polars scans and lazy plugin discovery."""

from __future__ import annotations

import importlib.metadata
import re
import threading
from functools import partial
from typing import Any, Protocol

import polars as pl

from .db import scan_db_relation
from .kafka import scan_kafka

SCAN_PROVIDER_ENTRY_POINT_GROUP = "fsspec_polars.scan_providers"


class ScanProvider(Protocol):
    def __call__(self, path: str, *, filesystem: Any) -> pl.LazyFrame | None:
        """Build a scan, or return None to use the generic scan for this path."""
        ...


def _protocol(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9+_.-]*", value):
        raise ValueError(f"invalid scan protocol: {value!r}")
    return value


class ScanProviderRegistry:
    """Exact protocol registrations. A new registry contains no built-in providers."""

    def __init__(self, *, discover_entry_points: bool = True):
        self._providers: dict[str, ScanProvider] = {}
        self._discover_entry_points = discover_entry_points
        self._entries: dict[str, list[importlib.metadata.EntryPoint]] | None = None
        self._lock = threading.RLock()
        self._loading = threading.local()

    def register(self, protocol: str, provider: ScanProvider, *, replace: bool = False) -> None:
        protocol = _protocol(protocol)
        if not callable(provider):
            raise TypeError("scan provider must be callable")
        with self._lock:
            if protocol in self._providers and not replace:
                raise ValueError(f"scan provider already registered for {protocol}")
            self._providers[protocol] = provider

    def get(self, protocol: str) -> ScanProvider | None:
        """Resolve a provider, loading only the matching entry point. Unknown names return None."""
        protocol = _protocol(protocol)
        with self._lock:
            if protocol in self._providers:
                return self._providers[protocol]
            if not self._discover_entry_points:
                return None
            if self._entries is None:
                entries: dict[str, list[importlib.metadata.EntryPoint]] = {}
                for entry in importlib.metadata.entry_points(group=SCAN_PROVIDER_ENTRY_POINT_GROUP):
                    try:
                        name = _protocol(entry.name)
                    except ValueError:
                        continue
                    entries.setdefault(name, []).append(entry)
                self._entries = entries
            matches = self._entries.get(protocol, [])
            if len(matches) > 1:
                raise ValueError(f"duplicate scan provider entry points for {protocol}")
            if not matches:
                return None
        loading = getattr(self._loading, "protocols", set())
        if protocol in loading:
            raise RuntimeError(f"recursive scan provider lookup for {protocol}")
        self._loading.protocols = loading | {protocol}
        try:
            provider = matches[0].load()
            if not callable(provider):
                raise TypeError(f"scan provider for {protocol} must be callable")
        finally:
            self._loading.protocols = loading
        with self._lock:
            return self._providers.setdefault(protocol, provider)


def _scan_kafka(path: str, *, filesystem: Any) -> pl.LazyFrame | None:
    # Rendered files and explicit offset ranges use the generic file scan.
    if "?" not in path and "#" not in path and filesystem.info(path).get("kind") in {"topic", "partition"}:
        return scan_kafka(path, filesystem=filesystem)
    return None


DEFAULT_SCAN_PROVIDERS = ScanProviderRegistry()
for _name in ("sqlite", "postgres", "postgresql", "mysql", "duckdb", "python", "sqlalchemy", "odbc"):
    DEFAULT_SCAN_PROVIDERS.register(f"db+{_name}", partial(scan_db_relation, f"db+{_name}"))
DEFAULT_SCAN_PROVIDERS.register("kafka", _scan_kafka)
DEFAULT_SCAN_PROVIDERS.register("kafka+offset", _scan_kafka)


def register_scan_provider(protocol: str, provider: ScanProvider, *, replace: bool = False) -> None:
    """Register a provider in DEFAULT_SCAN_PROVIDERS."""
    DEFAULT_SCAN_PROVIDERS.register(protocol, provider, replace=replace)
