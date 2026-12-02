import importlib.metadata
import sqlite3
from contextlib import closing
from functools import partial
from types import SimpleNamespace
from urllib.parse import parse_qsl, urlsplit

import fsspec
import polars as pl
import pytest
from fsspec_data import DataViewFileSystem

from fsspec_polars import ScanProviderRegistry, paths as paths_mod, providers as providers_mod, register_scan_provider, scan_db_relation, scan_path
from fsspec_polars.tests.test_all import RecordingFileSystem
from fsspec_polars.tests.test_kafka import FakeKafkaFileSystem


def _provider(path, *, filesystem):
    return pl.DataFrame({"path": [path]}).lazy()


def _entries(monkeypatch, entries):
    def entry_points(*, group):
        assert group == "fsspec_polars.scan_providers"
        return entries

    monkeypatch.setattr(providers_mod.importlib.metadata, "entry_points", entry_points)


def test_registration_requires_explicit_replacement():
    registry = ScanProviderRegistry(discover_entry_points=False)
    registry.register("custom", _provider)
    retained = registry.get("custom")
    with pytest.raises(ValueError, match="already registered"):
        registry.register("custom", _provider)
    replacement = lambda path, *, filesystem: None
    registry.register("custom", replacement, replace=True)
    assert registry.get("custom") is replacement
    assert retained is _provider
    assert registry.get("absent") is None


@pytest.mark.parametrize("protocol", ["", "db://", "UPPER", "has space", None])
def test_invalid_protocol(protocol):
    registry = ScanProviderRegistry()
    with pytest.raises(ValueError, match="invalid scan protocol"):
        registry.register(protocol, _provider)
    with pytest.raises(ValueError, match="invalid scan protocol"):
        registry.get(protocol)


def test_provider_must_be_callable():
    with pytest.raises(TypeError, match="must be callable"):
        ScanProviderRegistry().register("custom", object())  # ty: ignore[invalid-argument-type]


def test_entry_points_load_only_on_matching_lookup(monkeypatch):
    loaded = []

    def load():
        loaded.append("custom")
        return _provider

    _entries(monkeypatch, [SimpleNamespace(name="custom", load=load), SimpleNamespace(name="unused"), SimpleNamespace(name="bad name")])
    registry = ScanProviderRegistry()
    assert not loaded
    assert registry.get("absent") is None
    assert not loaded
    assert registry.get("custom") is _provider
    assert registry.get("custom") is _provider
    assert loaded == ["custom"]


def test_explicit_registration_overrides_entry_points(monkeypatch):
    _entries(monkeypatch, [SimpleNamespace(name="custom"), SimpleNamespace(name="custom")])
    registry = ScanProviderRegistry()
    registry.register("custom", _provider)
    assert registry.get("custom") is _provider


def test_duplicate_entry_points_fail_only_for_the_requested_protocol(monkeypatch):
    _entries(monkeypatch, [SimpleNamespace(name="custom"), SimpleNamespace(name="custom")])
    registry = ScanProviderRegistry()
    assert registry.get("absent") is None
    with pytest.raises(ValueError, match="duplicate scan provider"):
        registry.get("custom")


def test_entry_point_errors_propagate_and_can_be_retried(monkeypatch):
    attempts = []

    def load():
        attempts.append(1)
        if len(attempts) == 1:
            raise ImportError("missing driver")
        return _provider

    _entries(monkeypatch, [SimpleNamespace(name="custom", load=load)])
    registry = ScanProviderRegistry()
    with pytest.raises(ImportError, match="missing driver"):
        registry.get("custom")
    assert registry.get("custom") is _provider


def test_entry_point_must_export_a_provider(monkeypatch):
    _entries(monkeypatch, [SimpleNamespace(name="custom", load=lambda: object())])
    with pytest.raises(TypeError, match="must be callable"):
        ScanProviderRegistry().get("custom")


def test_recursive_entry_point_fails_without_deadlock(monkeypatch):
    registry = ScanProviderRegistry()
    _entries(monkeypatch, [SimpleNamespace(name="custom", load=lambda: registry.get("custom"))])
    with pytest.raises(RuntimeError, match="recursive scan provider"):
        registry.get("custom")


def test_registration_during_plugin_load_takes_precedence(monkeypatch):
    registry = ScanProviderRegistry()

    def load():
        registry.register("custom", _provider)
        return lambda path, *, filesystem: None

    _entries(monkeypatch, [SimpleNamespace(name="custom", load=load)])
    assert registry.get("custom") is _provider


def test_default_registration_helper(monkeypatch):
    registry = ScanProviderRegistry(discover_entry_points=False)
    monkeypatch.setattr(providers_mod, "DEFAULT_SCAN_PROVIDERS", registry)
    register_scan_provider("custom", _provider)
    assert registry.get("custom") is _provider


def test_entry_point_scan_reuses_resolved_filesystem(monkeypatch):
    fs = SimpleNamespace(protocol="custom", session=object())
    options = {"session": fs.session}

    def resolve(path, **kwargs):
        assert path == "custom://orders"
        assert kwargs == options
        return fs, "orders"

    def provider(path, *, filesystem):
        assert filesystem is fs
        return _provider(path, filesystem=filesystem)

    monkeypatch.setattr(providers_mod, "external_provider", provider, raising=False)
    _entries(
        monkeypatch,
        [importlib.metadata.EntryPoint(name="custom", value="fsspec_polars.providers:external_provider", group="fsspec_polars.scan_providers")],
    )
    monkeypatch.setattr(fsspec.core, "url_to_fs", resolve)
    assert scan_path("custom://orders", storage_options=options, registry=ScanProviderRegistry()).collect().item() == "orders"


def test_replacement_does_not_change_existing_lazy_frames(monkeypatch):
    fs = SimpleNamespace(protocol="custom")
    monkeypatch.setattr(paths_mod, "_resolve", lambda path, options: (fs, "original"))
    registry = ScanProviderRegistry(discover_entry_points=False)
    registry.register("custom", _provider)
    first = scan_path("custom://orders", registry=registry)
    registry.register("custom", lambda path, *, filesystem: pl.DataFrame({"path": ["replacement"]}).lazy(), replace=True)
    assert first.collect().item() == "original"
    assert scan_path("custom://orders", registry=registry).collect().item() == "replacement"


def test_protocol_aliases_use_first_registered_provider(monkeypatch):
    fs = SimpleNamespace(protocol=("missing", "custom", "other"))
    registry = ScanProviderRegistry(discover_entry_points=False)
    registry.register("custom", _provider)
    registry.register("other", lambda *args, **kwargs: pytest.fail("wrong protocol"))
    monkeypatch.setattr(paths_mod, "_resolve", lambda path, options: (fs, "orders"))
    assert scan_path("custom://orders", registry=registry).collect().item() == "orders"


def test_registered_database_provider_receives_optimizer_hints(monkeypatch, tmp_path):
    database = tmp_path / "shop.db"
    with closing(sqlite3.connect(database)) as connection:
        connection.executescript("CREATE TABLE users (name TEXT, score INTEGER); INSERT INTO users VALUES ('ada', 1), ('grace', 2);")
    fs = RecordingFileSystem(fsspec.filesystem("db+sqlite", database=str(database)))
    monkeypatch.setattr(fs, "protocol", "db+custom", raising=False)
    registry = ScanProviderRegistry(discover_entry_points=False)
    registry.register("db+custom", partial(scan_db_relation, "db+custom", dialect="sqlite"))
    monkeypatch.setattr(paths_mod, "_resolve", lambda path, options: (fs, "/main/users.parquet"))
    frame = scan_path("db+custom://main/users.parquet", registry=registry).filter(pl.col("score") > 1).select("name").head(1).collect()
    assert frame.to_dicts() == [{"name": "grace"}]
    query = dict(parse_qsl(urlsplit(fs.paths[-1]).query))
    assert "score" in query["where"]
    assert scan_path("db+custom://main/users.parquet", registry=registry).select("name").head(1).collect().to_dicts() == [{"name": "ada"}]
    query = dict(parse_qsl(urlsplit(fs.paths[-1]).query))
    assert query["columns"] == "name"
    assert query["limit"] == "1"


def test_provider_error_is_not_replaced_by_generic_scan(monkeypatch):
    fs = SimpleNamespace(protocol="custom")
    monkeypatch.setattr(paths_mod, "_resolve", lambda path, options: (fs, "orders"))
    registry = ScanProviderRegistry(discover_entry_points=False)

    def fail(path, *, filesystem):
        raise PermissionError("denied")

    registry.register("custom", fail)
    with pytest.raises(PermissionError, match="denied"):
        scan_path("custom://orders", registry=registry)
    registry.register("custom", lambda *args, **kwargs: "bad result", replace=True)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="must return a LazyFrame"):
        scan_path("custom://orders", registry=registry)


@pytest.mark.parametrize("decline", [False, True])
def test_unregistered_or_declined_paths_use_generic_scan(tmp_path, decline):
    path = tmp_path / "orders.csv"
    path.write_text("n\n1\n2\n")
    registry = ScanProviderRegistry(discover_entry_points=False)
    if decline:
        registry.register("file", lambda path, *, filesystem: None)
    assert scan_path(path, registry=registry).filter(pl.col("n") > 1).head(1).collect().to_dicts() == [{"n": 2}]


def test_view_provider_gets_underlying_filesystem_and_node(monkeypatch):
    fs = fsspec.filesystem("memory")
    fs.pipe_file("/providers/orders.csv", b"n\n1\n")
    view = DataViewFileSystem("/providers", fs=fs)
    registry = ScanProviderRegistry(discover_entry_points=False)

    def provider(path, *, filesystem):
        assert filesystem is fs
        assert path == "/providers/orders.csv"
        return pl.DataFrame({"n": [9]}).lazy()

    registry.register("memory", provider)
    monkeypatch.setattr(paths_mod, "_resolve", lambda path, options: (view, "orders.parquet"))
    assert scan_path("mounted", registry=registry).collect().item() == 9


def test_converted_views_bypass_providers(monkeypatch):
    if not hasattr(DataViewFileSystem, "converts"):
        pytest.skip("needs fsspec-data with view schema options")
    fs = fsspec.filesystem("memory")
    fs.pipe_file("/providers/converted.csv", b"n,other\n1,2\n")
    view = DataViewFileSystem("/providers", fs=fs, requested_schema={"fields": [{"name": "n", "type": "int64"}]}, schema_policy="projection")
    registry = ScanProviderRegistry(discover_entry_points=False)
    registry.register("memory", lambda *args, **kwargs: pytest.fail("converted source bypassed"))
    registry.register("dataview", lambda *args, **kwargs: pytest.fail("converted view bypassed"))
    monkeypatch.setattr(paths_mod, "_resolve", lambda path, options: (view, "converted.parquet"))
    assert scan_path("mounted", registry=registry).collect().to_dicts() == [{"n": 1}]


@pytest.mark.parametrize("protocol", ["kafka", "kafka+offset"])
def test_kafka_topic_provider_uses_existing_pushdown(monkeypatch, protocol):
    fs = FakeKafkaFileSystem()
    monkeypatch.setattr(fs, "protocol", protocol, raising=False)
    monkeypatch.setattr(fs, "info", lambda path: {"kind": "topic"}, raising=False)
    monkeypatch.setattr(paths_mod, "_resolve", lambda path, options: (fs, "orders"))
    result = scan_path(f"{protocol}://orders").filter((pl.col("partition") == 1) & (pl.col("offset") > 0)).collect()
    assert result["offset"].to_list() == [1, 2]
    assert fs.paths[-1] == "orders/1.arrow?start=1&limit=2"


@pytest.mark.parametrize("path", ["orders.parquet", "orders/0.parquet", "orders/0/0-1000.parquet", "orders/0?start=2&limit=3"])
def test_kafka_files_and_explicit_ranges_decline_topic_scan(path):
    provider = providers_mod.DEFAULT_SCAN_PROVIDERS.get("kafka")
    assert provider is not None
    fs = SimpleNamespace(info=lambda path: {"kind": "window"})
    assert provider(path, filesystem=fs) is None
