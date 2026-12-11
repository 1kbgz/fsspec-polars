import sqlite3
import sys
import threading
import types
from urllib.parse import parse_qsl, urlsplit

import fsspec
import polars as pl
import pyarrow as pa
import pytest
from fsspec_data import DataSource, DataViewFileSystem, FileDataSource

import fsspec_polars.paths as paths_mod
from fsspec_polars import scan_path


@pytest.fixture
def memory():
    fs = fsspec.filesystem("memory")
    fs.store.clear()
    fs.pipe_file("/data/orders.csv", b"id,customer,amount\n1,a,10\n2,b,20\n3,a,5\n")
    return fs


def test_scan_path_reads_local_files(tmp_path):
    (tmp_path / "orders.csv").write_text("id,customer\n1,a\n2,b\n")

    frame = scan_path(tmp_path / "orders.csv").filter(pl.col("customer") == "b").collect()

    assert frame.to_dict(as_series=False) == {"id": [2], "customer": ["b"]}


def test_scan_path_reads_the_node_behind_a_rendered_file(memory):
    frame = scan_path("dataview://orders.parquet::memory:///data").filter(pl.col("customer") == "a").select("amount").head(1).collect()

    assert frame.to_dict(as_series=False) == {"amount": [10]}


def test_scan_path_reads_converted_views_through_the_rendered_file(memory):
    if not hasattr(DataViewFileSystem, "converts"):
        pytest.skip("needs fsspec-data with view schema options")
    frame = scan_path(
        "dataview://orders.parquet::memory:///data",
        storage_options={"requested_schema": {"fields": [{"name": "amount", "type": "int64"}]}, "schema_policy": "projection"},
    ).collect()

    assert frame.to_dict(as_series=False) == {"amount": [10, 20, 5]}


def test_scan_path_rejects_files_that_are_not_tables(memory):
    with pytest.raises(ValueError, match="renders metadata, not a table"):
        scan_path("dataview://orders.metadata.json::memory:///data")


def test_scan_path_resolves_mounted_paths(memory, monkeypatch, tmp_path):
    view = DataViewFileSystem("/data", fs=memory)
    mounted = tmp_path / "mnt" / "orders.parquet"
    fuse = types.ModuleType("fsspec_fuse")

    def resolve(path):
        if path != str(mounted):
            raise ValueError(path)
        return view, "orders.parquet"

    fuse.resolve = resolve
    monkeypatch.setitem(sys.modules, "fsspec_fuse", fuse)

    assert scan_path(mounted).select(pl.col("amount").sum()).collect().item() == 35
    (tmp_path / "local.csv").write_text("id\n1\n")
    assert scan_path(tmp_path / "local.csv").collect().height == 1


def test_scan_path_pushes_queries_on_database_views_to_the_database(tmp_path, monkeypatch):
    fsspec_db = pytest.importorskip("fsspec_db")
    if not issubclass(fsspec_db.SQLiteDatabaseFileSystem, DataSource):
        pytest.skip("needs fsspec-db with data source support")
    pytest.importorskip("polars_io_tools")
    database = tmp_path / "shop.db"
    with sqlite3.connect(database) as connection:
        connection.executescript(
            """
            CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT, amount REAL);
            INSERT INTO orders VALUES (1, 'a', 10), (2, 'b', 20), (3, 'a', 5);
            """
        )
    reads = []
    cat_file = fsspec_db.SQLiteDatabaseFileSystem.cat_file

    def recording_cat_file(self, path, *args, **kwargs):
        reads.append(path)
        return cat_file(self, path, *args, **kwargs)

    monkeypatch.setattr(fsspec_db.SQLiteDatabaseFileSystem, "cat_file", recording_cat_file)

    frame = (
        scan_path(f"dataview://main/orders.parquet::db+sqlite://{database}", storage_options={"skip_instance_cache": True})
        .filter(pl.col("amount") > 8)
        .select("customer")
        .collect()
    )

    assert frame.to_dict(as_series=False) == {"customer": ["a", "b"]}
    query = dict(parse_qsl(urlsplit(reads[-1]).query))
    assert urlsplit(reads[-1]).path == "/main/orders.arrow"
    assert set(query["columns"].split(",")) == {"customer", "amount"}
    assert "amount" in query["where"]


def test_scan_nested_manifest_through_data_view(tmp_path):
    data = pytest.importorskip("fsspec_data", minversion="0.12.0")
    table = data.ManifestTable(tmp_path)
    batch = pa.record_batch({"offset": [4, 4, 5], "value": [{"id": 7}, {"id": 8}, {"id": 9}]})
    with table.open_writer(batch.schema) as writer:
        writer.write_batch(batch, expected_position=0, key="batch")

    scan = scan_path("dataview://orders.parquet", storage_options={"fo": "orders", "source": table.as_source("orders")})
    assert scan.filter(pl.col("offset") == 4).select(pl.col("value").struct.field("id")).collect().to_dicts() == [{"id": 7}, {"id": 8}]


def test_source_frames_apply_projection_predicate_and_limit_per_batch(memory):
    source = FileDataSource(memory)
    frames = list(paths_mod._source_frames(source, "/data/orders.csv", ["amount"], pl.col("customer") == "a", 1, 1))

    assert pl.concat(frames).to_dicts() == [{"amount": 10}]
    assert pl.concat(paths_mod._source_frames(source, "/data/orders.csv", None, None, 2, 1)).height == 2


def test_sources_read_only_the_projected_and_filtered_columns(memory, monkeypatch):
    import fsspec_data

    monkeypatch.setattr(fsspec_data, "ScanRequest", None, raising=False)
    calls = []

    class Recording(FileDataSource):
        def scan_selected(self, path, **options):
            calls.append(options)
            return super().scan_selected(path, **options)

    source = Recording(memory)
    filtered = pl.concat(paths_mod._source_frames(source, "/data/orders.csv", ["amount"], pl.col("customer") == "a", None, 1024))
    limited = pl.concat(paths_mod._source_frames(source, "/data/orders.csv", ["id"], None, 2, 1024))
    everything = pl.concat(paths_mod._source_frames(source, "/data/orders.csv", None, None, None, 1024))

    assert filtered.to_dicts() == [{"amount": 10}, {"amount": 5}]
    assert limited.to_dicts() == [{"id": 1}, {"id": 2}]
    assert everything.columns == ["id", "customer", "amount"]
    assert [(call["columns"], call["row_limit"]) for call in calls] == [(["amount", "customer"], None), (["id"], 2), (None, None)]


def test_rendered_files_are_read_by_their_format(memory):
    view = DataViewFileSystem("/data", fs=memory, mapping={"table": ["parquet", "csv", "jsonl", "json", "arrow", "avro"]})

    for name in ("orders.parquet", "orders.csv", "orders.jsonl", "orders.json", "orders.arrow", "orders.avro"):
        assert paths_mod._scan_file(view, name).collect().height == 3


def test_scan_path_reads_local_files_without_fsspec_fuse(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "fsspec_fuse", None)
    (tmp_path / "orders.csv").write_text("id\n1\n2\n")

    assert scan_path(str(tmp_path / "orders.csv")).collect().height == 2


def test_sources_are_read_on_one_thread_however_polars_advances_them(monkeypatch):
    threads = set()

    class ThreadBound(DataSource):
        def schema(self, path):
            return pa.schema([("n", pa.int64())])

        def scan(self, path, **options):
            for n in range(3):
                threads.add(threading.get_ident())
                yield pa.record_batch([pa.array([n])], names=["n"])

    monkeypatch.setattr(paths_mod, "register_io_source", lambda source, schema: source)
    generator = paths_mod._scan_source(ThreadBound(), "x")(None, None, None, 1)
    frames = []
    for _ in range(3):
        worker = threading.Thread(target=lambda: frames.append(next(generator)))
        worker.start()
        worker.join()

    assert [frame.item() for frame in frames] == [0, 1, 2]
    assert len(threads) == 1
    assert threading.get_ident() not in threads


def test_source_errors_reach_the_scan(memory):
    class Failing(DataSource):
        def schema(self, path):
            return pa.schema([("n", pa.int64())])

        def scan(self, path, **options):
            raise OSError("source is gone")

    with pytest.raises(Exception, match="source is gone"):
        paths_mod._scan_source(Failing(), "x").collect()


def test_rendered_file_uses_registered_codec(monkeypatch):
    import io
    from types import SimpleNamespace

    calls = []
    batch = pa.record_batch({"amount": [10, 20]})

    class Codec:
        capabilities = SimpleNamespace(needs_schema=False)

        def decode_batches(self, file, *, schema):
            calls.append(file.read())
            return SimpleNamespace(schema=batch.schema, batches=[batch])

    class View:
        def resolve(self, path):
            return SimpleNamespace(form="external-format")

        def open(self, path, mode):
            return io.BytesIO(b"external bytes")

    def get(name):
        assert name == "external-format"
        return Codec()

    monkeypatch.setattr(paths_mod.DEFAULT_REGISTRY, "get", get)
    frame = paths_mod._scan_file(View(), "orders.external-format").collect()
    assert frame.to_dict(as_series=False) == {"amount": [10, 20]}
    assert calls == [b"external bytes"]


def test_structured_scan_keeps_residual_columns_and_limits_after_filtering(tmp_path):
    import fsspec_data

    if not hasattr(fsspec_data, "ScanRequest"):
        pytest.skip("needs structured scan support")
    path = tmp_path / "rows.parquet"
    frame = pl.DataFrame({"n": [0, 1, 2, 3, 4], "s": ["a", "b", "c", "a", "a"], "unused": [1] * 5})
    frame.write_parquet(path, row_group_size=1)
    calls = []

    class Recording(FileDataSource):
        def scan_request(self, path, request, **options):
            calls.append((request, options))
            return super().scan_request(path, request, **options)

    source = Recording(fsspec.filesystem("file"))
    predicate = (pl.col("n") > 0) & pl.col("s").str.contains("a")
    result = pl.concat(paths_mod._source_frames(source, str(path), ["n"], predicate, 1, 1))
    assert result.equals(frame.filter(predicate).select("n").head(1))
    request, options = calls[0]
    assert request.columns == ("n", "s")
    assert request.filter == {"op": "compare", "column": "n", "comparison": "gt", "value": 0}
    assert options["row_limit"] is None
    calls.clear()
    result = pl.concat(paths_mod._source_frames(source, str(path), ["s"], pl.col("n") > 1, 1, 1))
    assert result.to_dicts() == [{"s": "c"}]
    assert calls[0][0].columns == ("s",)
    assert calls[0][1]["row_limit"] == 1


def test_structured_parquet_scan_avoids_pruned_row_group_reads(tmp_path, monkeypatch):
    import fsspec_data
    import pyarrow.parquet as pq

    if not hasattr(fsspec_data, "ScanRequest"):
        pytest.skip("needs structured scan support")
    path = tmp_path / "groups.parquet"
    frame = pl.DataFrame({"n": list(range(100)), "label": [f"row-{n}" for n in range(100)]})
    pq.write_table(frame.to_arrow(), path, row_group_size=10)
    metadata = pq.read_metadata(path)
    reads = []

    fs = fsspec.filesystem("file")
    cat_ranges = fs.cat_ranges

    def recorded(paths, starts, ends, **kwargs):
        reads.extend(zip(starts, ends))
        return cat_ranges(paths, starts, ends, **kwargs)

    monkeypatch.setattr(fs, "cat_ranges", recorded)
    source = FileDataSource(fs)
    frames = list(paths_mod._source_frames(source, str(path), ["label"], pl.col("n") >= 90, None, 1024))
    assert pl.concat(frames).equals(frame.filter(pl.col("n") >= 90).select("label"))
    # Ignore suffix metadata reads and assert no data range overlaps earlier groups.
    for group in range(9):
        for column in range(2):
            chunk = metadata.row_group(group).column(column)
            start = chunk.dictionary_page_offset or chunk.data_page_offset
            end = start + chunk.total_compressed_size
            assert not any(a is not None and a >= 0 and a < end and (b is None or b > start) for a, b in reads)
    assert reads


def typed_frames():
    from datetime import date
    from decimal import Decimal

    return [
        (pl.Series("value", [date(1969, 12, 31), None, date(1970, 1, 1), date(1970, 1, 2)]), pl.lit(date(1970, 1, 1))),
        (pl.Series("value", [-1, None, 0, 1]).cast(pl.Datetime("ns")), pl.lit(0).cast(pl.Datetime("ns"))),
        (pl.Series("value", [-1, None, 0, 1]).cast(pl.Datetime("us", "UTC")), pl.lit(0).cast(pl.Datetime("us", "UTC"))),
        (pl.Series("value", [Decimal("-1.20"), None, Decimal("0.00"), Decimal("1.20")], dtype=pl.Decimal(10, 2)), pl.lit(Decimal("0.00"))),
    ]


@pytest.mark.parametrize("values,literal", typed_frames())
def test_typed_source_filters_preserve_residuals_and_limits(tmp_path, monkeypatch, values, literal):
    import fsspec_data
    import pyarrow.parquet as pq

    if not getattr(getattr(fsspec_data, "ScanRequest", None), "literal_types", ()):
        pytest.skip("needs typed filter support")
    path = tmp_path / "typed.parquet"
    frame = pl.DataFrame([values, pl.Series("label", ["a", "b", "c", "d"])])
    pq.write_table(frame.to_arrow(), path, row_group_size=2, write_page_index=True)
    source = FileDataSource(fsspec.filesystem("file"))
    original = source.scan_request
    calls = []

    def recording(path, request, **options):
        calls.append((request, options))
        return original(path, request, **options)

    monkeypatch.setattr(source, "scan_request", recording)
    for predicate in [pl.col("value") >= literal, (pl.col("value") >= literal) & pl.col("label").str.contains("d")]:
        calls.clear()
        actual = pl.concat(paths_mod._source_frames(source, str(path), ["label"], predicate, 1, 1))
        assert actual.equals(frame.filter(predicate).select("label").head(1))
        assert calls[0][0].filter["value"]["type"] in {"date", "timestamp", "decimal"}
        assert calls[0][0].columns == ("label",)
        assert calls[0][1]["row_limit"] == (None if "label" in predicate.meta.root_names() else 1)
    assert (
        scan_path(path)
        .filter(pl.col("value") >= literal)
        .select("label")
        .head(1)
        .collect()
        .equals(frame.filter(pl.col("value") >= literal).select("label").head(1))
    )


@pytest.mark.parametrize("dtype,values", [(pa.timestamp("s"), [0, 1]), (pa.date64(), [0, 86_400_000])])
def test_normalized_arrow_temporal_columns_keep_filters_local(dtype, values):
    from datetime import date, datetime

    table = pa.table({"value": pa.array(values, type=dtype), "label": ["a", "b"]})

    class Source(DataSource):
        def schema(self, path):
            return table.schema

        def scan(self, path, *, request=None, batch_size=1024, row_limit=None, byte_limit=None):
            assert request is None
            return iter(table.to_batches(max_chunksize=batch_size))

        def scan_request(self, path, request, **options):
            pytest.fail("normalized temporal comparison must stay local")

    predicate = pl.col("value") > (datetime(1970, 1, 1, microsecond=500) if pa.types.is_timestamp(dtype) else date(1970, 1, 1))
    actual = pl.concat(paths_mod._source_frames(Source(), "rows", ["label"], predicate, None, 1))
    assert actual.to_dicts() == [{"label": "b"}]


def test_scan_manifest_dates_and_provenance(tmp_path):
    from datetime import date

    import fsspec_data as data

    if not hasattr(data, "ManifestDataset"):
        pytest.skip("requires fsspec-data with manifest dataset discovery")
    for day in (1, 2, 3):
        table = data.ManifestTable(tmp_path / f"2026-05-0{day}")
        batch = pa.record_batch({"price": [day, day + 10]})
        with table.open_writer(batch.schema) as writer:
            writer.write_batch(batch, expected_position=0, key="prices")
    ds = data.ManifestDataset({"live": tmp_path}, schema=batch.schema)
    next((tmp_path / "2026-05-03" / "manifests").rglob("manifest.json")).write_bytes(b"unreadable")
    scan = scan_path("dataview://rows.parquet", storage_options={"fo": "rows", "source": ds})
    result = scan.filter((pl.col("_partition") < date(2026, 5, 3)) & (pl.col("price") > 10)).select("price", "_member", "_generation").collect()
    assert result.to_dicts() == [{"price": i, "_member": "live", "_generation": 0} for i in (11, 12)]
