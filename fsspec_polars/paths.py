from __future__ import annotations

import os
import queue
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, cast

import fsspec
import polars as pl
import pyarrow as pa
from fsspec_data import DEFAULT_REGISTRY, DataSource, DataViewFileSystem, FileDataSource
from polars.io.plugins import register_io_source

from .db import _apply_local_frame_ops, _normalize_predicate
from .filters import _data_plan, _read_columns
from .providers import DEFAULT_SCAN_PROVIDERS, ScanProviderRegistry


def scan_path(
    path: str | os.PathLike[str],
    *,
    storage_options: Mapping[str, Any] | None = None,
    registry: ScanProviderRegistry | None = None,
) -> pl.LazyFrame:
    """Scan the table behind ``path`` as a Polars LazyFrame.

    ``path`` is a local path, which may be on an fsspec-fuse mount, or an fsspec URL such as
    ``dataview://main/orders.parquet::db+sqlite:///shop.db``. Paths rendered by a data view
    resolve to the node they come from, so a scan of a mounted ``orders.parquet`` reads the
    database relation instead of the file. Database relations take projection, predicate,
    and row-limit pushdown through ``scan_db_relation``. Other sources read only the columns
    the scan needs. Supported predicates use structured scans when available, with unsupported
    terms applied locally before the row limit. ``registry`` selects protocol-specific scan providers; the default includes
    database and Kafka scans and discovers ``fsspec_polars.scan_providers`` entry points.
    """
    fs, source_path = _resolve(path, storage_options)
    if isinstance(fs, DataViewFileSystem):
        entry = fs.resolve(source_path)
        if entry.facet != "table":
            raise ValueError(f"{os.fspath(path)} renders {entry.facet}, not a table")
        if not getattr(fs, "converts", False):
            fs, source_path = fs.source, entry.node.path
    if isinstance(fs, DataViewFileSystem):
        return _scan_file(fs, source_path)
    registry = DEFAULT_SCAN_PROVIDERS if registry is None else registry
    provider_fs = fs.fs if type(fs) is FileDataSource else fs
    protocols = getattr(provider_fs, "protocol", ())
    if isinstance(protocols, str):
        protocols = (protocols,)
    for protocol in protocols:
        provider = registry.get(protocol)
        if provider is not None:
            scan = provider(source_path, filesystem=provider_fs)
            if scan is not None:
                if not isinstance(scan, pl.LazyFrame):
                    raise TypeError(f"scan provider for {protocol} must return a LazyFrame or None")
                return scan
            break
    source = fs if isinstance(fs, DataSource) else FileDataSource(fs)
    return _scan_source(source, source_path)


def _resolve(path: str | os.PathLike[str], storage_options: Mapping[str, Any] | None) -> tuple[Any, str]:
    if isinstance(path, os.PathLike) or not ("://" in path or "::" in path):
        local = os.fspath(path)
        try:
            from fsspec_fuse import resolve
        except ImportError:
            pass
        else:
            try:
                return resolve(local)
            except ValueError:
                pass
        path = local
    return fsspec.core.url_to_fs(path, **dict(storage_options or {}))


def _scan_source(source: DataSource, path: str) -> pl.LazyFrame:
    schema = pl.from_arrow(source.schema(path).empty_table()).schema

    def source_generator(
        with_columns: list[str] | None,
        predicate: pl.Expr | Sequence[pl.Expr] | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        return _on_one_thread(lambda: _source_frames(source, path, with_columns, _normalize_predicate(predicate), n_rows, batch_size))

    return register_io_source(source_generator, schema=schema)


def _on_one_thread(frames: Callable[[], Iterator[pl.DataFrame]]) -> Iterator[pl.DataFrame]:
    """Runs ``frames`` on one thread of its own and yields what it produces.

    Polars may advance an I/O source from a different worker thread for each batch, and some
    sources only work on the thread that created them: fsspec-data's native streams abort the
    process otherwise, and sqlite3 connections raise."""
    items: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)
    stopped = threading.Event()

    def put(item: tuple[str, Any]) -> bool:
        while not stopped.is_set():
            try:
                items.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def run() -> None:
        try:
            for frame in frames():
                if not put(("frame", frame)):
                    return
            put(("done", None))
        except Exception as error:  # noqa: BLE001  re-raised by the consumer
            put(("error", error))

    threading.Thread(target=run, daemon=True).start()
    try:
        while True:
            kind, value = items.get()
            if kind == "error":
                raise value
            if kind == "done":
                return
            yield value
    finally:
        stopped.set()


def _source_frames(
    source: DataSource,
    path: str,
    with_columns: list[str] | None,
    predicate: pl.Expr | None,
    n_rows: int | None,
    batch_size: int | None,
) -> Iterator[pl.DataFrame]:
    """Frames of ``path`` with projection, predicate, and row limit applied batch by batch.
    The source reads only the projected columns and those the predicate uses, and applies the
    row limit itself only when no local predicate remains."""
    import fsspec_data

    request_type = getattr(fsspec_data, "ScanRequest", None)
    scan_request = getattr(source, "scan_request", None)
    filter = None
    residual = predicate
    if predicate is not None and request_type is not None and callable(scan_request):
        arrow_schema = source.schema(path)
        schema = cast(pl.DataFrame, pl.from_arrow(arrow_schema.empty_table())).schema
        for field in arrow_schema:
            # Polars normalizes date64 and second timestamps on import. Keep comparisons
            # local when that conversion changes the representation seen by the source.
            dtype = schema[field.name]
            if pa.types.is_date64(field.type) or (
                pa.types.is_timestamp(field.type)
                and isinstance(dtype, pl.Datetime)
                and (field.type.unit != dtype.time_unit or field.type.tz != dtype.time_zone)
            ):
                schema[field.name] = pl.Object
        filter, residual = _data_plan(predicate, schema)
    columns = _read_columns(with_columns, residual)
    remaining = n_rows
    if filter is not None and request_type is not None and callable(scan_request):
        stream = scan_request(
            path,
            request_type(columns=columns, filter=filter),
            batch_size=batch_size or 1024,
            row_limit=n_rows if residual is None else None,
        )
    else:
        stream = source.scan_selected(path, columns=columns, batch_size=batch_size or 1024, row_limit=n_rows if residual is None else None)
    for batch in stream:
        frame = _apply_local_frame_ops(pl.from_arrow(pa.Table.from_batches([batch])), with_columns, residual, remaining)
        if remaining is not None:
            remaining -= frame.height
        yield frame
        if remaining is not None and remaining <= 0:
            return


def _scan_file(fs: Any, path: str) -> pl.LazyFrame:
    """Reads a rendered file in full. Used when the view applies schema options, so its rows
    differ from the source's and cannot be pushed down."""
    form = fs.resolve(path).form
    with fs.open(path, "rb") as file:
        if form == "json":
            return pl.read_json(file).lazy()
        codec = DEFAULT_REGISTRY.get(form)
        schema = None
        # Older fsspec-data releases expose only encode/decode/streaming capabilities.
        if getattr(codec.capabilities, "needs_schema", form in {"csv", "jsonl"}):
            sample_size = 1024 * 1024
            sample = file.read(sample_size + 1)
            schema = codec.infer_schema(sample[:sample_size], truncated=len(sample) > sample_size)
            file.seek(0)
        decoded = codec.decode_batches(file, schema=schema)
        return pl.from_arrow(pa.Table.from_batches(decoded.batches, schema=decoded.schema)).lazy()
