# How to scan relations and SQL

Use a relation scan for an existing table or view. Use a SQL scan for a query that
already defines the source rows. Install the backend and any driver required by
your `fsspec-db` protocol.

## Scan a relation

```python
import polars as pl

from fsspec_polars import scan_db_relation

users = scan_db_relation(
    "db+sqlite",
    "/main/users",
    storage_options={"database": "app.db"},
)
result = users.filter(pl.col("score") > 2).select("name").limit(10).collect()
```

## Reuse a filesystem and schema

Pass `filesystem=` when an application already owns the database connection. Supply
`schema=` to avoid the zero-row schema query during LazyFrame construction:

```python
import fsspec
import polars as pl

from fsspec_polars import scan_db_sql

fs = fsspec.filesystem("db+sqlite", database="app.db")
users = scan_db_sql(
    "db+sqlite",
    "SELECT name, score FROM users",
    filesystem=fs,
    schema={"name": pl.String, "score": pl.Int64},
)
result = users.limit(10).collect()
```

Match the schema to the actual source columns and dtypes. Keep the filesystem alive
until collection completes.

## Scan a mounted or viewed file

`scan_path` takes a local path or URL and scans the table behind it. A file rendered by an
fsspec-data view, directly or through an fsspec-fuse mount, scans its source, so filters on a
mounted database view reach the database:

```python
import polars as pl
from fsspec_fuse import mount

from fsspec_polars import scan_path

with mount("dataview::db+sqlite:///shop.db", "/mnt/shop"):
    big = scan_path("/mnt/shop/main/orders.parquet").filter(pl.col("amount") > 8).collect()
```

The same scan works without a mount:
`scan_path("dataview://main/orders.parquet::db+sqlite:///shop.db")`.

## Enable SQL translation

Install optional pushdown helpers:

```console
python -m pip install 'fsspec-polars[pushdown]'
```

Pass `dialect=` for protocols without an inferred SQL dialect:

```python
users = scan_db_relation(
    "db+duckdb",
    "/main/users",
    storage_options={"database": "warehouse.duckdb"},
    dialect="duckdb",
)
```

Unsupported predicates run locally. See [Query pushdown and materialization](explanation.md)
for the resulting read costs and the [reference](reference.md) for path-query handling.

## Filter Parquet before reading unrelated row groups

With the pushdown extra and an fsspec-data installation exposing `ScanRequest`, use
`scan_path` with ordinary Polars expressions:

```python
orders = scan_path("s3://warehouse/orders.parquet")
result = (
    orders.filter((pl.col("id") >= 1000) & pl.col("name").str.contains("^A"))
    .select("name")
    .head(10)
    .collect()
)
```

The integer comparison can skip Parquet row groups. The string expression runs locally,
and the limit counts rows that pass both filters. Older fsspec-data versions run the full
filter locally. See the [supported translations](reference.md#partial-filter-pushdown).

## Register a backend's scan

For a custom database protocol that accepts fsspec-db relation paths and returns Arrow
IPC streams, register the existing relation scanner with its SQLGlot dialect:

```python
from functools import partial

from fsspec_polars import register_scan_provider, scan_db_relation, scan_path

warehouse_scan = partial(scan_db_relation, "db+warehouse", dialect="postgres")
register_scan_provider("db+warehouse", warehouse_scan)
orders = scan_path("db+warehouse://main/orders", storage_options={"host": "warehouse"})
```

The backend must also register its filesystem with fsspec. For a different scan
implementation, provide a callable accepting `path` and keyword-only `filesystem`,
returning a LazyFrame. Return `None` for paths that should use the generic source scan.
Use Polars' `register_io_source` inside that callable to receive optimizer hints.
See the [provider contract](reference.md#scan-providers) for filter and limit handling.

To distribute the provider, export that callable from your package and declare an
entry point in its `pyproject.toml`:

```toml
[project.entry-points."fsspec_polars.scan_providers"]
"db+warehouse" = "my_warehouse.polars:warehouse_scan"
```

To limit a registration to one application component, create a `ScanProviderRegistry`,
register the provider there, and pass it as `scan_path(..., registry=registry)`. Set
`discover_entry_points=False` on that registry to use only explicit registrations.

## Filter timestamp and decimal columns

When fsspec-data exposes `ScanRequest.literal_types`, the adapter translates compatible
temporal and decimal literals without converting them to floats or losing nanoseconds:

```python
from decimal import Decimal
import polars as pl
from fsspec_polars import scan_path

orders = scan_path("orders.parquet")
result = (
    orders.filter(
        (pl.col("created_at") >= pl.lit(1796342400000000001).cast(pl.Datetime("ns", "UTC")))
        & (pl.col("amount") >= Decimal("100.00"))
    )
    .select("order_id")
    .collect()
)
```

Here `created_at` is a UTC nanosecond timestamp and `amount` is a decimal column. If a
literal cannot be represented exactly by the source, its filter runs locally before
projection and limits. Older fsspec-data installations use the same local fallback.

## Query prices across daily manifests

With a version of fsspec-data that provides `ManifestDataset`, point the view
at its `rows` table. Filter on `_partition` to select dates and on `price` to
filter rows in the selected snapshots.

```python
from datetime import date
import polars as pl
from fsspec_data import ManifestDataset
from fsspec_polars import scan_path

prices = ManifestDataset(
    {"live": "/data/prices/live", "archive": "s3://prices/archive"},
    start=date(2026, 1, 1),
    stop=date(2026, 2, 1),
)
rows = scan_path("dataview://rows.parquet", storage_options={"source": prices})
result = (
    rows.filter((pl.col("_partition") == date(2026, 1, 5)) & (pl.col("price") > 100))
    .select("price", "_member", "_generation")
    .collect()
)
```
