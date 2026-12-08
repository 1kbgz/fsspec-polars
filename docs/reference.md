# Scan reference

The scan functions are exported from `fsspec_polars` and return `polars.LazyFrame`.

## `scan_db_relation`

```python
scan_db_relation(protocol, path, *, storage_options=None, filesystem=None,
                 schema=None, dialect=None)
```

| Parameter                                   | Meaning                                                       |
| ------------------------------------------- | ------------------------------------------------------------- |
| `protocol: str`                             | fsspec protocol used to construct a database filesystem.      |
| `path: str`                                 | Database relation path, such as `/main/users`.                |
| `storage_options: Mapping \| None`          | Constructor options; defaults to an empty mapping.            |
| `filesystem`                                | Existing filesystem; takes precedence over `storage_options`. |
| `schema: Mapping[str, pl.DataType] \| None` | Source schema. Defaults to the inferred relation schema.      |
| `dialect: str \| None`                      | SQL dialect override.                                         |

The read path uses `.arrow`; recognized `.parquet`, `.csv`, and `.jsonl` suffixes
are replaced. The backend must return Arrow IPC stream bytes from `cat_file`.
Schema inference starts with a zero-row read. If a column has Arrow's null type
and the filesystem provides a relation schema, the scan uses it to resolve the
column type. SQLAlchemy may read the relation to infer types from its rows.
Pass `schema=` to avoid this read or to type columns in an empty table.

Optimizer hints replace existing `columns`, `where`, and `limit` query parameters;
other query parameters remain. Original values of those three keys are not source
constraints.

## `scan_path`

```python
scan_path(path, *, storage_options=None, registry=None)
```

| Parameter                                | Meaning                                                         |
| ---------------------------------------- | --------------------------------------------------------------- |
| `path: str \| os.PathLike`               | Local path, possibly on an fsspec-fuse mount, or an fsspec URL. |
| `storage_options: Mapping \| None`       | Options for opening a URL, such as `dataview` schema options.   |
| `registry: ScanProviderRegistry \| None` | Scan providers; defaults to `DEFAULT_SCAN_PROVIDERS`.           |

A local path on a mount made in this process, or carrying `user.fsspec.url`, resolves
through `fsspec_fuse.resolve` when fsspec-fuse is installed; other local paths open with
fsspec. A path rendered by a `dataview` resolves to its node. The resolved filesystem's
protocol selects a registered provider. An ordinary `FileDataSource` wrapper uses its
underlying filesystem for provider lookup; subclasses retain their own scan behavior.
The provider receives the existing filesystem, including its connection options.
Without a provider, table nodes use `DataSource.scan_request` when installed fsspec-data
exposes `ScanRequest` and the predicate has supported terms. Supported filters execute in
the source, including Parquet row-group pruning. Older fsspec-data installations and
unsupported predicates use `scan_selected` with local filtering. The source reads projected
columns and columns needed by local filters. Row limits reach the source only when no
local filter remains. A view with
schema options (`converts`) is read through its rendered file instead, since its rows differ
from the source's. A rendered path that is not a table raises `ValueError`.

## Scan providers

```python
ScanProviderRegistry(*, discover_entry_points=True)
registry.register(protocol, provider, *, replace=False)
registry.get(protocol)
register_scan_provider(protocol, provider, *, replace=False)
```

`ScanProviderRegistry` starts without built-in providers. `register_scan_provider`
registers in `DEFAULT_SCAN_PROVIDERS`. Protocols are exact lowercase names, including
compound names such as `db+sqlite`. Invalid names raise `ValueError`.

A provider is a callable with signature `provider(path, *, filesystem)`. It returns a
`polars.LazyFrame`, or `None` to use the generic scan for that path. Providers that use
Polars' `register_io_source` receive projection, predicate, row-limit and batch-size
hints through its callback. They must apply any filter they cannot push down before
applying the row limit, and read all columns needed by that filter. Returned rows must
satisfy the callback's complete query. Registration does not validate pushdown semantics.

`get` returns a provider or `None` for an unknown protocol. For a filesystem with
multiple protocol aliases, `scan_path` selects the first registered alias in the
filesystem's declared order. A selected provider returning `None` uses the generic scan;
it does not try another alias. Provider lookup, import and scan errors propagate.
An invalid return type raises `TypeError`.

Existing registrations require `replace=True` to overwrite. Replacement changes
subsequent lookups; LazyFrames already constructed continue using their original scans.
Registrations take precedence over entry points. Passing a separate registry to
`scan_path` replaces the default registry for that call.

Entry points in `fsspec_polars.scan_providers` use the protocol as their name and export
the provider callable, not a factory. Discovery snapshots the installed entries on the
first unresolved lookup; only the requested provider is imported and then cached.
Duplicate entries for a requested protocol raise `ValueError`; invalid entry-point
names are ignored. Recursive lookup while importing the same provider raises
`RuntimeError`. Import failures can be retried. `discover_entry_points=False` disables
discovery for that registry.

`DEFAULT_SCAN_PROVIDERS` registers `scan_db_relation` for `db+sqlite`, `db+postgres`,
`db+postgresql`, `db+mysql`, `db+duckdb`, `db+python`, `db+sqlalchemy` and `db+odbc`.
Other `db+` protocols need registration for SQL pushdown; otherwise they use the
generic source scan. The database scanner's `dialect=` remains a SQLGlot dialect name,
independent of the database's SQL dialect registry.

The `kafka` and `kafka+offset` providers use `scan_kafka` for topic and partition nodes
identified by `filesystem.info`. Rendered Kafka files and paths with query parameters use
the generic source scan. `kafka+time`, `kafka+records` and `kafka+history` retain the
generic scan too. Views with schema conversion bypass providers and read their rendered
files. Direct calls to `scan_db_relation`, `scan_db_sql` and `scan_kafka` do not consult
the provider registry.

## `scan_db_sql`

```python
scan_db_sql(protocol, sql, *, storage_options=None, filesystem=None,
            schema=None, dialect=None)
```

Common parameters have the same meaning as in `scan_db_relation`. `sql` is the
source SQL; surrounding whitespace and one trailing semicolon are removed. The
filesystem must implement `query(sql)` returning a `pyarrow.Table`.

Without `schema`, construction runs:

```sql
SELECT * FROM (<source SQL>) AS __fsspec_polars_schema LIMIT 0
```

When pushdown helpers are available, source SQL can be wrapped with optimizer
projection, predicates, and limits. Otherwise the source query runs unchanged and
Polars operations are applied locally.

SQLite expression and aggregate columns can have different inferred dtypes in a
zero-row query and a populated result. An explicit `schema` supplies the expected
dtypes when the backend cannot infer them consistently.

## `scan_kafka`

```python
scan_kafka(path, *, storage_options=None, filesystem=None)
```

| Parameter                          | Meaning                                                             |
| ---------------------------------- | ------------------------------------------------------------------- |
| `path: str`                        | Topic, such as `kafka://orders`, or one partition, `orders/0`.      |
| `storage_options: Mapping \| None` | fsspec-kafka options, such as `bootstrap.servers` and value format. |
| `filesystem`                       | Existing filesystem; takes precedence over `storage_options`.       |

Requires fsspec-kafka 0.3 or later. Construction reads the topic's `metadata` for the
partitions and their offset ranges, and a zero-message read of the first partition for
the schema. Each partition is then read as `topic/partition.arrow?start=&limit=`.

With the `pushdown` extra, predicates narrow those reads. `partition ==` and
`partition.is_in` skip partitions, comparisons on `offset` set `start` and `limit`, and
a lower bound on `timestamp` starts each read at the offset `offsets_for_time` returns. Converting
time-zone-aware timestamps needs time zone data, which the extra installs on Windows as
`tzdata`. Other
predicates, including `|`, do not narrow reads. Supported `&` terms still narrow reads
when another term is unsupported. The full predicate is always applied
to the rows read. A row limit stops reading further partitions, but each partition is
read whole, because compaction leaves gaps between offsets.

## Partial filter pushdown

With the `pushdown` extra, supported `&` terms can execute at the source independently.
An `|` expression must translate completely or remain local. Local terms retain their
input columns and run before the row limit and final projection.

Database scans translate supported terms through `polars-io-tools` using the selected
SQL dialect. Both relation and SQL scans retain unsupported terms as local filters.
Backend collation and SQL comparison behavior still apply to translated expressions.
Kafka read bounds are advisory, so its complete predicate runs locally after reading.

Generic data-source scans translate comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`),
`is_in` (up to 4,096 literals), `is_between`, `is_null`, `is_not_null`, `&` and `|` into
structured filters. Comparisons require a plain column and a literal with the same scalar
type and a value within the column's range. Supported scalar columns are signed/unsigned
8–64-bit integers, strings and booleans. Null tests support any column type.
With fsspec-data advertising `ScanRequest.literal_types`, date, timestamp and decimal
comparisons, membership and ranges also translate. Timestamp literals retain integer
ticks, including nanoseconds, and require matching timezone labels and exact unit conversion.
Decimals must fit the source's precision and scale without rounding. Literal casts are
supported for these types; column casts remain local. Arrow date64 and timestamps whose
unit or timezone changes on import into Polars also remain local.

Column-to-column comparisons, functions, float comparisons and membership lists containing
null remain local. In particular, Polars and fsspec-data have different
NaN comparison rules, so float comparisons are not translated.

This translation requires an fsspec-data installation with `ScanRequest`; it is detected
at runtime. No new fsspec-data API is required for database or Kafka scans. Scan errors
propagate without retrying through a different scan path.

## Dialects and dependencies

| Protocol                       | Inferred dialect |
| ------------------------------ | ---------------- |
| `db+sqlite`                    | `sqlite`         |
| `db+postgres`, `db+postgresql` | `postgres`       |
| `db+mysql`                     | `mysql`          |
| Other                          | None             |

The `pushdown` extra supplies `polars-io-tools` and `sqlglot`. Relation projection
and row-limit hints do not require the extra when no predicate needs local
fallback. SQL rewriting requires the extra.

Database, codec, and expression errors propagate from the underlying libraries.
