import sys

import polars as pl
import pytest

from fsspec_polars.filters import _data_plan, _partition

SCHEMA = {"n": pl.Int64, "s": pl.String, "b": pl.Boolean, "f": pl.Float64, "u": pl.UInt8}


@pytest.mark.parametrize(
    "predicate",
    [
        pl.col("n") == 1,
        pl.col("n") != 1,
        pl.col("n") < 1,
        pl.col("n") <= 1,
        pl.col("n") > 1,
        pl.col("n") >= 1,
        pl.lit(1) < pl.col("n"),
        pl.col("s") == "a",
        pl.col("b") == True,
        pl.col("n").is_null(),
        pl.col("n").is_not_null(),
        pl.col("n").is_in([1, 3]),
        pl.col("n").is_in([]),
        pl.col("n").is_between(1, 3),
        pl.col("n").is_between(1, 3, closed="none"),
        (pl.col("n") < 1) | (pl.col("n") > 3),
    ],
)
def test_supported_filter_matches_polars(predicate):
    pytest.importorskip("polars_io_tools")
    filter, residual = _data_plan(predicate, SCHEMA)
    assert filter is not None
    assert residual is None
    import fsspec_data

    if not hasattr(fsspec_data, "ScanRequest"):
        return
    import pyarrow as pa
    from fsspec_data.interchange import _rust

    frame = pl.DataFrame({"n": [None, 0, 1, 2, 3, 4], "s": [None, "a", "b", "a", "c", "d"], "b": [None, True, False, True, False, True]})
    table = frame.to_arrow()
    request = fsspec_data.ScanRequest(filter=filter)
    schema, stream = _rust.filter_batches(table.schema, iter(table.to_batches()), request._json, 1024, None, None)
    actual = pl.from_arrow(pa.Table.from_batches(stream, schema=schema))
    assert isinstance(actual, pl.DataFrame)
    assert actual.equals(frame.filter(predicate))


@pytest.mark.parametrize(
    "predicate",
    [
        pl.col("f") == 0.0,
        pl.col("n") == 1.5,
        pl.col("n") == True,
        pl.col("s") == 1,
        pl.col("u") == 256,
        pl.col("u") == -1,
        pl.col("n").cast(pl.String) == "1",
        pl.col("n").is_in([1, None]),
        pl.col("n").is_in([1, None], nulls_equal=True),
        pl.col("s").str.contains("a"),
        (pl.col("n") > 1) | pl.col("s").str.contains("a"),
        pl.col("n") > pl.col("u"),
        pl.col("n") == pl.lit(None),
    ],
)
def test_unsupported_filter_remains_local(predicate):
    filter, residual = _data_plan(predicate, SCHEMA)
    assert filter is None
    assert residual is not None
    assert residual.meta.eq(predicate)


def test_only_supported_conjuncts_are_pushed():
    predicate = (pl.col("n") > 1) & ((pl.col("s").str.contains("a")) & pl.col("b").is_not_null())
    filter, residual = _data_plan(predicate, SCHEMA)
    assert filter == {
        "op": "and",
        "filters": [
            {"op": "compare", "column": "n", "comparison": "gt", "value": 1},
            {"op": "is_not_null", "column": "b"},
        ],
    }
    assert residual is not None
    assert residual.meta.eq(pl.col("s").str.contains("a"))


def test_missing_optional_translator_keeps_predicate_local(monkeypatch):
    monkeypatch.setitem(sys.modules, "polars_io_tools.io_sources.base", None)
    predicate = pl.col("n") > 1
    assert _data_plan(predicate, SCHEMA)[0] is None
    accepted, residual = _partition(predicate, lambda expr: False)
    assert accepted is None
    assert residual is not None
    assert residual.meta.eq(predicate)
