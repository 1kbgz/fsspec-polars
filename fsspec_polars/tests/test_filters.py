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


@pytest.fixture
def typed_literals(monkeypatch):
    from types import SimpleNamespace

    import fsspec_data

    # Translation tests also run against older wheels; execution tests use the real capability.
    monkeypatch.setattr(fsspec_data, "ScanRequest", SimpleNamespace(literal_types={"date", "timestamp", "decimal"}), raising=False)


def test_typed_translation_preserves_nanoseconds_and_large_decimals(typed_literals):
    from datetime import date
    from decimal import Decimal

    cases = [
        (pl.Date, pl.lit(date(1969, 12, 31)), {"type": "date", "value": "1969-12-31"}),
        (pl.Datetime("ns"), pl.lit(-1).cast(pl.Datetime("ns")), {"type": "timestamp", "value": -1, "unit": "ns", "timezone": None}),
        (
            pl.Datetime("ms", "UTC"),
            pl.lit(-1000).cast(pl.Datetime("us", "UTC")),
            {"type": "timestamp", "value": -1000, "unit": "us", "timezone": "UTC"},
        ),
        (pl.Decimal(38, 9), pl.lit(Decimal("12345678901234567890.123456789")), {"type": "decimal", "value": "12345678901234567890.123456789"}),
    ]
    for dtype, literal, expected in cases:
        filter, residual = _data_plan(pl.col("value") >= literal, {"value": dtype})
        assert residual is None
        assert filter == {"op": "compare", "column": "value", "comparison": "ge", "value": expected}
        reversed_filter, residual = _data_plan(literal <= pl.col("value"), {"value": dtype})
        assert residual is None
        assert reversed_filter == filter


def test_typed_membership_and_ranges(typed_literals):
    from datetime import date
    from decimal import Decimal

    cases = [
        (pl.Date, [date(1969, 12, 31), date(1970, 1, 1)], [{"type": "date", "value": "1969-12-31"}, {"type": "date", "value": "1970-01-01"}]),
        (pl.Decimal(6, 2), [Decimal("1.20"), Decimal("2.30")], [{"type": "decimal", "value": "1.20"}, {"type": "decimal", "value": "2.30"}]),
    ]
    for dtype, values, expected in cases:
        filter, residual = _data_plan(pl.col("value").is_in(values), {"value": dtype})
        assert residual is None
        assert filter == {"op": "in", "column": "value", "values": expected}
        filter, residual = _data_plan(pl.col("value").is_between(*values, closed="right"), {"value": dtype})
        assert residual is None
        assert filter == {
            "op": "and",
            "filters": [
                {"op": "compare", "column": "value", "comparison": "gt", "value": expected[0]},
                {"op": "compare", "column": "value", "comparison": "le", "value": expected[1]},
            ],
        }
    values = pl.Series([1, 2], dtype=pl.Int64).cast(pl.Datetime("ns"))
    filter, residual = _data_plan(pl.col("value").is_in(values.implode()), {"value": pl.Datetime("ns")})
    assert residual is None
    assert filter is not None
    assert filter["values"] == [{"type": "timestamp", "value": n, "unit": "ns", "timezone": None} for n in [1, 2]]


def test_inexact_typed_predicates_remain_local(typed_literals):
    from datetime import date
    from decimal import Decimal

    cases = [
        (pl.Datetime("ms"), pl.lit(1).cast(pl.Datetime("us"))),
        (pl.Datetime("ns"), pl.lit(2**63 - 1).cast(pl.Datetime("ms"))),
        (pl.Datetime("us", "UTC"), pl.lit(0).cast(pl.Datetime("us"))),
        (pl.Datetime("us"), pl.lit(0).cast(pl.Datetime("us", "UTC"))),
        (pl.Decimal(4, 2), pl.lit(Decimal("1.001"))),
        (pl.Decimal(4, 2), pl.lit(Decimal("100.00"))),
        (pl.Decimal(4, 2), pl.lit(1.2)),
        (pl.Date, pl.lit("1970-01-01")),
    ]
    for dtype, literal in cases:
        predicate = pl.col("value") == literal
        filter, residual = _data_plan(predicate, {"value": dtype})
        assert filter is None
        assert residual is not None and residual.meta.eq(predicate)
    filter, residual = _data_plan(pl.col("value").is_in([date(1970, 1, 1), None], nulls_equal=True), {"value": pl.Date})
    assert filter is None and residual is not None


def test_old_data_capabilities_keep_typed_filters_local(monkeypatch):
    from datetime import date
    from types import SimpleNamespace

    import fsspec_data

    for request in [None, SimpleNamespace()]:
        monkeypatch.setattr(fsspec_data, "ScanRequest", request, raising=False)
        filter, residual = _data_plan((pl.col("n") > 1) & (pl.col("date") == date(1970, 1, 1)), {"n": pl.Int64, "date": pl.Date})
        assert filter == {"op": "compare", "column": "n", "comparison": "gt", "value": 1}
        assert residual is not None and residual.meta.eq(pl.col("date") == date(1970, 1, 1))
