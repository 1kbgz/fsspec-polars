"""Conservative predicate translation and residual planning for scan providers."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any

import polars as pl


def _conjuncts(predicate: pl.Expr) -> Iterator[pl.Expr]:
    try:
        from polars_io_tools.io_sources.base import BinaryExprNode, get_parsed_expr
        from polars_io_tools.io_sources.enum import OperatorType
    except ImportError:
        yield predicate
        return
    node = get_parsed_expr(predicate)
    if isinstance(node, BinaryExprNode) and node.op == OperatorType.AND:
        yield from _conjuncts(node.left.expr)
        yield from _conjuncts(node.right.expr)
    else:
        yield predicate


def _combine(expressions: list[pl.Expr]) -> pl.Expr | None:
    if not expressions:
        return None
    result = expressions[0]
    for expression in expressions[1:]:
        result = result & expression
    return result


def _partition(predicate: pl.Expr | None, accepts: Callable[[pl.Expr], bool]) -> tuple[pl.Expr | None, pl.Expr | None]:
    accepted, residual = [], []
    if predicate is not None:
        for expression in _conjuncts(predicate):
            (accepted if accepts(expression) else residual).append(expression)
    return _combine(accepted), _combine(residual)


def _read_columns(columns: list[str] | None, residual: pl.Expr | None) -> list[str] | None:
    if columns is None:
        return None
    return list(dict.fromkeys([*columns, *(residual.meta.root_names() if residual is not None else [])]))


def _data_filter(predicate: pl.Expr, schema: Mapping[str, pl.DataType | type[pl.DataType]]) -> dict[str, Any] | None:
    try:
        from polars_io_tools.io_sources.base import BinaryExprNode, ColumnNode, FunctionNode, LiteralNode, get_parsed_expr
        from polars_io_tools.io_sources.enum import BooleanFunctionType, OperatorType
    except ImportError:
        return None

    comparisons = {
        OperatorType.EQ: "eq",
        OperatorType.NOT_EQ: "ne",
        OperatorType.LT: "lt",
        OperatorType.LT_EQ: "le",
        OperatorType.GT: "gt",
        OperatorType.GT_EQ: "ge",
    }

    def value_matches(column, value):
        dtype = schema.get(column)
        if dtype == pl.Boolean:
            return type(value) is bool
        if dtype == pl.String:
            return type(value) is str
        bits = {pl.Int8: 8, pl.Int16: 16, pl.Int32: 32, pl.Int64: 64, pl.UInt8: 8, pl.UInt16: 16, pl.UInt32: 32, pl.UInt64: 64}.get(dtype)
        if bits is None or type(value) is not int:
            return False
        signed = dtype in {pl.Int8, pl.Int16, pl.Int32, pl.Int64}
        return -(2 ** (bits - 1)) <= value < 2 ** (bits - 1) if signed else 0 <= value < 2**bits

    def comparison(left, right, op):
        if isinstance(right, ColumnNode) and isinstance(left, LiteralNode):
            left, right = right, left
            op = {"eq": "eq", "ne": "ne", "lt": "gt", "le": "ge", "gt": "lt", "ge": "le"}[op]
        if isinstance(left, ColumnNode) and isinstance(right, LiteralNode) and value_matches(left.name, right.value):
            return {"op": "compare", "column": left.name, "comparison": op, "value": right.value}
        return None

    def translate(node):
        if isinstance(node, BinaryExprNode):
            if node.op in (OperatorType.AND, OperatorType.OR):
                children = [translate(node.left), translate(node.right)]
                if all(child is not None for child in children):
                    return {"op": "and" if node.op == OperatorType.AND else "or", "filters": children}
            elif node.op in comparisons:
                return comparison(node.left, node.right, comparisons[node.op])
        if isinstance(node, FunctionNode) and node.inputs and isinstance(node.inputs[0], ColumnNode):
            column = node.inputs[0].name
            if column not in schema:
                return None
            if node.function_type in (BooleanFunctionType.IS_NULL, BooleanFunctionType.IS_NOT_NULL):
                return {"op": "is_null" if node.function_type == BooleanFunctionType.IS_NULL else "is_not_null", "column": column}
            if node.function_type == BooleanFunctionType.IS_IN and len(node.inputs) == 2 and isinstance(node.inputs[1], LiteralNode):
                values = node.inputs[1].value
                if isinstance(values, list) and len(values) <= 4096 and all(value_matches(column, value) for value in values):
                    return {"op": "in", "column": column, "values": values}
            if node.function_type == BooleanFunctionType.IS_BETWEEN and len(node.inputs) == 3:
                closed = node.options.get("closed")
                if closed not in {"Both", "Left", "Right", "None"}:
                    return None
                lower = comparison(node.inputs[0], node.inputs[1], "ge" if closed in {"Both", "Left"} else "gt")
                upper = comparison(node.inputs[0], node.inputs[2], "le" if closed in {"Both", "Right"} else "lt")
                if lower is not None and upper is not None:
                    return {"op": "and", "filters": [lower, upper]}
        return None

    return translate(get_parsed_expr(predicate))


def _data_plan(predicate: pl.Expr | None, schema: Mapping[str, pl.DataType | type[pl.DataType]]) -> tuple[dict[str, Any] | None, pl.Expr | None]:
    filters = []

    def accepts(expression):
        translated = _data_filter(expression, schema)
        if translated is None:
            return False
        filters.append(translated)
        return True

    _, residual = _partition(predicate, accepts)
    return (filters[0] if len(filters) == 1 else {"op": "and", "filters": filters} if filters else None), residual
