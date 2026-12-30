"""Canonical execution result comparator for Text-to-SQL evaluation."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from sqlsmith.eval.sandbox import ExecutionResult

CompareMode = Literal["bird_set", "bag"]
CanonicalCell = tuple[str, Any]
CanonicalRow = tuple[CanonicalCell, ...]


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    """Outcome of comparing a predicted execution result against gold."""

    is_match: bool
    reason: str
    mode: CompareMode
    pred_row_count: int
    gold_row_count: int
    order_checked: bool = False
    columns_swapped_match: bool = False
    truncated_warning: bool = False


def _canonicalize_value(
    value: Any,
    *,
    float_tol: float = 1e-6,
    strip_strings: bool = False,
) -> CanonicalCell:
    if value is None:
        return ("null", None)
    if isinstance(value, bool):
        return ("num", int(value))
    if isinstance(value, int):
        return ("num", value)
    if isinstance(value, (float, Decimal)):
        fval = float(value)
        if math.isnan(fval):
            return ("nan", "nan")
        if math.isinf(fval):
            return ("inf", 1 if fval > 0 else -1)
        nearest_int = round(fval)
        if math.isclose(fval, nearest_int, rel_tol=float_tol, abs_tol=float_tol):
            return ("num", nearest_int)
        return ("float", fval)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return ("bytes", bytes(value))
    if isinstance(value, str):
        return ("str", value.strip() if strip_strings else value)
    return ("other", str(value))


def _canonicalize_rows(
    rows: tuple[tuple[Any, ...], ...],
    *,
    float_tol: float = 1e-6,
    strip_strings: bool = False,
) -> list[CanonicalRow]:
    return [
        tuple(
            _canonicalize_value(cell, float_tol=float_tol, strip_strings=strip_strings)
            for cell in row
        )
        for row in rows
    ]


def _values_close(a: CanonicalCell, b: CanonicalCell, float_tol: float) -> bool:
    if a == b:
        return True
    kind_a, val_a = a
    kind_b, val_b = b
    if kind_a in ("num", "float") and kind_b in ("num", "float"):
        return math.isclose(float(val_a), float(val_b), rel_tol=float_tol, abs_tol=float_tol)
    return False


def _rows_close(a: CanonicalRow, b: CanonicalRow, float_tol: float) -> bool:
    if len(a) != len(b):
        return False
    return all(_values_close(ca, cb, float_tol) for ca, cb in zip(a, b, strict=True))


def _row_sort_key(row: CanonicalRow) -> tuple[tuple[int, str], ...]:
    type_rank = {
        "null": 0,
        "nan": 1,
        "inf": 2,
        "num": 3,
        "float": 3,
        "str": 4,
        "bytes": 5,
        "other": 6,
    }
    return tuple(
        (type_rank.get(kind, 9), repr(val) if kind != "float" else f"{val:.12g}")
        for kind, val in row
    )


def _cell_sort_key(cell: CanonicalCell) -> tuple[int, str]:
    return _row_sort_key((cell,))[0]


def _has_floats(rows: list[CanonicalRow]) -> bool:
    return any(kind == "float" for row in rows for kind, _ in row)


def _match_multiset_with_tol(
    pred_rows: list[CanonicalRow],
    gold_rows: list[CanonicalRow],
    float_tol: float,
) -> bool:
    if len(pred_rows) != len(gold_rows):
        return False
    remaining = list(gold_rows)
    for prow in pred_rows:
        matched_idx: int | None = None
        for idx, grow in enumerate(remaining):
            if _rows_close(prow, grow, float_tol):
                matched_idx = idx
                break
        if matched_idx is None:
            return False
        remaining.pop(matched_idx)
    return True


def _match_set_with_tol(
    pred_rows: list[CanonicalRow],
    gold_rows: list[CanonicalRow],
    float_tol: float,
) -> bool:
    pred_unique = list(dict.fromkeys(pred_rows))
    gold_unique = list(dict.fromkeys(gold_rows))
    pred_covered = all(
        any(_rows_close(prow, grow, float_tol) for grow in gold_unique) for prow in pred_unique
    )
    if not pred_covered:
        return False
    return all(
        any(_rows_close(grow, prow, float_tol) for prow in pred_unique) for grow in gold_unique
    )


def has_top_level_order_by(sql: str | None, *, dialect: str = "sqlite") -> bool:
    """Return True if the root SQL statement contains a top-level ORDER BY clause."""
    if not sql or not sql.strip():
        return False
    try:
        node = sqlglot.parse_one(sql, read=dialect)
    except ParseError:
        return False
    while isinstance(node, exp.Subquery) and node.this is not None:
        node = node.this
    return node.args.get("order") is not None


def _check_swapped_columns(
    pred_rows: list[CanonicalRow],
    gold_rows: list[CanonicalRow],
    *,
    mode: CompareMode,
    float_tol: float,
) -> bool:
    if not pred_rows or not gold_rows:
        return False
    if len(pred_rows[0]) <= 1 or len(pred_rows[0]) != len(gold_rows[0]):
        return False
    pred_sorted = [tuple(sorted(row, key=_cell_sort_key)) for row in pred_rows]
    gold_sorted = [tuple(sorted(row, key=_cell_sort_key)) for row in gold_rows]
    if mode == "bird_set":
        if set(pred_sorted) == set(gold_sorted):
            return True
        if _has_floats(pred_sorted) or _has_floats(gold_sorted):
            return _match_set_with_tol(pred_sorted, gold_sorted, float_tol)
        return False
    if Counter(pred_sorted) == Counter(gold_sorted):
        return True
    if _has_floats(pred_sorted) or _has_floats(gold_sorted):
        return _match_multiset_with_tol(pred_sorted, gold_sorted, float_tol)
    return False


def compare_results(
    pred: ExecutionResult,
    gold: ExecutionResult,
    *,
    mode: CompareMode = "bird_set",
    float_tol: float = 1e-6,
    strip_strings: bool = False,
    gold_sql: str | None = None,
    check_order_if_gold_orders: bool = False,
    dialect: str = "sqlite",
) -> ComparisonResult:
    """Compare predicted vs gold SQL execution results canonically.

    - ``bird_set`` matches official BIRD Execution Accuracy (unordered row set equality).
    - ``bag`` preserves row multiplicity (``Counter`` multiset equality).
    - When ``check_order_if_gold_orders=True`` and ``gold_sql`` has a top-level
      ``ORDER BY``, exact row ordering is required.
    - Non-OK execution results never match.
    """
    if mode not in ("bird_set", "bag"):
        raise ValueError(f"Unsupported compare mode: {mode!r}")

    truncated_warning = pred.truncated or gold.truncated
    pred_n = len(pred.rows)
    gold_n = len(gold.rows)

    if not gold.is_ok:
        return ComparisonResult(
            is_match=False,
            reason=f"gold_execution_failed:{gold.status.value}",
            mode=mode,
            pred_row_count=pred_n,
            gold_row_count=gold_n,
            truncated_warning=truncated_warning,
        )

    if not pred.is_ok:
        return ComparisonResult(
            is_match=False,
            reason=f"pred_execution_failed:{pred.status.value}",
            mode=mode,
            pred_row_count=pred_n,
            gold_row_count=gold_n,
            truncated_warning=truncated_warning,
        )

    if truncated_warning:
        return ComparisonResult(
            is_match=False,
            reason="result_truncated",
            mode=mode,
            pred_row_count=pred_n,
            gold_row_count=gold_n,
            truncated_warning=True,
        )

    pred_rows = _canonicalize_rows(pred.rows, float_tol=float_tol, strip_strings=strip_strings)
    gold_rows = _canonicalize_rows(gold.rows, float_tol=float_tol, strip_strings=strip_strings)

    order_required = check_order_if_gold_orders and has_top_level_order_by(
        gold_sql or gold.sql,
        dialect=dialect,
    )

    if order_required:
        if len(pred_rows) == len(gold_rows) and all(
            _rows_close(p, g, float_tol) for p, g in zip(pred_rows, gold_rows, strict=True)
        ):
            return ComparisonResult(
                is_match=True,
                reason="exact_ordered_match",
                mode=mode,
                pred_row_count=pred_n,
                gold_row_count=gold_n,
                order_checked=True,
            )
        unordered_match = (
            _match_multiset_with_tol(pred_rows, gold_rows, float_tol)
            if len(pred_rows) == len(gold_rows)
            else False
        )
        return ComparisonResult(
            is_match=False,
            reason="order_mismatch" if unordered_match else "value_mismatch",
            mode=mode,
            pred_row_count=pred_n,
            gold_row_count=gold_n,
            order_checked=True,
        )

    if mode == "bird_set":
        exact = set(pred_rows) == set(gold_rows)
        tol_match = (
            True
            if exact
            else (
                _match_set_with_tol(pred_rows, gold_rows, float_tol)
                if (_has_floats(pred_rows) or _has_floats(gold_rows))
                else False
            )
        )
    else:
        exact = Counter(pred_rows) == Counter(gold_rows)
        tol_match = (
            True
            if exact
            else (
                _match_multiset_with_tol(pred_rows, gold_rows, float_tol)
                if (_has_floats(pred_rows) or _has_floats(gold_rows))
                else False
            )
        )

    if tol_match:
        return ComparisonResult(
            is_match=True,
            reason="exact_match" if exact else "float_tolerance_match",
            mode=mode,
            pred_row_count=pred_n,
            gold_row_count=gold_n,
        )

    swapped = _check_swapped_columns(pred_rows, gold_rows, mode=mode, float_tol=float_tol)
    if pred_n == 0 and gold_n > 0:
        reason = "pred_empty_result"
    elif pred_rows and gold_rows and len(pred_rows[0]) != len(gold_rows[0]):
        reason = "column_count_mismatch"
    elif swapped:
        reason = "columns_swapped"
    elif pred_n != gold_n:
        reason = "row_count_mismatch"
    else:
        reason = "value_mismatch"

    return ComparisonResult(
        is_match=False,
        reason=reason,
        mode=mode,
        pred_row_count=pred_n,
        gold_row_count=gold_n,
        columns_swapped_match=swapped,
    )
