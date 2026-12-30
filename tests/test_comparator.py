"""Unit tests for canonical SQL execution result comparison."""

from __future__ import annotations

from sqlsmith.eval import ExecutionResult, ExecutionStatus, compare_results


def _ok(
    rows: tuple[tuple[object, ...], ...],
    columns: tuple[str, ...] = (),
    sql: str = "",
    *,
    truncated: bool = False,
) -> ExecutionResult:
    return ExecutionResult(
        status=ExecutionStatus.OK,
        columns=columns,
        rows=rows,
        sql=sql,
        truncated=truncated,
    )


def test_compare_ignores_column_aliases_and_row_order_in_bird_set() -> None:
    gold = _ok((("Alice", 10), ("Bob", 20)), columns=("name", "cnt"))
    pred = _ok((("Bob", 20), ("Alice", 10)), columns=("user_name", "total"))
    res = compare_results(pred, gold, mode="bird_set")
    assert res.is_match
    assert res.reason == "exact_match"


def test_compare_bird_set_vs_bag_duplicates() -> None:
    gold = _ok((("a",), ("a",), ("b",)))
    pred = _ok((("a",), ("b",)))
    assert compare_results(pred, gold, mode="bird_set").is_match is True
    bag_res = compare_results(pred, gold, mode="bag")
    assert bag_res.is_match is False
    assert bag_res.reason == "row_count_mismatch"


def test_compare_int_float_and_bool_equivalence() -> None:
    gold = _ok(((3, 1.0, 1),))
    pred = _ok(((3.0, 1.0000002, True),))
    assert compare_results(pred, gold, float_tol=1e-6).is_match is True


def test_compare_float_boundary_tolerance() -> None:
    # Straddles rounding boundary yet sits within relative/abs tolerance
    gold = _ok(((1.2345674,),))
    pred = _ok(((1.2345676,),))
    res = compare_results(pred, gold, float_tol=1e-6)
    assert res.is_match is True
    assert res.reason == "float_tolerance_match"


def test_compare_handles_nulls_and_swapped_columns_diagnostic() -> None:
    gold = _ok(((None, "Alice"), (2, "Bob")))
    pred = _ok((("Alice", None), ("Bob", 2)))
    res = compare_results(pred, gold)
    assert res.is_match is False
    assert res.columns_swapped_match is True
    assert res.reason == "columns_swapped"


def test_compare_order_by_enforcement() -> None:
    gold = _ok(
        (("Cara", 200), ("Alice", 150)),
        sql="SELECT name, total FROM t ORDER BY total DESC",
    )
    wrong_order = _ok((("Alice", 150), ("Cara", 200)))

    assert compare_results(wrong_order, gold, check_order_if_gold_orders=False).is_match is True
    ordered_res = compare_results(wrong_order, gold, check_order_if_gold_orders=True)
    assert ordered_res.is_match is False
    assert ordered_res.order_checked is True
    assert ordered_res.reason == "order_mismatch"

    # Subquery ORDER BY alone should not force outer ordering
    subq_gold = _ok(
        (("Cara", 200), ("Alice", 150)),
        sql="SELECT name, total FROM (SELECT name, total FROM t ORDER BY total DESC) sub",
    )
    assert compare_results(wrong_order, subq_gold, check_order_if_gold_orders=True).is_match is True


def test_compare_non_ok_and_truncated_never_match() -> None:
    gold = _ok(((1,),))
    err = ExecutionResult(status=ExecutionStatus.SYNTAX_ERROR, error="bad sql")
    assert compare_results(err, gold).is_match is False
    assert compare_results(err, gold).reason == "pred_execution_failed:syntax_error"
    assert compare_results(gold, err).reason == "gold_execution_failed:syntax_error"

    trunc = _ok(((1,),), truncated=True)
    trunc_res = compare_results(trunc, gold)
    assert trunc_res.is_match is False
    assert trunc_res.truncated_warning is True
    assert trunc_res.reason == "result_truncated"


def test_compare_empty_and_column_count_mismatch() -> None:
    gold = _ok((("Alice", 10),))
    empty = _ok(())
    assert compare_results(empty, gold).reason == "pred_empty_result"
    assert compare_results(empty, empty).is_match is True

    wrong_cols = _ok((("Alice",),))
    assert compare_results(wrong_cols, gold).reason == "column_count_mismatch"


def test_compare_strip_strings_option() -> None:
    gold = _ok((("Alice",),))
    pred = _ok((("  Alice ",),))
    assert compare_results(pred, gold, strip_strings=False).is_match is False
    assert compare_results(pred, gold, strip_strings=True).is_match is True
