"""Unit tests for error taxonomy classification and resumable eval runner."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from sqlsmith.data import BirdExample
from sqlsmith.eval import (
    ErrorCategory,
    ExecutionResult,
    ExecutionStatus,
    GenerationResponse,
    classify_error,
    compare_results,
    estimate_cost_usd,
    render_baseline_markdown,
    run_evaluation,
)


@pytest.fixture
def eval_db(tmp_path: Path) -> list[BirdExample]:
    db_path = tmp_path / "tiny.sqlite"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, price REAL);
            INSERT INTO items VALUES (1, 'Pen', 2.0), (2, 'Book', 10.0);
            """
        )
        conn.commit()
    finally:
        conn.close()

    return [
        BirdExample(
            "q1", "tiny", "List item names", "", "SELECT name FROM items", "simple", str(db_path)
        ),
        BirdExample(
            "q2", "tiny", "Count items", "", "SELECT COUNT(*) FROM items", "moderate", str(db_path)
        ),
        BirdExample(
            "q3",
            "tiny",
            "Total price",
            "",
            "SELECT SUM(price) FROM items",
            "challenging",
            str(db_path),
        ),
    ]


def test_classify_error_buckets() -> None:
    gold = ExecutionResult(status=ExecutionStatus.OK, rows=(("Pen", 2.0),))
    assert classify_error(None, gold, None, api_error="429") == ErrorCategory.API_ERROR
    assert (
        classify_error(gold, ExecutionResult(status=ExecutionStatus.RUNTIME_ERROR), None)
        == ErrorCategory.GOLD_FAILED
    )
    assert (
        classify_error(ExecutionResult(status=ExecutionStatus.EMPTY_SQL), gold, None)
        == ErrorCategory.FORMAT_VIOLATION
    )
    assert (
        classify_error(ExecutionResult(status=ExecutionStatus.UNSAFE_SQL), gold, None)
        == ErrorCategory.BLOCKED_UNSAFE_SQL
    )
    assert (
        classify_error(ExecutionResult(status=ExecutionStatus.SYNTAX_ERROR), gold, None)
        == ErrorCategory.SYNTAX_ERROR
    )
    assert (
        classify_error(ExecutionResult(status=ExecutionStatus.TIMEOUT), gold, None)
        == ErrorCategory.TIMEOUT
    )
    assert (
        classify_error(
            ExecutionResult(status=ExecutionStatus.RUNTIME_ERROR, error="no such column: foo"),
            gold,
            None,
        )
        == ErrorCategory.SCHEMA_LINK_ERROR
    )

    swapped_pred = ExecutionResult(status=ExecutionStatus.OK, rows=((2.0, "Pen"),))
    swapped_comp = compare_results(swapped_pred, gold)
    assert classify_error(swapped_pred, gold, swapped_comp) == ErrorCategory.COLUMNS_SWAPPED

    empty_pred = ExecutionResult(status=ExecutionStatus.OK, rows=())
    assert (
        classify_error(empty_pred, gold, compare_results(empty_pred, gold))
        == ErrorCategory.EMPTY_RESULT
    )


def test_run_evaluation_checkpoints_and_resumes_skipping_completed(
    tmp_path: Path,
    eval_db: list[BirdExample],
) -> None:
    calls = 0

    def _first_pass(messages: list[dict[str, str]]) -> GenerationResponse:
        nonlocal calls
        calls += 1
        user_msg = messages[1]["content"]
        if "List item names" in user_msg:
            return GenerationResponse("```sql\nSELECT name FROM items\n```", 100, 12, 150.0, "mock")
        if "Count items" in user_msg:
            return GenerationResponse(
                "```sql\nSELECT missing_col FROM items\n```", 100, 12, 160.0, "mock"
            )
        return GenerationResponse("", 0, 0, 0.0, "mock", error="429 rate limit")

    out_path = tmp_path / "run.jsonl"
    _, s1 = run_evaluation(eval_db, _first_pass, out_path, run_name="mock_run", resume=True)
    assert calls == 3
    assert s1["correct"] == 1
    assert s1["api_errors"] == 1
    assert s1["scorable"] == 2

    # Second pass should skip q1 and q2 and retry only q3 (api_error).
    retry_calls = 0

    def _second_pass(messages: list[dict[str, str]]) -> GenerationResponse:
        nonlocal retry_calls
        retry_calls += 1
        assert "Total price" in messages[1]["content"]
        return GenerationResponse(
            "```sql\nSELECT SUM(price) FROM items\n```", 100, 14, 140.0, "mock"
        )

    _, s2 = run_evaluation(eval_db, _second_pass, out_path, run_name="mock_run", resume=True)
    assert retry_calls == 1
    assert s2["correct"] == 2
    assert s2["scorable"] == 3
    assert s2["api_errors"] == 0
    assert s2["taxonomy"]["schema_link_error"]["count"] == 1
    assert (out_path.with_suffix(".summary.json")).is_file()

    md = render_baseline_markdown([s2])
    assert "`mock_run`" in md
    assert "`schema_link_error`" in md
    assert json.loads(out_path.with_suffix(".summary.json").read_text())["correct"] == 2


def test_estimate_cost_usd() -> None:
    cost = estimate_cost_usd(1_800_000, 180_000, input_price_per_1m=0.15, output_price_per_1m=0.60)
    assert cost == pytest.approx(0.378)
