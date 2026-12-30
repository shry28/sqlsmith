"""Automated error taxonomy classification and eval metric aggregation."""

from __future__ import annotations

from collections import Counter, defaultdict
from enum import StrEnum
from typing import Any

import numpy as np

from sqlsmith.eval.comparator import ComparisonResult
from sqlsmith.eval.sandbox import ExecutionResult, ExecutionStatus


class ErrorCategory(StrEnum):
    """Fine-grained failure categories driving Phase 2-3 training decisions."""

    OK = "ok"
    FORMAT_VIOLATION = "format_violation"
    BLOCKED_UNSAFE_SQL = "blocked_unsafe_sql"
    SYNTAX_ERROR = "syntax_error"
    SCHEMA_LINK_ERROR = "schema_link_error"
    TIMEOUT = "timeout"
    RUNTIME_ERROR = "runtime_error"
    EMPTY_RESULT = "empty_result"
    COLUMNS_SWAPPED = "columns_swapped"
    COLUMN_COUNT_MISMATCH = "column_count_mismatch"
    WRONG_RESULT_JOIN_OR_AGG = "wrong_result_join_or_agg"
    RESULT_TRUNCATED = "result_truncated"
    GOLD_FAILED = "gold_failed"
    API_ERROR = "api_error"


_SCHEMA_ERROR_MARKERS = (
    "no such table",
    "no such column",
    "ambiguous column name",
    "has no column named",
    "no such function",
)


def classify_error(
    pred: ExecutionResult | None,
    gold: ExecutionResult | None,
    comparison: ComparisonResult | None,
    *,
    api_error: str | None = None,
) -> ErrorCategory:
    """Classify a single evaluated prediction into one taxonomy bucket."""
    if api_error:
        return ErrorCategory.API_ERROR
    if gold is None or not gold.is_ok:
        return ErrorCategory.GOLD_FAILED
    if pred is None:
        return ErrorCategory.FORMAT_VIOLATION

    if comparison is not None and comparison.is_match:
        return ErrorCategory.OK

    status = pred.status
    if status == ExecutionStatus.EMPTY_SQL:
        return ErrorCategory.FORMAT_VIOLATION
    if status == ExecutionStatus.UNSAFE_SQL:
        return ErrorCategory.BLOCKED_UNSAFE_SQL
    if status == ExecutionStatus.SYNTAX_ERROR:
        return ErrorCategory.SYNTAX_ERROR
    if status == ExecutionStatus.TIMEOUT:
        return ErrorCategory.TIMEOUT
    if status == ExecutionStatus.RUNTIME_ERROR:
        msg = (pred.error or "").lower()
        if any(marker in msg for marker in _SCHEMA_ERROR_MARKERS):
            return ErrorCategory.SCHEMA_LINK_ERROR
        return ErrorCategory.RUNTIME_ERROR
    if status != ExecutionStatus.OK:
        return ErrorCategory.RUNTIME_ERROR

    if comparison is None:
        return ErrorCategory.WRONG_RESULT_JOIN_OR_AGG

    reason = comparison.reason
    if reason == "result_truncated":
        return ErrorCategory.RESULT_TRUNCATED
    if reason == "pred_empty_result":
        return ErrorCategory.EMPTY_RESULT
    if reason == "columns_swapped" or comparison.columns_swapped_match:
        return ErrorCategory.COLUMNS_SWAPPED
    if reason == "column_count_mismatch":
        return ErrorCategory.COLUMN_COUNT_MISMATCH
    return ErrorCategory.WRONG_RESULT_JOIN_OR_AGG


def summarize_eval_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall EX, valid-SQL rate, difficulty breakdown, latency, cost, and taxonomy."""
    n_total = len(records)
    if n_total == 0:
        return {
            "total": 0,
            "scorable": 0,
            "gold_failed": 0,
            "api_errors": 0,
            "execution_accuracy": 0.0,
            "valid_sql_rate": 0.0,
            "difficulty": {},
            "taxonomy": {},
            "latency_ms": {},
            "tokens": {"input": 0, "output": 0, "total": 0},
            "cost_usd": {"actual": 0.0, "per_1k_actual": 0.0, "ref_paid_per_1k": 0.0},
        }

    cat_counts: Counter[str] = Counter()
    diff_correct: defaultdict[str, int] = defaultdict(int)
    diff_total: defaultdict[str, int] = defaultdict(int)
    latencies: list[float] = []
    valid_sql = 0
    correct = 0
    scorable = 0
    gold_failed = 0
    api_errors = 0
    in_tok = 0
    out_tok = 0
    actual_cost = 0.0
    ref_paid_cost = 0.0

    for rec in records:
        category = str(rec.get("error_category", ErrorCategory.API_ERROR.value))
        cat_counts[category] += 1
        in_tok += int(rec.get("input_tokens") or 0)
        out_tok += int(rec.get("output_tokens") or 0)
        actual_cost += float(rec.get("cost_usd") or 0.0)
        ref_paid_cost += float(rec.get("ref_paid_cost_usd") or 0.0)

        lat = rec.get("llm_latency_ms")
        if lat is not None:
            latencies.append(float(lat))

        if category == ErrorCategory.GOLD_FAILED.value:
            gold_failed += 1
            continue
        if category == ErrorCategory.API_ERROR.value:
            api_errors += 1
            continue

        scorable += 1
        pred_status = rec.get("pred_status")
        if pred_status == ExecutionStatus.OK.value:
            valid_sql += 1

        is_match = bool(rec.get("is_match"))
        diff = str(rec.get("difficulty") or "unknown")
        diff_total[diff] += 1
        if is_match:
            correct += 1
            diff_correct[diff] += 1

    difficulty_stats = {
        diff: {
            "correct": diff_correct[diff],
            "total": diff_total[diff],
            "execution_accuracy": diff_correct[diff] / diff_total[diff],
        }
        for diff in sorted(diff_total)
    }

    taxonomy_stats = {
        cat: {"count": count, "pct": (count / n_total) * 100.0}
        for cat, count in cat_counts.most_common()
    }

    latency_stats: dict[str, float] = {}
    if latencies:
        arr = np.asarray(latencies, dtype=np.float64)
        latency_stats = {
            "mean": float(arr.mean()),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(arr.max()),
        }

    scale = 1000.0 / n_total
    return {
        "total": n_total,
        "scorable": scorable,
        "gold_failed": gold_failed,
        "api_errors": api_errors,
        "correct": correct,
        "execution_accuracy": (correct / scorable) if scorable else 0.0,
        "valid_sql_rate": (valid_sql / scorable) if scorable else 0.0,
        "difficulty": difficulty_stats,
        "taxonomy": taxonomy_stats,
        "latency_ms": latency_stats,
        "tokens": {"input": in_tok, "output": out_tok, "total": in_tok + out_tok},
        "cost_usd": {
            "actual": actual_cost,
            "per_1k_actual": actual_cost * scale,
            "ref_paid_total": ref_paid_cost,
            "ref_paid_per_1k": ref_paid_cost * scale,
        },
    }
