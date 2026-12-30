"""Evaluation sandbox, SQL extraction, and canonical result comparison."""

from sqlsmith.eval.comparator import ComparisonResult, compare_results
from sqlsmith.eval.sandbox import (
    ExecutionResult,
    ExecutionStatus,
    ValidationResult,
    execute_sql,
    extract_sql,
    validate_readonly_sql,
)

__all__ = [
    "ComparisonResult",
    "ExecutionResult",
    "ExecutionStatus",
    "ValidationResult",
    "compare_results",
    "execute_sql",
    "extract_sql",
    "validate_readonly_sql",
]
