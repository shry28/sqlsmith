"""Evaluation sandbox, SQL extraction, canonical comparison, taxonomy, and runner."""

from sqlsmith.eval.comparator import ComparisonResult, compare_results
from sqlsmith.eval.runner import (
    GenerationResponse,
    estimate_cost_usd,
    make_openai_compatible_generator,
    render_baseline_markdown,
    run_evaluation,
)
from sqlsmith.eval.sandbox import (
    ExecutionResult,
    ExecutionStatus,
    ValidationResult,
    execute_sql,
    extract_sql,
    validate_readonly_sql,
)
from sqlsmith.eval.taxonomy import ErrorCategory, classify_error, summarize_eval_records

__all__ = [
    "ComparisonResult",
    "ErrorCategory",
    "ExecutionResult",
    "ExecutionStatus",
    "GenerationResponse",
    "ValidationResult",
    "classify_error",
    "compare_results",
    "estimate_cost_usd",
    "execute_sql",
    "extract_sql",
    "make_openai_compatible_generator",
    "render_baseline_markdown",
    "run_evaluation",
    "summarize_eval_records",
    "validate_readonly_sql",
]
