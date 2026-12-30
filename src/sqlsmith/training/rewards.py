"""Deterministic execution-based reward functions for verifiable RL (GRPO)."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlsmith.eval.comparator import CompareMode, compare_results
from sqlsmith.eval.sandbox import ExecutionResult, ExecutionStatus, execute_sql, extract_sql
from sqlsmith.eval.taxonomy import ErrorCategory, classify_error

_SQL_FENCE_PRESENT_RE = re.compile(r"```(?:sqlite|sql)\s+.*?\s*```", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True, slots=True)
class RewardWeights:
    """Component weights for verifiable Text-to-SQL RL rewards."""

    exact_match: float = 1.00
    executable_valid: float = 0.15
    column_count_match: float = 0.10
    format_fence: float = 0.10
    unsafe_penalty: float = -1.00


@dataclass(frozen=True, slots=True)
class RewardBreakdown:
    """Transparent component-level reward breakdown for a single SQL rollout."""

    total: float
    exact_match_score: float
    executable_score: float
    column_count_score: float
    format_score: float
    unsafe_penalty: float
    error_category: str
    pred_sql: str


def _has_clean_sql_fence(raw_text: str) -> bool:
    """Return True if output wraps SQL cleanly in a single fenced block."""
    if not raw_text:
        return False
    stripped = raw_text.strip()
    match = _SQL_FENCE_PRESENT_RE.fullmatch(stripped)
    return match is not None


def score_sql_completion(
    completion: str,
    *,
    db_path: str,
    gold_sql: str,
    gold_result: ExecutionResult | None = None,
    timeout_seconds: float = 5.0,
    max_rows: int = 50_000,
    compare_mode: CompareMode = "bird_set",
    weights: RewardWeights | None = None,
) -> RewardBreakdown:
    """Score one model completion using read-only SQLite execution verification.

    Design goals:
    - Hard negative penalty (``-1.0``) for unsafe/mutation SQL prevents policy drift.
    - Small format + executability + column-count shaping avoids zero-gradient plateaus
      on challenging queries and directly targets projection discipline (6.5% of Phase 1
      Gemini errors).
    - Exact canonical execution match dominates total reward.
    """
    w = weights or RewardWeights()
    pred_sql = extract_sql(completion)

    if gold_result is None:
        gold_result = execute_sql(
            db_path,
            gold_sql,
            timeout_seconds=timeout_seconds,
            max_rows=max_rows,
            trust_gold=True,
        )

    pred_result = execute_sql(
        db_path,
        pred_sql,
        timeout_seconds=timeout_seconds,
        max_rows=max_rows,
    )

    if pred_result.status == ExecutionStatus.UNSAFE_SQL:
        return RewardBreakdown(
            total=w.unsafe_penalty,
            exact_match_score=0.0,
            executable_score=0.0,
            column_count_score=0.0,
            format_score=0.0,
            unsafe_penalty=w.unsafe_penalty,
            error_category=ErrorCategory.BLOCKED_UNSAFE_SQL.value,
            pred_sql=pred_sql,
        )

    comp = compare_results(pred_result, gold_result, mode=compare_mode, gold_sql=gold_sql)
    cat = classify_error(pred_result, gold_result, comp)

    fmt_score = w.format_fence if _has_clean_sql_fence(completion) else 0.0
    exec_score = w.executable_valid if pred_result.is_ok else 0.0

    col_score = 0.0
    if pred_result.is_ok and gold_result.is_ok:
        if pred_result.rows and gold_result.rows:
            if len(pred_result.rows[0]) == len(gold_result.rows[0]):
                col_score = w.column_count_match
        elif len(pred_result.columns) == len(gold_result.columns) and pred_result.columns:
            col_score = w.column_count_match

    match_score = w.exact_match if comp.is_match else 0.0
    total = fmt_score + exec_score + col_score + match_score

    return RewardBreakdown(
        total=total,
        exact_match_score=match_score,
        executable_score=exec_score,
        column_count_score=col_score,
        format_score=fmt_score,
        unsafe_penalty=0.0,
        error_category=cat.value,
        pred_sql=pred_sql,
    )


def _completion_to_text(item: Any) -> str:
    """Normalize TRL string or chat-message completion payloads to plain text."""
    if isinstance(item, str):
        return item
    if isinstance(item, list) and item:
        last = item[-1]
        if isinstance(last, dict):
            return str(last.get("content") or "")
    if isinstance(item, dict):
        return str(item.get("content") or "")
    return str(item or "")


def make_grpo_reward_fn(
    *,
    timeout_seconds: float = 5.0,
    max_rows: int = 50_000,
    compare_mode: CompareMode = "bird_set",
    weights: RewardWeights | None = None,
) -> Callable[..., list[float]]:
    """Build a cached TRL ``GRPOTrainer``-compatible batch reward function."""
    gold_cache: dict[tuple[str, str], ExecutionResult] = {}

    def _reward_fn(
        completions: list[Any],
        db_path: list[str],
        gold_sql: list[str],
        **kwargs: Any,
    ) -> list[float]:
        del kwargs
        scores: list[float] = []
        for comp, db, g_sql in zip(completions, db_path, gold_sql, strict=True):
            cache_key = (db, g_sql)
            if cache_key not in gold_cache:
                gold_cache[cache_key] = execute_sql(
                    db,
                    g_sql,
                    timeout_seconds=timeout_seconds,
                    max_rows=max_rows,
                    trust_gold=True,
                )
            breakdown = score_sql_completion(
                _completion_to_text(comp),
                db_path=db,
                gold_sql=g_sql,
                gold_result=gold_cache[cache_key],
                timeout_seconds=timeout_seconds,
                max_rows=max_rows,
                compare_mode=compare_mode,
                weights=weights,
            )
            scores.append(breakdown.total)
        return scores

    _reward_fn.__name__ = "sqlsmith_execution_reward"
    return _reward_fn
