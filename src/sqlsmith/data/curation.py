"""Execution-verified SFT, DPO, and GRPO dataset curation for Text-to-SQL."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot.errors import ParseError

from sqlsmith.data.bird import BirdExample
from sqlsmith.data.profile import make_default_token_counter
from sqlsmith.data.pruning import fit_schema_to_budget
from sqlsmith.data.schema import (
    DatabaseSchema,
    build_text_to_sql_messages,
    extract_db_schema,
)
from sqlsmith.data.splits import audit_leakage
from sqlsmith.eval.comparator import CompareMode, compare_results
from sqlsmith.eval.sandbox import execute_sql, extract_sql, validate_readonly_sql
from sqlsmith.eval.taxonomy import ErrorCategory, classify_error

_WS_RE = re.compile(r"\s+")

_HARD_NEGATIVE_CATEGORIES = frozenset(
    {
        ErrorCategory.COLUMN_COUNT_MISMATCH.value,
        ErrorCategory.COLUMNS_SWAPPED.value,
        ErrorCategory.EMPTY_RESULT.value,
        ErrorCategory.WRONG_RESULT_JOIN_OR_AGG.value,
    }
)
_MEDIUM_NEGATIVE_CATEGORIES = frozenset(
    {
        ErrorCategory.SCHEMA_LINK_ERROR.value,
        ErrorCategory.RUNTIME_ERROR.value,
        ErrorCategory.TIMEOUT.value,
    }
)


@dataclass(frozen=True, slots=True)
class CurationStats:
    """Summary metrics produced while verifying and formatting training examples."""

    raw_count: int
    deduped_count: int
    verified_ok: int
    dropped_execution_failed: int
    dropped_empty_sql: int
    dropped_over_budget: int
    empty_result_tagged: int
    non_readonly_ast_tagged: int
    prune_stage_counts: dict[str, int]
    failure_reasons: dict[str, int]


def canonicalize_sql(sql: str, *, dialect: str = "sqlite") -> str:
    """Canonicalize SQL for deduplication, falling back to whitespace folding."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        return ""
    try:
        return sqlglot.parse_one(cleaned, read=dialect).sql(dialect=dialect)
    except ParseError:
        return _WS_RE.sub(" ", cleaned).strip()


def format_sql_completion(sql: str) -> str:
    """Format an assistant SQL response matching SYSTEM_PROMPT_STRICT."""
    cleaned = sql.strip()
    return f"```sql\n{cleaned}\n```"


def verify_no_db_leakage(
    train: list[BirdExample],
    val: list[BirdExample],
    dev_test: list[BirdExample] | None = None,
) -> None:
    """Hard invariant raising ValueError if any ``db_id`` leaks across splits."""
    report = audit_leakage(train, val, dev_test)
    if report.has_db_leakage:
        raise ValueError(
            "Database leakage detected across splits: "
            f"train_val={report.train_val_db_overlap}, "
            f"train_test={report.train_test_db_overlap}, "
            f"val_test={report.val_test_db_overlap}"
        )


def curate_sft_dataset(
    examples: list[BirdExample],
    *,
    sample_rows: int = 3,
    max_prompt_tokens: int = 3584,
    timeout_seconds: float = 5.0,
    max_rows: int = 50_000,
    include_evidence: bool = True,
    strict_format: bool = True,
    drop_over_budget: bool = False,
    count_fn: Callable[[str], int] | None = None,
) -> tuple[list[dict[str, Any]], CurationStats]:
    """Deduplicate, execution-verify, schema-fit, and format SFT chat examples."""
    if count_fn is None:
        _, count_fn = make_default_token_counter()

    seen_keys: set[tuple[str, str, str]] = set()
    schema_cache: dict[str, DatabaseSchema] = {}
    records: list[dict[str, Any]] = []
    prune_counts: Counter[str] = Counter()
    failure_reasons: Counter[str] = Counter()

    deduped = 0
    dropped_empty_sql = 0
    dropped_exec = 0
    dropped_budget = 0
    empty_tagged = 0
    non_ro_tagged = 0

    for ex in examples:
        sql_clean = ex.sql.strip()
        if not sql_clean:
            dropped_empty_sql += 1
            continue

        norm_q = _WS_RE.sub(" ", ex.question.lower().strip())
        norm_sql = canonicalize_sql(sql_clean)
        dedup_key = (ex.db_id, norm_q, norm_sql)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        deduped += 1

        if not ex.db_path:
            dropped_exec += 1
            failure_reasons["missing_db_path"] += 1
            continue

        exec_res = execute_sql(
            ex.db_path,
            sql_clean,
            timeout_seconds=timeout_seconds,
            max_rows=max_rows,
            trust_gold=True,
        )
        if not exec_res.is_ok:
            dropped_exec += 1
            failure_reasons[exec_res.status.value] += 1
            continue

        is_empty_result = len(exec_res.rows) == 0
        if is_empty_result:
            empty_tagged += 1

        ast_check = validate_readonly_sql(sql_clean)
        if not ast_check.is_safe:
            non_ro_tagged += 1

        if ex.db_id not in schema_cache:
            schema_cache[ex.db_id] = extract_db_schema(
                ex.db_path,
                db_id=ex.db_id,
                sample_rows=sample_rows,
            )

        fitted = fit_schema_to_budget(
            schema_cache[ex.db_id],
            ex.question,
            evidence=ex.evidence if include_evidence else "",
            max_prompt_tokens=max_prompt_tokens,
            strict_format=strict_format,
            count_fn=count_fn,
        )
        if drop_over_budget and fitted.prompt_tokens > max_prompt_tokens:
            dropped_budget += 1
            continue

        prune_counts[fitted.prune_stage] += 1
        messages = build_text_to_sql_messages(
            fitted.schema_text,
            ex.question,
            evidence=ex.evidence if include_evidence else "",
            strict_format=strict_format,
        )
        completion = format_sql_completion(sql_clean)

        records.append(
            {
                "question_id": ex.question_id,
                "db_id": ex.db_id,
                "db_path": ex.db_path,
                "difficulty": ex.difficulty,
                "question": ex.question,
                "evidence": ex.evidence if include_evidence else "",
                "sql": sql_clean,
                "messages": [*messages, {"role": "assistant", "content": completion}],
                "prompt_messages": messages,
                "prompt_tokens": fitted.prompt_tokens,
                "prune_stage": fitted.prune_stage,
                "kept_tables": list(fitted.kept_tables),
                "dropped_tables": list(fitted.dropped_tables),
                "is_empty_result": is_empty_result,
                "readonly_ast_ok": ast_check.is_safe,
            }
        )

    stats = CurationStats(
        raw_count=len(examples),
        deduped_count=deduped,
        verified_ok=len(records),
        dropped_execution_failed=dropped_exec,
        dropped_empty_sql=dropped_empty_sql,
        dropped_over_budget=dropped_budget,
        empty_result_tagged=empty_tagged,
        non_readonly_ast_tagged=non_ro_tagged,
        prune_stage_counts=dict(prune_counts),
        failure_reasons=dict(failure_reasons),
    )
    return records, stats


def _negative_priority(category: str) -> int:
    # Lower number = higher training priority (hard semantic/projection errors first).
    if category == ErrorCategory.COLUMN_COUNT_MISMATCH.value:
        return 0
    if category == ErrorCategory.COLUMNS_SWAPPED.value:
        return 1
    if category in _HARD_NEGATIVE_CATEGORIES:
        return 2
    if category in _MEDIUM_NEGATIVE_CATEGORIES:
        return 3
    return 4


def build_dpo_pairs_from_rollouts(
    sft_records: list[dict[str, Any]],
    rollouts_by_qid: dict[str, list[str]],
    *,
    timeout_seconds: float = 5.0,
    max_rows: int = 50_000,
    compare_mode: CompareMode = "bird_set",
    max_pairs_per_question: int = 2,
    prefer_on_policy_chosen: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert execution-verified model rollouts into prioritized DPO preference pairs.

    Hard negatives (executable SQL with wrong columns/joins/aggregations) are ranked
    ahead of syntax/format failures so DPO directly targets Phase 1's top error buckets.
    """
    pairs: list[dict[str, Any]] = []
    rejected_cats: Counter[str] = Counter()
    on_policy_chosen_count = 0
    gold_fallback_chosen_count = 0
    hard_neg_count = 0
    skipped_no_negative = 0
    skipped_gold_failed = 0

    for rec in sft_records:
        qid = str(rec["question_id"])
        candidates = rollouts_by_qid.get(qid) or []
        if not candidates:
            continue

        db_path = rec["db_path"]
        gold_sql = rec["sql"]
        gold_res = execute_sql(
            db_path,
            gold_sql,
            timeout_seconds=timeout_seconds,
            max_rows=max_rows,
            trust_gold=True,
        )
        if not gold_res.is_ok:
            skipped_gold_failed += 1
            continue

        passing: list[tuple[str, str]] = []
        failing: list[tuple[int, str, str, str]] = []
        seen_sql: set[str] = set()

        for raw in candidates:
            pred_sql = extract_sql(raw)
            norm = canonicalize_sql(pred_sql) if pred_sql else raw.strip()
            if norm in seen_sql:
                continue
            seen_sql.add(norm)

            pred_res = execute_sql(
                db_path,
                pred_sql,
                timeout_seconds=timeout_seconds,
                max_rows=max_rows,
            )
            comp = compare_results(pred_res, gold_res, mode=compare_mode, gold_sql=gold_sql)
            cat = classify_error(pred_res, gold_res, comp)
            if cat == ErrorCategory.OK:
                passing.append((raw.strip(), pred_sql))
            elif cat != ErrorCategory.GOLD_FAILED:
                failing.append((_negative_priority(cat.value), cat.value, raw.strip(), pred_sql))

        if not failing:
            skipped_no_negative += 1
            continue

        if prefer_on_policy_chosen and passing:
            chosen_text, _ = passing[0]
            chosen_source = "on_policy"
        else:
            chosen_text = format_sql_completion(gold_sql)
            chosen_source = "gold"

        failing.sort(key=lambda item: item[0])
        seen_rejected: set[str] = set()
        added = 0
        for _, cat_value, raw_rej, rej_sql in failing:
            if added >= max_pairs_per_question:
                break
            if raw_rej == chosen_text or raw_rej in seen_rejected:
                continue
            seen_rejected.add(raw_rej)

            pairs.append(
                {
                    "question_id": qid,
                    "db_id": rec["db_id"],
                    "difficulty": rec.get("difficulty", "unknown"),
                    "prompt": rec["prompt_messages"],
                    "chosen": [{"role": "assistant", "content": chosen_text}],
                    "rejected": [{"role": "assistant", "content": raw_rej}],
                    "chosen_source": chosen_source,
                    "rejected_category": cat_value,
                    "rejected_sql": rej_sql,
                    "gold_sql": gold_sql,
                    "is_hard_negative": cat_value in _HARD_NEGATIVE_CATEGORIES,
                }
            )
            rejected_cats[cat_value] += 1
            if cat_value in _HARD_NEGATIVE_CATEGORIES:
                hard_neg_count += 1
            if chosen_source == "on_policy":
                on_policy_chosen_count += 1
            else:
                gold_fallback_chosen_count += 1
            added += 1

    total = len(pairs)
    summary = {
        "total_pairs": total,
        "on_policy_chosen": on_policy_chosen_count,
        "gold_fallback_chosen": gold_fallback_chosen_count,
        "hard_negative_pairs": hard_neg_count,
        "hard_negative_pct": (hard_neg_count / total * 100.0) if total else 0.0,
        "skipped_no_negative": skipped_no_negative,
        "skipped_gold_failed": skipped_gold_failed,
        "rejected_category_counts": dict(rejected_cats.most_common()),
    }
    return pairs, summary


def build_rl_prompt_records(sft_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert curated SFT records into verifiable-reward GRPO prompt rows."""
    return [
        {
            "question_id": rec["question_id"],
            "db_id": rec["db_id"],
            "db_path": rec["db_path"],
            "difficulty": rec.get("difficulty", "unknown"),
            "prompt": rec["prompt_messages"],
            "gold_sql": rec["sql"],
        }
        for rec in sft_records
    ]


def write_jsonl(records: list[dict[str, Any]], path: str | Path) -> Path:
    """Write a list of dicts to UTF-8 JSONL."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out
