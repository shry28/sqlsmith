"""Unit tests for FK-preserving schema pruning and execution-verified dataset curation."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from sqlsmith.data import (
    BirdExample,
    build_dpo_pairs_from_rollouts,
    build_rl_prompt_records,
    canonicalize_sql,
    curate_sft_dataset,
    extract_db_schema,
    fit_schema_to_budget,
    verify_no_db_leakage,
)


@pytest.fixture
def multi_table_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "company.sqlite"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE departments (
                dept_id INTEGER PRIMARY KEY,
                dept_name TEXT
            );
            CREATE TABLE employees (
                emp_id INTEGER PRIMARY KEY,
                dept_id INTEGER REFERENCES departments(dept_id),
                name TEXT,
                salary REAL
            );
            CREATE TABLE audit_logs (
                log_id INTEGER PRIMARY KEY,
                payload TEXT,
                extra_col_alpha TEXT,
                extra_col_beta TEXT,
                extra_col_gamma TEXT
            );
            INSERT INTO departments VALUES (1, 'Eng'), (2, 'Sales');
            INSERT INTO employees VALUES (10, 1, 'Alice', 120.0), (11, 2, 'Bob', 90.0);
            INSERT INTO audit_logs VALUES
                (100, 'unrelated log payload text alpha beta gamma delta', 'a', 'b', 'c'),
                (101, 'second unrelated log payload text alpha beta gamma', 'x', 'y', 'z');
            """
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def test_fit_schema_to_budget_graceful_cascade_and_fk_closure(multi_table_db: Path) -> None:
    schema = extract_db_schema(multi_table_db, db_id="company", sample_rows=2)
    char_counter = lambda s: len(s)  # noqa: E731

    full = fit_schema_to_budget(
        schema,
        "List employee names",
        max_prompt_tokens=10_000,
        count_fn=char_counter,
    )
    assert full.prune_stage == "full"
    assert full.dropped_tables == ()

    # Tight budget fits 2 tables (DDL + 1-hop FK) but forces dropping unrelated audit_logs.
    tight = fit_schema_to_budget(
        schema,
        "List employee names",
        max_prompt_tokens=1150,
        count_fn=char_counter,
    )
    assert tight.prune_stage == "fk_table_pruned"
    assert "employees" in tight.kept_tables
    assert "departments" in tight.kept_tables  # 1-hop FK neighbor preserved!
    assert "audit_logs" in tight.dropped_tables


def test_canonicalize_sql_normalizes_whitespace_and_semicolon() -> None:
    assert canonicalize_sql("SELECT  a,b  FROM t;") == canonicalize_sql("select a, b from t")


def test_verify_no_db_leakage_raises_on_overlap() -> None:
    a = BirdExample("1", "shared_db", "Q1", "", "SELECT 1")
    b = BirdExample("2", "shared_db", "Q2", "", "SELECT 2")
    with pytest.raises(ValueError, match="Database leakage detected"):
        verify_no_db_leakage([a], [b])


def test_curate_sft_dataset_dedups_verifies_and_tags(multi_table_db: Path) -> None:
    examples = [
        BirdExample(
            "q1",
            "company",
            "List names",
            "",
            "SELECT name FROM employees",
            "simple",
            str(multi_table_db),
        ),
        # Duplicate after canonicalization
        BirdExample(
            "q1_dup",
            "company",
            "list   names",
            "",
            "select name from employees;",
            "simple",
            str(multi_table_db),
        ),
        # Broken SQL should be dropped
        BirdExample(
            "q_bad",
            "company",
            "Bad query",
            "",
            "SELECT no_col FROM employees",
            "simple",
            str(multi_table_db),
        ),
        # Valid SQL returning 0 rows should be kept and tagged
        BirdExample(
            "q_empty",
            "company",
            "High earners",
            "",
            "SELECT name FROM employees WHERE salary > 9999",
            "moderate",
            str(multi_table_db),
        ),
    ]
    records, stats = curate_sft_dataset(examples, max_prompt_tokens=4096)
    assert stats.raw_count == 4
    assert stats.deduped_count == 3
    assert stats.verified_ok == 2
    assert stats.dropped_execution_failed == 1
    assert stats.empty_result_tagged == 1
    assert records[0]["messages"][-1]["role"] == "assistant"
    assert records[0]["messages"][-1]["content"].startswith("```sql\n")

    rl_rows = build_rl_prompt_records(records)
    assert len(rl_rows) == 2
    assert rl_rows[0]["gold_sql"] == "SELECT name FROM employees"


def test_build_dpo_pairs_prioritizes_hard_negatives_and_on_policy_chosen(
    multi_table_db: Path,
) -> None:
    examples = [
        BirdExample(
            "q1",
            "company",
            "List employee names",
            "",
            "SELECT name FROM employees",
            "simple",
            str(multi_table_db),
        ),
    ]
    sft_records, _ = curate_sft_dataset(examples, max_prompt_tokens=4096)

    rollouts = {
        "q1": [
            # Syntax error (easy negative — lowest priority)
            "```sql\nSELECT FROM ((\n```",
            # Wrong rows / extra column (hard negative — highest priority!)
            "```sql\nSELECT emp_id, name FROM employees\n```",
            # Valid on-policy passing query (should be preferred as chosen!)
            "```sql\nSELECT e.name FROM employees e\n```",
            # Wrong result agg/filter (hard negative — second priority)
            "```sql\nSELECT name FROM employees WHERE salary > 100\n```",
        ]
    }
    pairs, summary = build_dpo_pairs_from_rollouts(
        sft_records,
        rollouts,
        max_pairs_per_question=2,
        prefer_on_policy_chosen=True,
    )
    assert summary["total_pairs"] == 2
    assert summary["on_policy_chosen"] == 2
    assert summary["hard_negative_pairs"] == 2
    assert pairs[0]["rejected_category"] == "column_count_mismatch"
    assert "SELECT e.name" in pairs[0]["chosen"][0]["content"]
    assert pairs[1]["rejected_category"] == "wrong_result_join_or_agg"
