"""Unit tests for the read-only SQLite sandbox and SQL extractor."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from sqlsmith.eval import (
    ExecutionStatus,
    execute_sql,
    extract_sql,
    validate_readonly_sql,
)


@pytest.fixture
def sample_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "shop sample.sqlite"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE users (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                tier TEXT NOT NULL
            );
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id),
                amount REAL NOT NULL
            );
            INSERT INTO users (id, name, tier) VALUES
                (1, 'Alice', 'pro'),
                (2, 'Bob', 'free'),
                (3, 'Cara', 'pro');
            INSERT INTO orders (id, user_id, amount) VALUES
                (10, 1, 100.0),
                (11, 1, 50.5),
                (12, 2, 25.0),
                (13, 3, 200.0);
            """
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("SELECT 1", "SELECT 1"),
        ("```sql\nSELECT * FROM users;\n```", "SELECT * FROM users;"),
        ("Here is the query:\n```sqlite\nSELECT id FROM users\n```\nDone.", "SELECT id FROM users"),
        ("<sql>\nSELECT name FROM users\n</sql>", "SELECT name FROM users"),
        ('{"sql": "SELECT count(*) FROM orders"}', "SELECT count(*) FROM orders"),
        ('```json\n{"query": "SELECT 42"}\n```', "SELECT 42"),
        (
            "```\nWITH c AS (SELECT 1 AS x) SELECT x FROM c\n```",
            "WITH c AS (SELECT 1 AS x) SELECT x FROM c",
        ),
        ("```sql\nsql\nSELECT name FROM users\n```", "SELECT name FROM users"),
        ("   \n\t  ", ""),
    ],
)
def test_extract_sql_formats(raw: str, expected: str) -> None:
    assert extract_sql(raw) == expected


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1",
        "SELECT name FROM users WHERE tier = 'pro';",
        "WITH totals AS (SELECT user_id, SUM(amount) AS s FROM orders GROUP BY user_id) SELECT * FROM totals",
        "SELECT id FROM users UNION SELECT user_id FROM orders",
        "SELECT 'DROP TABLE users; --' AS safe_literal",
        "SELECT ';' AS semi_in_string",
        "(SELECT name FROM users LIMIT 1)",
    ],
)
def test_validate_readonly_allows_safe_queries(sql: str) -> None:
    result = validate_readonly_sql(sql)
    assert result.is_safe, result.error


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO users (id, name, tier) VALUES (9, 'Eve', 'free')",
        "UPDATE users SET tier = 'pro'",
        "DELETE FROM users WHERE id = 1",
        "DROP TABLE users",
        "ALTER TABLE users ADD COLUMN age INT",
        "CREATE TABLE evil (x INT)",
        "ATTACH DATABASE ':memory:' AS extra",
        "DETACH DATABASE main",
        "PRAGMA table_info(users)",
        "VACUUM",
        "REPLACE INTO users (id, name, tier) VALUES (1, 'X', 'Y')",
        "SELECT * FROM users; DROP TABLE users;",
        "SELECT load_extension('evil.so')",
        "WITH d AS (SELECT 1) DELETE FROM users",
        "SELECT 1; SELECT 2",
        "/* sneaky */ DELETE FROM orders",
    ],
)
def test_validate_readonly_blocks_unsafe_queries(sql: str) -> None:
    result = validate_readonly_sql(sql)
    assert result.status == ExecutionStatus.UNSAFE_SQL


def test_validate_readonly_empty_and_comments_only() -> None:
    assert validate_readonly_sql("").status == ExecutionStatus.EMPTY_SQL
    assert (
        validate_readonly_sql("-- just a comment\n/* block */").status == ExecutionStatus.EMPTY_SQL
    )


def test_validate_readonly_syntax_error() -> None:
    result = validate_readonly_sql("SELECT FROM (((")
    assert result.status == ExecutionStatus.SYNTAX_ERROR


def test_validate_readonly_explain_flag() -> None:
    assert validate_readonly_sql("EXPLAIN SELECT * FROM users").status == ExecutionStatus.UNSAFE_SQL
    assert validate_readonly_sql(
        "EXPLAIN SELECT * FROM users",
        allow_explain=True,
    ).is_safe
    assert validate_readonly_sql(
        "EXPLAIN QUERY PLAN SELECT * FROM users",
        allow_explain=True,
    ).is_safe
    assert (
        validate_readonly_sql(
            "EXPLAIN DELETE FROM users",
            allow_explain=True,
        ).status
        == ExecutionStatus.UNSAFE_SQL
    )
    assert (
        validate_readonly_sql(
            "EXPLAIN SELECT * FROM users; DROP TABLE users",
            allow_explain=True,
        ).status
        == ExecutionStatus.UNSAFE_SQL
    )


def test_execute_sql_valid_join_with_space_in_windows_path(sample_db: Path) -> None:
    res = execute_sql(
        sample_db,
        """
        SELECT u.name, SUM(o.amount) AS total_spent
        FROM users u
        JOIN orders o ON u.id = o.user_id
        WHERE u.tier = 'pro'
        GROUP BY u.name
        ORDER BY total_spent DESC
        """,
    )
    assert res.is_ok, res.error
    assert res.columns == ("name", "total_spent")
    assert res.rows == (("Cara", 200.0), ("Alice", 150.5))
    assert not res.truncated
    assert res.elapsed_ms >= 0.0


def test_execute_sql_timeout_triggers(sample_db: Path) -> None:
    heavy_sql = """
    WITH RECURSIVE cnt(x) AS (
        SELECT 1
        UNION ALL
        SELECT x + 1 FROM cnt WHERE x < 5000000
    )
    SELECT SUM(x) FROM cnt
    """
    res = execute_sql(sample_db, heavy_sql, timeout_seconds=0.05, progress_steps=1000)
    assert res.status == ExecutionStatus.TIMEOUT


def test_execute_sql_truncates_at_max_rows(sample_db: Path) -> None:
    res = execute_sql(sample_db, "SELECT id FROM orders ORDER BY id", max_rows=2)
    assert res.is_ok
    assert res.truncated is True
    assert res.rows == ((10,), (11,))


def test_execute_sql_blocks_mutation_and_leaves_db_intact(sample_db: Path) -> None:
    blocked = execute_sql(sample_db, "DELETE FROM users")
    assert blocked.status == ExecutionStatus.UNSAFE_SQL

    check = execute_sql(sample_db, "SELECT COUNT(*) FROM users")
    assert check.is_ok
    assert check.rows == ((3,),)


def test_execute_sql_runtime_error_and_missing_db(sample_db: Path, tmp_path: Path) -> None:
    missing_col = execute_sql(sample_db, "SELECT nonexistent_col FROM users")
    assert missing_col.status == ExecutionStatus.RUNTIME_ERROR

    missing_db = execute_sql(tmp_path / "does_not_exist.sqlite", "SELECT 1")
    assert missing_db.status == ExecutionStatus.DB_NOT_FOUND


def test_execute_sql_trust_gold_still_enforces_readonly(sample_db: Path) -> None:
    res = execute_sql(sample_db, "DELETE FROM users", trust_gold=True)
    assert res.status == ExecutionStatus.RUNTIME_ERROR
    assert res.error is not None and "readonly" in res.error.lower()
