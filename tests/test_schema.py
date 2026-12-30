"""Unit tests for deterministic SQLite schema extraction and prompt formatting."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from sqlsmith.data import (
    build_text_to_sql_messages,
    extract_db_schema,
    render_schema_prompt,
)


@pytest.fixture
def demo_db(tmp_path: Path) -> Path:
    db_dir = tmp_path / "demo_shop"
    desc_dir = db_dir / "database_description"
    desc_dir.mkdir(parents=True)
    db_path = db_dir / "demo_shop.sqlite"

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE accounts (
                id INTEGER PRIMARY KEY,
                name TEXT,
                note TEXT,
                avatar BLOB
            );
            CREATE TABLE invoices (
                id INTEGER PRIMARY KEY,
                account_id INTEGER REFERENCES accounts(id),
                amount REAL
            );
            INSERT INTO accounts VALUES (1, 'Alice', 'line1\nline2 ' || printf('%0100d', 0), X'010203');
            INSERT INTO accounts VALUES (2, NULL, 'ok', NULL);
            INSERT INTO invoices VALUES (10, 1, 99.5);
            """
        )
        conn.commit()
    finally:
        conn.close()

    (desc_dir / "accounts.csv").write_text(
        "original_column_name,column_description,value_description\n"
        "name,Account holder display name,Non-empty for active users\n",
        encoding="utf-8-sig",
    )
    return db_path


def test_extract_and_render_schema_deterministic_and_truncated(demo_db: Path) -> None:
    schema = extract_db_schema(demo_db, db_id="demo_shop", sample_rows=2, max_cell_chars=25)
    assert [t.name for t in schema.tables] == ["accounts", "invoices"]
    assert schema.tables[1].foreign_keys == ("invoices.account_id -> accounts.id",)

    rendered = render_schema_prompt(schema, include_sample_rows=True, include_descriptions=True)
    assert "Database: demo_shop" in rendered
    assert "Foreign Keys:\n- invoices.account_id -> accounts.id" in rendered
    assert "Account holder display name" in rendered
    assert "<BLOB 3B>" in rendered
    assert "NULL" in rendered
    assert "..." in rendered
    assert "line1 line2" in rendered


def test_messages_place_schema_prefix_first_for_kv_caching(demo_db: Path) -> None:
    schema = extract_db_schema(demo_db, db_id="demo_shop", sample_rows=1)
    schema_text = render_schema_prompt(schema)
    m1 = build_text_to_sql_messages(schema_text, "How many accounts?", evidence="All rows.")
    m2 = build_text_to_sql_messages(schema_text, "Total invoice amount?", evidence="")

    assert m1[0]["role"] == "system"
    assert m1[1]["content"].startswith(f"### Database Schema\n{schema_text}")
    assert m2[1]["content"].startswith(f"### Database Schema\n{schema_text}")
    assert "### Evidence\nAll rows." in m1[1]["content"]
    assert "### Evidence" not in m2[1]["content"]
