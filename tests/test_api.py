"""Unit tests for Phase 5 FastAPI gateway, safe DDL validation, and side-by-side compare."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sqlsmith.api import SqlsmithService, create_app, validate_custom_ddl
from sqlsmith.eval import GenerationResponse


@pytest.fixture
def api_client(tmp_path: Path) -> TestClient:
    db_dir = tmp_path / "mini_shop"
    db_dir.mkdir()
    db_path = db_dir / "mini_shop.sqlite"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, price REAL);
            INSERT INTO products VALUES (1, 'Pen', 2.0), (2, 'Notebook', 8.5);
            """
        )
        conn.commit()
    finally:
        conn.close()

    call_counts = {"teacher": 0, "specialist": 0}

    def _teacher(messages):
        del messages
        call_counts["teacher"] += 1
        return GenerationResponse(
            text="```sql\nSELECT name, price FROM products ORDER BY price DESC\n```",
            input_tokens=200,
            output_tokens=20,
            latency_ms=420.0,
            model="fake-teacher",
        )

    def _specialist(messages):
        call_counts["specialist"] += 1
        last = messages[-1]["content"]
        # First pass intentionally returns a bad column so we verify +1 repair pass!
        if "previous query failed" not in last:
            return GenerationResponse(
                text="```sql\nSELECT wrong_col FROM products\n```",
                input_tokens=200,
                output_tokens=15,
                latency_ms=110.0,
                model="fake-specialist",
            )
        return GenerationResponse(
            text="```sql\nSELECT name, price FROM products ORDER BY price DESC\n```",
            input_tokens=240,
            output_tokens=20,
            latency_ms=120.0,
            model="fake-specialist",
        )

    service = SqlsmithService(
        db_root=tmp_path,
        generators={"teacher": _teacher, "specialist": _specialist},
    )
    return TestClient(create_app(service))


def test_validate_custom_ddl_allows_create_only() -> None:
    safe = validate_custom_ddl("CREATE TABLE t (id INT PRIMARY KEY, name TEXT);")
    assert "CREATE TABLE" in safe

    for bad in [
        "",
        "DROP TABLE users;",
        "CREATE TABLE t (id INT); DELETE FROM t;",
        "PRAGMA table_info(t);",
        "ATTACH DATABASE ':memory:' AS x;",
    ]:
        with pytest.raises(ValueError):
            validate_custom_ddl(bad)


def test_health_databases_and_schema(api_client: TestClient) -> None:
    health = api_client.get("/health").json()
    assert health["status"] == "ok"
    assert health["databases_loaded"] == 1
    assert health["teacher_configured"] is True
    assert health["specialist_configured"] is True

    dbs = api_client.get("/v1/databases").json()
    assert dbs == [{"db_id": "mini_shop", "table_count": 1, "tables": ["products"]}]

    schema = api_client.get("/v1/databases/mini_shop/schema").json()
    assert "CREATE TABLE products" in schema["schema_text"]
    assert api_client.get("/v1/databases/missing/schema").status_code == 404


def test_query_single_pass_and_repair_pass(api_client: TestClient) -> None:
    single = api_client.post(
        "/v1/query",
        json={"db_id": "mini_shop", "question": "List products", "provider": "specialist"},
    ).json()
    assert single["status"] == "runtime_error"
    assert single["repaired"] is False
    assert single["attempts"] == 1

    repaired = api_client.post(
        "/v1/query",
        json={
            "db_id": "mini_shop",
            "question": "List products",
            "provider": "specialist",
            "allow_repair": True,
        },
    ).json()
    assert repaired["status"] == "ok"
    assert repaired["repaired"] is True
    assert repaired["attempts"] == 2
    assert repaired["columns"] == ["name", "price"]
    assert repaired["rows"] == [["Notebook", 8.5], ["Pen", 2.0]]


def test_compare_side_by_side_and_custom_ddl(api_client: TestClient) -> None:
    cmp_res = api_client.post(
        "/v1/compare",
        json={"db_id": "mini_shop", "question": "List products", "allow_repair": True},
    ).json()
    assert cmp_res["exact_result_match"] is True
    assert cmp_res["teacher"]["status"] == "ok"
    assert cmp_res["specialist"]["repaired"] is True

    ddl_res = api_client.post(
        "/v1/compare",
        json={
            "custom_ddl": "CREATE TABLE widgets (id INT PRIMARY KEY, label TEXT);",
            "question": "Count widgets",
        },
    )
    assert ddl_res.status_code == 200
    assert ddl_res.json()["teacher"]["status"] == "ddl_only"

    bad_ddl = api_client.post(
        "/v1/query",
        json={"custom_ddl": "DROP TABLE products;", "question": "oops"},
    )
    assert bad_ddl.status_code == 400
