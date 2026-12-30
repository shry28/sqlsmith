"""Deterministic SQLite schema extraction and prompt formatting."""

from __future__ import annotations

import csv
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote


@dataclass(frozen=True, slots=True)
class ColumnDescription:
    """Optional human description metadata for a database column."""

    column_name: str
    description: str = ""
    value_description: str = ""


@dataclass(frozen=True, slots=True)
class TableSchema:
    """Extracted schema, foreign keys, sample rows, and metadata for one SQLite table."""

    name: str
    ddl: str
    columns: tuple[str, ...]
    foreign_keys: tuple[str, ...] = ()
    sample_rows: tuple[tuple[str, ...], ...] = ()
    descriptions: dict[str, ColumnDescription] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DatabaseSchema:
    """Complete extracted schema for a SQLite database."""

    db_id: str
    db_path: Path
    tables: tuple[TableSchema, ...]


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _sqlite_ro_uri(db_path: Path) -> str:
    return f"file:{quote(db_path.resolve().as_posix(), safe='/:')}?mode=ro"


def _format_cell(value: Any, max_chars: int = 80) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<BLOB {len(value)}B>"
    text = str(value).replace("\r", " ").replace("\n", " ")
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def _load_bird_descriptions(
    description_dir: Path | None,
    table_name: str,
) -> dict[str, ColumnDescription]:
    if description_dir is None or not description_dir.is_dir():
        return {}
    csv_path = description_dir / f"{table_name}.csv"
    if not csv_path.is_file():
        return {}

    raw_text: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            raw_text = csv_path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    if raw_text is None:
        return {}

    result: dict[str, ColumnDescription] = {}
    reader = csv.DictReader(raw_text.splitlines())
    for row in reader:
        col = (row.get("original_column_name") or row.get("column_name") or "").strip()
        if not col:
            continue
        desc = (row.get("column_description") or "").strip().replace("\n", " ")
        val_desc = (row.get("value_description") or "").strip().replace("\n", " ")
        if desc or val_desc:
            result[col.lower()] = ColumnDescription(
                column_name=col,
                description=desc,
                value_description=val_desc,
            )
    return result


def extract_db_schema(
    db_path: str | Path,
    *,
    db_id: str | None = None,
    sample_rows: int = 3,
    max_cell_chars: int = 80,
    timeout_seconds: float = 2.0,
    description_dir: str | Path | None = None,
) -> DatabaseSchema:
    """Extract deterministic DDL, foreign keys, and sample rows from a SQLite DB."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {path}")

    resolved_id = db_id or path.stem
    desc_path = Path(description_dir) if description_dir is not None else None
    if desc_path is None:
        candidate = path.parent / "database_description"
        if candidate.is_dir():
            desc_path = candidate

    conn = sqlite3.connect(_sqlite_ro_uri(path), uri=True, timeout=timeout_seconds)
    try:
        conn.execute("PRAGMA query_only = ON")
        table_rows = conn.execute(
            """
            SELECT name, sql
            FROM sqlite_master
            WHERE type = 'table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL
            ORDER BY name
            """
        ).fetchall()

        tables: list[TableSchema] = []
        for table_name, ddl in table_rows:
            quoted_table = _quote_ident(table_name)
            col_info = conn.execute(f"PRAGMA table_info({quoted_table})").fetchall()
            columns = tuple(str(row[1]) for row in col_info)

            fk_info = conn.execute(f"PRAGMA foreign_key_list({quoted_table})").fetchall()
            foreign_keys = tuple(
                f"{table_name}.{row[3]} -> {row[2]}.{row[4]}"
                for row in fk_info
                if row[2] and row[4]
            )

            samples: tuple[tuple[str, ...], ...] = ()
            if sample_rows > 0:
                deadline = time.monotonic() + timeout_seconds
                conn.set_progress_handler(
                    lambda d=deadline: 1 if time.monotonic() >= d else 0, 5000
                )
                try:
                    raw_samples = conn.execute(
                        f"SELECT * FROM {quoted_table} LIMIT ?",
                        (sample_rows,),
                    ).fetchall()
                    samples = tuple(
                        tuple(_format_cell(cell, max_chars=max_cell_chars) for cell in row)
                        for row in raw_samples
                    )
                except sqlite3.Error:
                    samples = ()
                finally:
                    conn.set_progress_handler(None, 0)

            descriptions = _load_bird_descriptions(desc_path, table_name)
            tables.append(
                TableSchema(
                    name=table_name,
                    ddl=str(ddl).strip(),
                    columns=columns,
                    foreign_keys=foreign_keys,
                    sample_rows=samples,
                    descriptions=descriptions,
                )
            )

        return DatabaseSchema(db_id=resolved_id, db_path=path, tables=tuple(tables))
    finally:
        conn.close()


def render_schema_prompt(
    schema: DatabaseSchema,
    *,
    include_sample_rows: bool = True,
    include_foreign_keys: bool = True,
    include_descriptions: bool = False,
) -> str:
    """Render a stable, cache-friendly schema prefix for a database."""
    parts: list[str] = [f"Database: {schema.db_id}"]

    for table in schema.tables:
        ddl = table.ddl if table.ddl.endswith(";") else f"{table.ddl};"
        block = [ddl]

        if include_descriptions and table.descriptions:
            desc_lines = []
            for col in table.columns:
                meta = table.descriptions.get(col.lower())
                if meta is None:
                    continue
                bits = [b for b in (meta.description, meta.value_description) if b]
                if bits:
                    desc_lines.append(f"-- {col}: {' | '.join(bits)}")
            if desc_lines:
                block.append("/* Column notes:\n" + "\n".join(desc_lines) + "\n*/")

        if include_sample_rows and table.sample_rows:
            header = " | ".join(table.columns)
            sample_lines = [" | ".join(row) for row in table.sample_rows]
            block.append(
                f"/* Sample rows ({len(sample_lines)}) from {table.name}:\n"
                f"{header}\n" + "\n".join(sample_lines) + "\n*/"
            )

        parts.append("\n".join(block))

    if include_foreign_keys:
        all_fks = [fk for table in schema.tables for fk in table.foreign_keys]
        if all_fks:
            parts.append("Foreign Keys:\n" + "\n".join(f"- {fk}" for fk in all_fks))

    return "\n\n".join(parts)


SYSTEM_PROMPT_STRICT = (
    "You are an expert SQLite database engineer. Given a database schema, optional domain "
    "evidence, and a natural language question, write ONE valid, read-only SQLite SELECT "
    "(or WITH ... SELECT) query that accurately answers the question. "
    "Use exact table and column names from the schema, handle NULLs and division-by-zero "
    "safely (use CAST AS REAL when computing ratios), and output ONLY the SQL inside a "
    "```sql ... ``` code block with no explanation."
)

SYSTEM_PROMPT_ZERO_SHOT = (
    "You are a helpful SQLite assistant. Write a SQLite query to answer the user's question "
    "based on the provided database schema."
)


def build_text_to_sql_messages(
    schema_text: str,
    question: str,
    *,
    evidence: str = "",
    strict_format: bool = True,
) -> list[dict[str, str]]:
    """Build chat messages with the stable schema prefix first for KV prefix caching."""
    system_prompt = SYSTEM_PROMPT_STRICT if strict_format else SYSTEM_PROMPT_ZERO_SHOT

    user_parts = [f"### Database Schema\n{schema_text}"]
    if evidence and evidence.strip():
        user_parts.append(f"### Evidence\n{evidence.strip()}")
    user_parts.append(f"### Question\n{question.strip()}")
    if strict_format:
        user_parts.append("Return only a single read-only SQLite query wrapped in ```sql ... ```.")

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]
