"""Read-only SQLite execution sandbox with sqlglot AST validation and hard timeouts."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import quote

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError


class ExecutionStatus(StrEnum):
    """Outcome categories for SQL validation and execution."""

    OK = "ok"
    EMPTY_SQL = "empty_sql"
    UNSAFE_SQL = "unsafe_sql"
    SYNTAX_ERROR = "syntax_error"
    RUNTIME_ERROR = "runtime_error"
    TIMEOUT = "timeout"
    DB_NOT_FOUND = "db_not_found"


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Result of read-only AST validation before execution."""

    status: ExecutionStatus
    sql: str
    error: str | None = None

    @property
    def is_safe(self) -> bool:
        return self.status == ExecutionStatus.OK


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Structured result returned by executing SQL in the sandbox."""

    status: ExecutionStatus
    columns: tuple[str, ...] = ()
    rows: tuple[tuple[Any, ...], ...] = ()
    truncated: bool = False
    elapsed_ms: float = 0.0
    error: str | None = None
    sql: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_ok(self) -> bool:
        return self.status == ExecutionStatus.OK


_ALLOWED_ROOT_NAMES = ("Select", "Union", "Intersect", "Except", "Subquery")
_ALLOWED_ROOT_TYPES: tuple[type[exp.Expression], ...] = tuple(
    t for name in _ALLOWED_ROOT_NAMES if (t := getattr(exp, name, None)) is not None
)

_FORBIDDEN_NODE_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Alter",
    "Create",
    "TruncateTable",
    "Pragma",
    "Attach",
    "Detach",
    "Command",
    "Transaction",
    "Commit",
    "Rollback",
    "Merge",
    "Grant",
    "Revoke",
    "Set",
    "Use",
    "LoadData",
    "Copy",
    "Replace",
    "Into",
)
_FORBIDDEN_NODE_TYPES: tuple[type[exp.Expression], ...] = tuple(
    t for name in _FORBIDDEN_NODE_NAMES if (t := getattr(exp, name, None)) is not None
)

_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "load_extension",
        "fts3_tokenizer",
        "writefile",
        "edit",
        "eval",
    }
)

_SQL_TAG_RE = re.compile(r"<sql>\s*(.*?)\s*</sql>", re.IGNORECASE | re.DOTALL)
_SQL_FENCE_RE = re.compile(r"```(?:sqlite|sql)\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```json\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_GENERIC_FENCE_RE = re.compile(r"```\s*(.*?)\s*```", re.DOTALL)
_EXPLAIN_PREFIX_RE = re.compile(r"^\s*EXPLAIN(?:\s+QUERY\s+PLAN)?\s+", re.IGNORECASE)


def _try_extract_json_sql(text: str) -> str | None:
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if isinstance(payload, dict):
        for key in ("sql", "query"):
            value = payload.get(key)
            if isinstance(value, str):
                return value.strip()
    return None


def extract_sql(raw: str) -> str:
    """Extract a SQL string from raw model output.

    Supports JSON envelopes (``{"sql": "..."}``), ``<sql>...</sql>`` tags,
    fenced code blocks, and bare SQL strings.
    """
    if not raw or not raw.strip():
        return ""

    text = raw.strip()

    if text.startswith("{"):
        extracted = _try_extract_json_sql(text)
        if extracted is not None:
            return extracted

    json_fence = _JSON_FENCE_RE.search(text)
    if json_fence:
        extracted = _try_extract_json_sql(json_fence.group(1).strip())
        if extracted is not None:
            return extracted

    sql_tag = _SQL_TAG_RE.search(text)
    if sql_tag:
        return sql_tag.group(1).strip()

    sql_fence = _SQL_FENCE_RE.search(text)
    if sql_fence:
        candidate = sql_fence.group(1).strip()
        return re.sub(
            r"^(?:sqlite|sql)\s+(?=(?:select\b|with\b|\())",
            "",
            candidate,
            count=1,
            flags=re.IGNORECASE,
        )

    generic_fence = _GENERIC_FENCE_RE.search(text)
    if generic_fence:
        candidate = generic_fence.group(1).strip()
        if candidate.lower().startswith(("select", "with", "(select")):
            return candidate

    return text


def _is_allowed_root(node: exp.Expression) -> bool:
    if isinstance(node, _ALLOWED_ROOT_TYPES):
        if isinstance(node, exp.Subquery) and node.this is not None:
            return _is_allowed_root(node.this)
        return True
    return False


def _find_forbidden_node_reason(root: exp.Expression) -> str | None:
    for node in root.walk():
        if _FORBIDDEN_NODE_TYPES and isinstance(node, _FORBIDDEN_NODE_TYPES):
            return f"Forbidden SQL operation: {type(node).__name__}"
        if isinstance(node, exp.Anonymous):
            fn_name = (node.name or "").lower()
            if fn_name in _FORBIDDEN_FUNCTIONS:
                return f"Forbidden SQL function: {fn_name}"
        elif isinstance(node, exp.Func):
            sql_name = getattr(node, "sql_name", None)
            if callable(sql_name):
                name = (sql_name() or "").lower()
                if name in _FORBIDDEN_FUNCTIONS:
                    return f"Forbidden SQL function: {name}"
    return None


def validate_readonly_sql(
    sql: str,
    *,
    dialect: str = "sqlite",
    allow_explain: bool = False,
) -> ValidationResult:
    """Validate that SQL is a single, read-only SELECT/WITH query via sqlglot AST."""
    cleaned = sql.strip() if sql else ""
    if not cleaned:
        return ValidationResult(ExecutionStatus.EMPTY_SQL, "", "SQL string is empty.")

    if allow_explain and (explain_match := _EXPLAIN_PREFIX_RE.match(cleaned)):
        inner_sql = cleaned[explain_match.end() :].strip()
        inner_res = validate_readonly_sql(inner_sql, dialect=dialect, allow_explain=False)
        if not inner_res.is_safe:
            return ValidationResult(
                inner_res.status,
                cleaned,
                f"EXPLAIN is only allowed on read-only SELECT/WITH queries ({inner_res.error}).",
            )
        return ValidationResult(ExecutionStatus.OK, cleaned, None)

    try:
        parsed = sqlglot.parse(cleaned, read=dialect)
    except ParseError as exc:
        return ValidationResult(
            ExecutionStatus.SYNTAX_ERROR,
            cleaned,
            f"SQL parse error: {exc}",
        )

    statements = [stmt for stmt in parsed if stmt is not None]
    if not statements:
        return ValidationResult(
            ExecutionStatus.EMPTY_SQL,
            cleaned,
            "SQL contains only comments or whitespace.",
        )

    if len(statements) > 1:
        return ValidationResult(
            ExecutionStatus.UNSAFE_SQL,
            cleaned,
            f"Multiple SQL statements are not allowed (found {len(statements)}).",
        )

    root = statements[0]
    if not _is_allowed_root(root):
        return ValidationResult(
            ExecutionStatus.UNSAFE_SQL,
            cleaned,
            f"Only read-only SELECT/WITH queries are allowed (got {type(root).__name__}).",
        )

    forbidden_reason = _find_forbidden_node_reason(root)
    if forbidden_reason is not None:
        return ValidationResult(ExecutionStatus.UNSAFE_SQL, cleaned, forbidden_reason)

    return ValidationResult(ExecutionStatus.OK, cleaned, None)


def _sqlite_ro_uri(db_path: Path) -> str:
    posix_path = db_path.resolve().as_posix()
    encoded = quote(posix_path, safe="/:")
    return f"file:{encoded}?mode=ro"


def _classify_sqlite_error(exc: sqlite3.Error) -> ExecutionStatus:
    msg = str(exc).lower()
    if "interrupted" in msg:
        return ExecutionStatus.TIMEOUT
    if "syntax error" in msg or "incomplete input" in msg:
        return ExecutionStatus.SYNTAX_ERROR
    return ExecutionStatus.RUNTIME_ERROR


def execute_sql(
    db_path: str | Path,
    sql: str,
    *,
    timeout_seconds: float = 5.0,
    max_rows: int = 1000,
    dialect: str = "sqlite",
    allow_explain: bool = False,
    trust_gold: bool = False,
    progress_steps: int = 10_000,
) -> ExecutionResult:
    """Execute SQL safely inside a read-only SQLite sandbox with a hard timeout.

    Parameters
    ----------
    db_path:
        Path to the target SQLite database file.
    sql:
        SQL query string to validate and execute.
    timeout_seconds:
        Hard wall-clock timeout enforced via SQLite's progress handler.
    max_rows:
        Maximum number of rows returned; sets ``truncated=True`` if exceeded.
    trust_gold:
        When ``True``, skips strict sqlglot AST parsing (for known-safe benchmark
        gold SQL that may use obscure SQLite syntax), while still enforcing read-only
        URI mode, ``PRAGMA query_only = ON``, hard timeout, and row capping.
    """
    path = Path(db_path)
    if not path.is_file():
        return ExecutionResult(
            status=ExecutionStatus.DB_NOT_FOUND,
            error=f"Database file not found: {path}",
            sql=sql or "",
        )

    cleaned = sql.strip() if sql else ""
    if not cleaned:
        return ExecutionResult(
            status=ExecutionStatus.EMPTY_SQL,
            error="SQL string is empty.",
            sql="",
        )

    if not trust_gold:
        validation = validate_readonly_sql(
            cleaned,
            dialect=dialect,
            allow_explain=allow_explain,
        )
        if not validation.is_safe:
            return ExecutionResult(
                status=validation.status,
                error=validation.error,
                sql=validation.sql,
            )
        cleaned = validation.sql

    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive.")
    if max_rows < 0:
        raise ValueError("max_rows must be non-negative.")

    uri = _sqlite_ro_uri(path)
    start = time.monotonic()
    deadline = start + timeout_seconds
    conn: sqlite3.Connection | None = None

    try:
        conn = sqlite3.connect(uri, uri=True, timeout=timeout_seconds, isolation_level=None)
        conn.execute("PRAGMA query_only = ON")

        def _timeout_guard() -> int:
            return 1 if time.monotonic() >= deadline else 0

        conn.set_progress_handler(_timeout_guard, progress_steps)

        cursor = conn.execute(cleaned)
        columns = tuple(desc[0] for desc in cursor.description) if cursor.description else ()
        fetched = cursor.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        rows = tuple(tuple(row) for row in fetched[:max_rows])
        elapsed_ms = (time.monotonic() - start) * 1000.0

        return ExecutionResult(
            status=ExecutionStatus.OK,
            columns=columns,
            rows=rows,
            truncated=truncated,
            elapsed_ms=elapsed_ms,
            sql=cleaned,
        )
    except sqlite3.Error as exc:
        elapsed_ms = (time.monotonic() - start) * 1000.0
        return ExecutionResult(
            status=_classify_sqlite_error(exc),
            elapsed_ms=elapsed_ms,
            error=str(exc),
            sql=cleaned,
        )
    finally:
        if conn is not None:
            conn.set_progress_handler(None, 0)
            conn.close()
