"""Core query, side-by-side comparison, safe custom-DDL, and self-repair service logic."""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from sqlsmith.api.models import (
    CompareResponse,
    DatabaseSummary,
    ModelAnswer,
    ProviderName,
)
from sqlsmith.data.schema import (
    build_text_to_sql_messages,
    extract_db_schema,
    render_schema_prompt,
)
from sqlsmith.eval.comparator import compare_results
from sqlsmith.eval.runner import (
    GenerationResponse,
    estimate_cost_usd,
    make_openai_compatible_generator,
)
from sqlsmith.eval.sandbox import ExecutionStatus, execute_sql, extract_sql

GeneratorFn = Callable[[list[dict[str, str]]], GenerationResponse]


def discover_databases(db_root: str | Path) -> dict[str, Path]:
    """Discover ``{db_id}/{db_id}.sqlite`` or ``{db_id}.sqlite`` files under ``db_root``."""
    root = Path(db_root)
    if not root.is_dir():
        return {}
    found: dict[str, Path] = {}
    for sqlite_file in sorted(root.rglob("*.sqlite")):
        if sqlite_file.is_file():
            found.setdefault(sqlite_file.stem, sqlite_file.resolve())
    return found


def summarize_database(db_id: str, db_path: Path) -> DatabaseSummary:
    schema = extract_db_schema(db_path, db_id=db_id, sample_rows=0)
    tables = [t.name for t in schema.tables]
    return DatabaseSummary(db_id=db_id, table_count=len(tables), tables=tables)


def validate_custom_ddl(ddl_text: str) -> str:
    """Ensure pasted custom DDL contains only CREATE TABLE statements (no DML/PRAGMA/ATTACH)."""
    cleaned = ddl_text.strip()
    if not cleaned:
        raise ValueError("Custom DDL is empty.")
    try:
        parsed = sqlglot.parse(cleaned, read="sqlite")
    except ParseError as exc:
        raise ValueError(f"Invalid SQLite DDL: {exc}") from exc

    statements = [s for s in parsed if s is not None]
    if not statements:
        raise ValueError("Custom DDL contains no SQL statements.")

    for stmt in statements:
        if not isinstance(stmt, exp.Create):
            raise ValueError(
                f"Only CREATE TABLE statements are allowed in custom DDL (got {type(stmt).__name__})."
            )
    return cleaned


def _json_safe_cell(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<BLOB {len(value)}B>"
    return value


def _build_repair_messages(
    base_messages: list[dict[str, str]],
    failed_sql: str,
    error_message: str,
) -> list[dict[str, str]]:
    return [
        *base_messages,
        {"role": "assistant", "content": f"```sql\n{failed_sql}\n```"},
        {
            "role": "user",
            "content": (
                f"The previous query failed with SQLite error:\n{error_message}\n\n"
                "Fix the query using exact table and column names from the schema above. "
                "Return ONLY one read-only SQLite query wrapped in ```sql ... ```."
            ),
        },
    ]


def build_default_provider_generators() -> dict[ProviderName, GeneratorFn | None]:
    """Build teacher (Gemini/OpenRouter) and specialist (vLLM/Modal) clients from env."""
    generators: dict[ProviderName, GeneratorFn | None] = {
        "teacher": None,
        "specialist": None,
    }
    try:
        generators["teacher"] = make_openai_compatible_generator(
            min_interval_seconds=0.0,
            max_retries=2,
            load_dotenv=True,
        )
    except Exception:
        generators["teacher"] = None

    vllm_url = os.environ.get("VLLM_BASE_URL", "").strip()
    vllm_model = os.environ.get("VLLM_MODEL", "sqlsmith").strip()
    vllm_key = os.environ.get("VLLM_API_KEY", "EMPTY").strip()
    if vllm_url:
        try:
            generators["specialist"] = make_openai_compatible_generator(
                base_url=vllm_url,
                api_key=vllm_key or "EMPTY",
                model=vllm_model,
                min_interval_seconds=0.0,
                max_retries=1,
                load_dotenv=False,
            )
        except Exception:
            generators["specialist"] = None
    return generators


class SqlsmithService:
    """Orchestrates schema inspection, read-only SQL execution, and provider comparison."""

    def __init__(
        self,
        *,
        db_root: str | Path = "data/raw/bird_dev/dev_databases",
        generators: dict[ProviderName, GeneratorFn | None] | None = None,
        teacher_prices_per_1m: tuple[float, float] = (0.15, 0.60),
        specialist_prices_per_1m: tuple[float, float] = (0.04, 0.16),
        timeout_seconds: float = 5.0,
    ) -> None:
        self.db_root = Path(db_root)
        self.databases = discover_databases(self.db_root)
        self.generators = (
            generators if generators is not None else build_default_provider_generators()
        )
        self.prices = {
            "teacher": teacher_prices_per_1m,
            "specialist": specialist_prices_per_1m,
        }
        self.timeout_seconds = timeout_seconds

    def list_databases(self) -> list[DatabaseSummary]:
        return [summarize_database(db_id, path) for db_id, path in sorted(self.databases.items())]

    def get_schema_text(self, db_id: str, *, sample_rows: int = 3) -> str:
        if db_id not in self.databases:
            raise KeyError(f"Unknown db_id: {db_id!r}")
        schema = extract_db_schema(self.databases[db_id], db_id=db_id, sample_rows=sample_rows)
        return render_schema_prompt(schema, include_sample_rows=sample_rows > 0)

    def resolve_schema_context(
        self,
        *,
        db_id: str | None,
        custom_ddl: str | None,
    ) -> tuple[str, str, Path | None]:
        if custom_ddl and custom_ddl.strip():
            safe_ddl = validate_custom_ddl(custom_ddl)
            return "custom_ddl", safe_ddl, None
        if not db_id:
            raise ValueError("Provide either db_id or custom_ddl.")
        schema_text = self.get_schema_text(db_id)
        return db_id, schema_text, self.databases[db_id]

    def run_provider(
        self,
        provider: ProviderName,
        messages: list[dict[str, str]],
        *,
        db_path: Path | None,
        allow_repair: bool = False,
        max_rows: int = 100,
    ) -> ModelAnswer:
        gen_fn = self.generators.get(provider)
        if gen_fn is None:
            return ModelAnswer(
                provider=provider,
                model="unconfigured",
                sql="",
                status="unconfigured",
                error=f"Provider {provider!r} is not configured. Set env vars and restart.",
            )

        in_price, out_price = self.prices[provider]
        gen = gen_fn(messages)
        total_in = gen.input_tokens
        total_out = gen.output_tokens
        total_lat = gen.latency_ms
        attempts = 1
        repaired = False

        if gen.error:
            return ModelAnswer(
                provider=provider,
                model=gen.model,
                sql="",
                status="api_error",
                error=gen.error,
                llm_latency_ms=total_lat,
            )

        pred_sql = extract_sql(gen.text)
        if db_path is None:
            cost = estimate_cost_usd(
                total_in,
                total_out,
                input_price_per_1m=in_price,
                output_price_per_1m=out_price,
            )
            return ModelAnswer(
                provider=provider,
                model=gen.model,
                sql=pred_sql,
                raw_output=gen.text,
                status="ddl_only",
                llm_latency_ms=total_lat,
                input_tokens=total_in,
                output_tokens=total_out,
                estimated_cost_usd=cost,
                estimated_usd_per_1k=cost * 1000.0,
            )

        exec_res = execute_sql(
            db_path,
            pred_sql,
            timeout_seconds=self.timeout_seconds,
            max_rows=max_rows,
        )

        # Optional +1 self-repair loop (strictly labeled via repaired=True, attempts=2).
        if (
            allow_repair
            and not exec_res.is_ok
            and exec_res.status in (ExecutionStatus.SYNTAX_ERROR, ExecutionStatus.RUNTIME_ERROR)
        ):
            repair_msgs = _build_repair_messages(messages, pred_sql, exec_res.error or "")
            repair_gen = gen_fn(repair_msgs)
            attempts = 2
            repaired = True
            total_in += repair_gen.input_tokens
            total_out += repair_gen.output_tokens
            total_lat += repair_gen.latency_ms
            if not repair_gen.error:
                gen = repair_gen
                pred_sql = extract_sql(repair_gen.text)
                exec_res = execute_sql(
                    db_path,
                    pred_sql,
                    timeout_seconds=self.timeout_seconds,
                    max_rows=max_rows,
                )

        cost = estimate_cost_usd(
            total_in,
            total_out,
            input_price_per_1m=in_price,
            output_price_per_1m=out_price,
        )
        return ModelAnswer(
            provider=provider,
            model=gen.model,
            sql=pred_sql,
            raw_output=gen.text,
            status=exec_res.status.value,
            error=exec_res.error,
            columns=list(exec_res.columns),
            rows=[[_json_safe_cell(cell) for cell in row] for row in exec_res.rows],
            truncated=exec_res.truncated,
            llm_latency_ms=total_lat,
            sql_elapsed_ms=exec_res.elapsed_ms,
            input_tokens=total_in,
            output_tokens=total_out,
            estimated_cost_usd=cost,
            estimated_usd_per_1k=cost * 1000.0,
            repaired=repaired,
            attempts=attempts,
        )

    def compare(
        self,
        *,
        question: str,
        db_id: str | None = None,
        custom_ddl: str | None = None,
        evidence: str = "",
        allow_repair: bool = False,
        max_rows: int = 100,
    ) -> CompareResponse:
        resolved_id, schema_text, db_path = self.resolve_schema_context(
            db_id=db_id,
            custom_ddl=custom_ddl,
        )
        messages = build_text_to_sql_messages(
            schema_text,
            question,
            evidence=evidence,
            strict_format=True,
        )

        with ThreadPoolExecutor(max_workers=2) as pool:
            t_fut = pool.submit(
                self.run_provider,
                "teacher",
                messages,
                db_path=db_path,
                allow_repair=allow_repair,
                max_rows=max_rows,
            )
            s_fut = pool.submit(
                self.run_provider,
                "specialist",
                messages,
                db_path=db_path,
                allow_repair=allow_repair,
                max_rows=max_rows,
            )
            teacher_ans = t_fut.result()
            specialist_ans = s_fut.result()

        exact_match: bool | None = None
        if (
            db_path is not None
            and teacher_ans.status == ExecutionStatus.OK.value
            and specialist_ans.status == ExecutionStatus.OK.value
        ):
            t_exec = execute_sql(
                db_path,
                teacher_ans.sql,
                timeout_seconds=self.timeout_seconds,
                max_rows=max_rows,
            )
            s_exec = execute_sql(
                db_path,
                specialist_ans.sql,
                timeout_seconds=self.timeout_seconds,
                max_rows=max_rows,
            )
            exact_match = compare_results(s_exec, t_exec, mode="bird_set").is_match

        return CompareResponse(
            db_id=resolved_id,
            question=question,
            evidence=evidence,
            teacher=teacher_ans,
            specialist=specialist_ans,
            exact_result_match=exact_match,
        )
