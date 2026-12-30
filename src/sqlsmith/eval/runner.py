"""Resumable OpenAI-compatible evaluation harness for Text-to-SQL baselines."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sqlsmith.data.bird import BirdExample
from sqlsmith.data.schema import (
    DatabaseSchema,
    build_text_to_sql_messages,
    extract_db_schema,
    render_schema_prompt,
)
from sqlsmith.eval.comparator import CompareMode, compare_results
from sqlsmith.eval.sandbox import ExecutionResult, execute_sql, extract_sql
from sqlsmith.eval.taxonomy import ErrorCategory, classify_error, summarize_eval_records


@dataclass(frozen=True, slots=True)
class GenerationResponse:
    """Normalized LLM generation output with latency and token telemetry."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""
    error: str | None = None


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    *,
    input_price_per_1m: float = 0.0,
    output_price_per_1m: float = 0.0,
) -> float:
    """Estimate USD cost for a single generation call."""
    return (input_tokens * input_price_per_1m + output_tokens * output_price_per_1m) / 1_000_000.0


def _is_retryable_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status in (408, 429, 500, 502, 503, 504):
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "429",
            "rate limit",
            "resource_exhausted",
            "timeout",
            "temporarily unavailable",
            "503",
        )
    )


def make_openai_compatible_generator(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
    timeout_seconds: float = 60.0,
    max_retries: int = 5,
    min_interval_seconds: float = 0.0,
    load_dotenv: bool = True,
) -> Callable[[list[dict[str, str]]], GenerationResponse]:
    """Create a rate-limit-aware OpenAI-compatible chat generator.

    Works with Gemini Free Tier, OpenRouter, OpenAI, DeepSeek, and vLLM servers
    without logging or printing secret API keys.
    """
    if load_dotenv:
        try:
            from dotenv import load_dotenv as _load_dotenv

            _load_dotenv()
        except ImportError:
            pass

    from openai import OpenAI

    resolved_base_url = base_url or os.environ.get("TEACHER_API_BASE_URL")
    resolved_api_key = api_key or os.environ.get("TEACHER_API_KEY")
    resolved_model = model or os.environ.get("TEACHER_MODEL")

    if not resolved_api_key or "your_" in resolved_api_key:
        raise ValueError("TEACHER_API_KEY is missing or still set to a placeholder in .env.")
    if not resolved_model:
        raise ValueError("Model name is missing; pass model= or set TEACHER_MODEL in .env.")

    client = OpenAI(
        api_key=resolved_api_key,
        base_url=resolved_base_url,
        timeout=timeout_seconds,
        max_retries=0,  # Handle retries explicitly for free-tier pacing.
    )

    last_call_ts = 0.0

    def _generate(messages: list[dict[str, str]]) -> GenerationResponse:
        nonlocal last_call_ts
        if min_interval_seconds > 0:
            wait = min_interval_seconds - (time.monotonic() - last_call_ts)
            if wait > 0:
                time.sleep(wait)

        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            t0 = time.monotonic()
            try:
                last_call_ts = t0
                resp = client.chat.completions.create(
                    model=resolved_model,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                choice = resp.choices[0].message.content or ""
                usage = resp.usage
                return GenerationResponse(
                    text=choice,
                    input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                    output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                    latency_ms=elapsed_ms,
                    model=resolved_model,
                )
            except Exception as exc:
                last_err = exc
                if attempt >= max_retries or not _is_retryable_error(exc):
                    break
                backoff = min(60.0, (2.0**attempt) * 2.0)
                time.sleep(backoff)

        return GenerationResponse(
            text="",
            latency_ms=0.0,
            model=resolved_model,
            error=f"{type(last_err).__name__}: {last_err}",
        )

    return _generate


def _load_completed_records(output_path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not output_path.is_file():
        return done
    with output_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            qid = str(rec.get("question_id", ""))
            # Retry previous transient API errors on resume.
            if qid and rec.get("error_category") != ErrorCategory.API_ERROR.value:
                done[qid] = rec
    return done


def run_evaluation(
    examples: list[BirdExample],
    generator: Callable[[list[dict[str, str]]], GenerationResponse],
    output_jsonl: str | Path,
    *,
    run_name: str,
    strict_format: bool = True,
    include_evidence: bool = True,
    include_sample_rows: bool = True,
    include_descriptions: bool = False,
    sample_rows: int = 3,
    timeout_seconds: float = 5.0,
    max_rows: int = 1000,
    compare_mode: CompareMode = "bird_set",
    input_price_per_1m: float = 0.0,
    output_price_per_1m: float = 0.0,
    ref_paid_input_per_1m: float = 0.15,
    ref_paid_output_per_1m: float = 0.60,
    resume: bool = True,
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run resumable single-pass evaluation and checkpoint every row to JSONL."""
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    completed = _load_completed_records(out_path) if resume else {}
    schema_cache: dict[str, DatabaseSchema] = {}
    schema_text_cache: dict[str, str] = {}
    gold_cache: dict[tuple[str, str], ExecutionResult] = {}

    records: list[dict[str, Any]] = []
    mode = "a" if (resume and out_path.is_file()) else "w"
    total = len(examples)

    with out_path.open(mode, encoding="utf-8") as fh:
        for idx, ex in enumerate(examples, start=1):
            if ex.question_id in completed:
                rec = completed[ex.question_id]
                records.append(rec)
                if progress_callback:
                    progress_callback(idx, total, rec)
                continue

            if not ex.db_path:
                raise ValueError(f"Example {ex.question_id!r} has empty db_path.")

            if ex.db_id not in schema_text_cache:
                schema = extract_db_schema(ex.db_path, db_id=ex.db_id, sample_rows=sample_rows)
                schema_cache[ex.db_id] = schema
                schema_text_cache[ex.db_id] = render_schema_prompt(
                    schema,
                    include_sample_rows=include_sample_rows,
                    include_descriptions=include_descriptions,
                )

            messages = build_text_to_sql_messages(
                schema_text_cache[ex.db_id],
                ex.question,
                evidence=ex.evidence if include_evidence else "",
                strict_format=strict_format,
            )

            gen = generator(messages)
            gold_key = (ex.db_id, ex.sql)
            if gold_key not in gold_cache:
                gold_cache[gold_key] = execute_sql(
                    ex.db_path,
                    ex.sql,
                    timeout_seconds=timeout_seconds,
                    max_rows=max_rows,
                    trust_gold=True,
                )
            gold_res = gold_cache[gold_key]

            if gen.error:
                pred_sql = ""
                pred_res = None
                comp = None
                category = classify_error(None, gold_res, None, api_error=gen.error)
            else:
                pred_sql = extract_sql(gen.text)
                pred_res = execute_sql(
                    ex.db_path,
                    pred_sql,
                    timeout_seconds=timeout_seconds,
                    max_rows=max_rows,
                )
                comp = compare_results(
                    pred_res,
                    gold_res,
                    mode=compare_mode,
                    gold_sql=ex.sql,
                )
                category = classify_error(pred_res, gold_res, comp)

            rec = {
                "run_name": run_name,
                "question_id": ex.question_id,
                "db_id": ex.db_id,
                "difficulty": ex.difficulty,
                "question": ex.question,
                "gold_sql": ex.sql,
                "pred_sql": pred_sql,
                "raw_output": gen.text,
                "model": gen.model,
                "is_match": bool(comp.is_match) if comp is not None else False,
                "compare_reason": comp.reason if comp is not None else "",
                "pred_status": pred_res.status.value if pred_res is not None else None,
                "pred_error": pred_res.error if pred_res is not None else gen.error,
                "gold_status": gold_res.status.value,
                "gold_error": gold_res.error,
                "error_category": category.value,
                "input_tokens": gen.input_tokens,
                "output_tokens": gen.output_tokens,
                "llm_latency_ms": gen.latency_ms,
                "sql_elapsed_ms": pred_res.elapsed_ms if pred_res is not None else 0.0,
                "cost_usd": estimate_cost_usd(
                    gen.input_tokens,
                    gen.output_tokens,
                    input_price_per_1m=input_price_per_1m,
                    output_price_per_1m=output_price_per_1m,
                ),
                "ref_paid_cost_usd": estimate_cost_usd(
                    gen.input_tokens,
                    gen.output_tokens,
                    input_price_per_1m=ref_paid_input_per_1m,
                    output_price_per_1m=ref_paid_output_per_1m,
                ),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            records.append(rec)
            if progress_callback:
                progress_callback(idx, total, rec)

    summary = summarize_eval_records(records)
    summary["run_name"] = run_name
    summary["strict_format"] = strict_format
    summary["include_evidence"] = include_evidence
    summary["compare_mode"] = compare_mode

    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return records, summary


def render_baseline_markdown(
    summaries: list[dict[str, Any]], *, title: str = "Phase 1 Baselines"
) -> str:
    """Render concise markdown tables comparing baseline runs and error taxonomies."""
    lines = [f"# {title}", "", "## Summary Comparison", ""]
    lines.append(
        "| Run | Scorable | EX (%) | Valid SQL (%) | p50 Latency (ms) | p95 Latency (ms) | "
        "Tokens (In/Out) | Actual USD/1k | Ref Paid USD/1k |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for s in summaries:
        lat = s.get("latency_ms", {})
        tok = s.get("tokens", {})
        cost = s.get("cost_usd", {})
        lines.append(
            f"| `{s.get('run_name', 'run')}` "
            f"| {s.get('scorable', 0)} "
            f"| {s.get('execution_accuracy', 0.0) * 100:.1f}% "
            f"| {s.get('valid_sql_rate', 0.0) * 100:.1f}% "
            f"| {lat.get('p50', 0.0):.0f} "
            f"| {lat.get('p95', 0.0):.0f} "
            f"| {tok.get('input', 0):,} / {tok.get('output', 0):,} "
            f"| ${cost.get('per_1k_actual', 0.0):.3f} "
            f"| ${cost.get('ref_paid_per_1k', 0.0):.3f} |"
        )

    for s in summaries:
        lines.extend(["", f"## `{s.get('run_name', 'run')}` Breakdown", ""])
        diff = s.get("difficulty", {})
        if diff:
            lines.append("**By Difficulty:**")
            lines.append("")
            lines.append("| Difficulty | Correct / Total | EX (%) |")
            lines.append("| :--- | ---: | ---: |")
            for name, stats in diff.items():
                lines.append(
                    f"| {name} | {stats['correct']} / {stats['total']} | {stats['execution_accuracy'] * 100:.1f}% |"
                )
            lines.append("")

        tax = s.get("taxonomy", {})
        if tax:
            lines.append("**Error Taxonomy:**")
            lines.append("")
            lines.append("| Category | Count | Share (%) |")
            lines.append("| :--- | ---: | ---: |")
            for cat, stats in tax.items():
                lines.append(f"| `{cat}` | {stats['count']} | {stats['pct']:.1f}% |")

    return "\n".join(lines) + "\n"


def save_dataclass_json(obj: Any, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(asdict(obj), indent=2), encoding="utf-8")
    return out
