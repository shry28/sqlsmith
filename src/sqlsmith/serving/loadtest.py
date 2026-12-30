"""Async streaming load tester measuring TTFT, TPOT, latency percentiles, and QPS."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class RequestSample:
    """Telemetry captured for a single streamed chat completion request."""

    ok: bool
    ttft_ms: float
    total_ms: float
    tpot_ms: float
    input_tokens: int
    output_tokens: int
    db_id: str = ""
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ConcurrencySummary:
    """Aggregated serving metrics at one concurrency level."""

    concurrency: int
    num_requests: int
    ok_requests: int
    error_rate_pct: float
    wall_seconds: float
    qps: float
    output_tok_per_s: float
    total_tok_per_s: float
    ttft_ms: dict[str, float]
    tpot_ms: dict[str, float]
    latency_ms: dict[str, float]
    avg_input_tokens: float
    avg_output_tokens: float
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
    }


def summarize_samples(
    samples: Sequence[RequestSample],
    *,
    concurrency: int,
    wall_seconds: float,
    label: str = "",
) -> ConcurrencySummary:
    """Aggregate raw request samples into latency percentiles and throughput stats."""
    n_total = len(samples)
    ok_samples = [s for s in samples if s.ok]
    n_ok = len(ok_samples)
    err_pct = ((n_total - n_ok) / n_total * 100.0) if n_total else 0.0
    safe_wall = max(wall_seconds, 1e-9)

    total_out = sum(s.output_tokens for s in ok_samples)
    total_in = sum(s.input_tokens for s in ok_samples)

    return ConcurrencySummary(
        concurrency=concurrency,
        num_requests=n_total,
        ok_requests=n_ok,
        error_rate_pct=err_pct,
        wall_seconds=wall_seconds,
        qps=n_ok / safe_wall,
        output_tok_per_s=total_out / safe_wall,
        total_tok_per_s=(total_in + total_out) / safe_wall,
        ttft_ms=_percentiles([s.ttft_ms for s in ok_samples]),
        tpot_ms=_percentiles([s.tpot_ms for s in ok_samples]),
        latency_ms=_percentiles([s.total_ms for s in ok_samples]),
        avg_input_tokens=(total_in / n_ok) if n_ok else 0.0,
        avg_output_tokens=(total_out / n_ok) if n_ok else 0.0,
        label=label,
    )


def compute_tpot_ms(ttft_ms: float, total_ms: float, output_tokens: int) -> float:
    """Compute time per output token (ms/tok) after the first token arrives."""
    if output_tokens <= 1:
        return 0.0
    return max(0.0, (total_ms - ttft_ms) / (output_tokens - 1))


def make_sse_request_fn(
    *,
    base_url: str,
    model: str,
    api_key: str = "EMPTY",
    max_tokens: int = 256,
    temperature: float = 0.0,
    timeout_seconds: float = 120.0,
) -> Callable[[list[dict[str, str]], str], Awaitable[RequestSample]]:
    """Build an async streaming OpenAI-compatible SSE requester (works with vLLM/Modal)."""
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    async def _send(messages: list[dict[str, str]], db_id: str = "") -> RequestSample:
        import httpx

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        t0 = time.monotonic()
        ttft_ms: float | None = None
        chunk_count = 0
        in_tok = 0
        out_tok = 0

        try:
            async with (
                httpx.AsyncClient(timeout=timeout_seconds) as client,
                client.stream("POST", endpoint, headers=headers, json=payload) as resp,
            ):
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")[:200]
                    return RequestSample(
                        ok=False,
                        ttft_ms=0.0,
                        total_ms=(time.monotonic() - t0) * 1000.0,
                        tpot_ms=0.0,
                        input_tokens=0,
                        output_tokens=0,
                        db_id=db_id,
                        error=f"HTTP {resp.status_code}: {body}",
                    )
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    evt = json.loads(data)
                    usage = evt.get("usage")
                    if usage:
                        in_tok = int(usage.get("prompt_tokens") or in_tok)
                        out_tok = int(usage.get("completion_tokens") or out_tok)
                    choices = evt.get("choices") or []
                    if choices:
                        delta = (choices[0].get("delta") or {}).get("content") or ""
                        if delta:
                            if ttft_ms is None:
                                ttft_ms = (time.monotonic() - t0) * 1000.0
                            chunk_count += 1

            total_ms = (time.monotonic() - t0) * 1000.0
            resolved_ttft = ttft_ms if ttft_ms is not None else total_ms
            resolved_out = out_tok if out_tok > 0 else chunk_count
            return RequestSample(
                ok=True,
                ttft_ms=resolved_ttft,
                total_ms=total_ms,
                tpot_ms=compute_tpot_ms(resolved_ttft, total_ms, resolved_out),
                input_tokens=in_tok,
                output_tokens=resolved_out,
                db_id=db_id,
            )
        except Exception as exc:
            return RequestSample(
                ok=False,
                ttft_ms=0.0,
                total_ms=(time.monotonic() - t0) * 1000.0,
                tpot_ms=0.0,
                input_tokens=0,
                output_tokens=0,
                db_id=db_id,
                error=f"{type(exc).__name__}: {exc}",
            )

    return _send


async def run_concurrency_level(
    prompts: Sequence[tuple[list[dict[str, str]], str]],
    request_fn: Callable[[list[dict[str, str]], str], Awaitable[RequestSample]],
    *,
    concurrency: int,
    label: str = "",
) -> ConcurrencySummary:
    """Run all prompts bounded by an asyncio semaphore and measure real throughput."""
    if concurrency <= 0:
        raise ValueError("concurrency must be positive.")

    sem = asyncio.Semaphore(concurrency)

    async def _bounded(messages: list[dict[str, str]], db_id: str) -> RequestSample:
        async with sem:
            return await request_fn(messages, db_id)

    t0 = time.monotonic()
    samples = await asyncio.gather(*[_bounded(msgs, db_id) for msgs, db_id in prompts])
    wall = time.monotonic() - t0
    return summarize_samples(samples, concurrency=concurrency, wall_seconds=wall, label=label)


async def run_concurrency_sweep(
    prompts: Sequence[tuple[list[dict[str, str]], str]],
    request_fn: Callable[[list[dict[str, str]], str], Awaitable[RequestSample]],
    *,
    concurrency_levels: Sequence[int] = (1, 4, 8, 16),
    warmup_requests: int = 2,
    label: str = "",
) -> list[ConcurrencySummary]:
    """Warm up the server, then sweep concurrency levels cleanly."""
    if warmup_requests > 0 and prompts:
        for msgs, db_id in prompts[: min(warmup_requests, len(prompts))]:
            await request_fn(msgs, db_id)

    results: list[ConcurrencySummary] = []
    for level in concurrency_levels:
        results.append(
            await run_concurrency_level(
                prompts,
                request_fn,
                concurrency=level,
                label=label or f"c{level}",
            )
        )
    return results
