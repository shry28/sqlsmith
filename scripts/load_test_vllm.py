"""Run async vLLM concurrency sweeps, prefix-cache tests, and break-even QPS economics."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from sqlsmith.data import (
    build_text_to_sql_messages,
    extract_db_schema,
    load_examples_jsonl,
    render_schema_prompt,
)
from sqlsmith.serving import (
    build_economics_report,
    make_sse_request_fn,
    run_concurrency_level,
    run_concurrency_sweep,
)


def _prepare_prompts(
    dataset_path: Path,
    *,
    num_requests: int,
    sample_rows: int = 3,
    target_db: str | None = None,
) -> list[tuple[list[dict[str, str]], str]]:
    examples = load_examples_jsonl(dataset_path)
    if target_db:
        examples = [ex for ex in examples if ex.db_id == target_db]
    if not examples:
        raise ValueError(f"No examples found in {dataset_path} (target_db={target_db!r}).")

    chosen = examples[:num_requests]
    schema_cache: dict[str, str] = {}
    prompts: list[tuple[list[dict[str, str]], str]] = []
    for ex in chosen:
        if ex.db_id not in schema_cache:
            schema = extract_db_schema(ex.db_path, db_id=ex.db_id, sample_rows=sample_rows)
            schema_cache[ex.db_id] = render_schema_prompt(schema, include_sample_rows=True)
        msgs = build_text_to_sql_messages(
            schema_cache[ex.db_id],
            ex.question,
            evidence=ex.evidence,
            strict_format=True,
        )
        prompts.append((msgs, ex.db_id))
    return prompts


def _most_common_db(dataset_path: Path) -> str:
    examples = load_examples_jsonl(dataset_path)
    return Counter(ex.db_id for ex in examples).most_common(1)[0][0]


async def _run_async(args: argparse.Namespace) -> dict:
    levels = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    mixed_prompts = _prepare_prompts(args.dataset, num_requests=args.num_requests)

    request_fn = make_sse_request_fn(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        max_tokens=args.max_tokens,
        temperature=0.0,
    )

    sweep = await run_concurrency_sweep(
        mixed_prompts,
        request_fn,
        concurrency_levels=levels,
        warmup_requests=args.warmup,
        label=args.label,
    )
    peak_qps = max((r.qps for r in sweep), default=0.0)
    economics = (
        build_economics_report(
            gpu_name=args.gpu_name,
            peak_qps=peak_qps,
            api_usd_per_1k=args.api_usd_per_1k,
            gpu_hourly_usd=args.gpu_hourly_usd,
        ).to_dict()
        if peak_qps > 0
        else None
    )

    prefix_cache_result = None
    if args.prefix_cache_test:
        hot_db = args.hot_db or _most_common_db(args.dataset)
        hot_prompts = _prepare_prompts(
            args.dataset,
            num_requests=min(args.num_requests, 20),
            target_db=hot_db,
        )
        # Warm one request to populate KV cache, then measure shared-prefix burst.
        await request_fn(*hot_prompts[0])
        shared_res = await run_concurrency_level(
            hot_prompts,
            request_fn,
            concurrency=min(4, max(levels)),
            label=f"apc_shared_{hot_db}",
        )
        mixed_res = await run_concurrency_level(
            mixed_prompts[: len(hot_prompts)],
            request_fn,
            concurrency=min(4, max(levels)),
            label="apc_mixed_dbs",
        )
        ttft_speedup = (
            (mixed_res.ttft_ms["p50"] / shared_res.ttft_ms["p50"])
            if shared_res.ttft_ms["p50"] > 0
            else 0.0
        )
        prefix_cache_result = {
            "hot_db": hot_db,
            "shared_prefix": shared_res.to_dict(),
            "mixed_prefix": mixed_res.to_dict(),
            "p50_ttft_speedup_x": round(ttft_speedup, 2),
        }

    return {
        "label": args.label,
        "base_url": args.base_url,
        "model": args.model,
        "gpu_name": args.gpu_name,
        "concurrency_sweep": [r.to_dict() for r in sweep],
        "peak_qps": peak_qps,
        "economics": economics,
        "prefix_cache_test": prefix_cache_result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark vLLM serving and unit economics.")
    parser.add_argument("--base-url", type=str, required=True, help="OpenAI-compatible /v1 URL.")
    parser.add_argument("--model", type=str, default="sqlsmith")
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--label", type=str, default="vllm_l4_awq")
    parser.add_argument(
        "--dataset", type=Path, default=Path("data/processed/bird_dev_slice_200.jsonl")
    )
    parser.add_argument("--num-requests", type=int, default=32)
    parser.add_argument("--concurrency", type=str, default="1,4,8,16")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--gpu-name", type=str, default="L4")
    parser.add_argument("--gpu-hourly-usd", type=float, default=None)
    parser.add_argument("--api-usd-per-1k", type=float, default=0.484)
    parser.add_argument("--prefix-cache-test", action="store_true")
    parser.add_argument("--hot-db", type=str, default="")
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/benchmarks/vllm_loadtest.json")
    )
    args = parser.parse_args()

    report = asyncio.run(_run_async(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"DONE load test -> {args.output} (peak QPS={report['peak_qps']:.2f})")
    for row in report["concurrency_sweep"]:
        print(
            f"  c={row['concurrency']:>2} | QPS={row['qps']:.2f} | "
            f"out_tok/s={row['output_tok_per_s']:.1f} | "
            f"TTFT p50={row['ttft_ms']['p50']:.0f}ms p95={row['ttft_ms']['p95']:.0f}ms | "
            f"TPOT p50={row['tpot_ms']['p50']:.1f}ms | err={row['error_rate_pct']:.1f}%"
        )
    if report["economics"]:
        econ = report["economics"]
        print(
            f"  Break-even QPS vs ${econ['api_usd_per_1k']:.3f}/1k: "
            f"{econ['break_even_qps']:.2f} QPS "
            f"({econ['break_even_queries_per_day']:,.0f} queries/day, "
            f"{econ['break_even_utilization'] * 100:.1f}% util)"
        )
    if report["prefix_cache_test"]:
        apc = report["prefix_cache_test"]
        print(
            f"  Prefix cache p50 TTFT speedup ({apc['hot_db']}): {apc['p50_ttft_speedup_x']:.2f}x"
        )


if __name__ == "__main__":
    main()
