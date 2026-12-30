"""Unit tests for Phase 4 serving economics, SSE load-test aggregation, vLLM presets, and plots."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import pytest

from sqlsmith.serving import (
    RequestSample,
    break_even_qps,
    build_economics_report,
    build_vllm_serve_args,
    compute_tpot_ms,
    cost_per_1k_queries_api,
    cost_per_1k_queries_self_hosted,
    run_concurrency_sweep,
    summarize_samples,
)


def test_cost_and_break_even_qps_math() -> None:
    # Phase 1 empirical average: 2948 in, 69 out at $0.15/$0.60 -> ~$0.484/1k
    api_cost = cost_per_1k_queries_api(
        avg_input_tokens=2948,
        avg_output_tokens=69,
        input_price_per_1m=0.15,
        output_price_per_1m=0.60,
    )
    assert api_cost == pytest.approx(0.4836, rel=1e-3)

    # Prefix caching (80% hit rate at 50% discount) cuts input portion significantly.
    cached_cost = cost_per_1k_queries_api(
        avg_input_tokens=2948,
        avg_output_tokens=69,
        input_price_per_1m=0.15,
        output_price_per_1m=0.60,
        cached_input_ratio=0.8,
        cache_discount=0.5,
    )
    assert cached_cost < api_cost

    # Verify break-even QPS matches self-hosted == API exactly.
    be = break_even_qps(gpu_hourly_usd=0.80, api_usd_per_1k=api_cost)
    self_hosted_at_be = cost_per_1k_queries_self_hosted(
        gpu_hourly_usd=0.80,
        peak_qps=be,
        utilization=1.0,
    )
    assert self_hosted_at_be == pytest.approx(api_cost, rel=1e-6)

    report = build_economics_report(gpu_name="L4", peak_qps=2.0, api_usd_per_1k=api_cost)
    assert report.break_even_qps == pytest.approx(be, rel=1e-6)
    assert report.by_utilization[-1].utilization == 1.0
    assert report.by_utilization[-1].beats_api is True


def test_tpot_and_loadtest_sweep_aggregation() -> None:
    assert compute_tpot_ms(100.0, 500.0, 21) == pytest.approx(20.0)
    assert compute_tpot_ms(100.0, 200.0, 1) == 0.0

    samples = [
        RequestSample(True, 100.0, 300.0, 10.0, 2000, 21, "db1"),
        RequestSample(True, 200.0, 600.0, 20.0, 2000, 21, "db1"),
        RequestSample(False, 0.0, 50.0, 0.0, 0, 0, "db2", error="HTTP 503"),
    ]
    summary = summarize_samples(samples, concurrency=2, wall_seconds=1.0, label="test")
    assert summary.ok_requests == 2
    assert summary.error_rate_pct == pytest.approx(100.0 / 3.0)
    assert summary.qps == pytest.approx(2.0)
    assert summary.output_tok_per_s == pytest.approx(42.0)
    assert summary.ttft_ms["p50"] == pytest.approx(150.0)

    async def _fake_req(messages, db_id):
        del messages
        await asyncio.sleep(0.01)
        return RequestSample(True, 10.0, 20.0, 1.0, 100, 11, db_id)

    prompts = [([{"role": "user", "content": "hi"}], "db1") for _ in range(4)]
    sweep = asyncio.run(
        run_concurrency_sweep(
            prompts,
            _fake_req,
            concurrency_levels=(1, 2),
            warmup_requests=1,
        )
    )
    assert [r.concurrency for r in sweep] == [1, 2]
    assert all(r.ok_requests == 4 for r in sweep)


def test_build_vllm_serve_args_presets() -> None:
    t4_cmd = build_vllm_serve_args("/models/sql-awq", "t4_awq", served_model_name="sqlsmith")
    assert "half" in t4_cmd
    assert "awq" in t4_cmd
    assert "--enable-prefix-caching" in t4_cmd
    assert "6144" in t4_cmd

    no_apc = build_vllm_serve_args("/models/sql-fp8", "l40s_fp8", enable_prefix_caching=False)
    assert "fp8" in no_apc
    assert "--enable-prefix-caching" not in no_apc

    with pytest.raises(ValueError, match="Unknown preset"):
        build_vllm_serve_args("/models/x", "mystery_gpu")


def test_plot_pareto_markdown_and_charts(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("plot_pareto", "scripts/plot_pareto.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    loadtests = [
        {
            "label": "vllm_l4_awq",
            "gpu_name": "L4",
            "model": "sqlsmith",
            "concurrency_sweep": [
                {
                    "concurrency": 1,
                    "qps": 1.2,
                    "output_tok_per_s": 70.0,
                    "ttft_ms": {"p50": 180.0, "p95": 240.0},
                    "tpot_ms": {"p50": 14.0},
                    "latency_ms": {"p95": 820.0},
                    "error_rate_pct": 0.0,
                },
                {
                    "concurrency": 4,
                    "qps": 3.5,
                    "output_tok_per_s": 210.0,
                    "ttft_ms": {"p50": 260.0, "p95": 410.0},
                    "tpot_ms": {"p50": 18.0},
                    "latency_ms": {"p95": 1150.0},
                    "error_rate_pct": 0.0,
                },
            ],
            "economics": build_economics_report(
                gpu_name="L4",
                peak_qps=3.5,
                api_usd_per_1k=0.484,
            ).to_dict(),
            "prefix_cache_test": {
                "hot_db": "codebase_community",
                "shared_prefix": {"ttft_ms": {"p50": 95.0}},
                "mixed_prefix": {"ttft_ms": {"p50": 280.0}},
                "p50_ttft_speedup_x": 2.95,
            },
        }
    ]
    quants = [
        {
            "method": "awq",
            "bits": 4,
            "group_size": 128,
            "source_size_gb": 14.2,
            "quantized_size_gb": 4.9,
            "compression_ratio": 2.90,
        }
    ]
    md = mod.build_benchmarks_markdown(loadtests, quant_metas=quants)
    assert "2.90x" in md
    assert "2.95x" in md
    assert "Break-even" in md

    points = [
        {"label": "Gemini 3.5 Flash Lite", "ex_pct": 60.0, "usd_per_1k": 0.484, "p95_ms": 12794},
        {"label": "sqlsmith-7B-AWQ (L4 50%)", "ex_pct": 63.0, "usd_per_1k": 0.127, "p95_ms": 1150},
    ]
    charts = mod.render_pareto_charts(
        points=points, loadtests=loadtests, out_dir=tmp_path / "charts"
    )
    assert len(charts) == 3
    assert all(p.is_file() and p.stat().st_size > 0 for p in charts)
