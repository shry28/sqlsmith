"""Serving, vLLM config, load testing, and GPU vs. API economics utilities."""

from sqlsmith.serving.economics import (
    REFERENCE_GPU_HOURLY_USD,
    EconomicsReport,
    UtilizationCost,
    break_even_qps,
    build_economics_report,
    cost_per_1k_queries_api,
    cost_per_1k_queries_self_hosted,
)
from sqlsmith.serving.loadtest import (
    ConcurrencySummary,
    RequestSample,
    compute_tpot_ms,
    make_sse_request_fn,
    run_concurrency_level,
    run_concurrency_sweep,
    summarize_samples,
)
from sqlsmith.serving.vllm_config import VLLM_PRESETS, VllmPreset, build_vllm_serve_args

__all__ = [
    "REFERENCE_GPU_HOURLY_USD",
    "VLLM_PRESETS",
    "ConcurrencySummary",
    "EconomicsReport",
    "RequestSample",
    "UtilizationCost",
    "VllmPreset",
    "break_even_qps",
    "build_economics_report",
    "build_vllm_serve_args",
    "compute_tpot_ms",
    "cost_per_1k_queries_api",
    "cost_per_1k_queries_self_hosted",
    "make_sse_request_fn",
    "run_concurrency_level",
    "run_concurrency_sweep",
    "summarize_samples",
]
