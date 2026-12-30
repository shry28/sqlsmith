"""Self-hosted GPU vs. API cost math and break-even QPS economics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

# Reference on-demand GPU hourly prices (USD/hr, approximate Modal/cloud rates).
# Always override via CLI/config when publishing final live numbers.
REFERENCE_GPU_HOURLY_USD: dict[str, float] = {
    "T4": 0.59,
    "L4": 0.80,
    "A10G": 1.10,
    "L40S": 1.95,
    "A100-40GB": 2.10,
    "A100-80GB": 2.50,
}


@dataclass(frozen=True, slots=True)
class UtilizationCost:
    """Self-hosted unit economics at a given sustained GPU utilization."""

    utilization: float
    effective_qps: float
    queries_per_day: float
    usd_per_1k_queries: float
    beats_api: bool


@dataclass(frozen=True, slots=True)
class EconomicsReport:
    """Comparison of self-hosted serving cost vs. API pricing."""

    gpu_name: str
    gpu_hourly_usd: float
    peak_qps: float
    api_label: str
    api_usd_per_1k: float
    break_even_qps: float
    break_even_queries_per_day: float
    break_even_utilization: float
    by_utilization: tuple[UtilizationCost, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def cost_per_1k_queries_self_hosted(
    *,
    gpu_hourly_usd: float,
    peak_qps: float,
    utilization: float,
) -> float:
    """Return USD per 1,000 queries for a dedicated GPU at a given utilization."""
    if gpu_hourly_usd < 0:
        raise ValueError("gpu_hourly_usd must be non-negative.")
    if peak_qps <= 0:
        raise ValueError("peak_qps must be positive.")
    if not 0.0 < utilization <= 1.0:
        raise ValueError("utilization must be in (0, 1].")
    queries_per_hour = peak_qps * utilization * 3600.0
    return (gpu_hourly_usd / queries_per_hour) * 1000.0


def cost_per_1k_queries_api(
    *,
    avg_input_tokens: float,
    avg_output_tokens: float,
    input_price_per_1m: float,
    output_price_per_1m: float,
    cached_input_ratio: float = 0.0,
    cache_discount: float = 0.5,
) -> float:
    """Return USD per 1,000 queries for a token-billed LLM API (optionally with caching)."""
    if not 0.0 <= cached_input_ratio <= 1.0:
        raise ValueError("cached_input_ratio must be in [0, 1].")
    if not 0.0 <= cache_discount <= 1.0:
        raise ValueError("cache_discount must be in [0, 1].")
    effective_in_price = input_price_per_1m * (1.0 - cached_input_ratio * cache_discount)
    cost_per_query = (
        avg_input_tokens * effective_in_price + avg_output_tokens * output_price_per_1m
    ) / 1_000_000.0
    return cost_per_query * 1000.0


def break_even_qps(*, gpu_hourly_usd: float, api_usd_per_1k: float) -> float:
    """Return sustained QPS where self-hosted GPU cost equals API cost."""
    if api_usd_per_1k <= 0:
        raise ValueError("api_usd_per_1k must be positive.")
    if gpu_hourly_usd < 0:
        raise ValueError("gpu_hourly_usd must be non-negative.")
    return gpu_hourly_usd / (api_usd_per_1k * 3.6)


def build_economics_report(
    *,
    gpu_name: str,
    peak_qps: float,
    api_usd_per_1k: float,
    api_label: str = "gpt-4o-mini-ref",
    gpu_hourly_usd: float | None = None,
    utilizations: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 1.00),
) -> EconomicsReport:
    """Compute break-even QPS and cost-per-1k across GPU utilization levels."""
    resolved_price = (
        gpu_hourly_usd
        if gpu_hourly_usd is not None
        else REFERENCE_GPU_HOURLY_USD.get(gpu_name.upper())
    )
    if resolved_price is None:
        raise ValueError(
            f"Unknown GPU {gpu_name!r}; pass gpu_hourly_usd= explicitly "
            f"(known: {sorted(REFERENCE_GPU_HOURLY_USD)})."
        )

    be_qps = break_even_qps(gpu_hourly_usd=resolved_price, api_usd_per_1k=api_usd_per_1k)
    rows: list[UtilizationCost] = []
    for util in utilizations:
        eff_qps = peak_qps * util
        usd_1k = cost_per_1k_queries_self_hosted(
            gpu_hourly_usd=resolved_price,
            peak_qps=peak_qps,
            utilization=util,
        )
        rows.append(
            UtilizationCost(
                utilization=util,
                effective_qps=eff_qps,
                queries_per_day=eff_qps * 86_400.0,
                usd_per_1k_queries=usd_1k,
                beats_api=usd_1k < api_usd_per_1k,
            )
        )

    return EconomicsReport(
        gpu_name=gpu_name,
        gpu_hourly_usd=resolved_price,
        peak_qps=peak_qps,
        api_label=api_label,
        api_usd_per_1k=api_usd_per_1k,
        break_even_qps=be_qps,
        break_even_queries_per_day=be_qps * 86_400.0,
        break_even_utilization=be_qps / peak_qps if peak_qps > 0 else float("inf"),
        by_utilization=tuple(rows),
    )
