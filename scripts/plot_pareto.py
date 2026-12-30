"""Generate Pareto frontier charts and docs/benchmarks.md from eval + load-test JSONs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_benchmarks_markdown(
    loadtests: list[dict[str, Any]],
    *,
    quant_metas: list[dict[str, Any]] | None = None,
) -> str:
    """Render concise serving, quantization, prefix-cache, and economics markdown."""
    lines = ["# Phase 4 Serving, Quantization & Cost Benchmarks", ""]

    if quant_metas:
        lines.extend(
            [
                "## Quantization Footprint",
                "",
                "| Method | Bits | Group Size | FP16 (GB) | Quantized (GB) | Compression |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for q in quant_metas:
            lines.append(
                f"| `{q.get('method')}` | {q.get('bits')} | {q.get('group_size') or '—'} "
                f"| {q.get('source_size_gb', 0.0):.2f} | {q.get('quantized_size_gb', 0.0):.2f} "
                f"| {q.get('compression_ratio', 0.0):.2f}x |"
            )
        lines.append("")

    for lt in loadtests:
        lines.extend(
            [
                f"## `{lt.get('label', 'run')}` ({lt.get('gpu_name', 'GPU')} · `{lt.get('model')}`)",
                "",
                "| Concurrency | QPS | Out tok/s | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | E2E p95 (ms) | Error % |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in lt.get("concurrency_sweep", []):
            lines.append(
                f"| {r['concurrency']} | {r['qps']:.2f} | {r['output_tok_per_s']:.1f} "
                f"| {r['ttft_ms']['p50']:.0f} | {r['ttft_ms']['p95']:.0f} "
                f"| {r['tpot_ms']['p50']:.1f} | {r['latency_ms']['p95']:.0f} "
                f"| {r['error_rate_pct']:.1f}% |"
            )
        lines.append("")

        econ = lt.get("economics")
        if econ:
            lines.extend(
                [
                    f"**Unit Economics vs. `{econ['api_label']}` (`${econ['api_usd_per_1k']:.3f}` / 1k queries):** "
                    f"Break-even = **`{econ['break_even_qps']:.2f}` QPS** "
                    f"(`{econ['break_even_queries_per_day']:,.0f}` queries/day, "
                    f"`{econ['break_even_utilization'] * 100:.1f}%` of peak).",
                    "",
                    "| Utilization | Effective QPS | Queries/Day | Self-Hosted USD/1k | Beats API? |",
                    "| ---: | ---: | ---: | ---: | :--- |",
                ]
            )
            for u in econ.get("by_utilization", []):
                lines.append(
                    f"| {u['utilization'] * 100:.0f}% | {u['effective_qps']:.2f} "
                    f"| {u['queries_per_day']:,.0f} | ${u['usd_per_1k_queries']:.3f} "
                    f"| {'Yes' if u['beats_api'] else 'No'} |"
                )
            lines.append("")

        apc = lt.get("prefix_cache_test")
        if apc:
            lines.append(
                f"**Automatic Prefix Caching (`{apc['hot_db']}`):** "
                f"Shared-prefix p50 TTFT = **`{apc['shared_prefix']['ttft_ms']['p50']:.0f} ms`** vs. "
                f"Mixed-DB p50 TTFT = **`{apc['mixed_prefix']['ttft_ms']['p50']:.0f} ms`** "
                f"(**`{apc['p50_ttft_speedup_x']:.2f}x` faster**)."
            )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_pareto_charts(
    *,
    points: list[dict[str, Any]],
    loadtests: list[dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    """Generate Accuracy-vs-Cost, Accuracy-vs-Latency, and Concurrency-Scaling PNGs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    if points:
        # 1) Accuracy vs Cost
        fig, ax = plt.subplots(figsize=(8.2, 4.8))
        for pt in points:
            ax.scatter(pt["usd_per_1k"], pt["ex_pct"], s=90, label=pt["label"])
            ax.annotate(
                pt["label"],
                (pt["usd_per_1k"], pt["ex_pct"]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=8,
            )
        ax.set_xlabel("Cost per 1,000 Queries (USD, lower is better)")
        ax.set_ylabel("Execution Accuracy (%, higher is better)")
        ax.set_title("Pareto Frontier: Accuracy vs. Cost")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p1 = out_dir / "pareto_accuracy_vs_cost.png"
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        saved.append(p1)

        # 2) Accuracy vs p95 Latency
        fig, ax = plt.subplots(figsize=(8.2, 4.8))
        for pt in points:
            ax.scatter(pt["p95_ms"], pt["ex_pct"], s=90, label=pt["label"])
            ax.annotate(
                pt["label"],
                (pt["p95_ms"], pt["ex_pct"]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=8,
            )
        ax.set_xlabel("p95 End-to-End Latency (ms, lower is better)")
        ax.set_ylabel("Execution Accuracy (%, higher is better)")
        ax.set_title("Pareto Frontier: Accuracy vs. p95 Latency")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p2 = out_dir / "pareto_accuracy_vs_latency.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        saved.append(p2)

    if loadtests:
        # 3) Dual-panel concurrency scaling
        fig, (ax_qps, ax_ttft) = plt.subplots(1, 2, figsize=(10.5, 4.4))
        for lt in loadtests:
            sweep = lt.get("concurrency_sweep", [])
            cs = [r["concurrency"] for r in sweep]
            qps = [r["qps"] for r in sweep]
            ttft50 = [r["ttft_ms"]["p50"] for r in sweep]
            ttft95 = [r["ttft_ms"]["p95"] for r in sweep]
            lbl = lt.get("label", "run")
            ax_qps.plot(cs, qps, marker="o", label=lbl)
            ax_ttft.plot(cs, ttft50, marker="o", label=f"{lbl} p50")
            ax_ttft.plot(cs, ttft95, marker="s", linestyle="--", label=f"{lbl} p95")

        ax_qps.set_xlabel("Concurrency")
        ax_qps.set_ylabel("Throughput (QPS)")
        ax_qps.set_title("Throughput vs. Concurrency")
        ax_qps.grid(alpha=0.3)
        ax_qps.legend(fontsize=8)

        ax_ttft.set_xlabel("Concurrency")
        ax_ttft.set_ylabel("TTFT (ms)")
        ax_ttft.set_title("Time to First Token vs. Concurrency")
        ax_ttft.grid(alpha=0.3)
        ax_ttft.legend(fontsize=8)

        fig.tight_layout()
        p3 = out_dir / "vllm_concurrency_scaling.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved.append(p3)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Build docs/benchmarks.md and Pareto charts.")
    parser.add_argument("--loadtests", type=Path, nargs="+", required=True)
    parser.add_argument("--quant-metas", type=Path, nargs="*", default=[])
    parser.add_argument(
        "--pareto-points",
        type=Path,
        default=None,
        help="Optional JSON list of {'label','ex_pct','usd_per_1k','p95_ms'}.",
    )
    parser.add_argument("--output-md", type=Path, default=Path("docs/benchmarks.md"))
    parser.add_argument("--charts-dir", type=Path, default=Path("docs/diagrams"))
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args()

    loadtests = [json.loads(p.read_text(encoding="utf-8")) for p in args.loadtests]
    quant_metas = [json.loads(p.read_text(encoding="utf-8")) for p in args.quant_metas]
    points = (
        json.loads(args.pareto_points.read_text(encoding="utf-8"))
        if args.pareto_points and args.pareto_points.is_file()
        else []
    )

    md = build_benchmarks_markdown(loadtests, quant_metas=quant_metas)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md, encoding="utf-8")
    print(f"Wrote {args.output_md}")

    if not args.no_charts:
        saved = render_pareto_charts(points=points, loadtests=loadtests, out_dir=args.charts_dir)
        print("Saved charts:", [str(p) for p in saved])


if __name__ == "__main__":
    main()
