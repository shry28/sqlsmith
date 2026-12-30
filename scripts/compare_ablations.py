"""Compare eval summaries across Base, SFT, DPO, GRPO, and Teacher API with charts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_ablation_markdown(
    summaries: list[dict[str, Any]],
    *,
    base_run: str | None = None,
    teacher_run: str | None = None,
) -> str:
    """Build a crisp ablation report comparing EX, deltas, difficulty, and error shifts."""
    by_name = {str(s.get("run_name", "run")): s for s in summaries}
    base_ex = by_name[base_run]["execution_accuracy"] if base_run in by_name else None
    teacher_ex = by_name[teacher_run]["execution_accuracy"] if teacher_run in by_name else None

    ordered = sorted(summaries, key=lambda s: float(s.get("execution_accuracy", 0.0)), reverse=True)

    lines = [
        "# Phase 3 Ablation & Post-Training Results",
        "",
        "> Single-pass results only. Any `+1 repair` loop runs must carry a `-repair1` suffix "
        "so comparisons remain apples-to-apples.",
        "",
        "## Overall Comparison",
        "",
        "| Run | Scorable | EX (%) | vs Base | vs Teacher | Valid SQL (%) | p50 (ms) | p95 (ms) | Ref USD/1k |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in ordered:
        ex = float(s.get("execution_accuracy", 0.0))
        d_base = f"{(ex - base_ex) * 100:+.1f} pp" if base_ex is not None else "—"
        d_teach = f"{(ex - teacher_ex) * 100:+.1f} pp" if teacher_ex is not None else "—"
        lat = s.get("latency_ms", {})
        cost = s.get("cost_usd", {})
        lines.append(
            f"| `{s.get('run_name', 'run')}` "
            f"| {s.get('scorable', 0)} "
            f"| {ex * 100:.1f}% "
            f"| {d_base} "
            f"| {d_teach} "
            f"| {float(s.get('valid_sql_rate', 0.0)) * 100:.1f}% "
            f"| {lat.get('p50', 0.0):.0f} "
            f"| {lat.get('p95', 0.0):.0f} "
            f"| ${cost.get('ref_paid_per_1k', 0.0):.3f} |"
        )

    diffs = sorted({d for s in ordered for d in (s.get("difficulty") or {})})
    if diffs:
        lines.extend(["", "## EX by Difficulty", ""])
        header = "| Run | " + " | ".join(diffs) + " |"
        sep = "| :--- | " + " | ".join("---:" for _ in diffs) + " |"
        lines.extend([header, sep])
        for s in ordered:
            vals = []
            for d in diffs:
                st = (s.get("difficulty") or {}).get(d)
                vals.append(f"{st['execution_accuracy'] * 100:.1f}%" if st else "—")
            lines.append(f"| `{s.get('run_name', 'run')}` | " + " | ".join(vals) + " |")

    cats = sorted(
        {c for s in ordered for c in (s.get("taxonomy") or {}) if c != "ok"},
        key=lambda c: (
            -max(float(((s.get("taxonomy") or {}).get(c) or {}).get("pct", 0.0)) for s in ordered)
        ),
    )
    if cats:
        lines.extend(["", "## Error Taxonomy Share (% of total)", ""])
        header = (
            "| Error Category | " + " | ".join(f"`{s.get('run_name')}`" for s in ordered) + " |"
        )
        sep = "| :--- | " + " | ".join("---:" for _ in ordered) + " |"
        lines.extend([header, sep])
        for cat in cats:
            vals = [
                f"{float(((s.get('taxonomy') or {}).get(cat) or {}).get('pct', 0.0)):.1f}%"
                for s in ordered
            ]
            lines.append(f"| `{cat}` | " + " | ".join(vals) + " |")

    return "\n".join(lines) + "\n"


def render_ablation_charts(summaries: list[dict[str, Any]], out_dir: Path) -> list[Path]:
    """Generate publication-ready difficulty and error-taxonomy comparison PNGs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    labels = [str(s.get("run_name", "run")) for s in summaries]

    # Chart 1: Execution accuracy by difficulty + overall
    groups = ["overall", "simple", "moderate", "challenging"]
    x = np.arange(len(groups))
    width = 0.78 / max(1, len(summaries))

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for i, s in enumerate(summaries):
        diff = s.get("difficulty") or {}
        vals = [float(s.get("execution_accuracy", 0.0)) * 100.0]
        for g in groups[1:]:
            vals.append(float((diff.get(g) or {}).get("execution_accuracy", 0.0)) * 100.0)
        offset = (i - (len(summaries) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=labels[i])
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels([g.title() for g in groups])
    ax.set_ylabel("Execution Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Text-to-SQL Execution Accuracy by Difficulty")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p1 = out_dir / "ablation_ex_by_difficulty.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # Chart 2: Top error buckets shift across runs
    top_cats = [
        "wrong_result_join_or_agg",
        "column_count_mismatch",
        "schema_link_error",
        "syntax_error",
        "empty_result",
    ]
    cx = np.arange(len(top_cats))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, s in enumerate(summaries):
        tax = s.get("taxonomy") or {}
        vals = [float((tax.get(c) or {}).get("pct", 0.0)) for c in top_cats]
        offset = (i - (len(summaries) - 1) / 2.0) * width
        ax.bar(cx + offset, vals, width, label=labels[i])

    ax.set_xticks(cx)
    ax.set_xticklabels([c.replace("_", "\n") for c in top_cats], fontsize=8)
    ax.set_ylabel("Share of Total Queries (%)")
    ax.set_title("Error Taxonomy Shift Across Post-Training Stages")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p2 = out_dir / "error_taxonomy_shift.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare evaluation summary JSONs.")
    parser.add_argument("--summaries", type=Path, nargs="+", required=True)
    parser.add_argument("--base-run", type=str, default="qwen2.5-coder-7b-base-strict")
    parser.add_argument("--teacher-run", type=str, default="gemini-3.5-flash-lite-strict")
    parser.add_argument("--output-md", type=Path, default=Path("docs/ablations.md"))
    parser.add_argument("--charts-dir", type=Path, default=Path("docs/diagrams"))
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args()

    summaries = [json.loads(p.read_text(encoding="utf-8")) for p in args.summaries]
    md = build_ablation_markdown(
        summaries,
        base_run=args.base_run,
        teacher_run=args.teacher_run,
    )
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md, encoding="utf-8")
    print(f"Wrote {args.output_md}")

    if not args.no_charts:
        saved = render_ablation_charts(summaries, args.charts_dir)
        print("Saved charts:", [str(p) for p in saved])


if __name__ == "__main__":
    main()
