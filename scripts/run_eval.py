"""Run a resumable baseline evaluation against an OpenAI-compatible endpoint (e.g. Gemini)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sqlsmith.data import load_examples_jsonl
from sqlsmith.eval import (
    make_openai_compatible_generator,
    render_baseline_markdown,
    run_evaluation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run resumable Text-to-SQL evaluation.")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to examples JSONL.")
    parser.add_argument("--output", type=Path, required=True, help="Path to output JSONL.")
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--model", type=str, default=None, help="Optional model override.")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on examples (0 = all).")
    parser.add_argument(
        "--min-interval", type=float, default=4.2, help="Seconds between API calls."
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-rows", type=int, default=50_000)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--no-strict-format", action="store_true")
    parser.add_argument("--no-evidence", action="store_true")
    parser.add_argument("--include-descriptions", action="store_true")
    parser.add_argument("--input-price", type=float, default=0.0, help="Actual $/1M input tokens.")
    parser.add_argument(
        "--output-price", type=float, default=0.0, help="Actual $/1M output tokens."
    )
    parser.add_argument("--update-markdown", type=Path, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    examples = load_examples_jsonl(args.dataset)
    if args.limit > 0:
        examples = examples[: args.limit]

    generator = make_openai_compatible_generator(
        model=args.model,
        max_tokens=args.max_tokens,
        timeout_seconds=args.timeout,
        max_retries=args.max_retries,
        min_interval_seconds=args.min_interval,
        load_dotenv=True,
    )

    def _on_progress(idx: int, total: int, rec: dict) -> None:
        if idx == 1 or idx % 10 == 0 or idx == total:
            print(
                f"[{idx}/{total}] db={rec['db_id']} diff={rec['difficulty']} "
                f"match={rec['is_match']} cat={rec['error_category']} "
                f"lat={rec['llm_latency_ms']:.0f}ms"
            )

    _, summary = run_evaluation(
        examples,
        generator,
        args.output,
        run_name=args.run_name,
        strict_format=not args.no_strict_format,
        include_evidence=not args.no_evidence,
        include_descriptions=args.include_descriptions,
        max_rows=args.max_rows,
        input_price_per_1m=args.input_price,
        output_price_per_1m=args.output_price,
        resume=not args.no_resume,
        progress_callback=_on_progress,
    )

    print(
        f"\nDONE {summary['run_name']}: "
        f"EX={summary['execution_accuracy'] * 100:.1f}% "
        f"({summary['correct']}/{summary['scorable']}), "
        f"valid_sql={summary['valid_sql_rate'] * 100:.1f}%, "
        f"api_errors={summary['api_errors']}, "
        f"tokens={summary['tokens']['total']:,}"
    )

    if args.update_markdown is not None:
        summary_files = sorted(args.output.parent.glob("*.summary.json"))
        summaries = [json.loads(p.read_text(encoding="utf-8")) for p in summary_files]
        md = render_baseline_markdown(summaries)
        args.update_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.update_markdown.write_text(md, encoding="utf-8")
        print(f"Updated {args.update_markdown}")


if __name__ == "__main__":
    main()
