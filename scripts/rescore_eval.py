"""Re-score saved eval JSONL predictions locally with zero API calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sqlsmith.data import load_examples_jsonl
from sqlsmith.eval import (
    classify_error,
    compare_results,
    execute_sql,
    extract_sql,
    render_baseline_markdown,
    summarize_eval_records,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline re-scoring of saved eval JSONL.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=50_000)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--update-markdown", type=Path, default=None)
    args = parser.parse_args()

    by_qid = {ex.question_id: ex for ex in load_examples_jsonl(args.dataset)}
    rows = [
        json.loads(line)
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    gold_cache = {}
    rescored: list[dict] = []
    changed = 0
    for rec in rows:
        ex = by_qid[str(rec["question_id"])]
        if rec.get("error_category") == "api_error":
            rescored.append(rec)
            continue

        gold_key = (ex.db_id, ex.sql)
        if gold_key not in gold_cache:
            gold_cache[gold_key] = execute_sql(
                ex.db_path,
                ex.sql,
                timeout_seconds=args.timeout,
                max_rows=args.max_rows,
                trust_gold=True,
            )
        gold_res = gold_cache[gold_key]

        pred_sql = extract_sql(rec.get("raw_output") or "")
        pred_res = execute_sql(
            ex.db_path,
            pred_sql,
            timeout_seconds=args.timeout,
            max_rows=args.max_rows,
        )
        comp = compare_results(pred_res, gold_res, mode="bird_set", gold_sql=ex.sql)
        cat = classify_error(pred_res, gold_res, comp)

        if cat.value != rec.get("error_category") or bool(comp.is_match) != bool(
            rec.get("is_match")
        ):
            changed += 1
            print(
                f"  changed qid={ex.question_id} ({ex.db_id}): "
                f"{rec.get('error_category')} -> {cat.value} "
                f"(match {rec.get('is_match')} -> {comp.is_match})"
            )

        updated = dict(rec)
        updated.update(
            {
                "pred_sql": pred_sql,
                "is_match": bool(comp.is_match),
                "compare_reason": comp.reason,
                "pred_status": pred_res.status.value,
                "pred_error": pred_res.error,
                "gold_status": gold_res.status.value,
                "gold_error": gold_res.error,
                "error_category": cat.value,
                "sql_elapsed_ms": pred_res.elapsed_ms,
            }
        )
        rescored.append(updated)

    args.predictions.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rescored) + "\n",
        encoding="utf-8",
    )
    summary = summarize_eval_records(rescored)
    summary["run_name"] = rescored[0]["run_name"] if rescored else args.predictions.stem
    summary["max_rows"] = args.max_rows
    summary_path = args.predictions.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Rescored {len(rescored)} rows ({changed} changed): "
        f"EX={summary['execution_accuracy'] * 100:.1f}% ({summary['correct']}/{summary['scorable']}), "
        f"valid_sql={summary['valid_sql_rate'] * 100:.1f}%"
    )
    if args.update_markdown is not None:
        summary_files = sorted(args.predictions.parent.glob("*.summary.json"))
        summaries = [json.loads(p.read_text(encoding="utf-8")) for p in summary_files]
        args.update_markdown.write_text(render_baseline_markdown(summaries), encoding="utf-8")
        print(f"Updated {args.update_markdown}")


if __name__ == "__main__":
    main()
