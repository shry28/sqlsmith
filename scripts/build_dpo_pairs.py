"""Build prioritized, execution-verified DPO pairs from sampled model rollouts."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from sqlsmith.data import build_dpo_pairs_from_rollouts, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DPO pairs from rollout JSONL.")
    parser.add_argument("--sft-train", type=Path, required=True, help="Curated sft_train.jsonl.")
    parser.add_argument(
        "--rollouts",
        type=Path,
        required=True,
        help="JSONL rows with {'question_id': ..., 'outputs': [...] | 'output': '...'}.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output dpo_pairs.jsonl.")
    parser.add_argument("--max-pairs-per-question", type=int, default=2)
    parser.add_argument("--timeout-seconds", type=float, default=5.0)
    parser.add_argument("--max-rows", type=int, default=50_000)
    parser.add_argument("--gold-only-chosen", action="store_true")
    args = parser.parse_args()

    sft_records = [
        json.loads(line)
        for line in args.sft_train.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rollouts_by_qid: dict[str, list[str]] = defaultdict(list)
    for line in args.rollouts.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = str(row["question_id"])
        if isinstance(row.get("outputs"), list):
            rollouts_by_qid[qid].extend(str(item) for item in row["outputs"])
        elif isinstance(row.get("output"), str):
            rollouts_by_qid[qid].append(row["output"])

    pairs, summary = build_dpo_pairs_from_rollouts(
        sft_records,
        rollouts_by_qid,
        timeout_seconds=args.timeout_seconds,
        max_rows=args.max_rows,
        max_pairs_per_question=args.max_pairs_per_question,
        prefer_on_policy_chosen=not args.gold_only_chosen,
    )
    write_jsonl(pairs, args.output)
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"DONE DPO pairs -> {args.output}\n"
        f"  Total pairs: {summary['total_pairs']} "
        f"(hard negs: {summary['hard_negative_pairs']} / {summary['hard_negative_pct']:.1f}%)\n"
        f"  Chosen source: on_policy={summary['on_policy_chosen']}, "
        f"gold={summary['gold_fallback_chosen']}\n"
        f"  Rejected categories: {summary['rejected_category_counts']}"
    )


if __name__ == "__main__":
    main()
