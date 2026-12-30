"""Build execution-verified, DB-disjoint SFT, val, and GRPO datasets from BIRD train."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from sqlsmith.data import (
    BirdExample,
    audit_leakage,
    build_rl_prompt_records,
    curate_sft_dataset,
    find_sqlite_db,
    load_bird_split,
    load_examples_jsonl,
    split_by_db_id,
    verify_no_db_leakage,
    write_jsonl,
)


def _load_hf_filtered_train(dataset_name: str, db_root: Path) -> list[BirdExample]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split="train")
    examples: list[BirdExample] = []
    missing_dbs: set[str] = set()
    for idx, item in enumerate(ds):
        db_id = str(item["db_id"])
        found = find_sqlite_db(db_root, db_id)
        if found is None:
            missing_dbs.add(db_id)
            continue
        examples.append(
            BirdExample(
                question_id=str(item.get("question_id", idx)),
                db_id=db_id,
                question=str(item.get("question") or "").strip(),
                evidence=str(item.get("evidence") or "").strip(),
                sql=str(item.get("SQL") or item.get("sql") or "").strip(),
                difficulty=str(item.get("difficulty") or "unknown").strip().lower(),
                db_path=str(found.resolve()),
            )
        )
    if missing_dbs:
        print(
            f"WARNING: Skipped {len(missing_dbs)} db_ids missing under {db_root}: "
            f"{sorted(missing_dbs)[:10]}"
        )
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 2 verified Text-to-SQL datasets.")
    parser.add_argument(
        "--db-root", type=Path, required=True, help="Root of BIRD train_databases/."
    )
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default="birdsql/bird23-train-filtered",
        help="HF dataset name (ignored if --train-json is passed).",
    )
    parser.add_argument("--train-json", type=Path, default=None)
    parser.add_argument(
        "--dev-jsonl", type=Path, default=Path("data/processed/bird_dev_full.jsonl")
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/phase2"))
    parser.add_argument("--val-db-ratio", type=float, default=0.15)
    parser.add_argument("--sample-rows", type=int, default=3)
    parser.add_argument("--max-prompt-tokens", type=int, default=3584)
    parser.add_argument("--timeout-seconds", type=float, default=5.0)
    parser.add_argument("--max-rows", type=int, default=50_000)
    parser.add_argument("--drop-over-budget", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.train_json is not None:
        raw_examples = load_bird_split(args.train_json, args.db_root, require_db=False)
        raw_examples = [ex for ex in raw_examples if ex.db_path]
        source_name = str(args.train_json)
    else:
        raw_examples = _load_hf_filtered_train(args.hf_dataset, args.db_root)
        source_name = args.hf_dataset

    if not raw_examples:
        raise RuntimeError(f"No training examples resolved against {args.db_root}")

    train_ex, val_ex = split_by_db_id(raw_examples, val_ratio=args.val_db_ratio, seed=args.seed)
    dev_ex = load_examples_jsonl(args.dev_jsonl) if args.dev_jsonl.is_file() else None

    # Hard safety invariant: abort on any DB overlap across train, val, and untouched dev.
    verify_no_db_leakage(train_ex, val_ex, dev_ex)
    leakage = audit_leakage(train_ex, val_ex, dev_ex)

    sft_train, train_stats = curate_sft_dataset(
        train_ex,
        sample_rows=args.sample_rows,
        max_prompt_tokens=args.max_prompt_tokens,
        timeout_seconds=args.timeout_seconds,
        max_rows=args.max_rows,
        drop_over_budget=args.drop_over_budget,
    )
    sft_val, val_stats = curate_sft_dataset(
        val_ex,
        sample_rows=args.sample_rows,
        max_prompt_tokens=args.max_prompt_tokens,
        timeout_seconds=args.timeout_seconds,
        max_rows=args.max_rows,
        drop_over_budget=args.drop_over_budget,
    )
    rl_train = build_rl_prompt_records(sft_train)

    write_jsonl(sft_train, args.out_dir / "sft_train.jsonl")
    write_jsonl(sft_val, args.out_dir / "sft_val.jsonl")
    write_jsonl(rl_train, args.out_dir / "rl_prompts_train.jsonl")

    card = {
        "source": source_name,
        "seed": args.seed,
        "val_db_ratio": args.val_db_ratio,
        "max_prompt_tokens": args.max_prompt_tokens,
        "sample_rows": args.sample_rows,
        "leakage_audit": asdict(leakage),
        "train_stats": asdict(train_stats),
        "val_stats": asdict(val_stats),
    }
    card_path = args.out_dir / "dataset_card.json"
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")

    print(
        f"DONE Phase 2 datasets ({source_name}) -> {args.out_dir}\n"
        f"  Leakage clean: {leakage.is_clean} "
        f"(dbs: train={leakage.train_dbs}, val={leakage.val_dbs}, dev={leakage.test_dbs})\n"
        f"  SFT train verified: {train_stats.verified_ok}/{train_stats.deduped_count} "
        f"(dropped exec={train_stats.dropped_execution_failed}, prune={train_stats.prune_stage_counts})\n"
        f"  SFT val verified:   {val_stats.verified_ok}/{val_stats.deduped_count} "
        f"(dropped exec={val_stats.dropped_execution_failed}, prune={val_stats.prune_stage_counts})"
    )


if __name__ == "__main__":
    main()
