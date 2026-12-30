"""Download BIRD dev (SQLite, ~346 MB zip), verify gold execution, and profile prompt tokens."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from sqlsmith.data import (
    BIRD_DEV_URL,
    audit_leakage,
    build_text_to_sql_messages,
    download_and_extract_zip,
    extract_db_schema,
    load_bird_split,
    make_stratified_slice,
    profile_prompt_lengths,
    render_schema_prompt,
    save_examples_jsonl,
)


def _locate_dev_files(root: Path) -> tuple[Path, Path]:
    json_candidates = sorted(root.rglob("dev.json"))
    if not json_candidates:
        raise FileNotFoundError(f"Could not locate dev.json under {root}")
    json_path = json_candidates[0]

    db_dir_candidates = [
        json_path.parent / "dev_databases",
        *sorted(p for p in root.rglob("dev_databases") if p.is_dir()),
    ]
    for db_dir in db_dir_candidates:
        if db_dir.is_dir():
            return json_path, db_dir
    raise FileNotFoundError(f"Could not locate dev_databases/ under {root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare BIRD dev benchmark locally.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/bird_dev"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--slice-size", type=int, default=200)
    parser.add_argument("--sample-rows", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--keep-zip", action="store_true")
    args = parser.parse_args()

    if not args.skip_download:
        print(f"Downloading & extracting BIRD dev from {BIRD_DEV_URL} -> {args.raw_dir} ...")
        download_and_extract_zip(BIRD_DEV_URL, args.raw_dir, keep_zip=args.keep_zip)

    dev_json, db_root = _locate_dev_files(args.raw_dir)
    examples = load_bird_split(dev_json, db_root, require_db=True)
    dev_slice = make_stratified_slice(examples, max_examples=args.slice_size, seed=args.seed)

    save_examples_jsonl(examples, args.out_dir / "bird_dev_full.jsonl")
    save_examples_jsonl(dev_slice, args.out_dir / f"bird_dev_slice_{len(dev_slice)}.jsonl")

    schema_texts: dict[str, str] = {}
    prompts_by_db: list[tuple[str, str]] = []
    for ex in examples:
        if ex.db_id not in schema_texts:
            schema = extract_db_schema(ex.db_path, db_id=ex.db_id, sample_rows=args.sample_rows)
            schema_texts[ex.db_id] = render_schema_prompt(schema, include_sample_rows=True)
        msgs = build_text_to_sql_messages(
            schema_texts[ex.db_id],
            ex.question,
            evidence=ex.evidence,
            strict_format=True,
        )
        prompts_by_db.append((ex.db_id, msgs[0]["content"] + "\n" + msgs[1]["content"]))

    profile = profile_prompt_lengths(prompts_by_db)
    leakage = audit_leakage(train=[], val=[], test=examples)

    report = {
        "dev_examples": len(examples),
        "dev_slice_examples": len(dev_slice),
        "distinct_dbs": leakage.test_dbs,
        "token_profile": asdict(profile),
    }
    report_path = args.out_dir / "bird_dev_profile.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Loaded {len(examples)} BIRD dev examples across {leakage.test_dbs} databases.")
    print(f"Saved full dev + stratified slice ({len(dev_slice)}) to {args.out_dir}")
    print(
        f"Prompt tokens ({profile.tokenizer_name}): "
        f"min={profile.min_tokens}, p50={profile.p50:.0f}, p95={profile.p95:.0f}, "
        f"p99={profile.p99:.0f}, max={profile.max_tokens} "
        f"(>2048: {profile.over_2048}, >4096: {profile.over_4096}, >8192: {profile.over_8192})"
    )
    print(f"Largest DBs: {profile.largest_dbs}")


if __name__ == "__main__":
    main()
