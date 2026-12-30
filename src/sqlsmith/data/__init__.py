"""Data loading, schema formatting, pruning, splitting, curation, and profiling utilities."""

from sqlsmith.data.bird import (
    BIRD_DEV_URL,
    BIRD_MINIDEV_URL,
    BIRD_TRAIN_URL,
    BirdExample,
    download_and_extract_zip,
    find_sqlite_db,
    load_bird_split,
)
from sqlsmith.data.curation import (
    CurationStats,
    build_dpo_pairs_from_rollouts,
    build_rl_prompt_records,
    canonicalize_sql,
    curate_sft_dataset,
    format_sql_completion,
    verify_no_db_leakage,
    write_jsonl,
)
from sqlsmith.data.profile import TokenProfile, make_default_token_counter, profile_prompt_lengths
from sqlsmith.data.pruning import PrunedSchemaResult, fit_schema_to_budget
from sqlsmith.data.schema import (
    ColumnDescription,
    DatabaseSchema,
    TableSchema,
    build_text_to_sql_messages,
    extract_db_schema,
    render_schema_prompt,
)
from sqlsmith.data.splits import (
    LeakageReport,
    audit_leakage,
    load_examples_jsonl,
    make_stratified_slice,
    save_examples_jsonl,
    split_by_db_id,
)

__all__ = [
    "BIRD_DEV_URL",
    "BIRD_MINIDEV_URL",
    "BIRD_TRAIN_URL",
    "BirdExample",
    "ColumnDescription",
    "CurationStats",
    "DatabaseSchema",
    "LeakageReport",
    "PrunedSchemaResult",
    "TableSchema",
    "TokenProfile",
    "audit_leakage",
    "build_dpo_pairs_from_rollouts",
    "build_rl_prompt_records",
    "build_text_to_sql_messages",
    "canonicalize_sql",
    "curate_sft_dataset",
    "download_and_extract_zip",
    "extract_db_schema",
    "find_sqlite_db",
    "fit_schema_to_budget",
    "format_sql_completion",
    "load_bird_split",
    "load_examples_jsonl",
    "make_default_token_counter",
    "make_stratified_slice",
    "profile_prompt_lengths",
    "render_schema_prompt",
    "save_examples_jsonl",
    "split_by_db_id",
    "verify_no_db_leakage",
    "write_jsonl",
]
