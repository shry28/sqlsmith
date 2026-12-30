"""Data loading, schema formatting, splitting, and token profiling utilities."""

from sqlsmith.data.bird import (
    BIRD_DEV_URL,
    BIRD_MINIDEV_URL,
    BIRD_TRAIN_URL,
    BirdExample,
    download_and_extract_zip,
    find_sqlite_db,
    load_bird_split,
)
from sqlsmith.data.profile import TokenProfile, make_default_token_counter, profile_prompt_lengths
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
    "DatabaseSchema",
    "LeakageReport",
    "TableSchema",
    "TokenProfile",
    "audit_leakage",
    "build_text_to_sql_messages",
    "download_and_extract_zip",
    "extract_db_schema",
    "find_sqlite_db",
    "load_bird_split",
    "load_examples_jsonl",
    "make_default_token_counter",
    "make_stratified_slice",
    "profile_prompt_lengths",
    "render_schema_prompt",
    "save_examples_jsonl",
    "split_by_db_id",
]
