"""Unit tests for Phase 3 verifiable rewards, completion-only masking, configs, and ablations."""

from __future__ import annotations

import importlib.util
import sqlite3
from pathlib import Path

import pytest

from sqlsmith.training import (
    TrainingConfig,
    build_completion_only_example,
    format_dpo_record,
    load_training_config,
    make_grpo_reward_fn,
    pad_completion_only_batch,
    score_sql_completion,
    tokenize_sft_records,
)


class _FakeTokenizer:
    eos_token = "<|eos|>"
    eos_token_id = 999

    def apply_chat_template(self, conversation, *, tokenize=False, add_generation_prompt=False):
        del tokenize
        text = "\n".join(f"{m['role']}: {m['content']}" for m in conversation)
        return text + ("\nassistant:" if add_generation_prompt else "")

    def __call__(self, text: str, *, add_special_tokens: bool = False):
        del add_special_tokens
        return {"input_ids": [i + 1 for i in range(len(text.split()))]}


@pytest.fixture
def reward_db(tmp_path: Path) -> str:
    db_path = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);
            INSERT INTO users VALUES (1, 'Alice'), (2, 'Bob');
            """
        )
        conn.commit()
    finally:
        conn.close()
    return str(db_path)


def test_score_sql_completion_components_and_safety(reward_db: str) -> None:
    gold = "SELECT name FROM users"

    perfect = score_sql_completion(
        "```sql\nSELECT name FROM users\n```",
        db_path=reward_db,
        gold_sql=gold,
    )
    assert perfect.total == pytest.approx(1.35)
    assert perfect.error_category == "ok"

    # Extra column gets valid + format shaping, but misses column_count & exact match.
    extra_col = score_sql_completion(
        "```sql\nSELECT id, name FROM users\n```",
        db_path=reward_db,
        gold_sql=gold,
    )
    assert extra_col.total == pytest.approx(0.25)
    assert extra_col.error_category == "column_count_mismatch"

    # Right column count, wrong values gets valid + format + column_count shaping.
    wrong_val = score_sql_completion(
        "```sql\nSELECT name FROM users WHERE id = 999\n```",
        db_path=reward_db,
        gold_sql=gold,
    )
    assert wrong_val.total == pytest.approx(0.35)

    # Syntax error with clean fence gets format score only.
    bad_syntax = score_sql_completion(
        "```sql\nSELECT FROM ((\n```",
        db_path=reward_db,
        gold_sql=gold,
    )
    assert bad_syntax.total == pytest.approx(0.10)

    # Unsafe SQL always receives hard negative penalty.
    unsafe = score_sql_completion(
        "```sql\nDELETE FROM users\n```",
        db_path=reward_db,
        gold_sql=gold,
    )
    assert unsafe.total == pytest.approx(-1.0)
    assert unsafe.error_category == "blocked_unsafe_sql"


def test_make_grpo_reward_fn_handles_strings_and_chat_payloads(reward_db: str) -> None:
    fn = make_grpo_reward_fn()
    scores = fn(
        completions=[
            "```sql\nSELECT name FROM users\n```",
            [{"role": "assistant", "content": "DELETE FROM users"}],
        ],
        db_path=[reward_db, reward_db],
        gold_sql=["SELECT name FROM users", "SELECT name FROM users"],
    )
    assert scores[0] == pytest.approx(1.35)
    assert scores[1] == pytest.approx(-1.0)


def test_completion_only_masking_drops_over_length_and_pads() -> None:
    tok = _FakeTokenizer()
    prompt_msgs = [
        {"role": "system", "content": "Be SQL expert"},
        {"role": "user", "content": "CREATE TABLE t (a INT) Question: count rows"},
    ]
    comp = "```sql\nSELECT COUNT(*) FROM t\n```"
    item = build_completion_only_example(prompt_msgs, comp, tok, max_seq_length=100)
    assert item is not None
    assert item["labels"].count(-100) > 0
    assert any(x != -100 for x in item["labels"])

    # Over-length must return None rather than truncating DDL.
    assert build_completion_only_example(prompt_msgs, comp, tok, max_seq_length=5) is None

    records = [
        {
            "prompt_messages": prompt_msgs,
            "messages": [*prompt_msgs, {"role": "assistant", "content": comp}],
        },
        {
            "prompt_messages": prompt_msgs,
            "messages": [*prompt_msgs, {"role": "assistant", "content": " "}],
        },
    ]
    tok_rows, stats = tokenize_sft_records(records, tok, max_seq_length=100)
    assert stats.kept == 1
    assert stats.dropped_empty_completion == 1
    assert 0.0 < stats.supervised_ratio_pct < 100.0

    batch = pad_completion_only_batch(
        [tok_rows[0], {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2]}],
        pad_token_id=0,
    )
    assert len(batch["input_ids"][0]) == len(batch["input_ids"][1])
    assert batch["attention_mask"][1][-1] == 0
    assert batch["labels"][1][-1] == -100


def test_format_dpo_record_and_training_config_validation() -> None:
    tok = _FakeTokenizer()
    row = {
        "prompt": [{"role": "user", "content": "Count rows"}],
        "chosen": [{"role": "assistant", "content": "```sql\nSELECT COUNT(*) FROM t\n```"}],
        "rejected": [{"role": "assistant", "content": "```sql\nSELECT * FROM t\n```"}],
    }
    formatted = format_dpo_record(row, tok)
    assert formatted["prompt"].endswith("assistant:")
    assert formatted["chosen"].endswith("<|eos|>")
    assert formatted["rejected"].endswith("<|eos|>")

    cfg = load_training_config("configs/default.yaml")
    assert cfg.hardware_profile == "kaggle_t4"
    assert cfg.use_fp16 is True
    assert cfg.use_bf16 is False

    with pytest.raises(ValueError, match="bf16"):
        TrainingConfig(
            hardware_profile="kaggle_t4", use_fp16=False, use_bf16=True
        ).validate_precision()


def test_compare_ablations_markdown_and_charts(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "compare_ablations", "scripts/compare_ablations.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    summaries = [
        {
            "run_name": "qwen2.5-coder-7b-base-strict",
            "scorable": 200,
            "execution_accuracy": 0.42,
            "valid_sql_rate": 0.88,
            "latency_ms": {"p50": 2100, "p95": 4200},
            "cost_usd": {"ref_paid_per_1k": 0.48},
            "difficulty": {
                "simple": {"execution_accuracy": 0.50},
                "moderate": {"execution_accuracy": 0.35},
                "challenging": {"execution_accuracy": 0.20},
            },
            "taxonomy": {
                "wrong_result_join_or_agg": {"pct": 40.0},
                "column_count_mismatch": {"pct": 10.0},
            },
        },
        {
            "run_name": "gemini-3.5-flash-lite-strict",
            "scorable": 200,
            "execution_accuracy": 0.60,
            "valid_sql_rate": 0.995,
            "latency_ms": {"p50": 1641, "p95": 12794},
            "cost_usd": {"ref_paid_per_1k": 0.484},
            "difficulty": {
                "simple": {"execution_accuracy": 0.653},
                "moderate": {"execution_accuracy": 0.55},
                "challenging": {"execution_accuracy": 0.421},
            },
            "taxonomy": {
                "wrong_result_join_or_agg": {"pct": 30.5},
                "column_count_mismatch": {"pct": 6.5},
            },
        },
    ]
    md = mod.build_ablation_markdown(
        summaries,
        base_run="qwen2.5-coder-7b-base-strict",
        teacher_run="gemini-3.5-flash-lite-strict",
    )
    assert "+18.0 pp" in md
    assert "`column_count_mismatch`" in md

    charts = mod.render_ablation_charts(summaries, tmp_path / "charts")
    assert len(charts) == 2
    assert all(p.is_file() and p.stat().st_size > 0 for p in charts)
