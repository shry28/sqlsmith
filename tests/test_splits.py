"""Unit tests for DB-disjoint splitting, stratified slicing, leakage audit, and token profiling."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from sqlsmith.data import (
    BirdExample,
    audit_leakage,
    load_bird_split,
    load_examples_jsonl,
    make_stratified_slice,
    profile_prompt_lengths,
    save_examples_jsonl,
    split_by_db_id,
)
from sqlsmith.data.bird import _safe_extract_zip


def _make_examples() -> list[BirdExample]:
    items: list[BirdExample] = []
    diffs = ["simple", "moderate", "challenging"]
    qid = 0
    for db_idx in range(10):
        for i in range(6):
            items.append(
                BirdExample(
                    question_id=str(qid),
                    db_id=f"db_{db_idx}",
                    question=f"Question {i} for db {db_idx}?",
                    evidence="",
                    sql="SELECT 1",
                    difficulty=diffs[i % 3],
                    db_path=f"/tmp/db_{db_idx}.sqlite",
                )
            )
            qid += 1
    return items


def test_split_by_db_id_is_disjoint_and_deterministic() -> None:
    examples = _make_examples()
    t1, v1 = split_by_db_id(examples, val_ratio=0.2, seed=7)
    t2, v2 = split_by_db_id(examples, val_ratio=0.2, seed=7)

    assert [e.question_id for e in t1] == [e.question_id for e in t2]
    assert [e.question_id for e in v1] == [e.question_id for e in v2]
    assert len({e.db_id for e in v1}) == 2
    assert len({e.db_id for e in t1}) == 8

    report = audit_leakage(t1, v1)
    assert report.is_clean
    assert not report.has_db_leakage
    assert report.train_val_db_overlap == ()


def test_audit_leakage_detects_db_and_question_overlap() -> None:
    a = BirdExample("1", "db_a", "What is the total?", "", "SELECT 1", "simple")
    b = BirdExample("2", "db_a", "what is the total", "", "SELECT 1", "simple")
    report = audit_leakage([a], [b])
    assert report.has_db_leakage is True
    assert report.is_clean is False
    assert report.train_val_db_overlap == ("db_a",)
    assert report.train_val_question_overlap == 1


def test_stratified_slice_preserves_exact_size_and_proportions() -> None:
    examples = _make_examples()
    sliced = make_stratified_slice(examples, max_examples=15, seed=42)
    assert len(sliced) == 15
    counts = {
        d: sum(1 for e in sliced if e.difficulty == d)
        for d in ("simple", "moderate", "challenging")
    }
    assert counts == {"simple": 5, "moderate": 5, "challenging": 5}


def test_jsonl_roundtrip_and_bird_loader(tmp_path: Path) -> None:
    examples = _make_examples()[:3]
    out = tmp_path / "split.jsonl"
    save_examples_jsonl(examples, out)
    loaded = load_examples_jsonl(out)
    assert loaded == examples

    db_file = tmp_path / "dbs" / "school" / "school.sqlite"
    db_file.parent.mkdir(parents=True)
    db_file.write_bytes(b"")
    bird_json = tmp_path / "dev.json"
    bird_json.write_text(
        json.dumps(
            [
                {
                    "question_id": 99,
                    "db_id": "school",
                    "question": "Count students",
                    "evidence": "active only",
                    "SQL": "SELECT COUNT(*) FROM students",
                    "difficulty": "simple",
                }
            ]
        ),
        encoding="utf-8",
    )
    loaded_bird = load_bird_split(bird_json, tmp_path / "dbs")
    assert len(loaded_bird) == 1
    assert loaded_bird[0].db_path == str(db_file.resolve())
    assert loaded_bird[0].question_id == "99"


def test_safe_extract_zip_blocks_zip_slip(tmp_path: Path) -> None:
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../outside.txt", "boom")
    with pytest.raises(ValueError, match="Unsafe zip entry"):
        _safe_extract_zip(bad_zip, tmp_path / "extract")


def test_profile_prompt_lengths_percentiles() -> None:
    prompts = [("db_small", "short"), ("db_big", "x " * 3000)]
    prof = profile_prompt_lengths(prompts, count_fn=lambda s: len(s), tokenizer_name="chars")
    assert prof.count == 2
    assert prof.min_tokens == 5
    assert prof.max_tokens == 6000
    assert prof.over_4096 == 1
    assert prof.largest_dbs[0][0] == "db_big"
