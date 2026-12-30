"""Strict db_id-disjoint dataset splitting, stratified sampling, and leakage audits."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from sqlsmith.data.bird import BirdExample

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class LeakageReport:
    """Audit report checking DB and normalized-question overlap across splits."""

    train_dbs: int
    val_dbs: int
    test_dbs: int
    train_val_db_overlap: tuple[str, ...]
    train_test_db_overlap: tuple[str, ...]
    val_test_db_overlap: tuple[str, ...]
    train_val_question_overlap: int
    train_test_question_overlap: int
    val_test_question_overlap: int

    @property
    def has_db_leakage(self) -> bool:
        return bool(
            self.train_val_db_overlap or self.train_test_db_overlap or self.val_test_db_overlap
        )

    @property
    def is_clean(self) -> bool:
        return not self.has_db_leakage


def _normalize_question(text: str) -> str:
    lowered = text.lower().strip()
    cleaned = _NON_ALNUM_RE.sub(" ", lowered)
    return _WS_RE.sub(" ", cleaned).strip()


def split_by_db_id(
    examples: list[BirdExample],
    *,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[BirdExample], list[BirdExample]]:
    """Split examples into (train, val) strictly by unique ``db_id``."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be strictly between 0 and 1.")

    unique_dbs = sorted({ex.db_id for ex in examples})
    if len(unique_dbs) < 2:
        raise ValueError(f"Need at least 2 distinct databases to split (got {len(unique_dbs)}).")

    rng = random.Random(seed)
    rng.shuffle(unique_dbs)

    n_val = max(1, min(len(unique_dbs) - 1, round(len(unique_dbs) * val_ratio)))
    val_dbs = set(unique_dbs[:n_val])

    train = [ex for ex in examples if ex.db_id not in val_dbs]
    val = [ex for ex in examples if ex.db_id in val_dbs]
    return train, val


def make_stratified_slice(
    examples: list[BirdExample],
    *,
    max_examples: int = 200,
    seed: int = 42,
) -> list[BirdExample]:
    """Sample a deterministic slice stratified proportionally by ``difficulty``."""
    if max_examples <= 0:
        raise ValueError("max_examples must be positive.")
    if len(examples) <= max_examples:
        return list(examples)

    rng = random.Random(seed)
    by_diff: dict[str, list[BirdExample]] = defaultdict(list)
    for ex in examples:
        by_diff[ex.difficulty].append(ex)

    for items in by_diff.values():
        rng.shuffle(items)

    total = len(examples)
    allocations: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    assigned = 0

    for diff in sorted(by_diff):
        exact = (len(by_diff[diff]) / total) * max_examples
        base = min(len(by_diff[diff]), int(exact))
        allocations[diff] = base
        assigned += base
        remainders.append((exact - base, diff))

    # Largest remainder method preserves exact target size.
    for _, diff in sorted(remainders, reverse=True):
        if assigned >= max_examples:
            break
        if allocations[diff] < len(by_diff[diff]):
            allocations[diff] += 1
            assigned += 1

    selected: list[BirdExample] = []
    for diff in sorted(by_diff):
        selected.extend(by_diff[diff][: allocations[diff]])
    rng.shuffle(selected)
    return selected


def audit_leakage(
    train: list[BirdExample],
    val: list[BirdExample],
    test: list[BirdExample] | None = None,
) -> LeakageReport:
    """Audit database-ID and normalized-question overlap across splits."""
    test_items = test or []
    train_dbs = {ex.db_id for ex in train}
    val_dbs = {ex.db_id for ex in val}
    test_dbs = {ex.db_id for ex in test_items}

    train_qs = {_normalize_question(ex.question) for ex in train if ex.question.strip()}
    val_qs = {_normalize_question(ex.question) for ex in val if ex.question.strip()}
    test_qs = {_normalize_question(ex.question) for ex in test_items if ex.question.strip()}

    return LeakageReport(
        train_dbs=len(train_dbs),
        val_dbs=len(val_dbs),
        test_dbs=len(test_dbs),
        train_val_db_overlap=tuple(sorted(train_dbs & val_dbs)),
        train_test_db_overlap=tuple(sorted(train_dbs & test_dbs)),
        val_test_db_overlap=tuple(sorted(val_dbs & test_dbs)),
        train_val_question_overlap=len(train_qs & val_qs),
        train_test_question_overlap=len(train_qs & test_qs),
        val_test_question_overlap=len(val_qs & test_qs),
    )


def save_examples_jsonl(examples: list[BirdExample], path: str | Path) -> Path:
    """Write examples to UTF-8 JSONL."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
    return out


def load_examples_jsonl(path: str | Path) -> list[BirdExample]:
    """Read examples from UTF-8 JSONL."""
    items: list[BirdExample] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                items.append(BirdExample.from_dict(json.loads(line)))
    return items
