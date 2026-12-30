"""Prompt token-length profiling to prevent silent schema truncation during training."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class TokenProfile:
    """Summary statistics of prompt token lengths across a dataset split."""

    count: int
    min_tokens: int
    p50: float
    p90: float
    p95: float
    p99: float
    max_tokens: int
    over_2048: int
    over_4096: int
    over_8192: int
    tokenizer_name: str
    largest_dbs: tuple[tuple[str, int], ...] = ()


def make_default_token_counter() -> tuple[str, Callable[[str], int]]:
    """Return a fast approximate token counter using tiktoken (cl100k_base) if installed."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return "tiktoken:cl100k_base", lambda text: len(enc.encode(text, disallowed_special=()))
    except ImportError:
        return "approx:chars_div_4", lambda text: max(1, (len(text) + 3) // 4)


def profile_prompt_lengths(
    prompts_by_db: list[tuple[str, str]],
    *,
    count_fn: Callable[[str], int] | None = None,
    tokenizer_name: str | None = None,
    top_k_dbs: int = 5,
) -> TokenProfile:
    """Compute token-length percentiles and truncation risk counts."""
    if not prompts_by_db:
        raise ValueError("prompts_by_db must not be empty.")

    if count_fn is None:
        default_name, count_fn = make_default_token_counter()
        resolved_name = tokenizer_name or default_name
    else:
        resolved_name = tokenizer_name or "custom"

    lengths: list[int] = []
    max_by_db: dict[str, int] = {}
    for db_id, text in prompts_by_db:
        n_tok = count_fn(text)
        lengths.append(n_tok)
        if n_tok > max_by_db.get(db_id, 0):
            max_by_db[db_id] = n_tok

    arr = np.asarray(lengths, dtype=np.int64)
    largest = tuple(sorted(max_by_db.items(), key=lambda kv: kv[1], reverse=True)[:top_k_dbs])

    return TokenProfile(
        count=int(arr.size),
        min_tokens=int(arr.min()),
        p50=float(np.percentile(arr, 50)),
        p90=float(np.percentile(arr, 90)),
        p95=float(np.percentile(arr, 95)),
        p99=float(np.percentile(arr, 99)),
        max_tokens=int(arr.max()),
        over_2048=int((arr > 2048).sum()),
        over_4096=int((arr > 4096).sum()),
        over_8192=int((arr > 8192).sum()),
        tokenizer_name=resolved_name,
        largest_dbs=largest,
    )
