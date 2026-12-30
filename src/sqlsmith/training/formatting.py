"""Completion-only loss masking and TRL-compatible chat formatting helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol


class ChatTokenizer(Protocol):
    """Minimal Hugging Face tokenizer interface needed for masking helpers."""

    eos_token: str | None
    eos_token_id: int | None

    def apply_chat_template(
        self,
        conversation: Sequence[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str: ...

    def __call__(self, text: str, *, add_special_tokens: bool = False) -> dict[str, list[int]]: ...


@dataclass(frozen=True, slots=True)
class MaskedSftStats:
    """Diagnostics proving prompt tokens are masked and no rows silently truncated."""

    kept: int
    dropped_over_length: int
    dropped_empty_completion: int
    total_tokens: int
    supervised_tokens: int

    @property
    def supervised_ratio_pct(self) -> float:
        return (self.supervised_tokens / self.total_tokens * 100.0) if self.total_tokens else 0.0


def build_completion_only_example(
    prompt_messages: Sequence[dict[str, str]],
    completion_text: str,
    tokenizer: ChatTokenizer,
    *,
    max_seq_length: int = 4096,
    ignore_index: int = -100,
) -> dict[str, list[int]] | None:
    """Tokenize one example with ``labels = -100`` on all prompt tokens.

    In Text-to-SQL, DDL prompts are ~95-97% of the sequence while the SQL answer is
    only ~3-5%. Masking prompt tokens concentrates gradient updates strictly on SQL
    generation and prevents memorizing training database DDL.

    Returns ``None`` if the example exceeds ``max_seq_length`` rather than silently
    truncating schema definitions or the target SQL.
    """
    completion = completion_text.strip()
    if not completion:
        return None

    prompt_str = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    eos = tokenizer.eos_token or ""
    completion_with_eos = f"{completion}{eos}"

    prompt_ids = list(tokenizer(prompt_str, add_special_tokens=False)["input_ids"])
    comp_ids = list(tokenizer(completion_with_eos, add_special_tokens=False)["input_ids"])

    if not comp_ids:
        return None

    total_len = len(prompt_ids) + len(comp_ids)
    if total_len > max_seq_length:
        return None

    input_ids = prompt_ids + comp_ids
    attention_mask = [1] * total_len
    labels = [ignore_index] * len(prompt_ids) + comp_ids

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def tokenize_sft_records(
    records: Sequence[dict[str, Any]],
    tokenizer: ChatTokenizer,
    *,
    max_seq_length: int = 4096,
    ignore_index: int = -100,
) -> tuple[list[dict[str, list[int]]], MaskedSftStats]:
    """Tokenize a list of curated SFT records with completion-only loss masking."""
    tokenized: list[dict[str, list[int]]] = []
    dropped_len = 0
    dropped_empty = 0
    total_tokens = 0
    supervised_tokens = 0

    for rec in records:
        if "prompt_messages" in rec and rec.get("messages"):
            prompt_msgs = rec["prompt_messages"]
            completion = str(rec["messages"][-1]["content"])
        else:
            msgs = rec["messages"]
            prompt_msgs = msgs[:-1]
            completion = str(msgs[-1]["content"])

        if not completion.strip():
            dropped_empty += 1
            continue

        item = build_completion_only_example(
            prompt_msgs,
            completion,
            tokenizer,
            max_seq_length=max_seq_length,
            ignore_index=ignore_index,
        )
        if item is None:
            dropped_len += 1
            continue

        total_tokens += len(item["input_ids"])
        supervised_tokens += sum(1 for tok in item["labels"] if tok != ignore_index)
        tokenized.append(item)

    stats = MaskedSftStats(
        kept=len(tokenized),
        dropped_over_length=dropped_len,
        dropped_empty_completion=dropped_empty,
        total_tokens=total_tokens,
        supervised_tokens=supervised_tokens,
    )
    return tokenized, stats


def format_dpo_record(row: dict[str, Any], tokenizer: ChatTokenizer) -> dict[str, str]:
    """Render a DPO pair into exact chat-templated string fields for TRL DPOTrainer."""
    prompt_str = tokenizer.apply_chat_template(
        row["prompt"],
        tokenize=False,
        add_generation_prompt=True,
    )
    chosen_raw = row["chosen"]
    rejected_raw = row["rejected"]
    chosen_text = (
        str(chosen_raw[-1]["content"]) if isinstance(chosen_raw, list) else str(chosen_raw)
    )
    rejected_text = (
        str(rejected_raw[-1]["content"]) if isinstance(rejected_raw, list) else str(rejected_raw)
    )
    eos = tokenizer.eos_token or ""
    return {
        "prompt": prompt_str,
        "chosen": chosen_text.strip() + eos,
        "rejected": rejected_text.strip() + eos,
    }


def pad_completion_only_batch(
    features: Sequence[dict[str, list[int]]],
    *,
    pad_token_id: int,
    ignore_index: int = -100,
) -> dict[str, list[list[int]]]:
    """Right-pad a batch of masked SFT rows without touching torch."""
    max_len = max(len(f["input_ids"]) for f in features)
    batch_ids: list[list[int]] = []
    batch_mask: list[list[int]] = []
    batch_labels: list[list[int]] = []

    for feat in features:
        pad_n = max_len - len(feat["input_ids"])
        batch_ids.append(list(feat["input_ids"]) + [pad_token_id] * pad_n)
        batch_mask.append(list(feat["attention_mask"]) + [0] * pad_n)
        batch_labels.append(list(feat["labels"]) + [ignore_index] * pad_n)

    return {
        "input_ids": batch_ids,
        "attention_mask": batch_mask,
        "labels": batch_labels,
    }
