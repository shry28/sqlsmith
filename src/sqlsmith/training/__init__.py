"""Post-training helpers: completion-only masking, verifiable rewards, and typed configs."""

from sqlsmith.training.config import (
    DpoParams,
    GrpoParams,
    LoraParams,
    SftParams,
    TrainingConfig,
    load_training_config,
)
from sqlsmith.training.formatting import (
    MaskedSftStats,
    build_completion_only_example,
    format_dpo_record,
    pad_completion_only_batch,
    tokenize_sft_records,
)
from sqlsmith.training.rewards import (
    RewardBreakdown,
    RewardWeights,
    make_grpo_reward_fn,
    score_sql_completion,
)

__all__ = [
    "DpoParams",
    "GrpoParams",
    "LoraParams",
    "MaskedSftStats",
    "RewardBreakdown",
    "RewardWeights",
    "SftParams",
    "TrainingConfig",
    "build_completion_only_example",
    "format_dpo_record",
    "load_training_config",
    "make_grpo_reward_fn",
    "pad_completion_only_batch",
    "score_sql_completion",
    "tokenize_sft_records",
]
