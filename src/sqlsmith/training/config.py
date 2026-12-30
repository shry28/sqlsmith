"""Typed training configuration loader supporting Kaggle T4 (fp16) and Ampere+ (bf16)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class LoraParams(BaseModel):
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


class SftParams(BaseModel):
    epochs: int = 2
    learning_rate: float = 2.0e-4
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"
    completion_only_loss: bool = True
    max_seq_length: int = 4096


class DpoParams(BaseModel):
    epochs: int = 1
    learning_rate: float = 2.0e-5
    beta: float = 0.1
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    max_prompt_length: int = 3584
    max_length: int = 4096


class GrpoParams(BaseModel):
    epochs: int = 1
    learning_rate: float = 5.0e-6
    num_generations: int = 4
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    max_prompt_length: int = 3072
    max_completion_length: int = 320
    max_steps: int = 150


class TrainingConfig(BaseModel):
    base_model: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    seed: int = 42
    hardware_profile: Literal["kaggle_t4", "ampere_plus"] = "kaggle_t4"
    use_fp16: bool = True
    use_bf16: bool = False
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    lora: LoraParams = Field(default_factory=LoraParams)
    sft: SftParams = Field(default_factory=SftParams)
    dpo: DpoParams = Field(default_factory=DpoParams)
    grpo: GrpoParams = Field(default_factory=GrpoParams)

    def validate_precision(self) -> None:
        if self.use_fp16 and self.use_bf16:
            raise ValueError("Set only one of use_fp16 or use_bf16.")
        if self.hardware_profile == "kaggle_t4" and self.use_bf16:
            raise ValueError("Kaggle T4 GPUs lack native bf16 tensor cores; set use_fp16=True.")


def load_training_config(path: str | Path = "configs/default.yaml") -> TrainingConfig:
    """Load training settings from the project YAML config."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    train = dict(raw.get("training") or {})
    project = dict(raw.get("project") or {})
    model = dict(raw.get("model") or {})

    cfg = TrainingConfig(
        base_model=model.get("base_model", "Qwen/Qwen2.5-Coder-7B-Instruct"),
        seed=project.get("seed", 42),
        **train,
    )
    cfg.validate_precision()
    return cfg
