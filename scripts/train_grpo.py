"""Stage 2B: Verifiable-reward GRPO fine-tuning using SQLite execution rewards."""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
from typing import Any

from sqlsmith.training import load_training_config, make_grpo_reward_fn


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run execution-verified GRPO post-training.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--prompts-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--num-generations", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()

    cfg = load_training_config(args.config)
    if args.bf16:
        cfg.hardware_profile = "ampere_plus"
        cfg.use_fp16 = False
        cfg.use_bf16 = True
        cfg.validate_precision()

    model_name = args.base_model or cfg.base_model
    max_steps = args.max_steps if args.max_steps is not None else cfg.grpo.max_steps
    num_gens = args.num_generations or cfg.grpo.num_generations
    lr = args.lr or cfg.grpo.learning_rate

    import torch
    from datasets import Dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import GRPOConfig, GRPOTrainer

    compute_dtype = torch.bfloat16 if cfg.use_bf16 else torch.float16
    report_to = "wandb" if os.environ.get("WANDB_API_KEY") else "none"

    tokenizer = AutoTokenizer.from_pretrained(args.sft_adapter)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    raw_rows = _read_jsonl(args.prompts_jsonl)
    ds_rows: list[dict[str, str]] = []
    for row in raw_rows:
        prompt_str = tokenizer.apply_chat_template(
            row["prompt"],
            tokenize=False,
            add_generation_prompt=True,
        )
        if (
            len(tokenizer(prompt_str, add_special_tokens=False)["input_ids"])
            <= cfg.grpo.max_prompt_length
        ):
            ds_rows.append(
                {
                    "prompt": prompt_str,
                    "db_path": str(row["db_path"]),
                    "gold_sql": str(row["gold_sql"]),
                }
            )
    print(f"GRPO prompts kept: {len(ds_rows)}/{len(raw_rows)}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=compute_dtype,
    )
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(
        base,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = PeftModel.from_pretrained(base, str(args.sft_adapter), is_trainable=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    grpo_params = inspect.signature(GRPOConfig.__init__).parameters
    grpo_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir / "checkpoints"),
        "max_steps": max_steps,
        "per_device_train_batch_size": cfg.grpo.per_device_train_batch_size,
        "gradient_accumulation_steps": cfg.grpo.gradient_accumulation_steps,
        "learning_rate": lr,
        "num_generations": num_gens,
        "fp16": cfg.use_fp16,
        "bf16": cfg.use_bf16,
        "optim": "paged_adamw_8bit",
        "logging_steps": 5,
        "save_steps": 50,
        "save_total_limit": 2,
        "seed": cfg.seed,
        "report_to": report_to,
    }
    if "max_prompt_length" in grpo_params:
        grpo_kwargs["max_prompt_length"] = cfg.grpo.max_prompt_length
    if "max_completion_length" in grpo_params:
        grpo_kwargs["max_completion_length"] = cfg.grpo.max_completion_length

    trainer_params = inspect.signature(GRPOTrainer.__init__).parameters
    tok_kw = "processing_class" if "processing_class" in trainer_params else "tokenizer"
    reward_fn = make_grpo_reward_fn(timeout_seconds=5.0, max_rows=50_000)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward_fn],
        args=GRPOConfig(**grpo_kwargs),
        train_dataset=Dataset.from_list(ds_rows),
        **{tok_kw: tokenizer},
    )

    train_result = trainer.train()
    adapter_dir = args.output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    summary = {
        "stage": "grpo",
        "base_model": model_name,
        "sft_adapter": str(args.sft_adapter),
        "max_steps": max_steps,
        "num_generations": num_gens,
        "learning_rate": lr,
        "prompts_used": len(ds_rows),
        "hardware_profile": cfg.hardware_profile,
        "train_metrics": dict(train_result.metrics),
        "adapter_dir": str(adapter_dir),
    }
    (args.output_dir / "grpo_metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(f"DONE GRPO adapter -> {adapter_dir}")


if __name__ == "__main__":
    main()
