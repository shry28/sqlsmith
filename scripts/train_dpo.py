"""Stage 2A: Hard-negative DPO with PEFT implicit reference model (ref_model=None)."""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
from typing import Any

from sqlsmith.training import format_dpo_record, load_training_config


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DPO starting from an SFT LoRA adapter.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--dpo-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()

    cfg = load_training_config(args.config)
    if args.bf16:
        cfg.hardware_profile = "ampere_plus"
        cfg.use_fp16 = False
        cfg.use_bf16 = True
        cfg.validate_precision()

    model_name = args.base_model or cfg.base_model
    beta = args.beta if args.beta is not None else cfg.dpo.beta
    lr = args.lr or cfg.dpo.learning_rate
    epochs = args.epochs or cfg.dpo.epochs

    import torch
    from datasets import Dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    compute_dtype = torch.bfloat16 if cfg.use_bf16 else torch.float16
    report_to = "wandb" if os.environ.get("WANDB_API_KEY") else "none"

    tokenizer = AutoTokenizer.from_pretrained(args.sft_adapter)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    raw_rows = _read_jsonl(args.dpo_jsonl)
    formatted = [format_dpo_record(row, tokenizer) for row in raw_rows]
    # Drop overly long prompts instead of silently truncating DDL.
    kept = [
        row
        for row in formatted
        if len(tokenizer(row["prompt"], add_special_tokens=False)["input_ids"])
        <= cfg.dpo.max_prompt_length
    ]
    print(
        f"DPO dataset: kept={len(kept)}/{len(formatted)} (max_prompt={cfg.dpo.max_prompt_length})"
    )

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
    # ref_model=None lets PEFT disable the adapter to obtain the reference policy with 0 extra VRAM.
    model = PeftModel.from_pretrained(base, str(args.sft_adapter), is_trainable=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dpo_params = inspect.signature(DPOConfig.__init__).parameters
    dpo_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir / "checkpoints"),
        "num_train_epochs": epochs,
        "max_steps": args.max_steps,
        "per_device_train_batch_size": cfg.dpo.per_device_train_batch_size,
        "gradient_accumulation_steps": cfg.dpo.gradient_accumulation_steps,
        "learning_rate": lr,
        "beta": beta,
        "fp16": cfg.use_fp16,
        "bf16": cfg.use_bf16,
        "optim": "paged_adamw_8bit",
        "logging_steps": 10,
        "save_strategy": "steps",
        "save_steps": 50,
        "save_total_limit": 2,
        "seed": cfg.seed,
        "report_to": report_to,
        "remove_unused_columns": False,
    }
    if "max_prompt_length" in dpo_params:
        dpo_kwargs["max_prompt_length"] = cfg.dpo.max_prompt_length
    if "max_length" in dpo_params:
        dpo_kwargs["max_length"] = cfg.dpo.max_length

    trainer_params = inspect.signature(DPOTrainer.__init__).parameters
    tok_kw = "processing_class" if "processing_class" in trainer_params else "tokenizer"
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=DPOConfig(**dpo_kwargs),
        train_dataset=Dataset.from_list(kept),
        **{tok_kw: tokenizer},
    )

    train_result = trainer.train()
    adapter_dir = args.output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    summary = {
        "stage": "dpo",
        "base_model": model_name,
        "sft_adapter": str(args.sft_adapter),
        "beta": beta,
        "learning_rate": lr,
        "epochs": epochs,
        "pairs_used": len(kept),
        "hardware_profile": cfg.hardware_profile,
        "train_metrics": dict(train_result.metrics),
        "adapter_dir": str(adapter_dir),
    }
    (args.output_dir / "dpo_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"DONE DPO adapter -> {adapter_dir}")


if __name__ == "__main__":
    main()
