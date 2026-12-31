"""Stage 1: Completion-only QLoRA SFT for Qwen2.5-Coder-7B-Instruct (Kaggle T4 fp16-safe)."""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
from typing import Any

from sqlsmith.training import (
    load_training_config,
    pad_completion_only_batch,
    tokenize_sft_records,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _make_torch_collator(pad_token_id: int):
    import torch

    def _collate(features: list[dict[str, list[int]]]) -> dict[str, Any]:
        padded = pad_completion_only_batch(features, pad_token_id=pad_token_id)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in padded.items()}

    return _collate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run completion-only QLoRA SFT.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument(
        "--max-eval-samples",
        type=int,
        default=200,
        help="Cap eval_loss validation set size for fast T4 checkpoints (0 = all).",
    )
    parser.add_argument("--bf16", action="store_true", help="Switch to Ampere+ bf16 profile.")
    args = parser.parse_args()

    cfg = load_training_config(args.config)
    if args.bf16:
        cfg.hardware_profile = "ampere_plus"
        cfg.use_fp16 = False
        cfg.use_bf16 = True
        cfg.validate_precision()

    model_name = args.base_model or cfg.base_model
    lora_r = args.lora_r or cfg.lora.r
    lora_alpha = args.lora_alpha or (lora_r * 2 if args.lora_r else cfg.lora.alpha)
    lr = args.lr or cfg.sft.learning_rate
    epochs = args.epochs or cfg.sft.epochs
    max_seq_len = args.max_seq_length or cfg.sft.max_seq_length
    grad_accum = args.grad_accum or cfg.sft.gradient_accumulation_steps

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    compute_dtype = torch.bfloat16 if cfg.use_bf16 else torch.float16
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = local_rank == 0
    if world_size > 1:
        torch.cuda.set_device(local_rank)
    report_to = "wandb" if os.environ.get("WANDB_API_KEY") and is_main else "none"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_raw = _read_jsonl(args.train_jsonl)
    val_raw = _read_jsonl(args.val_jsonl)
    train_tok, train_stats = tokenize_sft_records(train_raw, tokenizer, max_seq_length=max_seq_len)
    val_tok, val_stats = tokenize_sft_records(val_raw, tokenizer, max_seq_length=max_seq_len)
    if args.max_eval_samples > 0 and len(val_tok) > args.max_eval_samples:
        step = len(val_tok) / args.max_eval_samples
        val_tok = [val_tok[int(i * step)] for i in range(args.max_eval_samples)]

    if is_main:
        print(
            f"SFT DDP world_size={world_size} | grad_accum={grad_accum} | "
            f"effective_batch={world_size * cfg.sft.per_device_train_batch_size * grad_accum}"
        )
        print(
            f"SFT tokenized train: kept={train_stats.kept}, dropped_len={train_stats.dropped_over_length}, "
            f"supervised={train_stats.supervised_tokens:,}/{train_stats.total_tokens:,} "
            f"({train_stats.supervised_ratio_pct:.2f}%)"
        )
        print(
            f"SFT tokenized val:   kept={val_stats.kept} (using {len(val_tok)} for fast eval_loss), "
            f"dropped_len={val_stats.dropped_over_length}, "
            f"supervised={val_stats.supervised_ratio_pct:.2f}%"
        )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map={"": local_rank},
        dtype=compute_dtype,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    # Qwen2.5 has untied 152k-vocab embed_tokens & lm_head; keeping those frozen
    # matrices in compute_dtype (fp16) instead of fp32 saves ~2.2 GiB VRAM on T4.
    for emb_fn in (model.get_input_embeddings, model.get_output_embeddings):
        layer = emb_fn()
        if (
            layer is not None
            and getattr(layer, "weight", None) is not None
            and layer.weight.dtype == torch.float32
        ):
            layer.weight.data = layer.weight.data.to(compute_dtype)
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_kw = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir / "checkpoints"),
        "num_train_epochs": epochs,
        "max_steps": args.max_steps,
        "per_device_train_batch_size": cfg.sft.per_device_train_batch_size,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": lr,
        "lr_scheduler_type": cfg.sft.lr_scheduler_type,
        ("warmup_ratio" if "warmup_ratio" in ta_params else "warmup_steps"): cfg.sft.warmup_ratio,
        "fp16": cfg.use_fp16,
        "bf16": cfg.use_bf16,
        "optim": "paged_adamw_8bit",
        "logging_steps": 10,
        eval_kw: "steps",
        "eval_steps": args.eval_steps,
        "save_strategy": "steps",
        "save_steps": args.eval_steps,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "prediction_loss_only": True,
        "seed": cfg.seed,
        "report_to": report_to,
        "remove_unused_columns": False,
    }
    if "group_by_length" in ta_params:
        ta_kwargs["group_by_length"] = True
    if "max_grad_norm" in ta_params:
        ta_kwargs["max_grad_norm"] = 1.0
    if "ddp_find_unused_parameters" in ta_params and world_size > 1:
        ta_kwargs["ddp_find_unused_parameters"] = False
    if "save_only_model" in ta_params:
        ta_kwargs["save_only_model"] = True

    import torch.nn.functional as F

    class CompletionOnlyTrainer(Trainer):
        """Run lm_head strictly on supervised SQL tokens to avoid 3+ GiB fp32 logits."""

        def __init__(self, *t_args: Any, **t_kwargs: Any) -> None:
            super().__init__(*t_args, **t_kwargs)
            self.model_accepts_loss_kwargs = False

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            **kwargs: Any,
        ) -> Any:
            del kwargs
            labels = inputs["labels"]
            unwrapped = model.module if hasattr(model, "module") else model
            base_causal = (
                unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
            )
            backbone = base_causal.model
            lm_head = base_causal.lm_head

            hidden = backbone(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                use_cache=False,
            ).last_hidden_state

            sup_pos = (labels != -100).nonzero(as_tuple=False)
            seq_len = labels.shape[1]
            if sup_pos.numel() == 0:
                start_idx, end_idx = 0, seq_len - 1
            else:
                first_sup = int(sup_pos[:, 1].min().item())
                last_sup = int(sup_pos[:, 1].max().item())
                # hidden[t - 1] predicts labels[t]
                start_idx = max(0, first_sup - 1)
                end_idx = last_sup

            sup_hidden = hidden[:, start_idx:end_idx, :].to(lm_head.weight.dtype)
            logits = F.linear(sup_hidden, lm_head.weight, lm_head.bias).float()
            targets = labels[:, start_idx + 1 : end_idx + 1].contiguous()
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
            # Trainer.prediction_step slices outputs[1:] when return_outputs=True.
            return (loss, (loss, logits)) if return_outputs else loss

    trainer = CompletionOnlyTrainer(
        model=model,
        args=TrainingArguments(**ta_kwargs),
        train_dataset=Dataset.from_list(train_tok),
        eval_dataset=Dataset.from_list(val_tok),
        data_collator=_make_torch_collator(tokenizer.pad_token_id),
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    adapter_dir = args.output_dir / "adapter"
    if trainer.is_world_process_zero():
        unwrapped_final = (
            trainer.accelerator.unwrap_model(model)
            if hasattr(trainer, "accelerator")
            else (model.module if hasattr(model, "module") else model)
        )
        unwrapped_final.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)

        summary = {
            "stage": "sft",
            "base_model": model_name,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "learning_rate": lr,
            "epochs": epochs,
            "max_steps": args.max_steps,
            "world_size": world_size,
            "max_seq_length": max_seq_len,
            "hardware_profile": cfg.hardware_profile,
            "train_tokens": {
                "kept": train_stats.kept,
                "dropped_over_length": train_stats.dropped_over_length,
                "supervised_ratio_pct": round(train_stats.supervised_ratio_pct, 2),
            },
            "val_tokens": {
                "kept": val_stats.kept,
                "dropped_over_length": val_stats.dropped_over_length,
                "supervised_ratio_pct": round(val_stats.supervised_ratio_pct, 2),
            },
            "train_metrics": dict(train_result.metrics),
            "eval_metrics": dict(eval_metrics),
            "adapter_dir": str(adapter_dir),
        }
        (args.output_dir / "sft_metrics.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(f"DONE SFT adapter -> {adapter_dir} | eval_loss={eval_metrics.get('eval_loss')}")

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
