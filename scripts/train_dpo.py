"""Stage 2A: OOM-proof, completion-only Hard-Negative DPO for Kaggle T4 (16 GB VRAM).

Why a custom DPO loop instead of black-box DPOTrainer?
- Qwen2.5 has an untied 152k-token vocabulary. Standard DPOTrainer concatenates
  chosen + rejected and materializes full [2, T, 152064] fp32 logits (~4.4 GiB!).
- Here we:
  1. Keep frozen embed_tokens & lm_head in fp16 (~2.2 GiB saved).
  2. Precompute reference log-probs once using ``model.disable_adapter()`` (0 extra VRAM).
  3. Run backbone hidden states sequentially for chosen and rejected, slicing strictly
     to completion tokens before ``F.linear(..., lm_head.weight).float()`` (~35 MiB!).
  4. Apply exact Rafailov et al. (2023) DPO loss with zero TRL API version churn.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

from sqlsmith.training import build_completion_only_example, load_training_config


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _extract_msg_content(value: Any) -> str:
    if isinstance(value, list) and value:
        return str(value[-1].get("content") or "")
    if isinstance(value, dict):
        return str(value.get("content") or "")
    return str(value or "")


def compute_dpo_loss_and_metrics(
    policy_chosen_logp: Any,
    policy_rejected_logp: Any,
    ref_chosen_logp: float,
    ref_rejected_logp: float,
    *,
    beta: float = 0.1,
) -> tuple[Any, dict[str, float]]:
    """Compute exact DPO loss and reward telemetry for one preference pair."""
    import torch.nn.functional as F

    chosen_reward = beta * (policy_chosen_logp - ref_chosen_logp)
    rejected_reward = beta * (policy_rejected_logp - ref_rejected_logp)
    margin = chosen_reward - rejected_reward
    loss = -F.logsigmoid(margin)
    return loss, {
        "loss": float(loss.detach().item()),
        "chosen_reward": float(chosen_reward.detach().item()),
        "rejected_reward": float(rejected_reward.detach().item()),
        "margin": float(margin.detach().item()),
        "acc": 1.0 if float(margin.detach().item()) > 0.0 else 0.0,
    }


def _completion_sum_logprob(
    model: Any,
    input_ids_list: list[int],
    labels_list: list[int],
    *,
    device: Any,
) -> Any:
    """Compute summed log-probability over supervised completion tokens only."""
    import torch
    import torch.nn.functional as F

    input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=device)
    labels = torch.tensor([labels_list], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)

    unwrapped = model.module if hasattr(model, "module") else model
    base_causal = unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
    backbone = base_causal.model
    lm_head = base_causal.lm_head

    hidden = backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    ).last_hidden_state

    sup_pos = (labels != -100).nonzero(as_tuple=False)
    first_sup = int(sup_pos[:, 1].min().item())
    last_sup = int(sup_pos[:, 1].max().item())
    start_idx = max(0, first_sup - 1)
    end_idx = last_sup

    sup_hidden = hidden[:, start_idx:end_idx, :].to(lm_head.weight.dtype)
    logits = F.linear(sup_hidden, lm_head.weight, lm_head.bias).float()
    targets = labels[:, start_idx + 1 : end_idx + 1].contiguous()

    log_probs = F.log_softmax(logits, dim=-1)
    safe_targets = targets.clamp(min=0)
    gathered = log_probs.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    mask = (targets != -100).to(gathered.dtype)
    return (gathered * mask).sum()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OOM-proof completion-only DPO.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--dpo-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-length", type=int, default=None)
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
    max_seq_len = args.max_seq_length or cfg.dpo.max_length

    import torch
    from bitsandbytes.optim import PagedAdamW8bit
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    compute_dtype = torch.bfloat16 if cfg.use_bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.sft_adapter)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_rows = _read_jsonl(args.dpo_jsonl)
    pairs: list[dict[str, Any]] = []
    dropped_len = 0
    for row in raw_rows:
        chosen_txt = _extract_msg_content(row["chosen"])
        rejected_txt = _extract_msg_content(row["rejected"])
        c_tok = build_completion_only_example(
            row["prompt"], chosen_txt, tokenizer, max_seq_length=max_seq_len
        )
        r_tok = build_completion_only_example(
            row["prompt"], rejected_txt, tokenizer, max_seq_length=max_seq_len
        )
        if c_tok is None or r_tok is None:
            dropped_len += 1
            continue
        pairs.append({"chosen": c_tok, "rejected": r_tok, "qid": row.get("question_id", "")})

    if not pairs:
        raise RuntimeError("No valid DPO pairs fit within max_seq_length.")
    print(
        f"DPO pairs tokenized: kept={len(pairs)}, dropped_len={dropped_len}, max_len={max_seq_len}"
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
        dtype=compute_dtype,
        attn_implementation="sdpa",
    )
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(
        base,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    # Keep untied frozen 152k-vocab matrices in fp16 to save ~2.2 GiB on T4.
    for emb_fn in (base.get_input_embeddings, base.get_output_embeddings):
        layer = emb_fn()
        if (
            layer is not None
            and getattr(layer, "weight", None) is not None
            and layer.weight.dtype == torch.float32
        ):
            layer.weight.data = layer.weight.data.to(compute_dtype)

    model = PeftModel.from_pretrained(base, str(args.sft_adapter), is_trainable=True)
    device = next(model.parameters()).device

    # Precompute reference log-probs from the SFT policy (adapter frozen & intact = ref policy!).
    # Using the SFT checkpoint itself as pi_ref prevents drifting away from SFT SQL formatting.
    print(f"Precomputing SFT reference log-probs for {len(pairs)} pairs...")
    t_ref = time.monotonic()
    model.eval()
    ref_chosen: list[float] = []
    ref_rejected: list[float] = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=compute_dtype):
        for pair in pairs:
            rc = _completion_sum_logprob(
                model,
                pair["chosen"]["input_ids"],
                pair["chosen"]["labels"],
                device=device,
            )
            rr = _completion_sum_logprob(
                model,
                pair["rejected"]["input_ids"],
                pair["rejected"]["labels"],
                device=device,
            )
            ref_chosen.append(float(rc.item()))
            ref_rejected.append(float(rr.item()))
    print(f"Reference log-probs ready in {time.monotonic() - t_ref:.1f}s")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = PagedAdamW8bit(trainable_params, lr=lr)
    total_opt_steps = math.ceil((len(pairs) * epochs) / args.grad_accum)
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    t_train = time.monotonic()
    opt_step = 0
    micro_in_step = 0
    history: list[dict[str, float]] = []
    acc_buf: list[dict[str, float]] = []
    stopped = False

    for epoch in range(epochs):
        indices = list(range(len(pairs)))
        rng.shuffle(indices)
        for idx in indices:
            pair = pairs[idx]
            with torch.amp.autocast("cuda", dtype=compute_dtype):
                pi_c = _completion_sum_logprob(
                    model,
                    pair["chosen"]["input_ids"],
                    pair["chosen"]["labels"],
                    device=device,
                )
                pi_r = _completion_sum_logprob(
                    model,
                    pair["rejected"]["input_ids"],
                    pair["rejected"]["labels"],
                    device=device,
                )
                loss, metrics = compute_dpo_loss_and_metrics(
                    pi_c, pi_r, ref_chosen[idx], ref_rejected[idx], beta=beta
                )
            (loss / args.grad_accum).backward()
            acc_buf.append(metrics)
            micro_in_step += 1

            is_last_in_epoch = idx == indices[-1] and epoch == epochs - 1
            if micro_in_step >= args.grad_accum or is_last_in_epoch:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                micro_in_step = 0

                avg = {k: sum(m[k] for m in acc_buf) / len(acc_buf) for k in acc_buf[0]}
                avg["step"] = float(opt_step)
                history.append(avg)
                acc_buf.clear()

                if opt_step == 1 or opt_step % 5 == 0 or opt_step >= total_opt_steps:
                    print(
                        f"DPO step {opt_step}/{total_opt_steps} | "
                        f"loss={avg['loss']:.4f} | margin={avg['margin']:.3f} | "
                        f"acc={avg['acc']:.2f} | "
                        f"r_c={avg['chosen_reward']:.3f} r_r={avg['rejected_reward']:.3f}"
                    )

                if opt_step >= total_opt_steps:
                    stopped = True
                    break
        if stopped:
            break

    train_runtime = time.monotonic() - t_train
    args.output_dir.mkdir(parents=True, exist_ok=True)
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
        "grad_accum": args.grad_accum,
        "optimizer_steps": opt_step,
        "pairs_used": len(pairs),
        "dropped_over_length": dropped_len,
        "hardware_profile": cfg.hardware_profile,
        "train_runtime_seconds": round(train_runtime, 2),
        "initial_metrics": history[0] if history else {},
        "final_metrics": history[-1] if history else {},
        "history": history,
        "adapter_dir": str(adapter_dir),
    }
    (args.output_dir / "dpo_metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(f"DONE DPO adapter -> {adapter_dir} in {train_runtime:.1f}s")


if __name__ == "__main__":
    main()
