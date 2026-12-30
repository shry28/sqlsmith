# Phase 3 Post-Training Runbook (Kaggle `T4 x2` Free GPU)

## Pipeline Overview
| Stage | Script | Key Engineering Choice | Default Hyperparams (`kaggle_t4`) |
| :--- | :--- | :--- | :--- |
| **1. QLoRA SFT** | `scripts/train_sft.py` | Completion-only loss (`labels=-100` on DDL prompt), no silent truncation, `paged_adamw_8bit` | `r=16, alpha=32, lr=2e-4, epochs=2, fp16 + NF4` |
| **2A. Hard-Neg DPO** | `scripts/train_dpo.py` | `ref_model=None` PEFT implicit reference (0 extra VRAM!), hard semantic/projection negatives prioritized | `beta=0.1, lr=2e-5, epochs=1, fp16 + NF4` |
| **2B. Verifiable GRPO** | `scripts/train_grpo.py` | Cached SQLite execution reward (`+1.0` EX, `+0.15` valid, `+0.10` col-count, `+0.10` fence, `-1.0` unsafe) | `G=4, lr=5e-6, max_steps=150, fp16 + NF4` |
| **Eval & Ablations** | `scripts/eval_adapter.py` + `scripts/compare_ablations.py` | Single-pass only on untouched `bird_dev_slice_200`; generates `ablations.md` + 2 PNG charts | `max_input_tokens=6144, max_rows=50000` |
| **Merge for Serving** | `scripts/merge_lora.py` | Clean `fp16` `safetensors` merge (`max_shard_size=4GB`) + optional HF Hub push | feeds Phase 4 (`AWQ`/`FP8` + `vLLM`) |

## What to Watch While Training
- **SFT masking log:** Verify `supervised=~2–5%` in stdout — confirms prompt DDL tokens are masked.
- **SFT overfitting:** Compare `eval_loss` every 50 steps (`load_best_model_at_end=True` selects the best checkpoint automatically).
- **DPO stability:** Check `rewards/accuracies` rises cleanly above `0.5` and `rewards/margins` stays positive without collapsing.
- **GRPO safety:** Confirm unsafe-SQL penalty never fires frequently and watch `reward` trend upward over 150 steps.
- **Ablation hygiene:** Always keep single-pass eval runs separate from any future `+1 repair` runs (`-repair1` suffix).

## Run on Kaggle
1. Run [`notebooks/kaggle_phase2_baseline_and_rollouts.ipynb`](../notebooks/kaggle_phase2_baseline_and_rollouts.ipynb) first and save `/kaggle/working/sqlsmith_phase2/` as a Kaggle dataset named `sqlsmith-phase2`.
2. Upload [`notebooks/kaggle_phase3_train_eval.ipynb`](../notebooks/kaggle_phase3_train_eval.ipynb) with **`GPU T4 x2`**, **Internet `ON`**, and attach `sqlsmith-phase2` (+ `sqlsmith-src` or set `REPO_URL`).
3. Leave `RUN_GRPO = False` on the first run to bank SFT + DPO + ablation charts fast; flip `RUN_GRPO = True` on a second pass to compare RL vs. DPO.
4. Once you pick the winning adapter, set `MERGE_BEST = True` (and optional `HF_REPO_ID` with Kaggle Secret `HF_TOKEN`) to export weights for **Phase 4 (`AWQ`/`FP8` quantization + `vLLM`)**.
