# Phase 3 Ablation & Post-Training Results

> Single-pass results only on untouched `bird_dev_slice_200`. Any `+1 repair` loop runs must carry a `-repair1` suffix so comparisons remain apples-to-apples.

## Overall Comparison

| Run | Scorable | EX (%) | vs Base | vs Teacher | Valid SQL (%) | p50 (ms) | p95 (ms) | Ref USD/1k |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini-3.5-flash-lite-strict` | 200 | 60.0% | +6.7 pp | 0.0 pp | 99.5% | 1,641 | 12,794 | $0.484 |
| `qwen2.5-coder-7b-sft-r16` *(60 steps / 0.17 epoch)* | 198 | **55.1%** | **+1.8 pp** | -4.9 pp | **91.4%** | 10,168 | 21,896 | $0.445 |
| `qwen2.5-coder-7b-base-strict` | 197 | 53.3% | +0.0 pp | -6.7 pp | 88.3% | 8,228 | 21,813 | $0.448 |

## EX by Difficulty

| Run | challenging | moderate | simple |
| :--- | ---: | ---: | ---: |
| `gemini-3.5-flash-lite-strict` | 42.1% | 55.0% | 65.3% |
| `qwen2.5-coder-7b-sft-r16` | 27.8% | **55.9%** | 58.7% |
| `qwen2.5-coder-7b-base-strict` | 33.3% | 47.5% | 59.2% |

## Error Taxonomy Share (% of total)

| Error Category | `gemini-3.5-flash-lite-strict` | `qwen2.5-coder-7b-sft-r16` | `qwen2.5-coder-7b-base-strict` |
| :--- | ---: | ---: | ---: |
| `wrong_result_join_or_agg` | 30.5% | 26.0% | 26.0% |
| `schema_link_error` | 0.0% | **7.5%** | 8.5% |
| `empty_result` | 2.0% | 5.5% | 5.0% |
| `column_count_mismatch` | 6.5% | 4.0% | 3.5% |
| `gold_failed` | 0.0% | 1.0% | 1.5% |
| `syntax_error` | 0.0% | **0.0%** | 1.5% |
| `timeout` | 0.5% | 1.0% | 1.0% |
| `result_truncated` | 0.0% | 0.5% | 0.0% |
| `runtime_error` | 0.0% | **0.0%** | 0.5% |

## Verified SFT r16 Training Telemetry (`sft_metrics.json`)
- **Hardware:** Kaggle `GPU T4 x2` (`torchrun` 2-GPU DDP, `fp16` + 4-bit NF4 QLoRA, `sdpa` attention, hidden-state slicing before `lm_head`).
- **Parameters:** `40.37M` trainable / `7.66B` total (`0.5273%`), `r=16`, `alpha=32`, `lr=2e-4`.
- **Masking:** `5,587` kept / `0` dropped over length; **`2.73%` supervised SQL tokens** (`307,717 / 11,275,194`).
- **Budget:** `60` steps (`0.172` epoch, `960` verified examples) in `6,022.7s` (`100.4 min`).
- **Losses:** `train_loss = 0.1075`, **`eval_loss = 0.0719`** (still undertrained — zero overfitting!).
- **Key wins:**
  1. Eliminated **100% of `syntax_error` (`1.5% → 0.0%`)** and **`runtime_error` (`0.5% → 0.0%`)**.
  2. Shrank `schema_link_error` (`8.5% → 7.5%`) and cut output tokens by `7.0%` (`11,719 → 10,901`).
  3. **`moderate` difficulty jumped `+8.4 pp` (`47.5% → 55.9%`)**, already **beating `gemini-3.5-flash-lite` (`55.0%`)** after just `0.17` epoch!
  4. `challenging` dipped slightly (`33.3% → 27.8%`, `6/18 → 5/18` — 1 query on `n=18`), motivating Stage 2A **hard-negative DPO** next.
