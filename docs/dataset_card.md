# Phase 2 Dataset Card & Split Integrity Audit

## Sources
- **Training pool:** [`birdsql/bird23-train-filtered`](https://huggingface.co/datasets/birdsql/bird23-train-filtered) (`6,601` curated BIRD train examples — filtered by the BIRD team to reduce schema inconsistencies and unfaithful question-SQL pairs).
- **Training SQLite DBs:** Official BIRD `train.zip` (`8.92 GB` compressed) — processed inside **Kaggle `/kaggle/tmp/`** (~70 GB scratch) so the laptop's `C:\` drive stays free.
- **Untouched final test benchmark:** Official BIRD `dev.zip` (`1,534` examples, `11` SQLite databases, stratified `200`-row fast slice `bird_dev_slice_200.jsonl`).

## Strict `db_id`-Disjoint Split Audit (Verified Locally)

| Split | Examples | Distinct DBs | DB Overlap w/ Other Splits | Normalized Question Overlap |
| :--- | ---: | ---: | ---: | ---: |
| `train` | `5,631` | `59` | `0` | `0` |
| `val` (`val_ratio=0.15`, `seed=42`) | `970` | `10` | `0` | `0` |
| `dev` *(untouched test)* | `1,534` | `11` | `0` | `0` |

> **Note:** Exact verified counts after SQLite execution filtering (`dropped_execution_failed`, `prune_stage_counts`, and `dpo_pairs.summary.json`) are generated automatically inside Kaggle into `dataset_card.json` when running [`notebooks/kaggle_phase2_baseline_and_rollouts.ipynb`](../notebooks/kaggle_phase2_baseline_and_rollouts.ipynb).

## Design Decisions Driven by Phase 1 Findings
1. **Graceful FK-preserving schema pruning (`src/sqlsmith/data/pruning.py`):**
   - Cascade: `full (3 sample rows)` → `sample_1` → `ddl_only` → `fk_table_pruned` (relevance-ranked tables + 1-hop FK neighbor closure).
   - Eliminates catastrophic mid-DDL truncation when fitting `T4` VRAM budgets (`max_prompt_tokens=3584` for training; `6144` for evaluation).
2. **Hard-negative prioritization for DPO (`src/sqlsmith/data/curation.py`):**
   - Ranks **executable wrong-SQL negatives** ahead of syntax errors:
     1. `column_count_mismatch` *(addressed directly — 6.5% of Phase 1 Gemini errors)*
     2. `columns_swapped`
     3. `wrong_result_join_or_agg` / `empty_result` *(32.5% of Phase 1 errors)*
     4. `schema_link_error` / `runtime_error` / `timeout`
     5. `syntax_error` / `format_violation` / `blocked_unsafe_sql`
   - Prefers **on-policy passing rollouts** as `chosen` when available (in-distribution), falling back to formatted gold SQL.
3. **Cache-friendly prompt ordering:** Stable schema DDL prefix appears before `Evidence` and `Question`, maximizing KV prefix-cache hit rates in Phase 4 `vLLM` serving.

## Running Phase 2 on Kaggle (`T4 x2` Free GPU)
1. Upload your repo (push to GitHub and set `REPO_URL`, or upload the repo folder as a private Kaggle dataset named `sqlsmith-src`).
2. Upload [`notebooks/kaggle_phase2_baseline_and_rollouts.ipynb`](../notebooks/kaggle_phase2_baseline_and_rollouts.ipynb) with **Accelerator: `GPU T4 x2`** and **Internet: `ON`**.
3. Run all cells — artifacts saved to `/kaggle/working/sqlsmith_phase2/`:
   - `sft_train.jsonl`, `sft_val.jsonl`, `rl_prompts_train.jsonl`, `dataset_card.json`
   - `qwen25_coder_7b_base_slice200.jsonl` + `.summary.json` *(apples-to-apples before-FT baseline vs. Gemini `60.0%`)*
   - `dpo_pairs.jsonl` + `.summary.json` *(execution-verified hard-negative preference pairs)*
4. Save `/kaggle/working/sqlsmith_phase2/` as a Kaggle Output / Dataset to feed straight into **Phase 3 (QLoRA SFT → DPO / GRPO)**.
