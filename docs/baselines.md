# Phase 1 Baselines

## Summary Comparison

| Run | Scorable | EX (%) | Valid SQL (%) | p50 Latency (ms) | p95 Latency (ms) | Tokens (In/Out) | Actual USD/1k | Ref Paid USD/1k |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini-3.5-flash-lite-strict` | 200 | 60.0% | 99.5% | 1641 | 12794 | 589,639 / 13,830 | $0.000 | $0.484 |
| `qwen2.5-coder-7b-base-strict` | 197 | 53.3% | 88.3% | 8228 | 21813 | 550,095 / 11,719 | $0.000 | $0.448 |

> **Headline Phase 1→2 gap:** Open-weights **`Qwen2.5-Coder-7B-Instruct` zero-shot (`53.3%`)** trails **`gemini-3.5-flash-lite` (`60.0%`)** by only **6.7 pp** — and **`schema_link_error` (`8.5%`, 17/200) vs. Gemini's `0.0%`** accounts for more than the entire gap!

## `qwen2.5-coder-7b-base-strict` Breakdown *(Kaggle T4, 4-bit NF4 + `fp16`)*

**By Difficulty:**

| Difficulty | Correct / Total | EX (%) |
| :--- | ---: | ---: |
| challenging | 6 / 18 | 33.3% |
| moderate | 28 / 59 | 47.5% |
| simple | 71 / 120 | 59.2% |

**Error Taxonomy:**

| Category | Count | Share (%) |
| :--- | ---: | ---: |
| `ok` | 105 | 52.5% |
| `wrong_result_join_or_agg` | 52 | 26.0% |
| `schema_link_error` | 17 | 8.5% |
| `empty_result` | 10 | 5.0% |
| `column_count_mismatch` | 7 | 3.5% |
| `gold_failed` | 3 | 1.5% |
| `syntax_error` | 3 | 1.5% |
| `timeout` | 2 | 1.0% |
| `runtime_error` | 1 | 0.5% |

## `gemini-3.5-flash-lite-strict` Breakdown

**By Difficulty:**

| Difficulty | Correct / Total | EX (%) |
| :--- | ---: | ---: |
| challenging | 8 / 19 | 42.1% |
| moderate | 33 / 60 | 55.0% |
| simple | 79 / 121 | 65.3% |

**Error Taxonomy:**

| Category | Count | Share (%) |
| :--- | ---: | ---: |
| `ok` | 120 | 60.0% |
| `wrong_result_join_or_agg` | 61 | 30.5% |
| `column_count_mismatch` | 13 | 6.5% |
| `empty_result` | 4 | 2.0% |
| `columns_swapped` | 1 | 0.5% |
| `timeout` | 1 | 0.5% |

**By Database:**

| Database | Correct / Total | EX (%) |
| :--- | ---: | ---: |
| `card_games` | 10 / 24 | 41.7% |
| `california_schools` | 5 / 11 | 45.5% |
| `toxicology` | 8 / 16 | 50.0% |
| `debit_card_specializing` | 4 / 8 | 50.0% |
| `thrombosis_prediction` | 10 / 20 | 50.0% |
| `financial` | 6 / 12 | 50.0% |
| `formula_1` | 13 / 23 | 56.5% |
| `european_football_2` | 12 / 19 | 63.2% |
| `codebase_community` | 20 / 30 | 66.7% |
| `student_club` | 19 / 23 | 82.6% |
| `superhero` | 13 / 14 | 92.9% |

## Eval-Harness Audit & Fixes (Zero Extra API Calls)

Inspecting the raw 200-row run caught two harness issues before Phase 2/3, fixed and re-scored offline via `scripts/rescore_eval.py`:
1. **UI row cap (`1,000`) leaked into offline scoring:** 5 queries returned >1,000 rows and were flagged `result_truncated`. Raising offline eval `max_rows` to `50,000` (keeping `1,000` for the online API) flipped **2 false negatives (`qid=351`, `qid=1059`) to `ok`** and exposed true failure buckets on the other 3.
2. **Duplicate fenced language tag:** `qid=50` emitted ```` ```sql\nsql\nSELECT ... ``` ````. Stripping a leading standalone `sql`/`sqlite` token inside fenced SQL blocks in `extract_sql()` flipped it from `syntax_error` to **`ok`**.
3. **Result:** Initial score moved from `58.8% (117/199)` → **`60.0% (120/200)`**, `valid_sql` **`99.5%`**, with zero `syntax_error`, `schema_link_error`, or `result_truncated` entries.

## Key Engineering Takeaways for Phase 2–3

- **Target #1 — Projection discipline (`6.5%` of total dataset, 13/200):** Gemini frequently returned extra helper columns (e.g., `(CustomerID, Consumption)` instead of `(Consumption)`). Strict SFT + DPO hard negatives directly address this.
- **Target #2 — Joins, filtering & BIRD casing/NULL quirks (`30.5%`, 61/200):** Dominates the error budget, especially on `card_games` (`41.7%`) and `california_schools` (`45.5%`).
- **Target #3 — Tail latency & prompt cost:** `p50 = 1,641 ms`, **`p95 = 12,794 ms`**, avg `2,948` input / `69` output tokens (`$0.484` ref paid USD/1k queries). Shared DB DDL prefixes make KV prefix caching in `vLLM` high-leverage in Phase 4.

## Dataset Audit & Token Profile (BIRD dev)

- **Size:** `1,534` examples across `11` SQLite databases (`bird_dev_full.jsonl` + stratified `bird_dev_slice_200.jsonl`: `simple=121`, `moderate=60`, `challenging=19`).
- **Prompt tokens (`tiktoken:cl100k_base`, 3 sample rows/table):** `min=645`, `p50=2,664`, `p95=5,225`, `p99=5,259`, `max=5,321` (`769 > 2048`, `129 > 4096`, `0 > 8192`).
- **Largest DBs:** `european_football_2` (5,321), `card_games` (3,825), `formula_1` (3,160), `california_schools` (2,799), `codebase_community` (2,754).
- **Action taken:** Raised `model.max_seq_length` in `configs/default.yaml` from `4096` to `6144` so wide schemas are not silently truncated.
