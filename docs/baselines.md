# Phase 1 Baselines

## Summary Comparison

| Run | Scorable | EX (%) | Valid SQL (%) | p50 Latency (ms) | p95 Latency (ms) | Tokens (In/Out) | Actual USD/1k | Ref Paid USD/1k |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini-3.5-flash-lite-strict` | 5 | 40.0% | 100.0% | 1500 | 5203 | 16,785 / 239 | $0.000 | $0.532 |

## `gemini-3.5-flash-lite-strict` Breakdown

**By Difficulty:**

| Difficulty | Correct / Total | EX (%) |
| :--- | ---: | ---: |
| moderate | 0 / 1 | 0.0% |
| simple | 2 / 4 | 50.0% |

**Error Taxonomy:**

| Category | Count | Share (%) |
| :--- | ---: | ---: |
| `wrong_result_join_or_agg` | 3 | 60.0% |
| `ok` | 2 | 40.0% |

> **Note:** The table above reflects the initial **5-row live smoke run** (resume-safe checkpoint at `outputs/evals/gemini_35_flash_lite_slice200.jsonl`).

## Dataset Audit & Token Profile (BIRD dev)

- **Size:** `1,534` examples across `11` SQLite databases (`bird_dev_full.jsonl` + stratified `bird_dev_slice_200.jsonl`: `simple=121`, `moderate=60`, `challenging=19`).
- **Gold SQL sandbox audit (200-row slice):** `199/200` executed cleanly read-only (`1` hit 5s timeout).
- **Prompt tokens (`tiktoken:cl100k_base`, 3 sample rows/table):** `min=645`, `p50=2,664`, `p95=5,225`, `p99=5,259`, `max=5,321` (`769 > 2048`, `129 > 4096`, `0 > 8192`).
- **Largest DBs:** `european_football_2` (5,321), `card_games` (3,825), `formula_1` (3,160), `california_schools` (2,799), `codebase_community` (2,754).
- **Action taken:** Raised `model.max_seq_length` in `configs/default.yaml` from `4096` to `6144` so wide schemas are not silently truncated.

## Smoke-Run Qualitative Error Inspection

1. `question_id=469` (`card_games`): model emitted `'Yes'`/`'No'` + `LIMIT 1` vs gold `'YES'`/`'NO'` (casing/row-count quirk).
2. `question_id=88` (`california_schools`): model added `WHERE t.rtype = 'S'` and swapped `(School, AdmEmail1)` vs gold `(AdmEmail1, School)`.
3. `question_id=393` (`card_games`): genuine logic bug (`IS NOT NULL AND IS NULL` instead of `IS NULL OR IS NULL`).

## Resume to Full 200-Row Slice

```bash
uv run --no-sync python scripts/run_eval.py \
  --dataset data/processed/bird_dev_slice_200.jsonl \
  --output outputs/evals/gemini_35_flash_lite_slice200.jsonl \
  --run-name gemini-3.5-flash-lite-strict \
  --model gemini-3.5-flash-lite \
  --min-interval 4.2 \
  --update-markdown docs/baselines.md
```
