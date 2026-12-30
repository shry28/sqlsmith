# sqlsmith

Verifiable multi-table Text-to-SQL specialist: **QLoRA SFT → DPO/GRPO** on **`Qwen/Qwen2.5-Coder-7B-Instruct`**, quantized and served with **`vLLM`**, benchmarked against **Gemini** on schema-disjoint BIRD splits.

## Status

- [x] **Phase 0:** Repo scaffold, CI, read-only SQLite execution sandbox (`sqlglot` AST guard + hard timeout), canonical execution comparator, unit tests
- [x] **Phase 1:** BIRD dev download (1,534 rows, 11 DBs), `db_id`-disjoint splitter & leakage audit, cache-friendly schema formatter, token profiler, error taxonomy, resumable eval runner + full 200-row `gemini-3.5-flash-lite` baseline (`60.0%` EX, `99.5%` valid SQL, `p95 = 12.8s`)
- [x] **Phase 2:** Verified dataset curation (`birdsql/bird23-train-filtered` audited: `5,631` train / `970` val / `1,534` dev, `0` DB & question overlap), FK-preserving schema pruning, hard-negative DPO pair builder, and Kaggle `T4 x2` notebook (`notebooks/kaggle_phase2_baseline_and_rollouts.ipynb`)
- [ ] **Phase 3:** Kaggle `T4 x2` (`fp16` QLoRA) SFT → DPO (and optional GRPO) + ablations
- [ ] **Phase 4:** Quantization (`BF16` vs `AWQ`/`FP8`), `vLLM` prefix caching & concurrency Pareto benchmarks
- [ ] **Phase 5:** Modal scale-to-zero deploy, FastAPI gateway, Streamlit side-by-side demo UI
- [ ] **Phase 6:** Portfolio write-up, demo GIF, and interview notes

## Quickstart (Phase 0)

```bash
uv sync --extra dev
uv run ruff check .
uv run pytest
```
