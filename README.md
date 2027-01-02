# sqlsmith

Verifiable multi-table Text-to-SQL specialist: **QLoRA SFT → DPO/GRPO** on **`Qwen/Qwen2.5-Coder-7B-Instruct`**, quantized and served with **`vLLM`**, benchmarked against **Gemini** on schema-disjoint BIRD splits.

## Status

- [x] **Phase 0:** Repo scaffold, CI, read-only SQLite execution sandbox (`sqlglot` AST guard + hard timeout), canonical execution comparator, unit tests
- [x] **Phase 1:** BIRD dev download (1,534 rows, 11 DBs), `db_id`-disjoint splitter & leakage audit, cache-friendly schema formatter, token profiler, error taxonomy, resumable eval runner + full 200-row `gemini-3.5-flash-lite` baseline (`60.0%` EX, `99.5%` valid SQL, `p95 = 12.8s`)
- [x] **Phase 2:** Verified dataset curation (`birdsql/bird23-train-filtered` audited: `5,631` train / `970` val / `1,534` dev, `0` DB & question overlap), FK-preserving schema pruning, hard-negative DPO pair builder, and Kaggle `T4 x2` notebook (`notebooks/kaggle_phase2_baseline_and_rollouts.ipynb`)
- [x] **Phase 3:** Completion-only QLoRA SFT (`r=16`, 60 steps / `0.17` epoch on Kaggle `T4 x2` DDP → **`55.1%` EX**, `+1.8 pp` vs. Base `53.3%`, `0.0%` syntax/runtime errors, `55.9%` moderate beating Gemini `55.0%`!), OOM-proof precomputed-ref DPO (`train_dpo.py`), GRPO (`train_grpo.py`), `merge_lora.py`, `eval_adapter.py`, and ablation report ([ablations.md](docs/ablations.md))
- [x] **Phase 4:** Domain-calibrated quantization (`quantize_model.py`: AWQ/FP8), `vLLM` presets + prefix caching (`vllm_config.py`), Modal scale-to-zero app (`modal_app.py`), async SSE load tester (`load_test_vllm.py`), break-even QPS economics (`economics.py`), and Pareto plotter (`plot_pareto.py`)
- [x] **Phase 5:** FastAPI gateway (`src/sqlsmith/api/`), safe custom-DDL validation, optional labeled `+1` repair pass, Streamlit side-by-side demo UI (`ui/app.py`), `Dockerfile`, and `docker-compose.yml`
- [ ] **Phase 6:** Portfolio write-up, demo GIF, and interview notes

## Quickstart (Phase 0)

```bash
uv sync --extra dev
uv run ruff check .
uv run pytest
```
