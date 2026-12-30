# sqlsmith

Verifiable multi-table Text-to-SQL specialist: **QLoRA SFT → DPO/GRPO** on **`Qwen/Qwen2.5-Coder-7B-Instruct`**, quantized and served with **`vLLM`**, benchmarked against **Gemini** on schema-disjoint BIRD splits.

## Status

- [x] **Phase 0:** Repo scaffold, CI, read-only SQLite execution sandbox (`sqlglot` AST guard + hard timeout), canonical execution comparator, unit tests
- [ ] **Phase 1:** BIRD download, strict `db_id`-disjoint splits, baselines (Gemini Free Tier + base 7B), error taxonomy
- [ ] **Phase 2:** Verified dataset curation & on-policy rejection-sampled preference pairs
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
