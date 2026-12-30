# Phase 4 Guide — Quantization, `vLLM` Serving & Pareto Benchmarks

## 1. Domain-Calibrated Quantization
Quantize your merged `fp16` checkpoint from Phase 3 (`scripts/merge_lora.py`) using **real SQL DDL prompts** instead of generic web text:

```bash
# INT4 AWQ (works on T4 / L4 / A10G)
python scripts/quantize_model.py \
  --model-dir /kaggle/tmp/sqlsmith_merged_fp16 \
  --output-dir /kaggle/tmp/sqlsmith_awq \
  --method awq \
  --calib-jsonl /kaggle/input/sqlsmith-phase2/sft_val.jsonl \
  --max-calib-samples 128 \
  --push-to-hub YOUR_USER/sqlsmith-qwen25-coder-7b-awq

# Optional FP8 (Ada/Hopper GPUs: L4 / L40S / H100)
python scripts/quantize_model.py \
  --model-dir /kaggle/tmp/sqlsmith_merged_fp16 \
  --output-dir /kaggle/tmp/sqlsmith_fp8 \
  --method fp8
```

After quantizing, **always** re-evaluate the quantized checkpoint on the exact same `bird_dev_slice_200` to quantify the exact accuracy delta vs. `FP16`/`BF16`.

## 2. Deploy Scale-to-Zero `vLLM` on Modal
- Uses `scaledown_window=180` (idle cost = **`$0`**), persistent HF weight cache Volume (`sqlsmith-hf-cache`), and `--enable-prefix-caching` so repeated DB DDL prefixes hit KV cache automatically.
- Launch preset builder helper: `sqlsmith.serving.build_vllm_serve_args(model_path, preset_name="l4_awq")` (presets: `t4_awq`, `l4_awq`, `l4_fp8`, `a10g_bf16`, `l40s_fp8`).

```bash
pip install modal
modal setup
SQLSMITH_MODEL_ID=YOUR_USER/sqlsmith-qwen25-coder-7b-awq \
SQLSMITH_PRESET=l4_awq \
modal deploy src/sqlsmith/serving/modal_app.py
```

*(Zero-card alternative: run `vllm serve` directly inside a Kaggle `T4 x2` session using `build_vllm_serve_args(model, "t4_awq")` and benchmark against `http://127.0.0.1:8000/v1`!)*

## 3. Run Concurrency Sweep + Prefix-Cache Test
```bash
uv run python scripts/load_test_vllm.py \
  --base-url https://<your-modal-url>/v1 \
  --model sqlsmith \
  --label vllm_l4_awq \
  --concurrency 1,4,8,16 \
  --num-requests 32 \
  --gpu-name L4 \
  --api-usd-per-1k 0.484 \
  --prefix-cache-test \
  --output outputs/benchmarks/vllm_l4_awq.json
```

## 4. Generate Pareto Plots & `docs/benchmarks.md`
```bash
uv run python scripts/plot_pareto.py \
  --loadtests outputs/benchmarks/vllm_l4_awq.json \
  --quant-metas outputs/benchmarks/quant_meta.json \
  --pareto-points outputs/benchmarks/pareto_points.json \
  --output-md docs/benchmarks.md \
  --charts-dir docs/diagrams
```

Outputs:
- `docs/benchmarks.md` (quantization ratio, concurrency table, APC speedup, utilization table, break-even QPS)
- `docs/diagrams/pareto_accuracy_vs_cost.png`
- `docs/diagrams/pareto_accuracy_vs_latency.png`
- `docs/diagrams/vllm_concurrency_scaling.png`
