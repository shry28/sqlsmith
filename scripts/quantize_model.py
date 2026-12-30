"""Domain-calibrated quantization (AWQ INT4 or FP8) for merged sqlsmith checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _dir_size_gb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024**3)


def _load_sql_calibration_texts(
    jsonl_path: Path, tokenizer, *, max_samples: int = 128
) -> list[str]:
    texts: list[str] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        msgs = row.get("messages") or row.get("prompt_messages")
        if not msgs:
            continue
        rendered = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt="prompt_messages" in row and "messages" not in row,
        )
        texts.append(rendered)
        if len(texts) >= max_samples:
            break
    if not texts:
        raise ValueError(f"No calibration samples loaded from {jsonl_path}")
    return texts


def _quantize_awq(args: argparse.Namespace) -> dict:
    from awq import AutoAWQForCausalLM
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    calib_texts = _load_sql_calibration_texts(
        args.calib_jsonl,
        tokenizer,
        max_samples=args.max_calib_samples,
    )
    print(f"Loaded {len(calib_texts)} domain SQL calibration samples from {args.calib_jsonl}")

    quant_config = {
        "zero_point": True,
        "q_group_size": args.group_size,
        "w_bit": 4,
        "version": "GEMM",
    }
    model = AutoAWQForCausalLM.from_pretrained(str(args.model_dir))
    model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_texts)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_quantized(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    return {"method": "awq", "bits": 4, "group_size": args.group_size, "calib_n": len(calib_texts)}


def _quantize_fp8(args: argparse.Namespace) -> dict:
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(str(args.model_dir), torch_dtype="auto")
    recipe = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"])

    oneshot(model=model, recipe=recipe)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir), save_compressed=True)
    tokenizer.save_pretrained(str(args.output_dir))
    return {"method": "fp8_dynamic", "bits": 8, "group_size": None, "calib_n": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize merged sqlsmith weights for vLLM.")
    parser.add_argument("--model-dir", type=Path, required=True, help="Merged fp16 checkpoint dir.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method", choices=["awq", "fp8"], default="awq")
    parser.add_argument(
        "--calib-jsonl",
        type=Path,
        default=None,
        help="Domain SQL JSONL (e.g. sft_val.jsonl) used to calibrate AWQ.",
    )
    parser.add_argument("--max-calib-samples", type=int, default=128)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--push-to-hub", type=str, default="")
    args = parser.parse_args()

    if args.method == "awq" and args.calib_jsonl is None:
        parser.error("--calib-jsonl is required for AWQ domain calibration.")

    src_gb = _dir_size_gb(args.model_dir)
    meta = _quantize_awq(args) if args.method == "awq" else _quantize_fp8(args)
    out_gb = _dir_size_gb(args.output_dir)

    meta.update(
        {
            "source_dir": str(args.model_dir),
            "output_dir": str(args.output_dir),
            "source_size_gb": round(src_gb, 3),
            "quantized_size_gb": round(out_gb, 3),
            "compression_ratio": round((src_gb / out_gb), 2) if out_gb > 0 else 0.0,
        }
    )
    (args.output_dir / "quant_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"DONE quantization: {json.dumps(meta, indent=2)}")

    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.push_to_hub, exist_ok=True)
        api.upload_folder(folder_path=str(args.output_dir), repo_id=args.push_to_hub)
        print(f"Uploaded quantized model -> https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()
