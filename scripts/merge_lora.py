"""Merge a trained LoRA adapter into fp16 base weights for quantization and vLLM serving."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base weights.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--push-to-hub", type=str, default="", help="Optional HF repo id.")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {args.base_model} in fp16 on CPU/GPU for clean merge...")
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    peft_model = PeftModel.from_pretrained(base, str(args.adapter_dir))
    merged = peft_model.merge_and_unload()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.output_dir, safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved merged fp16 model -> {args.output_dir}")

    if args.push_to_hub:
        print(f"Pushing merged model to Hugging Face Hub: {args.push_to_hub} ...")
        merged.push_to_hub(args.push_to_hub)
        tokenizer.push_to_hub(args.push_to_hub)
        print("Hub upload complete.")


if __name__ == "__main__":
    main()
