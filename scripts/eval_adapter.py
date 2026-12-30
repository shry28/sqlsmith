"""Evaluate a Hugging Face base model, merged checkpoint, or LoRA adapter on BIRD JSONL."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from sqlsmith.data import load_examples_jsonl
from sqlsmith.eval import GenerationResponse, run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate local HF model or LoRA adapter.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--max-input-tokens", type=int, default=6144)
    parser.add_argument("--max-rows", type=int, default=50_000)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    examples = load_examples_jsonl(args.dataset)
    if args.limit > 0:
        examples = examples[: args.limit]

    compute_dtype = torch.bfloat16 if args.bf16 else torch.float16
    tok_src = str(args.adapter_dir) if args.adapter_dir is not None else args.base_model
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=compute_dtype,
    )
    if args.adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(args.adapter_dir))
    model.eval()

    label = f"{args.base_model}+{args.adapter_dir.name}" if args.adapter_dir else args.base_model

    def _gen(messages: list[dict[str, str]]) -> GenerationResponse:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_input_tokens,
        ).to(model.device)
        in_len = int(inputs["input_ids"].shape[1])
        t0 = time.monotonic()
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        lat_ms = (time.monotonic() - t0) * 1000.0
        gen_ids = out[0][in_len:]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        return GenerationResponse(
            text=text,
            input_tokens=in_len,
            output_tokens=int(gen_ids.shape[0]),
            latency_ms=lat_ms,
            model=label,
        )

    _, summary = run_evaluation(
        examples,
        _gen,
        args.output,
        run_name=args.run_name,
        max_rows=args.max_rows,
        resume=not args.no_resume,
        progress_callback=lambda i, t, r: (
            print(
                f"[{i}/{t}] db={r['db_id']} diff={r['difficulty']} "
                f"match={r['is_match']} cat={r['error_category']} lat={r['llm_latency_ms']:.0f}ms"
            )
            if (i == 1 or i % 20 == 0 or i == t)
            else None
        ),
    )
    print(
        f"\nDONE {summary['run_name']}: "
        f"EX={summary['execution_accuracy'] * 100:.1f}% "
        f"({summary['correct']}/{summary['scorable']}), "
        f"valid_sql={summary['valid_sql_rate'] * 100:.1f}%, "
        f"p50={summary['latency_ms'].get('p50', 0):.0f}ms, "
        f"p95={summary['latency_ms'].get('p95', 0):.0f}ms"
    )


if __name__ == "__main__":
    main()
