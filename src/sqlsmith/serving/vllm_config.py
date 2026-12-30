"""Hardware-tuned vLLM launch configurations with prefix caching for Text-to-SQL."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VllmPreset:
    """Reproducible vLLM serving settings for one GPU / precision profile."""

    name: str
    gpu_name: str
    dtype: str
    quantization: str | None
    max_model_len: int
    gpu_memory_utilization: float
    enable_prefix_caching: bool = True
    max_num_seqs: int = 32
    enforce_eager: bool = False


VLLM_PRESETS: dict[str, VllmPreset] = {
    "t4_awq": VllmPreset(
        name="t4_awq",
        gpu_name="T4",
        dtype="half",  # T4 lacks native bf16 tensor cores
        quantization="awq",
        max_model_len=6144,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        max_num_seqs=16,
    ),
    "l4_awq": VllmPreset(
        name="l4_awq",
        gpu_name="L4",
        dtype="bfloat16",
        quantization="awq",
        max_model_len=6144,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        max_num_seqs=32,
    ),
    "l4_fp8": VllmPreset(
        name="l4_fp8",
        gpu_name="L4",
        dtype="bfloat16",
        quantization="fp8",
        max_model_len=6144,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        max_num_seqs=32,
    ),
    "a10g_bf16": VllmPreset(
        name="a10g_bf16",
        gpu_name="A10G",
        dtype="bfloat16",
        quantization=None,
        max_model_len=6144,
        gpu_memory_utilization=0.92,
        enable_prefix_caching=True,
        max_num_seqs=32,
    ),
    "l40s_fp8": VllmPreset(
        name="l40s_fp8",
        gpu_name="L40S",
        dtype="bfloat16",
        quantization="fp8",
        max_model_len=8192,
        gpu_memory_utilization=0.92,
        enable_prefix_caching=True,
        max_num_seqs=64,
    ),
}


def build_vllm_serve_args(
    model_path: str,
    preset_name: str = "l4_awq",
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    served_model_name: str | None = None,
    enable_prefix_caching: bool | None = None,
) -> list[str]:
    """Return the exact ``vllm serve`` command list for a preset."""
    if preset_name not in VLLM_PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}; expected one of {sorted(VLLM_PRESETS)}.")
    preset = VLLM_PRESETS[preset_name]
    use_apc = (
        preset.enable_prefix_caching if enable_prefix_caching is None else enable_prefix_caching
    )

    cmd = [
        "vllm",
        "serve",
        model_path,
        "--host",
        host,
        "--port",
        str(port),
        "--dtype",
        preset.dtype,
        "--max-model-len",
        str(preset.max_model_len),
        "--gpu-memory-utilization",
        str(preset.gpu_memory_utilization),
        "--max-num-seqs",
        str(preset.max_num_seqs),
    ]
    if preset.quantization:
        cmd.extend(["--quantization", preset.quantization])
    if use_apc:
        cmd.append("--enable-prefix-caching")
    if preset.enforce_eager:
        cmd.append("--enforce-eager")
    if served_model_name:
        cmd.extend(["--served-model-name", served_model_name])
    return cmd
