"""Modal scale-to-zero vLLM OpenAI-compatible server for sqlsmith (Phase 4/5).

Deploy with (after installing ``modal`` and running ``modal setup``):
    modal deploy src/sqlsmith/serving/modal_app.py

Environment variables read inside the container:
    SQLSMITH_MODEL_ID: Hugging Face repo ID or path (default: Qwen/Qwen2.5-Coder-7B-Instruct)
    SQLSMITH_PRESET:   vLLM preset from vllm_config.py (default: l4_awq)
"""

from __future__ import annotations

import os
import subprocess
import time
from typing import Any

try:
    import modal
except ImportError:  # pragma: no cover - optional cloud dep not needed for local tests
    modal = None  # type: ignore[assignment]

MODEL_VOLUME_NAME = "sqlsmith-hf-cache"
DEFAULT_MODEL_ID = os.environ.get("SQLSMITH_MODEL_ID", "Qwen/Qwen2.5-Coder-7B-Instruct")
DEFAULT_PRESET = os.environ.get("SQLSMITH_PRESET", "l4_awq")
VLLM_PORT = 8000

if modal is not None:  # pragma: no cover - runs on Modal infrastructure
    app = modal.App("sqlsmith-vllm")
    hf_cache = modal.Volume.from_name(MODEL_VOLUME_NAME, create_if_missing=True)

    vllm_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("vllm>=0.6.6", "huggingface-hub[hf_transfer]>=0.26.0")
        .env(
            {
                "HF_HOME": "/root/.cache/huggingface",
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
            }
        )
    )

    @app.cls(
        image=vllm_image,
        gpu="L4",
        scaledown_window=180,  # Scale to zero after 3 idle minutes ($0 idle cost)
        timeout=600,
        volumes={"/root/.cache/huggingface": hf_cache},
    )
    @modal.concurrent(max_inputs=32)
    class SqlsmithVllmServer:
        proc: subprocess.Popen[bytes] | None = None

        @modal.enter()
        def start(self) -> None:
            cmd = [
                "vllm",
                "serve",
                DEFAULT_MODEL_ID,
                "--host",
                "0.0.0.0",
                "--port",
                str(VLLM_PORT),
                "--dtype",
                "bfloat16",
                "--max-model-len",
                "6144",
                "--gpu-memory-utilization",
                "0.90",
                "--max-num-seqs",
                "32",
                "--enable-prefix-caching",
                "--served-model-name",
                "sqlsmith",
            ]
            if "awq" in DEFAULT_PRESET.lower() or "awq" in DEFAULT_MODEL_ID.lower():
                cmd.extend(["--quantization", "awq"])
            elif "fp8" in DEFAULT_PRESET.lower() or "fp8" in DEFAULT_MODEL_ID.lower():
                cmd.extend(["--quantization", "fp8"])

            self.proc = subprocess.Popen(cmd)
            self._wait_ready()

        def _wait_ready(self, timeout_seconds: float = 300.0) -> None:
            import urllib.request

            deadline = time.monotonic() + timeout_seconds
            url = f"http://127.0.0.1:{VLLM_PORT}/health"
            while time.monotonic() < deadline:
                if self.proc is not None and self.proc.poll() is not None:
                    raise RuntimeError(f"vLLM exited early with code {self.proc.returncode}")
                try:
                    with urllib.request.urlopen(url, timeout=2) as resp:
                        if resp.status == 200:
                            return
                except Exception:
                    time.sleep(2.0)
            raise TimeoutError("Timed out waiting for vLLM /health endpoint.")

        @modal.exit()
        def stop(self) -> None:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                self.proc.wait(timeout=15)

        @modal.web_server(port=VLLM_PORT, startup_timeout=360)
        def serve(self) -> Any:
            return None
