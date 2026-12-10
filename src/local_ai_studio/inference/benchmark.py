"""
Pillar 7d (llm-inference/BENCHMARKS.md & run_bench.sh):
Hardware Inspector & Live Local Ollama Inference Benchmark.
"""

from __future__ import annotations

import platform
import subprocess
from typing import Any, Dict, List, Optional

from local_ai_studio.core.ollama_client import OllamaClient


def inspect_local_hardware() -> Dict[str, Any]:
    """Detect local CPU, OS, NVIDIA GPU (via nvidia-smi), and Ollama models."""
    info: Dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "processor": platform.processor() or platform.machine(),
        "gpu": None,
    }

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 4:
                info["gpu"] = {
                    "name": parts[0],
                    "vram_total_mb": int(float(parts[1])),
                    "vram_free_mb": int(float(parts[2])),
                    "vram_total_gb": round(float(parts[1]) / 1024.0, 2),
                    "driver_version": parts[3],
                }
    except (FileNotFoundError, subprocess.SubprocessError, ValueError):
        info["gpu"] = None

    ollama = OllamaClient()
    info["ollama"] = ollama.health()
    return info


def run_live_benchmark(
    model: Optional[str] = None,
    prompt: str = "Explain why KV cache grows linearly with context length in 3 concise sentences.",
    num_predict: int = 96,
) -> Dict[str, Any]:
    """Run a live generation benchmark against local Ollama and report real tok/s."""
    ollama = OllamaClient()
    res = ollama.chat(
        messages=[{"role": "user", "content": prompt}],
        model=model,
        temperature=0.0,
        num_predict=num_predict,
    )
    return {
        "model": res.model,
        "prompt_tokens": res.prompt_eval_count,
        "generated_tokens": res.eval_count,
        "prefill_tok_per_sec": res.prefill_tok_per_sec,
        "decode_tok_per_sec": res.decode_tok_per_sec,
        "total_seconds": res.total_seconds,
        "sample_output": res.content,
    }


def benchmark_multiple_models(models: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    ollama = OllamaClient()
    if not models:
        health = ollama.health()
        models = [
            m["name"]
            for m in health.get("models", [])
            if "embed" not in m["name"].lower()
        ]
    results = []
    for m in models:
        results.append(run_live_benchmark(model=m))
    return results
