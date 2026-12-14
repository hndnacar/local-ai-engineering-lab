"""
Pillar 7a (llm-inference/kv_cache_calc.py & SERVING_AT_SCALE.md):
KV-Cache Memory Wall & PagedAttention Calculator.

Core Formula:
    kv_bytes_per_token = 2 * layers * kv_heads * head_dim * dtype_bytes
                         ^ (1 Key tensor + 1 Value tensor)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

# (layers, kv_heads [GQA], head_dim)
MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "llama-3.2-3b": {"layers": 28, "kv_heads": 8, "head_dim": 128, "weights_q4_gb": 2.0},
    "mistral-7b": {"layers": 32, "kv_heads": 8, "head_dim": 128, "weights_q4_gb": 4.4},
    "llama-3-8b": {"layers": 32, "kv_heads": 8, "head_dim": 128, "weights_q4_gb": 4.9},
    "qwen3-8b": {"layers": 36, "kv_heads": 8, "head_dim": 128, "weights_q4_gb": 4.7},
    "qwen3-30b-a3b-moe": {"layers": 48, "kv_heads": 4, "head_dim": 128, "weights_q4_gb": 18.0},
    "llama-3-70b": {"layers": 80, "kv_heads": 8, "head_dim": 128, "weights_q4_gb": 40.0},
    "llama-3-405b": {"layers": 126, "kv_heads": 8, "head_dim": 128, "weights_q4_gb": 226.0},
}

KV_DTYPES: Dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
    "turboquant-3bit": 0.375,
    "turboquant-2bit": 0.25,
}

GPU_VRAM_GB: Dict[str, float] = {
    "RTX 3050 Ti Laptop (4 GB)": 4.0,
    "RTX 5060 Laptop (8 GB)": 8.0,
    "RTX 3090 / 4090 (24 GB)": 24.0,
    "RTX 5090 (32 GB)": 32.0,
    "A100 / H100 (80 GB)": 80.0,
}


def format_bytes(num_bytes: float) -> str:
    for unit, div in (("PB", 1e15), ("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if num_bytes >= div:
            return f"{num_bytes / div:,.2f} {unit}"
    return f"{num_bytes:,.0f} B"


@dataclass
class KVCacheReport:
    model: str
    dtype: str
    seq_len: int
    concurrent: int
    bytes_per_token: float
    bytes_per_conversation: float
    total_kv_bytes: float
    naive_contiguous_waste_pct: float
    paged_attention_waste_pct: float
    gpu_fits: Dict[str, Dict[str, Any]]
    h100_count_kv_only: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "dtype": self.dtype,
            "seq_len": self.seq_len,
            "concurrent": self.concurrent,
            "bytes_per_token": self.bytes_per_token,
            "per_token_human": format_bytes(self.bytes_per_token),
            "bytes_per_conversation": self.bytes_per_conversation,
            "per_conversation_human": format_bytes(self.bytes_per_conversation),
            "total_kv_bytes": self.total_kv_bytes,
            "total_kv_human": format_bytes(self.total_kv_bytes),
            "naive_contiguous_waste_pct": self.naive_contiguous_waste_pct,
            "paged_attention_waste_pct": self.paged_attention_waste_pct,
            "gpu_fits": self.gpu_fits,
            "h100_count_kv_only": round(self.h100_count_kv_only, 2),
        }


def calculate_kv_cache(
    preset: str = "qwen3-8b",
    seq_len: int = 8192,
    dtype: str = "fp16",
    concurrent: int = 1,
    layers: int | None = None,
    kv_heads: int | None = None,
    head_dim: int = 128,
    block_size_tokens: int = 16,
) -> KVCacheReport:
    """Compute KV cache memory footprint and compare naive allocation vs PagedAttention."""
    if dtype not in KV_DTYPES:
        raise ValueError(f"Unsupported dtype '{dtype}'. Choose from {sorted(KV_DTYPES)}")
    if seq_len <= 0 or concurrent <= 0:
        raise ValueError("seq_len and concurrent must be positive integers.")

    if layers is not None and kv_heads is not None:
        if layers <= 0 or kv_heads <= 0 or head_dim <= 0:
            raise ValueError("layers, kv_heads, and head_dim must be positive integers.")
        model_name = f"custom-{layers}L-{kv_heads}kv-{head_dim}d"
        weights_gb = 0.0
    else:
        if preset not in MODEL_PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {sorted(MODEL_PRESETS)}")
        spec = MODEL_PRESETS[preset]
        layers = int(spec["layers"])
        kv_heads = int(spec["kv_heads"])
        head_dim = int(spec["head_dim"])
        weights_gb = float(spec["weights_q4_gb"])
        model_name = preset

    dtype_bytes = KV_DTYPES[dtype]
    bytes_per_token = 2.0 * layers * kv_heads * head_dim * dtype_bytes
    bytes_per_conversation = bytes_per_token * seq_len
    total_kv_bytes = bytes_per_conversation * concurrent

    # Naive static reservation assumes max_seq pre-allocation (~60% wasted on average real prompts).
    # PagedAttention wastes at most half of the final block (< 1-4%).
    naive_waste_pct = 60.0
    paged_waste_pct = round(min(4.0, (block_size_tokens / 2.0) / max(seq_len, 1) * 100.0), 3)

    gpu_fits: Dict[str, Dict[str, Any]] = {}
    for gpu_name, vram_gb in GPU_VRAM_GB.items():
        vram_bytes = vram_gb * 1e9
        kv_only_conv = int(vram_bytes // bytes_per_conversation)
        free_after_weights = max(0.0, (vram_gb - weights_gb) * 1e9)
        with_weights_conv = int(free_after_weights // bytes_per_conversation) if weights_gb > 0 else kv_only_conv
        gpu_fits[gpu_name] = {
            "vram_gb": vram_gb,
            "kv_only_conversations": kv_only_conv,
            "after_q4_weights_conversations": with_weights_conv,
            "fits_model_and_one_conv": with_weights_conv >= 1,
        }

    return KVCacheReport(
        model=model_name,
        dtype=dtype,
        seq_len=seq_len,
        concurrent=concurrent,
        bytes_per_token=bytes_per_token,
        bytes_per_conversation=bytes_per_conversation,
        total_kv_bytes=total_kv_bytes,
        naive_contiguous_waste_pct=naive_waste_pct,
        paged_attention_waste_pct=paged_waste_pct,
        gpu_fits=gpu_fits,
        h100_count_kv_only=total_kv_bytes / (80.0 * 1e9),
    )
