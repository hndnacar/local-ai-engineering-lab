"""
Pillar 7b (llm-inference/cluster_roofline.py & LOCAL_CLUSTER.md):
Memory-Bandwidth Roofline & Multi-Node Cluster Simulator.

First-principles LLM decode physics:
    time_per_token = active_bytes_per_token / effective_bandwidth (+ network_overhead)
    tok_per_sec = 1.0 / time_per_token

Strict unit discipline:
    1 GiB = 2^30 bytes (1.073741824 GB) — HuggingFace file sizes
    1 GB  = 10^9 bytes — hardware memory bandwidth specs (GB/s)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Literal

GIB_TO_BYTES = 2**30
GB_TO_BYTES = 10**9

ModeType = Literal["single", "pipeline", "tensor"]


@dataclass
class RooflineResult:
    mode: str
    active_bytes_per_token_gb: float
    theoretical_tok_per_sec: float
    realistic_tok_per_sec: float
    read_ms_per_token: float
    network_ms_per_token: float
    total_ms_per_token: float
    bottleneck: str
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "active_bytes_per_token_gb": round(self.active_bytes_per_token_gb, 3),
            "theoretical_tok_per_sec": round(self.theoretical_tok_per_sec, 2),
            "realistic_tok_per_sec": round(self.realistic_tok_per_sec, 2),
            "read_ms_per_token": round(self.read_ms_per_token, 3),
            "network_ms_per_token": round(self.network_ms_per_token, 3),
            "total_ms_per_token": round(self.total_ms_per_token, 3),
            "bottleneck": self.bottleneck,
            "explanation": self.explanation,
        }


def predict_decode_speed(
    model_gib: float,
    active_fraction: float = 1.0,
    vram_bandwidth_gbs: float = 192.0,
    ram_bandwidth_gbs: float = 45.0,
    cpu_offload_fraction: float = 0.0,
    mode: ModeType = "single",
    nodes: int = 1,
    layers: int = 32,
    link_latency_us: float = 300.0,
    efficiency: float = 0.72,
) -> RooflineResult:
    """
    Predict decode tok/s from memory bandwidth and network latency first principles.

    Defaults match an RTX 3050 Ti Laptop (~192 GB/s GDDR6) + DDR4 RAM (~45 GB/s).
    """
    if model_gib <= 0 or vram_bandwidth_gbs <= 0:
        raise ValueError("model_gib and vram_bandwidth_gbs must be positive.")
    if not (0.0 < active_fraction <= 1.0):
        raise ValueError("active_fraction must be in (0, 1].")
    if not (0.0 <= cpu_offload_fraction <= 1.0):
        raise ValueError("cpu_offload_fraction must be in [0, 1].")
    if nodes < 1:
        raise ValueError("nodes must be >= 1.")

    active_bytes = model_gib * GIB_TO_BYTES * active_fraction
    vram_bps = vram_bandwidth_gbs * GB_TO_BYTES
    ram_bps = max(1.0, ram_bandwidth_gbs) * GB_TO_BYTES

    if mode == "single":
        fast_bytes = active_bytes * (1.0 - cpu_offload_fraction)
        slow_bytes = active_bytes * cpu_offload_fraction
        read_sec = (fast_bytes / vram_bps) + (slow_bytes / ram_bps)
        net_sec = 0.0
        bottleneck = "DDR RAM offload bandwidth" if cpu_offload_fraction > 0.25 else "GPU VRAM bandwidth"
        explanation = (
            f"Active weights ({active_bytes / GB_TO_BYTES:.2f} GB/tok) split "
            f"{(1 - cpu_offload_fraction) * 100:.0f}% VRAM / {cpu_offload_fraction * 100:.0f}% RAM."
        )
    elif mode == "pipeline":
        # Nodes execute sequentially; total read time does not shrink, network hops add overhead.
        read_sec = active_bytes / vram_bps
        net_sec = max(0, nodes - 1) * (link_latency_us * 1e-6)
        bottleneck = "Sequential pipeline read + network hops"
        explanation = (
            f"Pipeline across {nodes} nodes gives CAPACITY, not speed: "
            f"each node reads sequentially plus {nodes - 1} network hops per token."
        )
    elif mode == "tensor":
        # All N nodes read 1/N concurrently; multi-node incurs ~2 collective round trips per layer.
        read_sec = (active_bytes / nodes) / vram_bps
        collectives = (2 * layers) if nodes > 1 else 0
        net_sec = collectives * (link_latency_us * 1e-6)
        bottleneck = (
            "Network collective latency (TCP wall)"
            if net_sec > read_sec
            else ("Single-node VRAM bandwidth" if nodes == 1 else "Sharded VRAM bandwidth")
        )
        explanation = (
            f"Tensor parallel across {nodes} nodes divides read by {nodes}x, "
            f"with {collectives} collective round-trips/token ({net_sec * 1e3:.2f} ms)."
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    total_sec_theoretical = read_sec + net_sec
    total_sec_realistic = (read_sec / max(0.1, efficiency)) + net_sec

    return RooflineResult(
        mode=mode,
        active_bytes_per_token_gb=active_bytes / GB_TO_BYTES,
        theoretical_tok_per_sec=1.0 / total_sec_theoretical,
        realistic_tok_per_sec=1.0 / total_sec_realistic,
        read_ms_per_token=read_sec * 1e3,
        network_ms_per_token=net_sec * 1e3,
        total_ms_per_token=total_sec_realistic * 1e3,
        bottleneck=bottleneck,
        explanation=explanation,
    )


def compare_moe_vs_dense_laptop(vram_bandwidth_gbs: float = 448.0, ram_bandwidth_gbs: float = 80.0) -> Dict[str, Any]:
    """Reproduce the signature benchmark insight from all-about-ai/llm-inference."""
    moe_30b = predict_decode_speed(
        model_gib=17.0,
        active_fraction=3.0 / 30.0,
        vram_bandwidth_gbs=vram_bandwidth_gbs,
        ram_bandwidth_gbs=ram_bandwidth_gbs,
        cpu_offload_fraction=0.65,
        mode="single",
    )
    dense_27b = predict_decode_speed(
        model_gib=12.64,
        active_fraction=1.0,
        vram_bandwidth_gbs=vram_bandwidth_gbs,
        ram_bandwidth_gbs=ram_bandwidth_gbs,
        cpu_offload_fraction=0.48,
        mode="single",
    )
    speedup = round(moe_30b.realistic_tok_per_sec / max(0.01, dense_27b.realistic_tok_per_sec), 2)
    return {
        "moe_30b_a3b": moe_30b.to_dict(),
        "dense_27b": dense_27b.to_dict(),
        "moe_speedup_factor": speedup,
        "takeaway": (
            f"MoE 30B-A3B is ~{speedup}x faster than a 27B dense model on the same laptop GPU "
            "because only ~3B active parameters are read per generated token."
        ),
    }
