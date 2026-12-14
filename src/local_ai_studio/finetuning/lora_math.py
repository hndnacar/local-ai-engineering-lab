"""
Pillar 6a (fine-tuning/02-huggingface-peft & 06-advanced-techniques):
Interactive NumPy demonstration of LoRA, DoRA, and PiSSA linear algebra.

Shows concretely *why* PEFT works:
1. LoRA  : W_new = W + (alpha / r) * (B @ A)
2. DoRA  : W_new = m * ((W + ΔW) / ||W + ΔW||_col)   (magnitude + direction)
3. PiSSA : Initialize A, B from top-r SVD components of W (principal singular values)
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def run_peft_math_demo(
    out_features: int = 512,
    in_features: int = 512,
    rank: int = 8,
    alpha: float = 16.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run LoRA, DoRA, and PiSSA matrix decompositions on a synthetic projection layer."""
    if rank <= 0 or rank >= min(out_features, in_features):
        raise ValueError("rank must be > 0 and < min(out_features, in_features)")

    rng = np.random.default_rng(seed)
    # Create a structured low-rank-dominated pretrained weight matrix W
    u_true = rng.normal(0, 0.2, size=(out_features, 16))
    v_true = rng.normal(0, 0.2, size=(16, in_features))
    w_base = (u_true @ v_true) + rng.normal(0, 0.01, size=(out_features, in_features))

    full_params = out_features * in_features
    lora_params = rank * (in_features + out_features)
    dora_params = lora_params + out_features  # + magnitude vector m
    reduction_pct = (1.0 - (lora_params / full_params)) * 100.0

    # --- 1. Standard LoRA ---
    # A initialized with small Gaussian, B initialized with zeros (so initial ΔW = 0)
    lora_a = rng.normal(0, 0.02, size=(rank, in_features))
    lora_b = np.zeros((out_features, rank))
    delta_init = (alpha / rank) * (lora_b @ lora_a)
    # Simulate one gradient update step on B
    lora_b_step1 = rng.normal(0, 0.01, size=(out_features, rank))
    delta_lora = (alpha / rank) * (lora_b_step1 @ lora_a)
    w_lora = w_base + delta_lora

    # --- 2. DoRA (Weight-Decomposed Low-Rank Adaptation) ---
    # For linear weight W of shape (out_features, in_features), decompose per output channel (axis=1)
    # into magnitude vector m of shape (out_features, 1) and unit direction V.
    m_vec = np.linalg.norm(w_base, axis=1, keepdims=True)  # shape: (out_features, 1)
    v_plus_delta = w_base + delta_lora
    row_norms = np.maximum(np.linalg.norm(v_plus_delta, axis=1, keepdims=True), 1e-8)
    m_updated = m_vec * (1.0 + rng.normal(0, 0.01, size=m_vec.shape))
    w_dora = m_updated * (v_plus_delta / row_norms)

    # --- 3. PiSSA (Principal Singular Values & Vectors Adaptation) ---
    # SVD(W) = U @ diag(S) @ Vt -> top-r forms initial adapter, remainder is frozen W_res
    u_svd, s_svd, vt_svd = np.linalg.svd(w_base, full_matrices=False)
    s_top = s_svd[:rank]
    pissa_b = u_svd[:, :rank] * np.sqrt(s_top)[None, :]
    pissa_a = np.sqrt(s_top)[:, None] * vt_svd[:rank, :]
    w_principal = pissa_b @ pissa_a
    w_residual = w_base - w_principal
    reconstruction_err = float(np.linalg.norm(w_base - (w_residual + w_principal)))
    total_energy = float(np.sum(s_svd**2))
    captured_energy_pct = float(np.sum(s_top**2) / max(total_energy, 1e-12) * 100.0)

    return {
        "matrix_shape": [out_features, in_features],
        "rank": rank,
        "alpha": alpha,
        "full_trainable_params": full_params,
        "lora_trainable_params": lora_params,
        "dora_trainable_params": dora_params,
        "parameter_reduction_pct": round(reduction_pct, 2),
        "lora": {
            "initial_delta_norm": float(np.linalg.norm(delta_init)),
            "after_step_delta_norm": round(float(np.linalg.norm(delta_lora)), 4),
            "result_norm": round(float(np.linalg.norm(w_lora)), 4),
        },
        "dora": {
            "magnitude_mean_before": round(float(np.mean(m_vec)), 4),
            "magnitude_mean_after": round(float(np.mean(m_updated)), 4),
            "result_norm": round(float(np.linalg.norm(w_dora)), 4),
            "why_better": "Decouples magnitude and direction updates, mimicking full fine-tuning dynamics.",
        },
        "pissa": {
            "top_r_energy_captured_pct": round(captured_energy_pct, 2),
            "exact_reconstruction_error": reconstruction_err,
            "why_faster": (
                f"Top-{rank} singular components already capture {captured_energy_pct:.1f}% "
                "of spectral energy instead of starting from random Gaussian noise."
            ),
        },
    }
