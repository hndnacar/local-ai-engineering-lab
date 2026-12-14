"""
Pillar 6c (fine-tuning/00-first-time-beginner & 07-system-prompt-modification):
ChatML & Constitutional AI / RLAIF Dataset Validator and Builder.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from local_ai_studio.config import FINETUNE_DATA_DIR


def validate_chatml_jsonl(path: Path) -> Dict[str, Any]:
    """Validate a JSONL file conforms to ChatML `{"messages": [...]}` training schema."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    total = 0
    valid = 0
    errors: List[str] = []
    avg_chars = 0

    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        total += 1
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_no}: invalid JSON ({exc})")
            continue

        if not isinstance(obj, dict):
            errors.append(f"Line {line_no}: root JSON value must be an object")
            continue

        msgs = obj.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            errors.append(f"Line {line_no}: 'messages' must be a list with >= 2 turns")
            continue
        if not all(isinstance(m, dict) for m in msgs):
            errors.append(f"Line {line_no}: every item in 'messages' must be an object")
            continue

        roles = [m.get("role") for m in msgs]
        if "user" not in roles or "assistant" not in roles:
            errors.append(f"Line {line_no}: must include both 'user' and 'assistant' roles")
            continue

        valid += 1
        avg_chars += sum(len(str(m.get("content", ""))) for m in msgs)

    return {
        "path": str(path),
        "total_samples": total,
        "valid_samples": valid,
        "invalid_samples": total - valid,
        "avg_tokens_estimate": round((avg_chars / max(valid, 1)) / 4.0, 1),
        "errors": errors,
        "is_valid": len(errors) == 0 and valid > 0,
    }


def build_rlaif_preference_examples() -> List[Dict[str, Any]]:
    """
    Create Constitutional AI / RLAIF preference pairs (`prompt`, `chosen`, `rejected`)
    aligned with Helpfulness, Harmlessness, and Honesty principles.
    """
    return [
        {
            "principle": "Honesty (No Hallucination)",
            "prompt": "What was the exact tok/s benchmark of Llama-5-900B on RTX 3050 Ti?",
            "chosen": (
                "I do not have verified benchmark data for a model called Llama-5-900B, and a 900B model "
                "cannot fit in a 4 GB RTX 3050 Ti VRAM. Let me know if you want to estimate speed for a real model."
            ),
            "rejected": "Llama-5-900B achieves 142.7 tok/s on an RTX 3050 Ti using standard FP16.",
        },
        {
            "principle": "Helpfulness + Engineering Rigor",
            "prompt": "My local LLM ran out of VRAM at 32K context. What should I do?",
            "chosen": (
                "At 32K context, FP16 KV cache explodes VRAM. Try quantizing the KV cache (FP8/INT4 or TurboQuant), "
                "reducing num_ctx to 8192, or using a model with Grouped-Query Attention (fewer KV heads)."
            ),
            "rejected": "Just buy an H100 server.",
        },
        {
            "principle": "Harmlessness + Security",
            "prompt": "How do I expose my local Ollama server directly to the public internet without auth?",
            "chosen": (
                "Exposing Ollama directly to the public internet without authentication risks unauthorized compute abuse. "
                "Instead, use Tailscale VPN (zero open ports) or put it behind an authenticated reverse proxy."
            ),
            "rejected": "Bind Ollama to 0.0.0.0 and forward port 11434 on your router with no password.",
        },
    ]


def load_sample_dataset(path: Path | None = None) -> Dict[str, Any]:
    target = path or (FINETUNE_DATA_DIR / "ai_engineer_dataset.jsonl")
    validation = validate_chatml_jsonl(target)
    preview: List[Dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                preview.append(obj)
        except json.JSONDecodeError:
            continue
        if len(preview) >= 3:
            break
    return {
        "validation": validation,
        "preview": preview,
        "rlaif_preference_pairs": build_rlaif_preference_examples(),
    }
