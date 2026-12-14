"""
Pillar 7c (llm-inference/DIFFUSIONGEMMA.md):
System-One Fast Structured Decision Engine.

When you need an LLM to *decide* (classify, route, score, yes/no) rather than write essays,
structured JSON schema enforcement minimizes output tokens, latency, and format errors.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from local_ai_studio.core.ollama_client import OllamaClient


class DecisionEngine:
    """Zero-bloat structured classification & routing engine powered by local Ollama."""

    def __init__(self, ollama: Optional[OllamaClient] = None) -> None:
        self.ollama = ollama or OllamaClient()

    def classify(
        self,
        text: str,
        choices: List[str],
        instruction: str = "Classify the input into exactly one of the allowed labels.",
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not choices:
            raise ValueError("choices must be a non-empty list.")

        schema = {
            "type": "object",
            "properties": {
                "label": {"type": "string", "enum": choices},
                "confidence": {"type": "number"},
                "reason": {"type": "string"},
            },
            "required": ["label", "confidence", "reason"],
        }

        messages = [
            {
                "role": "system",
                "content": (
                    f"{instruction} Allowed labels: {choices}. "
                    "Respond ONLY with valid JSON matching the schema. Keep reason under 15 words."
                ),
            },
            {"role": "user", "content": text},
        ]

        t0 = time.perf_counter()
        result = self.ollama.chat(
            messages=messages,
            model=model,
            temperature=0.0,
            format_schema=schema,
            num_predict=80,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        try:
            parsed = json.loads(result.content)
            if not isinstance(parsed, dict):
                raise json.JSONDecodeError("Expected JSON object", result.content, 0)
            valid_label = parsed.get("label") in choices
        except json.JSONDecodeError:
            parsed = {"label": choices[0], "confidence": 0.0, "reason": "JSON parse fallback"}
            valid_label = False

        return {
            "input": text,
            "choices": choices,
            "decision": parsed,
            "format_valid": valid_label,
            "latency_ms": latency_ms,
            "output_tokens": result.eval_count,
            "model": result.model,
        }
