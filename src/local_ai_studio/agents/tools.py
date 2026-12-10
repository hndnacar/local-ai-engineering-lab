"""
Shared Tool Registry connecting all pillars of LocalAI Engineering Lab.

Every tool is a real Python function with an explicit JSON Schema so local LLMs
(such as llama3.2:latest or qwen3:8b) can call them reliably via Ollama tool calling.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

from local_ai_studio.finetuning.planner import plan_finetuning
from local_ai_studio.inference.benchmark import inspect_local_hardware
from local_ai_studio.inference.kv_cache import calculate_kv_cache
from local_ai_studio.inference.roofline import predict_decode_speed
from local_ai_studio.rag.pipeline import RAGPipeline


class ToolRegistry:
    """Registry holding tool JSON schemas and executable Python callables."""

    def __init__(self, rag: Optional[RAGPipeline] = None) -> None:
        self.rag = rag or RAGPipeline()
        self._funcs: Dict[str, Callable[..., Any]] = {
            "search_knowledge_base": self._search_knowledge_base,
            "calculate_kv_cache": self._calculate_kv_cache,
            "predict_decode_speed": self._predict_decode_speed,
            "plan_finetuning": self._plan_finetuning,
            "inspect_local_hardware": self._inspect_local_hardware,
        }

    def schemas(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_knowledge_base",
                    "description": (
                        "Search the local AI Engineering RAG vector database for concepts like "
                        "LoRA, DoRA, PiSSA, QDoRA, RAG, Agents, KV Cache, MoE, PagedAttention, or WSL2 setup."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Semantic search query"},
                            "limit": {"type": "integer", "description": "Max snippets (default 3)"},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate_kv_cache",
                    "description": "Calculate KV cache VRAM usage and how many conversations fit on GPUs.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "preset": {
                                "type": "string",
                                "description": "Model preset: llama-3.2-3b, mistral-7b, qwen3-8b, qwen3-30b-a3b-moe, llama-3-70b",
                            },
                            "seq_len": {"type": "integer", "description": "Context length in tokens (e.g. 8192 or 32768)"},
                            "dtype": {
                                "type": "string",
                                "description": "KV precision: fp16, fp8, int4, turboquant-2bit",
                            },
                            "concurrent": {"type": "integer", "description": "Concurrent conversations (default 1)"},
                        },
                        "required": ["preset"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "predict_decode_speed",
                    "description": "Predict LLM generation speed (tok/s) using memory bandwidth roofline physics.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "model_gib": {"type": "number", "description": "Model size in GiB"},
                            "active_fraction": {"type": "number", "description": "Active weight ratio (1.0 dense, 0.1 for 30B-A3B MoE)"},
                            "vram_bandwidth_gbs": {"type": "number", "description": "GPU memory bandwidth in GB/s (default 192)"},
                            "cpu_offload_fraction": {"type": "number", "description": "Fraction of weights read from CPU RAM (0.0 to 1.0)"},
                        },
                        "required": ["model_gib"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "plan_finetuning",
                    "description": "Estimate trainable parameters and VRAM needed to fine-tune a model with LoRA, QLoRA, DoRA, QDoRA, or PiSSA.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "model_id": {
                                "type": "string",
                                "description": "HuggingFace model ID (e.g. Qwen/Qwen3-0.6B, meta-llama/Llama-3.2-3B-Instruct, Qwen/Qwen3-8B)",
                            },
                            "method": {
                                "type": "string",
                                "description": "Fine-tuning method: full, lora, qlora, dora, qdora, pissa",
                            },
                            "lora_rank": {"type": "integer", "description": "LoRA rank r (default 16)"},
                        },
                        "required": ["model_id", "method"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "inspect_local_hardware",
                    "description": "Inspect this computer's local NVIDIA GPU, VRAM, Python version, and installed Ollama models.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]

    def execute(self, name: str, arguments: Any) -> str:
        if name not in self._funcs:
            return json.dumps({"error": f"Unknown tool '{name}'"}, ensure_ascii=False)

        if isinstance(arguments, str):
            try:
                kwargs = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                kwargs = {}
        elif isinstance(arguments, dict):
            kwargs = arguments
        else:
            kwargs = {}

        try:
            result = self._funcs[name](**kwargs)
            return json.dumps(result, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"error": str(exc), "tool": name, "args": kwargs}, ensure_ascii=False)

    def _search_knowledge_base(self, query: str, limit: int = 3) -> Dict[str, Any]:
        hits = self.rag.retrieve(query=query, limit=int(limit))
        return {"query": query, "hits": [h.to_dict() for h in hits]}

    def _calculate_kv_cache(
        self,
        preset: str = "qwen3-8b",
        seq_len: int = 8192,
        dtype: str = "fp16",
        concurrent: int = 1,
    ) -> Dict[str, Any]:
        return calculate_kv_cache(
            preset=preset,
            seq_len=int(seq_len),
            dtype=dtype,
            concurrent=int(concurrent),
        ).to_dict()

    def _predict_decode_speed(
        self,
        model_gib: float,
        active_fraction: float = 1.0,
        vram_bandwidth_gbs: float = 192.0,
        cpu_offload_fraction: float = 0.0,
    ) -> Dict[str, Any]:
        return predict_decode_speed(
            model_gib=float(model_gib),
            active_fraction=float(active_fraction),
            vram_bandwidth_gbs=float(vram_bandwidth_gbs),
            cpu_offload_fraction=float(cpu_offload_fraction),
        ).to_dict()

    def _plan_finetuning(
        self,
        model_id: str = "Qwen/Qwen3-0.6B",
        method: str = "qdora",
        lora_rank: int = 16,
    ) -> Dict[str, Any]:
        return plan_finetuning(
            model_id=model_id,
            method=method,  # type: ignore[arg-type]
            lora_rank=int(lora_rank),
        ).to_dict()

    def _inspect_local_hardware(self) -> Dict[str, Any]:
        return inspect_local_hardware()
