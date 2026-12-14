"""
Unified FastAPI Server exposing all 7 pillars of LocalAI Engineering Lab
plus an interactive browser workbench at http://127.0.0.1:8000.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from local_ai_studio import __version__
from local_ai_studio.agents.multi_agent import MultiAgentCrew
from local_ai_studio.agents.recursive_agent import RecursiveAgent
from local_ai_studio.agents.state_graph import SQLiteCheckpointer, build_ai_engineering_workflow
from local_ai_studio.agents.tools import ToolRegistry
from local_ai_studio.core.ollama_client import OllamaClient
from local_ai_studio.finetuning.dataset_tools import load_sample_dataset
from local_ai_studio.finetuning.lora_math import run_peft_math_demo
from local_ai_studio.finetuning.planner import (
    BASE_MODELS,
    compare_quantization_levels,
    generate_ollama_modelfile,
    generate_training_script,
    plan_finetuning,
)
from local_ai_studio.inference.benchmark import inspect_local_hardware, run_live_benchmark
from local_ai_studio.inference.decision_engine import DecisionEngine
from local_ai_studio.inference.kv_cache import KV_DTYPES, MODEL_PRESETS, calculate_kv_cache
from local_ai_studio.inference.roofline import compare_moe_vs_dense_laptop, predict_decode_speed
from local_ai_studio.rag.pipeline import RAGPipeline
from local_ai_studio.voice.voice_pipeline import VoiceAssistantPipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="LocalAI Engineering Lab",
    description="Unified local AI engineering workbench covering LLM Basics, Agents, RAG, Voice, Fine-Tuning, and Inference Physics.",
    version=__version__,
)

ollama_client = OllamaClient()
rag_pipeline = RAGPipeline(ollama=ollama_client)
tool_registry = ToolRegistry(rag=rag_pipeline)
recursive_agent = RecursiveAgent(ollama=ollama_client, registry=tool_registry)
multi_agent_crew = MultiAgentCrew(ollama=ollama_client, rag=rag_pipeline)
decision_engine = DecisionEngine(ollama=ollama_client)
voice_pipeline = VoiceAssistantPipeline(ollama=ollama_client, registry=tool_registry)
checkpointer = SQLiteCheckpointer()


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    prompt: str
    history: List[Dict[str, Any]] = Field(default_factory=list)
    model: Optional[str] = None
    temperature: float = 0.2


class StatelessDemoRequest(BaseModel):
    secret_fact: str = "My favorite architecture is Mixture of Experts."


class AgentRequest(BaseModel):
    query: str
    model: Optional[str] = None


class WorkflowInvokeRequest(BaseModel):
    question: str
    require_human_approval: bool = False
    thread_id: Optional[str] = None


class WorkflowResumeRequest(BaseModel):
    thread_id: str
    human_feedback: str = "Approved by human reviewer."


class CrewRequest(BaseModel):
    topic: str
    model: Optional[str] = None


class RagIngestRequest(BaseModel):
    text: str
    source: str = "custom_note.md"


class RagQueryRequest(BaseModel):
    query: str
    limit: int = 3
    model: Optional[str] = None


class VoiceRequest(BaseModel):
    transcript: str
    model: Optional[str] = None
    speak_locally: bool = False


class FineTunePlanRequest(BaseModel):
    model_id: str = "Qwen/Qwen3-0.6B"
    method: str = "qdora"
    lora_rank: int = 16
    seq_len: int = 1024
    batch_size: int = 1


class PeftMathRequest(BaseModel):
    out_features: int = 512
    in_features: int = 512
    rank: int = 8
    alpha: float = 16.0


class KVCacheRequest(BaseModel):
    preset: str = "qwen3-8b"
    seq_len: int = 8192
    dtype: str = "fp16"
    concurrent: int = 1


class RooflineRequest(BaseModel):
    model_gib: float = 17.0
    active_fraction: float = 0.1
    vram_bandwidth_gbs: float = 192.0
    ram_bandwidth_gbs: float = 45.0
    cpu_offload_fraction: float = 0.65
    mode: str = "single"
    nodes: int = 1
    layers: int = 48
    link_latency_us: float = 300.0


class DecisionRequest(BaseModel):
    text: str
    choices: List[str] = Field(default_factory=lambda: ["positive", "neutral", "negative"])
    instruction: str = "Classify the sentiment of the message."
    model: Optional[str] = None


class BenchmarkRequest(BaseModel):
    model: Optional[str] = None
    num_predict: int = 80


# ---------------------------------------------------------------------------
# UI & System Status
# ---------------------------------------------------------------------------
@app.get("/")
def serve_dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    return {
        "version": __version__,
        "hardware": inspect_local_hardware(),
        "rag": rag_pipeline.status(),
        "presets": {
            "kv_models": sorted(MODEL_PRESETS.keys()),
            "kv_dtypes": sorted(KV_DTYPES.keys()),
            "finetune_models": sorted(BASE_MODELS.keys()),
        },
    }


# ---------------------------------------------------------------------------
# Pillar 1: LLM Basics (Raw HTTP, Statelessness, Streaming)
# ---------------------------------------------------------------------------
@app.post("/api/llm/chat")
def api_llm_chat(req: ChatRequest) -> Dict[str, Any]:
    messages = list(req.history) + [{"role": "user", "content": req.prompt}]
    try:
        res = ollama_client.chat(messages=messages, model=req.model, temperature=req.temperature)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ollama request failed: {exc}") from exc
    return {
        "model": res.model,
        "content": res.content,
        "prompt_tokens": res.prompt_eval_count,
        "output_tokens": res.eval_count,
        "decode_tok_per_sec": res.decode_tok_per_sec,
        "prefill_tok_per_sec": res.prefill_tok_per_sec,
        "total_seconds": res.total_seconds,
        "raw_request": res.raw_request,
    }


@app.post("/api/llm/stream")
def api_llm_stream(req: ChatRequest) -> StreamingResponse:
    messages = list(req.history) + [{"role": "user", "content": req.prompt}]

    def _safe_stream():
        try:
            yield from ollama_client.stream_chat(
                messages=messages, model=req.model, temperature=req.temperature
            )
        except Exception as exc:
            yield f"\n[Stream error: {exc}]"

    return StreamingResponse(_safe_stream(), media_type="text/plain; charset=utf-8")


@app.post("/api/llm/stateless-demo")
def api_stateless_demo(req: StatelessDemoRequest) -> Dict[str, Any]:
    try:
        return ollama_client.demonstrate_statelessness(secret_fact=req.secret_fact)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ollama request failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Pillar 2 & 3: Agents (Recursive Tool-Calling, StateGraph, Multi-Agent Crew)
# ---------------------------------------------------------------------------
@app.post("/api/agents/recursive")
def api_recursive_agent(req: AgentRequest) -> Dict[str, Any]:
    try:
        return recursive_agent.run(user_query=req.query, model=req.model)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Agent execution failed: {exc}") from exc


@app.post("/api/agents/workflow/invoke")
def api_workflow_invoke(req: WorkflowInvokeRequest) -> Dict[str, Any]:
    graph = build_ai_engineering_workflow(
        ollama=ollama_client,
        rag=rag_pipeline,
        require_human_approval=req.require_human_approval,
        checkpointer=checkpointer,
    )
    try:
        return graph.invoke({"question": req.question}, thread_id=req.thread_id)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Workflow failed: {exc}") from exc


@app.post("/api/agents/workflow/resume")
def api_workflow_resume(req: WorkflowResumeRequest) -> Dict[str, Any]:
    graph = build_ai_engineering_workflow(
        ollama=ollama_client,
        rag=rag_pipeline,
        require_human_approval=True,
        checkpointer=checkpointer,
    )
    try:
        return graph.resume(req.thread_id, state_updates={"human_feedback": req.human_feedback})
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Workflow resume failed: {exc}") from exc


@app.get("/api/agents/workflow/checkpoints")
def api_workflow_checkpoints() -> Dict[str, Any]:
    return {"threads": checkpointer.list_threads()}


@app.post("/api/agents/crew")
def api_multi_agent_crew(req: CrewRequest) -> Dict[str, Any]:
    try:
        return multi_agent_crew.kickoff(topic=req.topic, model=req.model)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Crew execution failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Pillar 4: RAG & Vector Search
# ---------------------------------------------------------------------------
@app.post("/api/rag/ingest-default")
def api_rag_ingest_default() -> Dict[str, Any]:
    try:
        return rag_pipeline.ingest_directory()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"RAG ingestion failed: {exc}") from exc


@app.post("/api/rag/ingest-text")
def api_rag_ingest_text(req: RagIngestRequest) -> Dict[str, Any]:
    try:
        return rag_pipeline.ingest_text(text=req.text, source=req.source)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"RAG text ingestion failed: {exc}") from exc


@app.post("/api/rag/ask")
def api_rag_ask(req: RagQueryRequest) -> Dict[str, Any]:
    try:
        return rag_pipeline.ask(query=req.query, limit=req.limit, model=req.model)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"RAG query failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Pillar 5: Voice Assistant
# ---------------------------------------------------------------------------
@app.post("/api/voice/turn")
def api_voice_turn(req: VoiceRequest) -> Dict[str, Any]:
    try:
        return voice_pipeline.handle_transcript(
            transcript=req.transcript,
            model=req.model,
            speak_locally=req.speak_locally,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Voice pipeline failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Pillar 6: Fine-Tuning Lab (LoRA/DoRA/QDoRA/PiSSA, Quantization, Dataset)
# ---------------------------------------------------------------------------
@app.post("/api/finetune/plan")
def api_finetune_plan(req: FineTunePlanRequest) -> Dict[str, Any]:
    try:
        plan = plan_finetuning(
            model_id=req.model_id,
            method=req.method,  # type: ignore[arg-type]
            lora_rank=req.lora_rank,
            seq_len=req.seq_len,
            batch_size=req.batch_size,
        )
        return {
            "plan": plan.to_dict(),
            "quantization_comparison": compare_quantization_levels(req.model_id),
            "generated_script": generate_training_script(
                model_id=req.model_id,
                method=req.method,  # type: ignore[arg-type]
                lora_rank=req.lora_rank,
            ),
            "ollama_modelfile": generate_ollama_modelfile(),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/finetune/math")
def api_finetune_math(req: PeftMathRequest) -> Dict[str, Any]:
    try:
        return run_peft_math_demo(
            out_features=req.out_features,
            in_features=req.in_features,
            rank=req.rank,
            alpha=req.alpha,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/finetune/dataset")
def api_finetune_dataset() -> Dict[str, Any]:
    return load_sample_dataset()


# ---------------------------------------------------------------------------
# Pillar 7: LLM Inference Lab (KV Cache, Roofline, Decision Engine, Benchmark)
# ---------------------------------------------------------------------------
@app.post("/api/inference/kv-cache")
def api_kv_cache(req: KVCacheRequest) -> Dict[str, Any]:
    try:
        return calculate_kv_cache(
            preset=req.preset,
            seq_len=req.seq_len,
            dtype=req.dtype,
            concurrent=req.concurrent,
        ).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/inference/roofline")
def api_roofline(req: RooflineRequest) -> Dict[str, Any]:
    try:
        result = predict_decode_speed(
            model_gib=req.model_gib,
            active_fraction=req.active_fraction,
            vram_bandwidth_gbs=req.vram_bandwidth_gbs,
            ram_bandwidth_gbs=req.ram_bandwidth_gbs,
            cpu_offload_fraction=req.cpu_offload_fraction,
            mode=req.mode,  # type: ignore[arg-type]
            nodes=req.nodes,
            layers=req.layers,
            link_latency_us=req.link_latency_us,
        )
        return {
            "prediction": result.to_dict(),
            "moe_vs_dense_reference": compare_moe_vs_dense_laptop(),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/inference/decide")
def api_decision_engine(req: DecisionRequest) -> Dict[str, Any]:
    try:
        return decision_engine.classify(
            text=req.text,
            choices=req.choices,
            instruction=req.instruction,
            model=req.model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Decision engine failed: {exc}") from exc


@app.post("/api/inference/benchmark")
def api_live_benchmark(req: BenchmarkRequest) -> Dict[str, Any]:
    try:
        return run_live_benchmark(model=req.model, num_predict=req.num_predict)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Benchmark failed: {exc}") from exc
