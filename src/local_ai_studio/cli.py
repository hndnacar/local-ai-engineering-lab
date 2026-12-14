"""
Unified CLI for LocalAI Engineering Lab.

Examples:
    python -m local_ai_studio status
    python -m local_ai_studio stateless
    python -m local_ai_studio rag-ingest
    python -m local_ai_studio rag-ask "LoRA ile DoRA arasindaki fark nedir?"
    python -m local_ai_studio agent "RTX 3050 Ti GPU'mda Qwen3-0.6B QDoRA fine-tuning yapabilir miyim?"
    python -m local_ai_studio workflow "32K baglamda KV cache neden VRAM'i patlatir?" --hitl
    python -m local_ai_studio voice "PiSSA neden daha hizli yakinsar?"
    python -m local_ai_studio decide "Sunucu 500 hatasi veriyor" --choices urgent,normal,low
    python -m local_ai_studio kv-cache --preset qwen3-8b --seq 32768 --dtype fp16
    python -m local_ai_studio roofline --model-gib 100 --active-frac 0.1 --mode tensor --nodes 4 --layers 94 --latency 30
    python -m local_ai_studio finetune-math
    python -m local_ai_studio benchmark
    python -m local_ai_studio serve
"""

from __future__ import annotations

import argparse
import json
import sys

import uvicorn

from local_ai_studio import __version__
from local_ai_studio.agents.multi_agent import MultiAgentCrew
from local_ai_studio.agents.recursive_agent import RecursiveAgent
from local_ai_studio.agents.state_graph import build_ai_engineering_workflow
from local_ai_studio.config import settings
from local_ai_studio.core.ollama_client import OllamaClient
from local_ai_studio.finetuning.dataset_tools import load_sample_dataset
from local_ai_studio.finetuning.lora_math import run_peft_math_demo
from local_ai_studio.finetuning.planner import plan_finetuning
from local_ai_studio.inference.benchmark import inspect_local_hardware, run_live_benchmark
from local_ai_studio.inference.decision_engine import DecisionEngine
from local_ai_studio.inference.kv_cache import calculate_kv_cache
from local_ai_studio.inference.roofline import compare_moe_vs_dense_laptop, predict_decode_speed
from local_ai_studio.rag.pipeline import RAGPipeline
from local_ai_studio.voice.voice_pipeline import VoiceAssistantPipeline


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="local-ai-lab",
        description="LocalAI Engineering Lab CLI — Unifying LLMs, Agents, RAG, Voice, Fine-Tuning & Inference Physics.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Inspect local GPU, Python, Ollama models, and RAG status")

    p_stateless = sub.add_parser("stateless", help="Run live stateless vs stateful LLM demonstration")
    p_stateless.add_argument(
        "--fact",
        default="My favorite architecture is Mixture of Experts.",
        help="Custom fact to test stateless vs stateful recall",
    )

    sub.add_parser("rag-ingest", help="Index local Markdown knowledge base into vector store")

    p_rag = sub.add_parser("rag-ask", help="Query the RAG pipeline")
    p_rag.add_argument("query", type=str)
    p_rag.add_argument("--limit", type=int, default=3)

    p_agent = sub.add_parser("agent", help="Run the manual recursive tool-calling agent")
    p_agent.add_argument("query", type=str)

    p_wf = sub.add_parser("workflow", help="Run the StateGraph workflow with SQLite checkpointing")
    p_wf.add_argument("question", type=str)
    p_wf.add_argument("--hitl", action="store_true", help="Pause before reviewer for human approval")
    p_wf.add_argument("--thread-id", default=None, help="Optional checkpoint thread ID")

    p_wfr = sub.add_parser("workflow-resume", help="Resume a paused HITL StateGraph thread")
    p_wfr.add_argument("thread_id", type=str)
    p_wfr.add_argument("--feedback", default="Approved via CLI reviewer.")

    p_crew = sub.add_parser("crew", help="Run the 3-agent Multi-Agent Crew (Researcher -> Engineer -> Reviewer)")
    p_crew.add_argument("topic", type=str)

    p_voice = sub.add_parser("voice", help="Run the local Voice Assistant pipeline (Agent + RAG + Speech Sanitizer)")
    p_voice.add_argument("transcript", type=str)
    p_voice.add_argument("--speak", action="store_true", help="Speak reply locally via Windows SAPI")

    sub.add_parser("finetune-math", help="Run live LoRA/DoRA/PiSSA NumPy linear algebra demo")
    sub.add_parser("finetune-dataset", help="Validate ChatML dataset & inspect RLAIF examples")

    p_ft = sub.add_parser("finetune-plan", help="Calculate fine-tuning VRAM & trainable parameters")
    p_ft.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p_ft.add_argument("--method", default="qdora")
    p_ft.add_argument("--rank", type=int, default=16)

    p_kv = sub.add_parser("kv-cache", help="Calculate KV cache memory wall & GPU concurrency")
    p_kv.add_argument("--preset", default="qwen3-8b")
    p_kv.add_argument("--seq", type=int, default=8192)
    p_kv.add_argument("--dtype", default="fp16")
    p_kv.add_argument("--concurrent", type=int, default=1)

    p_rf = sub.add_parser("roofline", help="Predict decode tok/s from memory bandwidth roofline")
    p_rf.add_argument("--model-gib", type=float, default=17.0)
    p_rf.add_argument("--active-frac", type=float, default=0.1)
    p_rf.add_argument("--vram-bw", type=float, default=192.0)
    p_rf.add_argument("--ram-bw", type=float, default=45.0)
    p_rf.add_argument("--offload", type=float, default=0.65)
    p_rf.add_argument("--mode", default="single", choices=["single", "pipeline", "tensor"])
    p_rf.add_argument("--nodes", type=int, default=1)
    p_rf.add_argument("--layers", type=int, default=48)
    p_rf.add_argument("--latency", type=float, default=300.0, help="Inter-node link latency in microseconds")

    p_dec = sub.add_parser("decide", help="Run the System-1 structured JSON Decision Engine")
    p_dec.add_argument("text", type=str)
    p_dec.add_argument("--choices", default="positive,neutral,negative", help="Comma-separated allowed labels")
    p_dec.add_argument("--instruction", default="Classify the input into exactly one of the allowed labels.")
    p_dec.add_argument("--model", default=None)

    p_bench = sub.add_parser("benchmark", help="Run a live tok/s benchmark on local Ollama")
    p_bench.add_argument("--model", default=None)

    p_srv = sub.add_parser("serve", help="Launch the FastAPI LocalAI Engineering Web Dashboard")
    p_srv.add_argument("--host", default=settings.app_host)
    p_srv.add_argument("--port", type=int, default=settings.app_port)

    args = parser.parse_args(argv)

    if args.command == "status":
        _print_json({"version": __version__, "hardware": inspect_local_hardware(), "rag": RAGPipeline().status()})
    elif args.command == "stateless":
        _print_json(OllamaClient().demonstrate_statelessness(secret_fact=args.fact))
    elif args.command == "rag-ingest":
        _print_json(RAGPipeline().ingest_directory())
    elif args.command == "rag-ask":
        _print_json(RAGPipeline().ask(args.query, limit=args.limit))
    elif args.command == "agent":
        _print_json(RecursiveAgent().run(args.query))
    elif args.command == "workflow":
        graph = build_ai_engineering_workflow(require_human_approval=args.hitl)
        _print_json(graph.invoke({"question": args.question}, thread_id=args.thread_id))
    elif args.command == "workflow-resume":
        graph = build_ai_engineering_workflow(require_human_approval=True)
        _print_json(graph.resume(args.thread_id, state_updates={"human_feedback": args.feedback}))
    elif args.command == "crew":
        _print_json(MultiAgentCrew().kickoff(args.topic))
    elif args.command == "voice":
        _print_json(VoiceAssistantPipeline().handle_transcript(args.transcript, speak_locally=args.speak))
    elif args.command == "finetune-math":
        _print_json(run_peft_math_demo())
    elif args.command == "finetune-dataset":
        _print_json(load_sample_dataset())
    elif args.command == "finetune-plan":
        _print_json(plan_finetuning(model_id=args.model, method=args.method, lora_rank=args.rank).to_dict())
    elif args.command == "kv-cache":
        _print_json(
            calculate_kv_cache(
                preset=args.preset, seq_len=args.seq, dtype=args.dtype, concurrent=args.concurrent
            ).to_dict()
        )
    elif args.command == "roofline":
        _print_json(
            {
                "prediction": predict_decode_speed(
                    model_gib=args.model_gib,
                    active_fraction=args.active_frac,
                    vram_bandwidth_gbs=args.vram_bw,
                    ram_bandwidth_gbs=args.ram_bw,
                    cpu_offload_fraction=args.offload,
                    mode=args.mode,
                    nodes=args.nodes,
                    layers=args.layers,
                    link_latency_us=args.latency,
                ).to_dict(),
                "moe_vs_dense_reference": compare_moe_vs_dense_laptop(),
            }
        )
    elif args.command == "decide":
        choices = [c.strip() for c in args.choices.split(",") if c.strip()]
        _print_json(
            DecisionEngine().classify(
                text=args.text, choices=choices, instruction=args.instruction, model=args.model
            )
        )
    elif args.command == "benchmark":
        _print_json(run_live_benchmark(model=args.model))
    elif args.command == "serve":
        uvicorn.run("local_ai_studio.web.app:app", host=args.host, port=args.port, reload=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
