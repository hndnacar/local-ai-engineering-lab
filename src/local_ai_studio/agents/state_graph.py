"""
Pillar 3a (ai-agents/02-agent-frameworks/langgraph):
StateGraph Workflow Engine with Conditional Routing, Persistent SQLite Checkpointer,
and Human-in-the-Loop (HITL) Interrupt/Resume Support.

Shows *why* LangGraph exists:
- Explicit typed State flowing between Nodes
- Conditional Edges for routing without spaghetti if/else
- Persistent Checkpointer (`thread_id`) so execution survives crashes or pauses for human approval
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from local_ai_studio.config import CHECKPOINT_DB_PATH
from local_ai_studio.core.ollama_client import OllamaClient
from local_ai_studio.finetuning.planner import plan_finetuning
from local_ai_studio.inference.kv_cache import calculate_kv_cache
from local_ai_studio.rag.pipeline import RAGPipeline

END = "__END__"


class SQLiteCheckpointer:
    """Persistent state checkpointer indexed by thread_id (LangGraph MemorySaver/SqliteSaver pattern)."""

    def __init__(self, db_path: Path = CHECKPOINT_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS checkpoints (
                        thread_id TEXT PRIMARY KEY,
                        next_node TEXT,
                        status TEXT,
                        state_json TEXT,
                        updated_at REAL
                    )
                    """
                )

    def save(self, thread_id: str, next_node: str, status: str, state: Dict[str, Any]) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO checkpoints (thread_id, next_node, status, state_json, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(thread_id) DO UPDATE SET
                        next_node = excluded.next_node,
                        status = excluded.status,
                        state_json = excluded.state_json,
                        updated_at = excluded.updated_at
                    """,
                    (thread_id, next_node, status, json.dumps(state, ensure_ascii=False), time.time()),
                )

    def load(self, thread_id: str) -> Optional[Dict[str, Any]]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            row = conn.execute(
                "SELECT thread_id, next_node, status, state_json, updated_at FROM checkpoints WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "thread_id": row[0],
            "next_node": row[1],
            "status": row[2],
            "state": json.loads(row[3]),
            "updated_at": row[4],
        }

    def list_threads(self, limit: int = 20) -> List[Dict[str, Any]]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute(
                "SELECT thread_id, next_node, status, updated_at FROM checkpoints ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {"thread_id": r[0], "next_node": r[1], "status": r[2], "updated_at": r[3]}
            for r in rows
        ]


class StateGraph:
    """Minimal, transparent LangGraph-style State Machine with Checkpoints & HITL interrupts."""

    def __init__(
        self,
        checkpointer: Optional[SQLiteCheckpointer] = None,
        interrupt_before: Optional[List[str]] = None,
    ) -> None:
        self.nodes: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}
        self.edges: Dict[str, str] = {}
        self.conditional_edges: Dict[str, Callable[[Dict[str, Any]], str]] = {}
        self.entry_point: Optional[str] = None
        self.checkpointer = checkpointer or SQLiteCheckpointer()
        self.interrupt_before = set(interrupt_before or [])

    def add_node(self, name: str, fn: Callable[[Dict[str, Any]], Dict[str, Any]]) -> None:
        self.nodes[name] = fn

    def set_entry_point(self, name: str) -> None:
        self.entry_point = name

    def add_edge(self, source: str, target: str) -> None:
        self.edges[source] = target

    def add_conditional_edges(self, source: str, router_fn: Callable[[Dict[str, Any]], str]) -> None:
        self.conditional_edges[source] = router_fn

    def invoke(
        self,
        initial_state: Dict[str, Any],
        thread_id: Optional[str] = None,
        max_hops: int = 10,
    ) -> Dict[str, Any]:
        tid = thread_id or f"thread-{uuid.uuid4().hex[:8]}"
        if not self.entry_point:
            raise ValueError("Graph has no entry point.")
        state = dict(initial_state)
        state.setdefault("visited_nodes", [])
        return self._execute_from(tid, self.entry_point, state, max_hops=max_hops, skip_interrupt=False)

    def resume(self, thread_id: str, state_updates: Optional[Dict[str, Any]] = None, max_hops: int = 10) -> Dict[str, Any]:
        saved = self.checkpointer.load(thread_id)
        if not saved:
            raise KeyError(f"No checkpoint found for thread_id={thread_id}")
        state = saved["state"]
        if state_updates:
            state.update(state_updates)
        return self._execute_from(thread_id, saved["next_node"], state, max_hops=max_hops, skip_interrupt=True)

    def _execute_from(
        self,
        thread_id: str,
        current_node: str,
        state: Dict[str, Any],
        max_hops: int,
        skip_interrupt: bool,
    ) -> Dict[str, Any]:
        hops = 0
        while current_node != END and hops < max_hops:
            if current_node in self.interrupt_before and not skip_interrupt:
                self.checkpointer.save(thread_id, current_node, "waiting_human_approval", state)
                return {
                    "thread_id": thread_id,
                    "status": "waiting_human_approval",
                    "paused_before": current_node,
                    "state": state,
                }
            skip_interrupt = False

            node_fn = self.nodes[current_node]
            updates = node_fn(state)
            if updates:
                state.update(updates)
            state["visited_nodes"].append(current_node)

            if current_node in self.conditional_edges:
                next_node = self.conditional_edges[current_node](state)
            else:
                next_node = self.edges.get(current_node, END)

            self.checkpointer.save(thread_id, next_node, "running" if next_node != END else "completed", state)
            current_node = next_node
            hops += 1

        final_status = "completed" if current_node == END else "max_hops_reached"
        if final_status != "completed":
            self.checkpointer.save(thread_id, current_node, final_status, state)

        return {
            "thread_id": thread_id,
            "status": final_status,
            "paused_before": None,
            "state": state,
        }


def build_ai_engineering_workflow(
    ollama: Optional[OllamaClient] = None,
    rag: Optional[RAGPipeline] = None,
    require_human_approval: bool = False,
    checkpointer: Optional[SQLiteCheckpointer] = None,
) -> StateGraph:
    """
    Build the flagship LocalAI StateGraph workflow:
        router -> (rag_node | inference_node | finetune_node) -> reviewer -> END
    """
    client = ollama or OllamaClient()
    rag_engine = rag or RAGPipeline(ollama=client)

    def router_node(state: Dict[str, Any]) -> Dict[str, Any]:
        q = state["question"].lower()
        if any(k in q for k in ("kv", "vram", "tok/s", "moe", "roofline", "bandwidth", "paged", "cache")):
            route = "inference_specialist"
        elif any(k in q for k in ("lora", "dora", "qdora", "pissa", "fine-tun", "finetun", "quantiz", "rlaif")):
            route = "finetune_specialist"
        else:
            route = "rag_specialist"
        return {"route": route}

    def rag_specialist_node(state: Dict[str, Any]) -> Dict[str, Any]:
        hits = rag_engine.retrieve(state["question"], limit=3)
        context = "\n".join(f"- [{h.source}] {h.content[:260]}" for h in hits)
        return {
            "specialist_data": {"backend": rag_engine.active_backend, "sources": [h.source for h in hits]},
            "draft_context": context,
        }

    def inference_specialist_node(state: Dict[str, Any]) -> Dict[str, Any]:
        kv_8b = calculate_kv_cache(preset="qwen3-8b", seq_len=8192, dtype="fp16").to_dict()
        kv_3b = calculate_kv_cache(preset="llama-3.2-3b", seq_len=8192, dtype="fp16").to_dict()
        return {
            "specialist_data": {"qwen3_8b_kv": kv_8b["per_conversation_human"], "llama32_3b_kv": kv_3b["per_conversation_human"]},
            "draft_context": (
                f"KV Cache @ 8K FP16: llama-3.2-3b = {kv_3b['per_conversation_human']}, "
                f"qwen3-8b = {kv_8b['per_conversation_human']}. "
                f"RTX 3050 Ti (4GB) fits llama-3.2-3b Q4 + 8K KV: {kv_3b['gpu_fits']['RTX 3050 Ti Laptop (4 GB)']['fits_model_and_one_conv']}."
            ),
        }

    def finetune_specialist_node(state: Dict[str, Any]) -> Dict[str, Any]:
        plan_qdora = plan_finetuning(model_id="Qwen/Qwen3-0.6B", method="qdora", lora_rank=16).to_dict()
        plan_3b = plan_finetuning(model_id="meta-llama/Llama-3.2-3B-Instruct", method="qlora", lora_rank=16).to_dict()
        return {
            "specialist_data": {"qwen3_0_6b_qdora": plan_qdora, "llama32_3b_qlora": plan_3b},
            "draft_context": (
                f"QDoRA Qwen3-0.6B needs ~{plan_qdora['estimated_total_vram_gb']} GB VRAM "
                f"(fits 4GB RTX 3050 Ti: {plan_qdora['fits_on_rtx_3050ti_4gb']}). "
                f"QLoRA Llama-3.2-3B needs ~{plan_3b['estimated_total_vram_gb']} GB VRAM."
            ),
        }

    def reviewer_node(state: Dict[str, Any]) -> Dict[str, Any]:
        human_note = state.get("human_feedback", "")
        prompt = (
            "You are a Senior AI Architecture Reviewer. Synthesize a crisp, practical answer "
            "using the specialist evidence below.\n\n"
            f"Question: {state['question']}\n"
            f"Routed Specialist: {state.get('route')}\n"
            f"Evidence:\n{state.get('draft_context', '')}\n"
            f"Human Feedback: {human_note or 'None'}\n\n"
            "Answer clearly in the user's language:"
        )
        res = client.chat([{"role": "user", "content": prompt}], temperature=0.15)
        return {"final_answer": res.content, "model": res.model}

    graph = StateGraph(
        checkpointer=checkpointer,
        interrupt_before=["reviewer"] if require_human_approval else [],
    )
    graph.add_node("router", router_node)
    graph.add_node("rag_specialist", rag_specialist_node)
    graph.add_node("inference_specialist", inference_specialist_node)
    graph.add_node("finetune_specialist", finetune_specialist_node)
    graph.add_node("reviewer", reviewer_node)

    graph.set_entry_point("router")
    graph.add_conditional_edges("router", lambda s: s["route"])
    graph.add_edge("rag_specialist", "reviewer")
    graph.add_edge("inference_specialist", "reviewer")
    graph.add_edge("finetune_specialist", "reviewer")
    graph.add_edge("reviewer", END)
    return graph
