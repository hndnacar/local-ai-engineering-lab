"""Tests for Pillar 2 (Recursive Agent), Pillar 3 (StateGraph & Crew), and Pillar 5 (Voice)."""

from pathlib import Path

import pytest

from local_ai_studio.agents.multi_agent import MultiAgentCrew
from local_ai_studio.agents.recursive_agent import RecursiveAgent
from local_ai_studio.agents.state_graph import (
    SQLiteCheckpointer,
    StateGraph,
    build_ai_engineering_workflow,
)
from local_ai_studio.agents.tools import ToolRegistry
from local_ai_studio.core.ollama_client import ChatResult
from local_ai_studio.rag.pipeline import RAGPipeline
from local_ai_studio.voice.voice_pipeline import (
    VOICE_SYSTEM_PROMPT,
    VoiceAssistantPipeline,
    sanitize_for_speech,
)


class _ScriptedToolOllama:
    """First call asks for calculate_kv_cache tool; second call returns final answer."""

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages, model=None, tools=None, temperature=0.1, **kwargs):
        self.calls += 1
        if self.calls == 1 and tools:
            return ChatResult(
                model="mock-llama",
                content="",
                tool_calls=[
                    {
                        "function": {
                            "name": "calculate_kv_cache",
                            "arguments": {"preset": "qwen3-8b", "seq_len": 8192, "dtype": "fp16"},
                        }
                    }
                ],
            )
        return ChatResult(model="mock-llama", content="KV cache for Qwen3-8B @ 8K FP16 is ~1.21 GB.")


class _AlwaysToolOllama:
    """Always requests a tool so max_steps guard is exercised."""

    def chat(self, messages, model=None, tools=None, temperature=0.1, **kwargs):
        if tools:
            return ChatResult(
                model="mock-llama",
                content="",
                tool_calls=[{"function": {"name": "calculate_kv_cache", "arguments": '{"preset": "qwen3-8b"}'}}],
            )
        return ChatResult(model="mock-llama", content="Forced final synthesis after max_steps.")


class _SimpleMockOllama:
    embed_model = "mock-embed"

    def embed(self, text: str):
        return [0.5, 0.5, 0.5]

    def chat(self, messages, model=None, temperature=0.1, **kwargs):
        return ChatResult(model="mock-llama", content="Mock synthesized response.")


def test_recursive_agent_executes_tool_loop():
    agent = RecursiveAgent(ollama=_ScriptedToolOllama(), registry=ToolRegistry())
    res = agent.run("Calculate KV cache for qwen3-8b at 8K.")
    assert res["steps"] == 2
    assert res["tools_used"] == ["calculate_kv_cache"]
    assert "1.21 GB" in res["answer"]


def test_recursive_agent_max_steps_guard_and_tool_registry_errors():
    registry = ToolRegistry()
    assert "Unknown tool" in registry.execute("nonexistent_tool", {})
    assert "error" in registry.execute("calculate_kv_cache", {"preset": "does-not-exist"})

    agent = RecursiveAgent(ollama=_AlwaysToolOllama(), registry=registry, max_steps=2)
    res = agent.run("Keep calling tools")
    assert res.get("stopped_by_guard") is True
    assert res["steps"] == 2
    assert len(res["tools_used"]) == 2
    assert "Forced final synthesis" in res["answer"]


def test_state_graph_checkpoint_and_human_in_the_loop(tmp_path: Path):
    cp = SQLiteCheckpointer(db_path=tmp_path / "cp.sqlite3")
    rag = RAGPipeline(ollama=_SimpleMockOllama(), local_store_path=tmp_path / "v.json")
    rag.qdrant_store.is_available = lambda: False

    graph = build_ai_engineering_workflow(
        ollama=_SimpleMockOllama(),
        rag=rag,
        require_human_approval=True,
        checkpointer=cp,
    )

    paused = graph.invoke({"question": "Explain LoRA vs QDoRA fine-tuning"}, thread_id="t-hitl-1")
    assert paused["status"] == "waiting_human_approval"
    assert paused["paused_before"] == "reviewer"
    assert paused["state"]["route"] == "finetune_specialist"
    assert "QDoRA" in paused["state"]["draft_context"]

    resumed = graph.resume("t-hitl-1", state_updates={"human_feedback": "Looks great!"})
    assert resumed["status"] == "completed"
    assert "reviewer" in resumed["state"]["visited_nodes"]
    assert resumed["state"]["final_answer"] == "Mock synthesized response."

    with pytest.raises(KeyError):
        graph.resume("nonexistent-thread-id")


def test_state_graph_routes_and_max_hops_guard(tmp_path: Path):
    cp = SQLiteCheckpointer(db_path=tmp_path / "cp2.sqlite3")
    rag = RAGPipeline(ollama=_SimpleMockOllama(), local_store_path=tmp_path / "v2.json")
    rag.qdrant_store.is_available = lambda: False
    rag.ingest_text("Local RAG docs", source="doc.md")

    graph = build_ai_engineering_workflow(ollama=_SimpleMockOllama(), rag=rag, checkpointer=cp)
    inf_res = graph.invoke({"question": "How big is KV cache in VRAM?"})
    assert inf_res["state"]["route"] == "inference_specialist"

    rag_res = graph.invoke({"question": "Tell me about Tailscale setup"})
    assert rag_res["state"]["route"] == "rag_specialist"

    # Loop graph should hit max_hops_reached instead of reporting completed
    loop_graph = StateGraph(checkpointer=cp)
    loop_graph.add_node("a", lambda s: {})
    loop_graph.set_entry_point("a")
    loop_graph.add_edge("a", "a")
    loop_res = loop_graph.invoke({}, max_hops=3)
    assert loop_res["status"] == "max_hops_reached"


def test_multi_agent_crew_and_voice_pipeline(tmp_path: Path):
    rag = RAGPipeline(ollama=_SimpleMockOllama(), local_store_path=tmp_path / "crew_vec.json")
    rag.qdrant_store.is_available = lambda: False
    rag.ingest_text("Local AI runs with Ollama and Qdrant.", source="doc.md")

    crew = MultiAgentCrew(ollama=_SimpleMockOllama(), rag=rag)
    out = crew.kickoff("Local RAG setup")
    assert len(out["steps"]) == 3
    assert [s["agent"] for s in out["steps"]] == ["Researcher", "Engineer", "Reviewer"]

    cleaned = sanitize_for_speech("**Hello** `#world` ```print(1)```")
    assert "*" not in cleaned and "#" not in cleaned and "code snippet omitted" in cleaned

    # Passing ollama + shared registry preserves the dedicated voice system prompt
    voice_shared = VoiceAssistantPipeline(
        ollama=_ScriptedToolOllama(),
        registry=ToolRegistry(rag=rag),
    )
    assert voice_shared.agent.system_prompt == VOICE_SYSTEM_PROMPT
    v_res = voice_shared.handle_transcript("How big is Qwen3 8B KV cache?", speak_locally=False)
    assert v_res["spoken_locally"] is False
    assert "1.21 GB" in v_res["spoken_text"]
