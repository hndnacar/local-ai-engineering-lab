"""Tests for Pillar 2 (Recursive Agent), Pillar 3 (StateGraph & Crew), and Pillar 5 (Voice)."""

from pathlib import Path

from local_ai_studio.agents.multi_agent import MultiAgentCrew
from local_ai_studio.agents.recursive_agent import RecursiveAgent
from local_ai_studio.agents.state_graph import SQLiteCheckpointer, build_ai_engineering_workflow
from local_ai_studio.agents.tools import ToolRegistry
from local_ai_studio.core.ollama_client import ChatResult
from local_ai_studio.rag.pipeline import RAGPipeline
from local_ai_studio.voice.voice_pipeline import VoiceAssistantPipeline, sanitize_for_speech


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


def test_state_graph_checkpoint_and_human_in_the_loop(tmp_path: Path):
    cp = SQLiteCheckpointer(db_path=tmp_path / "cp.sqlite3")
    rag = RAGPipeline(ollama=_SimpleMockOllama(), local_store_path=tmp_path / "v.json")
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

    resumed = graph.resume("t-hitl-1", state_updates={"human_feedback": "Looks great!"})
    assert resumed["status"] == "completed"
    assert "reviewer" in resumed["state"]["visited_nodes"]
    assert resumed["state"]["final_answer"] == "Mock synthesized response."


def test_multi_agent_crew_and_voice_sanitizer(tmp_path: Path):
    rag = RAGPipeline(ollama=_SimpleMockOllama(), local_store_path=tmp_path / "crew_vec.json")
    rag.ingest_text("Local AI runs with Ollama and Qdrant.", source="doc.md")
    crew = MultiAgentCrew(ollama=_SimpleMockOllama(), rag=rag)
    out = crew.kickoff("Local RAG setup")
    assert len(out["steps"]) == 3
    assert [s["agent"] for s in out["steps"]] == ["Researcher", "Engineer", "Reviewer"]

    cleaned = sanitize_for_speech("**Hello** `#world` ```print(1)```")
    assert "*" not in cleaned and "#" not in cleaned and "code snippet omitted" in cleaned

    voice = VoiceAssistantPipeline(agent=RecursiveAgent(ollama=_ScriptedToolOllama()))
    v_res = voice.handle_transcript("How big is Qwen3 8B KV cache?", speak_locally=False)
    assert v_res["spoken_locally"] is False
    assert "1.21 GB" in v_res["spoken_text"]
