"""Tests for Pillar 1 (LLM Basics) and Pillar 4 (RAG & Vector Store)."""

from pathlib import Path
from typing import List

from local_ai_studio.core.ollama_client import ChatResult, ConversationMemory
from local_ai_studio.rag.pipeline import RAGPipeline, chunk_text
from local_ai_studio.rag.vector_store import LocalJsonVectorStore


def _toy_embed(text: str) -> List[float]:
    t = text.lower()
    return [
        float("lora" in t or "dora" in t or "pissa" in t),
        float("kv" in t or "vram" in t or "moe" in t),
        float("rag" in t or "qdrant" in t or "vector" in t),
        0.1,
    ]


class _FakeOllama:
    embed_model = "fake-embed"

    def embed(self, text: str) -> List[float]:
        return _toy_embed(text)

    def chat(self, messages, model=None, temperature=0.1, **kwargs):
        return ChatResult(model="fake-llm", content="Grounded test answer based on context.")


def test_conversation_memory_sliding_window():
    mem = ConversationMemory(system_prompt="Be concise.", max_messages=3)
    for i in range(5):
        mem.add("user", f"msg {i}")
    msgs = mem.build_messages()
    assert msgs[0]["role"] == "system"
    assert len(msgs) == 4  # system + last 3
    assert msgs[-1]["content"] == "msg 4"
    assert mem.estimate_tokens() > 0


def test_chunking_and_local_vector_rag(tmp_path: Path):
    chunks = chunk_text("Para one about LoRA.\n\nPara two about KV Cache.\n\nPara three about RAG.", chunk_size=35, overlap=5)
    assert len(chunks) >= 2

    store_file = tmp_path / "vec.json"
    rag = RAGPipeline(ollama=_FakeOllama(), local_store_path=store_file, embed_fn=_toy_embed)
    rag.ingest_text("LoRA and DoRA reduce fine-tuning VRAM.", source="ft.md")
    rag.ingest_text("KV cache grows with sequence length and hits VRAM wall.", source="inf.md")

    hits = rag.retrieve("How does KV cache impact VRAM?", limit=1)
    assert len(hits) == 1
    assert hits[0].source == "inf.md"
    assert hits[0].score > 0.9

    ans = rag.ask("Explain KV cache VRAM", limit=1)
    assert ans["answer"] == "Grounded test answer based on context."
    assert ans["sources"][0]["source"] == "inf.md"

    reloaded = LocalJsonVectorStore(store_file)
    assert reloaded.count() == 2
