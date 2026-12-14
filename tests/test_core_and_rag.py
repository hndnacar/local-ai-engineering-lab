"""Tests for Config (.env), Pillar 1 (LLM Basics), and Pillar 4 (RAG & Vector Store)."""

from pathlib import Path
from typing import List

from local_ai_studio.config import Settings, load_dotenv_file
from local_ai_studio.core.ollama_client import ChatResult, ConversationMemory, OllamaClient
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


def test_dotenv_loader_and_settings(tmp_path: Path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment line\n'
        'OLLAMA_BASE_URL="http://127.0.0.1:11435/"\n'
        "APP_PORT=8600\n"
        "OLLAMA_TIMEOUT=90\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("APP_PORT", raising=False)
    monkeypatch.delenv("OLLAMA_TIMEOUT", raising=False)

    loaded = load_dotenv_file(env_file, override=True)
    assert loaded["APP_PORT"] == "8600"
    cfg = Settings.from_env()
    assert cfg.ollama_base_url == "http://127.0.0.1:11435"
    assert cfg.app_port == 8600
    assert cfg.request_timeout == 90


def test_conversation_memory_sliding_window():
    mem = ConversationMemory(system_prompt="Be concise.", max_messages=3)
    for i in range(5):
        mem.add("user", f"msg {i}")
    msgs = mem.build_messages()
    assert msgs[0]["role"] == "system"
    assert len(msgs) == 4  # system + last 3
    assert msgs[-1]["content"] == "msg 4"
    assert mem.estimate_tokens() > 0


def test_stateless_demo_uses_generic_question_for_custom_fact(monkeypatch):
    client = OllamaClient(base_url="http://localhost:11434")
    seen_prompts = []

    def _fake_chat(messages, **kwargs):
        seen_prompts.append(messages)
        if len(messages) == 1 and "Remember this fact" in messages[0]["content"]:
            return ChatResult(model="mock", content="OK")
        if len(messages) == 1:
            return ChatResult(model="mock", content="I don't know.")
        return ChatResult(model="mock", content="You told me the deploy day is Tuesday.")

    monkeypatch.setattr(client, "chat", _fake_chat)
    res = client.demonstrate_statelessness(secret_fact="Deploy day is Tuesday.")
    assert "favorite architecture" not in seen_prompts[1][0]["content"].lower()
    assert "I don't know" in res["stateless_reply"]
    assert "Tuesday" in res["stateful_reply"]


def test_chunk_text_splits_oversized_paragraph_after_short_para():
    text = "Short intro.\n\n" + ("A" * 120)
    chunks = chunk_text(text, chunk_size=50, overlap=10)
    assert len(chunks) >= 3
    assert all(len(c) <= 50 for c in chunks)


def test_chunking_and_local_vector_rag(tmp_path: Path):
    chunks = chunk_text(
        "Para one about LoRA.\n\nPara two about KV Cache.\n\nPara three about RAG.",
        chunk_size=35,
        overlap=5,
    )
    assert len(chunks) >= 2

    store_file = tmp_path / "vec.json"
    rag = RAGPipeline(ollama=_FakeOllama(), local_store_path=store_file, embed_fn=_toy_embed)
    rag.qdrant_store.is_available = lambda: False  # deterministic offline test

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


def test_local_vector_store_handles_corrupt_json_and_dim_mismatch(tmp_path: Path):
    corrupt = tmp_path / "bad.json"
    corrupt.write_text("{not-valid-json", encoding="utf-8")
    store = LocalJsonVectorStore(corrupt)
    assert store.count() == 0

    store.upsert([{"id": "1", "vector": [1.0, 0.0], "payload": {"content": "dim2", "source": "a.md"}}])
    # Searching with 3D vector should safely skip mismatched 2D vector
    assert store.search([1.0, 0.0, 0.0], limit=3) == []
