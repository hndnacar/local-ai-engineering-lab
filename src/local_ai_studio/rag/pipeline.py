"""
Pillar 4 (03-embeddings-rag): End-to-End Local RAG Pipeline.

Steps:
1. Chunk Markdown/text documents with configurable size and overlap.
2. Embed each chunk using local Ollama (`nomic-embed-text:latest`).
3. Persist vectors in Qdrant (if Docker container is up) AND local JSON vector store.
4. Retrieve top-k semantically similar chunks via Cosine Similarity.
5. Augment prompt with retrieved snippets and generate grounded answer with citations.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from local_ai_studio.config import KNOWLEDGE_BASE_DIR, LOCAL_VECTOR_STORE_PATH
from local_ai_studio.core.ollama_client import OllamaClient
from local_ai_studio.rag.vector_store import (
    LocalJsonVectorStore,
    QdrantHttpVectorStore,
    SearchHit,
)


def chunk_text(text: str, chunk_size: int = 650, overlap: int = 120) -> List[str]:
    """Split text into paragraph-aware overlapping chunks."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}".strip()
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap:] if overlap > 0 and len(current) > overlap else ""
                current = f"{tail}\n\n{para}".strip() if tail else para
            else:
                # Very long paragraph fallback: hard slice
                for start in range(0, len(para), max(1, chunk_size - overlap)):
                    chunks.append(para[start : start + chunk_size].strip())
                current = ""

    if current:
        chunks.append(current)
    return [c for c in chunks if c]


class RAGPipeline:
    """Complete Retrieval-Augmented Generation pipeline with automatic Qdrant/Local backend."""

    def __init__(
        self,
        ollama: Optional[OllamaClient] = None,
        local_store_path: Path = LOCAL_VECTOR_STORE_PATH,
        embed_fn: Optional[Callable[[str], List[float]]] = None,
    ) -> None:
        self.ollama = ollama or OllamaClient()
        self.embed_fn = embed_fn or self.ollama.embed
        self.local_store = LocalJsonVectorStore(local_store_path)
        self.qdrant_store = QdrantHttpVectorStore()

    @property
    def active_backend(self) -> str:
        return "qdrant" if self.qdrant_store.is_available() else "local-cosine-json"

    def status(self) -> Dict[str, Any]:
        qdrant_up = self.qdrant_store.is_available()
        return {
            "active_backend": "qdrant" if qdrant_up else "local-cosine-json",
            "qdrant_available": qdrant_up,
            "qdrant_points": self.qdrant_store.count() if qdrant_up else 0,
            "local_points": self.local_store.count(),
            "embed_model": self.ollama.embed_model,
        }

    def ingest_text(self, text: str, source: str, chunk_size: int = 650, overlap: int = 120) -> Dict[str, Any]:
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        points: List[Dict[str, Any]] = []
        for idx, chunk in enumerate(chunks):
            vec = self.embed_fn(chunk)
            point_id = hashlib.sha1(f"{source}::{idx}::{chunk[:64]}".encode("utf-8")).hexdigest()[:16]
            points.append(
                {
                    "id": point_id,
                    "vector": vec,
                    "payload": {
                        "content": chunk,
                        "source": source,
                        "chunk_index": idx,
                    },
                }
            )

        local_count = self.local_store.upsert(points)
        qdrant_count = 0
        if self.qdrant_store.is_available():
            qdrant_count = self.qdrant_store.upsert(points)

        return {
            "source": source,
            "chunks_indexed": len(chunks),
            "local_indexed": local_count,
            "qdrant_indexed": qdrant_count,
            "embedding_dim": len(points[0]["vector"]) if points else 0,
            "backend": self.active_backend,
        }

    def ingest_directory(self, directory: Path = KNOWLEDGE_BASE_DIR) -> Dict[str, Any]:
        files = sorted(
            [p for p in directory.glob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt"}]
        )
        total_chunks = 0
        indexed_files: List[Dict[str, Any]] = []
        for file_path in files:
            content = file_path.read_text(encoding="utf-8")
            result = self.ingest_text(content, source=file_path.name)
            total_chunks += result["chunks_indexed"]
            indexed_files.append(result)
        return {
            "directory": str(directory),
            "files_processed": len(files),
            "total_chunks": total_chunks,
            "backend": self.active_backend,
            "details": indexed_files,
        }

    def retrieve(self, query: str, limit: int = 3) -> List[SearchHit]:
        if self.local_store.count() == 0 and (not self.qdrant_store.is_available() or self.qdrant_store.count() == 0):
            if KNOWLEDGE_BASE_DIR.exists():
                self.ingest_directory(KNOWLEDGE_BASE_DIR)

        query_vec = self.embed_fn(query)
        if self.qdrant_store.is_available() and self.qdrant_store.count() > 0:
            return self.qdrant_store.search(query_vec, limit=limit)
        return self.local_store.search(query_vec, limit=limit)

    def ask(self, query: str, limit: int = 3, model: Optional[str] = None) -> Dict[str, Any]:
        hits = self.retrieve(query, limit=limit)
        context_block = "\n\n".join(
            f"[Kaynak: {h.source} | Skor: {h.score:.3f}]\n{h.content}" for h in hits
        )
        prompt = (
            "Sen teknik olarak dogru, net cevap veren bir AI Muhendislik asistanisin.\n"
            "Asagidaki BAGLAM bilgisini kullanarak kullanicinin sorusunu cevapla. "
            "Cevabinda hangi kaynak dosyasina dayandigini belirt. Baglamda bilgi yoksa bunu acikca soyle.\n\n"
            f"BAGLAM:\n{context_block}\n\n"
            f"SORU: {query}\n\nCEVAP:"
        )
        res = self.ollama.chat(
            messages=[{"role": "user", "content": prompt}],
            model=model,
            temperature=0.1,
        )
        return {
            "query": query,
            "answer": res.content,
            "backend": self.active_backend,
            "model": res.model,
            "decode_tok_per_sec": res.decode_tok_per_sec,
            "sources": [h.to_dict() for h in hits],
        }
