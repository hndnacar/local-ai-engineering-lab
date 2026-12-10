"""
Pillar 4 (03-embeddings-rag): Vector Database Abstraction.

Supports:
1. Qdrant over raw HTTP REST API (when Docker container from docker-compose.yml is running).
2. Local NumPy Cosine-Similarity JSON Vector Store (zero-setup offline fallback).

Keeping both backends behind one clean interface means RAG works out of the box
even before running `docker compose up -d`, while scaling seamlessly to Qdrant.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import requests

from local_ai_studio.config import LOCAL_VECTOR_STORE_PATH, settings


@dataclass
class SearchHit:
    doc_id: str
    content: str
    source: str
    score: float
    chunk_index: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "content": self.content,
            "source": self.source,
            "score": round(self.score, 4),
            "chunk_index": self.chunk_index,
        }


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class LocalJsonVectorStore:
    """Lightweight persistent cosine-similarity vector store backed by NumPy + JSON."""

    def __init__(self, store_path: Path = LOCAL_VECTOR_STORE_PATH) -> None:
        self.store_path = store_path
        self.records: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.store_path.exists():
            try:
                self.records = json.loads(self.store_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self.records = []

    def _save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text(json.dumps(self.records, ensure_ascii=False), encoding="utf-8")

    def upsert(self, points: List[Dict[str, Any]]) -> int:
        by_id = {r["id"]: r for r in self.records}
        for pt in points:
            by_id[pt["id"]] = pt
        self.records = list(by_id.values())
        self._save()
        return len(points)

    def clear(self) -> None:
        self.records = []
        self._save()

    def count(self) -> int:
        return len(self.records)

    def search(self, query_vector: List[float], limit: int = 3) -> List[SearchHit]:
        if not self.records:
            return []
        q = np.asarray(query_vector, dtype=np.float32)
        scored: List[SearchHit] = []
        for rec in self.records:
            vec = np.asarray(rec["vector"], dtype=np.float32)
            if vec.shape != q.shape:
                continue
            score = cosine_similarity(q, vec)
            payload = rec.get("payload", {})
            scored.append(
                SearchHit(
                    doc_id=str(rec["id"]),
                    content=payload.get("content", ""),
                    source=payload.get("source", "unknown"),
                    score=score,
                    chunk_index=int(payload.get("chunk_index", 0)),
                )
            )
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:limit]


class QdrantHttpVectorStore:
    """Direct HTTP REST client for Qdrant (no heavy gRPC dependency needed)."""

    def __init__(
        self,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        collection: Optional[str] = None,
    ) -> None:
        self.url = (url or settings.qdrant_url).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.qdrant_api_key
        self.collection = collection or settings.qdrant_collection

    @property
    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["api-key"] = self.api_key
        return headers

    def is_available(self) -> bool:
        try:
            resp = requests.get(f"{self.url}/collections", headers=self._headers, timeout=2)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def ensure_collection(self, vector_size: int) -> None:
        resp = requests.get(
            f"{self.url}/collections/{self.collection}",
            headers=self._headers,
            timeout=5,
        )
        if resp.status_code == 200:
            return
        create_resp = requests.put(
            f"{self.url}/collections/{self.collection}",
            headers=self._headers,
            json={"vectors": {"size": vector_size, "distance": "Cosine"}},
            timeout=10,
        )
        create_resp.raise_for_status()

    def upsert(self, points: List[Dict[str, Any]]) -> int:
        if not points:
            return 0
        self.ensure_collection(len(points[0]["vector"]))
        # Qdrant requires unsigned int or UUID ids
        formatted = []
        for pt in points:
            numeric_id = int(hashlib.md5(str(pt["id"]).encode("utf-8")).hexdigest()[:12], 16)
            formatted.append({"id": numeric_id, "vector": pt["vector"], "payload": pt["payload"]})
        resp = requests.put(
            f"{self.url}/collections/{self.collection}/points?wait=true",
            headers=self._headers,
            json={"points": formatted},
            timeout=30,
        )
        resp.raise_for_status()
        return len(formatted)

    def count(self) -> int:
        try:
            resp = requests.get(
                f"{self.url}/collections/{self.collection}",
                headers=self._headers,
                timeout=3,
            )
            if resp.status_code != 200:
                return 0
            return int(resp.json().get("result", {}).get("points_count", 0))
        except requests.RequestException:
            return 0

    def search(self, query_vector: List[float], limit: int = 3) -> List[SearchHit]:
        resp = requests.post(
            f"{self.url}/collections/{self.collection}/points/search",
            headers=self._headers,
            json={"vector": query_vector, "limit": limit, "with_payload": True},
            timeout=10,
        )
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        hits: List[SearchHit] = []
        for item in resp.json().get("result", []):
            payload = item.get("payload", {})
            hits.append(
                SearchHit(
                    doc_id=str(item.get("id", "")),
                    content=payload.get("content", ""),
                    source=payload.get("source", "qdrant"),
                    score=float(item.get("score", 0.0)),
                    chunk_index=int(payload.get("chunk_index", 0)),
                )
            )
        return hits
