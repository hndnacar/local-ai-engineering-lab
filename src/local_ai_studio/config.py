"""Central configuration for LocalAI Engineering Lab."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"
FINETUNE_DATA_DIR = DATA_DIR / "finetune"
LOCAL_VECTOR_STORE_PATH = DATA_DIR / "vector_store.json"
CHECKPOINT_DB_PATH = DATA_DIR / "checkpoints.sqlite3"


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    chat_model: str = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:latest")
    embed_model: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text:latest")
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/")
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", "qdrant_pass")
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "local_ai_engineering_kb")
    request_timeout: int = int(os.getenv("OLLAMA_TIMEOUT", "120"))


settings = Settings()
