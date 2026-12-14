"""Central configuration and zero-dependency .env loader for LocalAI Engineering Lab."""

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


def load_dotenv_file(env_path: Path | None = None, override: bool = False) -> dict[str, str]:
    """Load KEY=VALUE pairs from a local .env file into os.environ without external dependencies."""
    target = env_path or (PROJECT_ROOT / ".env")
    loaded: dict[str, str] = {}
    if not target.exists() or not target.is_file():
        return loaded

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key:
            loaded[key] = value
            if override or key not in os.environ:
                os.environ[key] = value
    return loaded


load_dotenv_file()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str = "http://localhost:11434"
    chat_model: str = "llama3.2:latest"
    embed_model: str = "nomic-embed-text:latest"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = "qdrant_pass"
    qdrant_collection: str = "local_ai_engineering_kb"
    request_timeout: int = 120
    app_host: str = "127.0.0.1"
    app_port: int = 8000

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            chat_model=os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:latest"),
            embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text:latest"),
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/"),
            qdrant_api_key=os.getenv("QDRANT_API_KEY", "qdrant_pass"),
            qdrant_collection=os.getenv("QDRANT_COLLECTION", "local_ai_engineering_kb"),
            request_timeout=_env_int("OLLAMA_TIMEOUT", 120),
            app_host=os.getenv("APP_HOST", "127.0.0.1"),
            app_port=_env_int("APP_PORT", 8000),
        )


settings = Settings.from_env()
