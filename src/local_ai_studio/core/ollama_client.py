"""
Pillar 1 (00-llm-basics): Raw HTTP Ollama Client & Context Window Manager.

Demonstrates the core fundamentals from all-about-ai/ai-agents/00-llm-basics:
1. Any software can call LLMs via standard HTTP REST (no magic black-box SDK needed).
2. LLMs are stateless: they only "remember" what you send in `messages`.
3. Streaming delivers tokens incrementally via NDJSON for responsive UX.
4. Context window management (sliding window) prevents context bloat.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional

import requests

from local_ai_studio.config import settings


@dataclass
class ChatResult:
    """Structured response returned from Ollama /api/chat."""

    model: str
    content: str
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    prompt_eval_count: int = 0
    eval_count: int = 0
    prompt_eval_duration_ns: int = 0
    eval_duration_ns: int = 0
    total_duration_ns: int = 0
    raw_request: Dict[str, Any] = field(default_factory=dict)
    raw_response: Dict[str, Any] = field(default_factory=dict)

    @property
    def decode_tok_per_sec(self) -> float:
        if self.eval_duration_ns <= 0 or self.eval_count <= 0:
            return 0.0
        return round(self.eval_count / (self.eval_duration_ns / 1e9), 2)

    @property
    def prefill_tok_per_sec(self) -> float:
        if self.prompt_eval_duration_ns <= 0 or self.prompt_eval_count <= 0:
            return 0.0
        return round(self.prompt_eval_count / (self.prompt_eval_duration_ns / 1e9), 2)

    @property
    def total_seconds(self) -> float:
        return round(self.total_duration_ns / 1e9, 3)


class ConversationMemory:
    """
    Sliding-window conversation history manager.

    Prevents the 'Context Bloating Problem' explained in all-about-ai by keeping
    the system prompt pinned and trimming older turns beyond `max_messages`.
    """

    def __init__(self, system_prompt: str = "", max_messages: int = 12) -> None:
        self.system_prompt = system_prompt
        self.max_messages = max(2, max_messages)
        self._messages: List[Dict[str, Any]] = []

    def add(self, role: str, content: str, **extra: Any) -> None:
        msg: Dict[str, Any] = {"role": role, "content": content}
        msg.update(extra)
        self._messages.append(msg)
        if len(self._messages) > self.max_messages:
            self._messages = self._messages[-self.max_messages :]

    def build_messages(self) -> List[Dict[str, Any]]:
        result: List[Dict[str, Any]] = []
        if self.system_prompt:
            result.append({"role": "system", "content": self.system_prompt})
        result.extend(self._messages)
        return result

    def clear(self) -> None:
        self._messages.clear()

    def estimate_tokens(self) -> int:
        # Rough rule of thumb: ~4 chars per token
        total_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in self.build_messages())
        return max(1, total_chars // 4)


class OllamaClient:
    """Debugger-friendly raw HTTP client for local Ollama REST API."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        default_model: Optional[str] = None,
        embed_model: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.default_model = default_model or settings.chat_model
        self.embed_model = embed_model or settings.embed_model
        self.timeout = timeout or settings.request_timeout

    def health(self) -> Dict[str, Any]:
        """Check whether Ollama server is reachable and list installed models."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            data = resp.json()
            models = [
                {
                    "name": m.get("name", ""),
                    "size_gb": round(m.get("size", 0) / (1024**3), 2),
                    "parameter_size": m.get("details", {}).get("parameter_size", "unknown"),
                    "quantization": m.get("details", {}).get("quantization_level", "unknown"),
                }
                for m in data.get("models", [])
            ]
            return {"status": "online", "base_url": self.base_url, "models": models}
        except requests.RequestException as exc:
            return {"status": "offline", "base_url": self.base_url, "error": str(exc), "models": []}

    def chat(
        self,
        messages: List[Dict[str, Any]],
        model: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        format_schema: Optional[Any] = None,
        num_predict: Optional[int] = None,
    ) -> ChatResult:
        """Send a synchronous POST /api/chat request and return detailed metrics."""
        payload: Dict[str, Any] = {
            "model": model or self.default_model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if num_predict is not None:
            payload["options"]["num_predict"] = num_predict
        if tools:
            payload["tools"] = tools
        if format_schema is not None:
            payload["format"] = format_schema

        t0 = time.perf_counter()
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        elapsed_ns = int((time.perf_counter() - t0) * 1e9)
        data = resp.json()
        message = data.get("message", {})

        return ChatResult(
            model=data.get("model", payload["model"]),
            content=message.get("content", ""),
            tool_calls=message.get("tool_calls") or [],
            prompt_eval_count=int(data.get("prompt_eval_count", 0)),
            eval_count=int(data.get("eval_count", 0)),
            prompt_eval_duration_ns=int(data.get("prompt_eval_duration", 0)),
            eval_duration_ns=int(data.get("eval_duration", 0)),
            total_duration_ns=int(data.get("total_duration", elapsed_ns)),
            raw_request=payload,
            raw_response=data,
        )

    def stream_chat(
        self,
        messages: List[Dict[str, Any]],
        model: Optional[str] = None,
        temperature: float = 0.2,
    ) -> Generator[str, None, None]:
        """Yield tokens incrementally from Ollama's NDJSON streaming endpoint."""
        payload = {
            "model": model or self.default_model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": temperature},
        }
        with requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            stream=True,
            timeout=self.timeout,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                chunk = json.loads(line)
                token = chunk.get("message", {}).get("content", "")
                if token:
                    yield token
                if chunk.get("done"):
                    break

    def embed(self, text: str, model: Optional[str] = None) -> List[float]:
        """Generate a dense embedding vector via Ollama /api/embeddings."""
        chosen_model = model or self.embed_model
        resp = requests.post(
            f"{self.base_url}/api/embeddings",
            json={"model": chosen_model, "prompt": text},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        embedding = resp.json().get("embedding")
        if not embedding:
            raise RuntimeError(f"Ollama returned empty embedding for model {chosen_model}")
        return [float(x) for x in embedding]

    def demonstrate_statelessness(self, secret_fact: str = "My favorite architecture is Mixture of Experts.") -> Dict[str, Any]:
        """
        Live proof of Concept #1 in all-about-ai:
        Turn 1 tells the LLM a fact.
        Turn 2 (stateless) asks without history -> LLM doesn't know.
        Turn 2 (stateful) sends full history -> LLM remembers.
        """
        turn1_msg = [{"role": "user", "content": f"Remember this fact: {secret_fact} Reply briefly with OK."}]
        turn1 = self.chat(turn1_msg, temperature=0.0, num_predict=30)

        question = (
            "What exact fact did I just ask you to remember? "
            "If you don't know, say 'I don't know'."
        )
        stateless_turn2 = self.chat([{"role": "user", "content": question}], temperature=0.0, num_predict=50)

        stateful_messages = [
            {"role": "user", "content": f"Remember this fact: {secret_fact}"},
            {"role": "assistant", "content": turn1.content or "OK, I will remember that."},
            {"role": "user", "content": question},
        ]
        stateful_turn2 = self.chat(stateful_messages, temperature=0.0, num_predict=60)

        return {
            "secret_fact": secret_fact,
            "turn1_reply": turn1.content,
            "stateless_reply": stateless_turn2.content,
            "stateful_reply": stateful_turn2.content,
            "lesson": (
                "LLMs have no built-in database. Stateless requests forget everything; "
                "sending conversation history (or RAG/external memory) creates the illusion of memory."
            ),
        }
