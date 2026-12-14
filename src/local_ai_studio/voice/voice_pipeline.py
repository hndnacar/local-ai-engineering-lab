"""
Pillar 5 (ai-agents/05-voice-assistant):
Voice Assistant Pipeline (STT -> Agent + RAG -> TTS).

Architecture:
    User Speech -> Browser Web Speech API (or local Whisper) -> Transcript
                -> RecursiveAgent (with RAG + Calculators) -> Voice-friendly concise text
                -> Browser SpeechSynthesis TTS (or Windows SAPI offline TTS) -> Audio
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
from typing import Any, Dict, Optional

from local_ai_studio.agents.recursive_agent import RecursiveAgent
from local_ai_studio.agents.tools import ToolRegistry
from local_ai_studio.core.ollama_client import OllamaClient

VOICE_SYSTEM_PROMPT = (
    "You are a fast, friendly local Voice AI Assistant. "
    "Use tools when helpful, and respond in 2-4 clear spoken sentences without Markdown formatting, "
    "in the user's language."
)


def sanitize_for_speech(text: str) -> str:
    """Strip Markdown symbols so TTS reads naturally without saying 'asterisk' or 'hashtag'."""
    cleaned = re.sub(r"```[\s\S]*?```", " code snippet omitted. ", text)
    cleaned = re.sub(r"[`*_#>\[\]]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def speak_windows_sapi(text: str) -> bool:
    """Optional offline Windows native TTS via System.Speech (zero external downloads)."""
    if platform.system().lower() != "windows":
        return False
    safe_text = sanitize_for_speech(text)[:500]
    if not safe_text:
        return False
    cmd = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.Speak($env:LOCAL_AI_TTS_TEXT)"
    )
    env = os.environ.copy()
    env["LOCAL_AI_TTS_TEXT"] = safe_text
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            env=env,
            timeout=30,
            check=True,
        )
        return True
    except (subprocess.SubprocessError, FileNotFoundError):
        return False


class VoiceAssistantPipeline:
    """End-to-end voice turn handler combining Agent + RAG + speech formatting."""

    def __init__(
        self,
        agent: Optional[RecursiveAgent] = None,
        ollama: Optional[OllamaClient] = None,
        registry: Optional[ToolRegistry] = None,
    ) -> None:
        self.agent = agent or RecursiveAgent(
            ollama=ollama,
            registry=registry,
            system_prompt=VOICE_SYSTEM_PROMPT,
        )

    def handle_transcript(
        self,
        transcript: str,
        model: Optional[str] = None,
        speak_locally: bool = False,
    ) -> Dict[str, Any]:
        result = self.agent.run(user_query=transcript, model=model)
        spoken_text = sanitize_for_speech(result["answer"])
        spoken_ok = speak_windows_sapi(spoken_text) if speak_locally else False

        return {
            "transcript": transcript,
            "raw_answer": result["answer"],
            "spoken_text": spoken_text,
            "tools_used": result["tools_used"],
            "steps": result["steps"],
            "spoken_locally": spoken_ok,
        }
