"""
Pillar 3b & 4b (ai-agents/02-agent-frameworks/crewai & 04-integrated-agents):
Multi-Agent Collaboration Crew with Context Isolation & RAG Integration.

Implements the CrewAI pattern cleanly:
- Agent 1: Knowledge Researcher (queries RAG vector DB; isolated context)
- Agent 2: Systems Engineer (applies VRAM/inference/fine-tuning constraints)
- Agent 3: Technical Reviewer (produces final crisp executive deliverable)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from local_ai_studio.core.ollama_client import OllamaClient
from local_ai_studio.rag.pipeline import RAGPipeline


@dataclass
class CrewAgentSpec:
    name: str
    role: str
    goal: str
    backstory: str


class MultiAgentCrew:
    """Sequential multi-agent team where each agent has its own focused context window."""

    def __init__(
        self,
        ollama: Optional[OllamaClient] = None,
        rag: Optional[RAGPipeline] = None,
    ) -> None:
        self.ollama = ollama or OllamaClient()
        self.rag = rag or RAGPipeline(ollama=self.ollama)
        self.researcher = CrewAgentSpec(
            name="Researcher",
            role="AI Knowledge Specialist",
            goal="Extract accurate facts from the local RAG vector database.",
            backstory="Expert in retrieving grounded technical facts without hallucinating.",
        )
        self.engineer = CrewAgentSpec(
            name="Engineer",
            role="Local AI Systems Architect",
            goal="Turn research notes into a concrete local engineering plan for consumer GPUs.",
            backstory="Experienced in Ollama, Qdrant, LoRA/QDoRA, and RTX laptop VRAM budgets.",
        )
        self.reviewer = CrewAgentSpec(
            name="Reviewer",
            role="Principal Technical Editor",
            goal="Verify clarity, remove fluff, and deliver an actionable final checklist.",
            backstory="Strict reviewer who values concise, accurate, structured engineering output.",
        )

    def _run_agent(self, spec: CrewAgentSpec, task_prompt: str, model: Optional[str] = None) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    f"Role: {spec.role}\nGoal: {spec.goal}\nBackstory: {spec.backstory}\n"
                    "Be concise, factual, and reply in the same language as the user's goal."
                ),
            },
            {"role": "user", "content": task_prompt},
        ]
        res = self.ollama.chat(messages=messages, model=model, temperature=0.2, num_predict=260)
        return res.content

    def kickoff(self, topic: str, model: Optional[str] = None) -> Dict[str, Any]:
        # Step 1: Researcher queries RAG (Integrated RAG + Multi-Agent)
        hits = self.rag.retrieve(topic, limit=3)
        rag_snippets = "\n".join(f"- ({h.source}) {h.content[:300]}" for h in hits)
        research_notes = self._run_agent(
            self.researcher,
            f"Topic: {topic}\n\nRetrieved Knowledge Base Snippets:\n{rag_snippets}\n\n"
            "Summarize the 3-4 most important technical facts in bullet points.",
            model=model,
        )

        # Step 2: Engineer receives ONLY the compressed research summary (no context bloat!)
        architecture_plan = self._run_agent(
            self.engineer,
            f"Topic: {topic}\n\nResearcher's Summary:\n{research_notes}\n\n"
            "Propose a practical 3-step local implementation plan suitable for a 4-8 GB VRAM laptop.",
            model=model,
        )

        # Step 3: Reviewer produces final polished output
        final_report = self._run_agent(
            self.reviewer,
            f"Topic: {topic}\n\nEngineer's Plan:\n{architecture_plan}\n\n"
            "Refine this into a crisp, final engineering recommendation with a 3-item action checklist.",
            model=model,
        )

        steps: List[Dict[str, Any]] = [
            {"agent": self.researcher.name, "role": self.researcher.role, "output": research_notes},
            {"agent": self.engineer.name, "role": self.engineer.role, "output": architecture_plan},
            {"agent": self.reviewer.name, "role": self.reviewer.role, "output": final_report},
        ]
        return {
            "topic": topic,
            "rag_sources": [h.source for h in hits],
            "steps": steps,
            "final_report": final_report,
        }
