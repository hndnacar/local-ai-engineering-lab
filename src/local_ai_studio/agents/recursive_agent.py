"""
Pillar 2 (ai-agents/01-tool-calling/03_recursive_agent.py):
Manual Recursive Tool-Calling Agent built from scratch (NO Frameworks!).

This implements the exact loop that turns an LLM into an Agent:
    User Prompt
      -> LLM decides: final answer OR tool_call(s)?
      -> If tool_call: execute locally, append `role: "tool"` result, loop again!
      -> Max-step guard prevents infinite loops.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from local_ai_studio.agents.tools import ToolRegistry
from local_ai_studio.core.ollama_client import OllamaClient

DEFAULT_SYSTEM_PROMPT = (
    "You are a hands-on Local AI Engineering Agent. "
    "Use the available tools whenever the user asks for calculations (KV cache, decode speed, fine-tuning VRAM), "
    "local hardware inspection, or conceptual explanations from the knowledge base. "
    "After receiving tool outputs, synthesize a clear, accurate, concise answer in the user's language."
)


class RecursiveAgent:
    """Pure Python recursive tool-calling loop with full step-by-step trace."""

    def __init__(
        self,
        ollama: Optional[OllamaClient] = None,
        registry: Optional[ToolRegistry] = None,
        max_steps: int = 5,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.ollama = ollama or OllamaClient()
        self.registry = registry or ToolRegistry()
        self.max_steps = max_steps
        self.system_prompt = system_prompt

    def run(self, user_query: str, model: Optional[str] = None) -> Dict[str, Any]:
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_query},
        ]
        trace: List[Dict[str, Any]] = []
        tools_used: List[str] = []

        for step in range(1, self.max_steps + 1):
            result = self.ollama.chat(
                messages=messages,
                model=model,
                tools=self.registry.schemas(),
                temperature=0.1,
            )

            # Case 1: Model requested one or more tools
            if result.tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": result.content,
                        "tool_calls": result.tool_calls,
                    }
                )
                step_calls = []
                for call in result.tool_calls:
                    fn = call.get("function", {})
                    name = fn.get("name", "")
                    args = fn.get("arguments", {})
                    tool_output = self.registry.execute(name, args)
                    tools_used.append(name)
                    messages.append({"role": "tool", "name": name, "content": tool_output})
                    step_calls.append(
                        {
                            "tool": name,
                            "arguments": args,
                            "output_preview": tool_output[:600],
                        }
                    )

                trace.append({"step": step, "action": "tool_call", "calls": step_calls})
                continue

            # Case 2: Model produced final natural language answer
            trace.append(
                {
                    "step": step,
                    "action": "final_answer",
                    "decode_tok_per_sec": result.decode_tok_per_sec,
                }
            )
            return {
                "query": user_query,
                "answer": result.content,
                "steps": step,
                "tools_used": tools_used,
                "trace": trace,
                "model": result.model,
            }

        # Max-steps safety guard reached -> force final synthesis without tools
        final_res = self.ollama.chat(messages=messages, model=model, temperature=0.1)
        trace.append({"step": self.max_steps + 1, "action": "max_steps_guard_synthesis"})
        return {
            "query": user_query,
            "answer": final_res.content,
            "steps": self.max_steps,
            "tools_used": tools_used,
            "trace": trace,
            "model": final_res.model,
            "stopped_by_guard": True,
        }
