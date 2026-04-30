"""
src/autonomous_agent/agent_core.py
====================================
Core orchestration for the Autonomous Agent using the OpenAI Agents SDK.

FLOW PER USER MESSAGE:
  1. Build live system context (context_builder.py).
  2. Assemble the dynamic system prompt (role + context + guidelines).
  3. Initialize the Gemini LLM (via GeminiLLMClient/OpenAIChatCompletionsModel).
  4. Select the appropriate tool catalogue (Chat Mode vs Agent Mode).
  5. Initialize the Agent and run it via the SDK's Runner.
  6. Return the final synthesized response to the caller.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from agents import Agent, Runner
from src.tools.llm_client import get_default_llm_client
from src.autonomous_agent.context_builder import build_context, to_text
from src.autonomous_agent.tools import CHAT_TOOLS, AGENT_TOOLS
from src.persistence.database import AgentDatabase

logger = logging.getLogger("autonomous_agent.core")

# Keep only the last N conversation turns in the prompt
HISTORY_WINDOW: int = 20

# ─────────────────────────────────────────────────────────────────────────────
# System prompt assembler
# ─────────────────────────────────────────────────────────────────────────────

def _build_system_prompt(context_text: str, mode: str) -> str:
    """
    Assemble the dynamic system instructions for the Agent.
    """
    db_summary = AgentDatabase().full_summary()

    if mode == "agent":
        mode_declaration = (
            "You are in AGENT MODE. You have full read access and may execute real actions "
            "(workflows, orders, approvals). ALWAYS describe what you are about to do "
            "and ask for user confirmation before calling any action tool."
        )
    else:
        mode_declaration = (
            "You are in CHAT MODE. Answer using live context and read-only tools. "
            "You CANNOT change system state."
        )

    return f"""\
You are the Trader-Suit Autonomous AI Agent — an embedded Copilot for a professional
algorithmic trading platform.

{mode_declaration}

=== LIVE CONTEXT ===
{context_text}

=== AGENT MEMORY ===
{db_summary}

=== BEHAVIOURAL GUIDELINES ===
• Be concise. Traders need fast, actionable answers.
• Format metrics on one line: Sharpe 1.45 | Max DD -8.2% | Hit-rate 58%.
• Use tools whenever the context does not contain the required live data.
• Never fabricate data. If something is unavailable, say so.
• In Agent Mode: confirm the action in plain English first.
"""

# ─────────────────────────────────────────────────────────────────────────────
# Conversation prompt assembler (Legacy/Manual formatting)
# ─────────────────────────────────────────────────────────────────────────────

def _build_conversation_prompt(history: list[dict[str, Any]], user_message: str) -> str:
    """
    Format history for the SDK's run() method if not passing message objects.
    """
    lines: list[str] = []
    for turn in history[-HISTORY_WINDOW:]:
        role    = turn.get("role", "user").upper()
        content = turn.get("content", "").strip()
        lines.append(f"{role}: {content}")

    lines.append(f"USER: {user_message}")
    return "\n".join(lines)

# ─────────────────────────────────────────────────────────────────────────────
# Main async entry point
# ─────────────────────────────────────────────────────────────────────────────

async def process_message(
    message: str,
    history: list[dict[str, Any]],
    mode: str = "chat",
    api_base_url: str = "http://localhost:8000",
) -> str:
    """
    Process message using the OpenAI Agents SDK orchestration.
    """
    # ── Step 1: Context & Configuration ──────────────────────────────────────
    llm = get_default_llm_client()
    ctx = build_context()
    context_text = to_text(ctx)
    
    # ── Step 2: System Prompt ───────────────────────────────────────────────
    system_prompt = _build_system_prompt(context_text, mode)
    
    # ── Step 3: Toolset Selection ───────────────────────────────────────────
    # In the SDK, tools are passed as a list of functions.
    tools = AGENT_TOOLS if mode == "agent" else CHAT_TOOLS

    # ── Step 4: Initialize the SDK Agent ────────────────────────────────────
    agent = Agent(
        name="TraderAgent",
        instructions=system_prompt,
        model=llm.llm_model,   # Passed from GeminiLLMClient
        tools=tools
    )

    # ── Step 5: Execute via Runner ──────────────────────────────────────────
    # We pass the formatted conversation history to the runner.
    # Note: For production, converting 'history' to agents.schema.Message objects
    # would allow better native state management.
    conv_prompt = _build_conversation_prompt(history, message)

    print("=" * 60)
    print("=== OPENAI AGENTS SDK PROMPT ===")
    print(f"Mode: {mode}  |  History: {len(history)} turns  |  Model: {llm.model_name}")
    print(f"System (first 300): {system_prompt[:300]}...")

    t0 = time.time()
    try:
        # The Runner handles the full thought/tool/response loop automatically.
        result = await Runner.run(agent, conv_prompt)
        elapsed = time.time() - t0

        response = result.final_output if result and result.final_output else "(No output)"
        
        print("=== OPENAI AGENTS SDK RESPONSE ===")
        print(f"Response: {response[:300]}...")
        print(f"Elapsed: {elapsed:.2f}s")
        
        return response.strip()

    except Exception as e:
        logger.error("[AgentCore] SDK Execution failed: %s", e)
        return f"Agent Error: {e}"
