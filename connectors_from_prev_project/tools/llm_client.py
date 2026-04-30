"""
src/tools/llm_client.py
========================
Gemini LLM client using the OpenAI Agents SDK with Multi-Key Rotation.

Automatically cycles through multiple Gemini API keys from the environment
(GEMINI_API_KEY, GEMINI_API_KEY_UNI_1, etc.) when a 429 error occurs.
"""

from __future__ import annotations

import logging
import os
import asyncio
from typing import Any, List, Optional, AsyncIterator

from openai import AsyncOpenAI
# Correct imports based on SDK inspection
from agents import (
    OpenAIChatCompletionsModel, 
    set_tracing_disabled, 
    ModelSettings,
    Tool,
    AgentOutputSchemaBase,
    Handoff,
    ModelTracing
)
from agents.items import (
    ModelResponse, 
    TResponseInputItem,
    TResponseStreamEvent
)
# This one might need the direct path or we can use Any for the complex prompt param
try:
    from openai.types.responses.response_prompt_param import ResponsePromptParam
except ImportError:
    ResponsePromptParam = Any

logger = logging.getLogger("autonomous_agent.llm")

# Global: Disable tracing as requested by the implementation pattern
set_tracing_disabled(disabled=True)

def _load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(override=False)
    except ImportError:
        pass

class RotatingGeminiModel(OpenAIChatCompletionsModel):
    """
    Subclass of OpenAIChatCompletionsModel that handles API key rotation 
    on 429 (Resource Exhausted) errors.
    """

    def __init__(self, model_name: str, api_keys: List[str]) -> None:
        self.model_name = model_name
        self.api_keys = api_keys
        self.current_key_index = 0
        self._init_client()

    def _init_client(self) -> None:
        key = self.api_keys[self.current_key_index].strip()
        logger.info(f"[RotatingModel] Using key index {self.current_key_index} (Keys available: {len(self.api_keys)})")
        
        self.external_client = AsyncOpenAI(
            api_key=key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        # Initialize super with the current client
        super().__init__(model=self.model_name, openai_client=self.external_client)

    async def get_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        *,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: ResponsePromptParam | None = None,
    ) -> ModelResponse:
        """
        Override get_response to perform retries with key rotation on quota exhaustion.
        """
        max_retries = len(self.api_keys)
        attempts = 0

        while attempts < max_retries:
            try:
                # Call the base implementation (which uses self.openai_client)
                return await super().get_response(
                    system_instructions=system_instructions,
                    input=input,
                    model_settings=model_settings,
                    tools=tools,
                    output_schema=output_schema,
                    handoffs=handoffs,
                    tracing=tracing,
                    previous_response_id=previous_response_id,
                    conversation_id=conversation_id,
                    prompt=prompt
                )
            except Exception as e:
                err_msg = str(e).upper()
                if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg or "QUOTA" in err_msg:
                    attempts += 1
                    if attempts >= max_retries:
                        logger.error("[RotatingModel] All API keys exhausted (429).")
                        raise e
                    
                    # Rotate to next key
                    self.current_key_index = (self.current_key_index + 1) % len(self.api_keys)
                    logger.warning(f"[RotatingModel] Quota exhausted (Attempt {attempts}). Rotating to key index {self.current_key_index}.")
                    self._init_client()
                    continue
                else:
                    # Non-retryable error
                    logger.error(f"[RotatingModel] Unexpected error: {e}")
                    raise e

        raise Exception("Failed to get response after rotating through all keys.")

    def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        *,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: ResponsePromptParam | None = None,
    ) -> AsyncIterator[TResponseStreamEvent]:
        """
        Pass-through to base stream_response. 
        (Rotation complex in streaming; using standard behavior for now).
        """
        return super().stream_response(
            system_instructions=system_instructions,
            input=input,
            model_settings=model_settings,
            tools=tools,
            output_schema=output_schema,
            handoffs=handoffs,
            tracing=tracing,
            previous_response_id=previous_response_id,
            conversation_id=conversation_id,
            prompt=prompt
        )

class GeminiLLMClient:
    """
    Async wrapper around Gemini via the OpenAI Agents SDK with automatic key rotation.
    """

    def __init__(self, model_name: str | None = None) -> None:
        _load_env()
        # Default to gemini-flash-latest confirmed to have quota
        self.model_name = (
            model_name or 
            os.environ.get("GEMINI_MODEL", "").strip() or 
            "gemini-flash-latest"
        )
        
        # Load all available keys
        self.api_keys = self._discover_keys()
        
        if not self.api_keys:
            logger.warning("[LLMClient] No GEMINI_API_KEY found in environment.")
            self.api_keys = [""]

        # Initialize the Rotating SDK model object
        self.llm_model = RotatingGeminiModel(
            model_name=self.model_name,
            api_keys=self.api_keys
        )

    def _discover_keys(self) -> List[str]:
        """Collect all environment variables that look like Gemini API keys."""
        keys = []
        # Check standard key first
        main_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if main_key:
            keys.append(main_key)
        
        # Check for other keys
        for name in ["GEMINI_API_KEY_UNI_1", "GEMINI_API_KEY_raja_1", "GEMINI_API_KEY_ML_1"]:
            val = os.environ.get(name, "").strip()
            if val and val not in keys:
                keys.append(val)
        
        return keys

    async def complete(self, prompt: str, system: str = "") -> str:
        """Legacy completion wrapper."""
        from agents import Agent, Runner

        temp_agent = Agent(
            name="RotatingGeminiClient",
            instructions=system if system else "You are a helpful assistant.",
            model=self.llm_model
        )

        try:
            result = await Runner.run(temp_agent, prompt)
            return result.final_output if result and result.final_output else "(Empty response)"
        except Exception as e:
            logger.error("[LLMClient] Error during completion: %s", e)
            return f"Error: {e}"

    async def count_tokens(self, prompt: str, system: str = "") -> int:
        return (len(system) + len(prompt)) // 4

def get_default_llm_client() -> GeminiLLMClient:
    return GeminiLLMClient()
