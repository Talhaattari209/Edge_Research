Here’s the exact implementation showing how your 4 Gemini keys are used.

`src/tools/llm_client.py` discovers all 4 env vars, builds a key list, and rotates on `429/RESOURCE_EXHAUSTED/QUOTA`:

```187:201:src/tools/llm_client.py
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
```

```57:73:src/tools/llm_client.py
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
```

```94:126:src/tools/llm_client.py
while attempts < max_retries:
    try:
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
            logger.error(f"[RotatingModel] Unexpected error: {e}")
            raise e
```

And this rotating model is what the main agent uses:

```105:121:src/autonomous_agent/agent_core.py
llm = get_default_llm_client()
ctx = build_context()
context_text = to_text(ctx)

# ── Step 2: System Prompt ───────────────────────────────────────────────
system_prompt = _build_system_prompt(context_text, mode)

# ── Step 3: Toolset Selection ───────────────────────────────────────────
tools = AGENT_TOOLS if mode == "agent" else CHAT_TOOLS

# ── Step 4: Initialize the SDK Agent ────────────────────────────────────
agent = Agent(
    name="TraderAgent",
    instructions=system_prompt,
    model=llm.llm_model,   # Passed from GeminiLLMClient
    tools=tools
)
```

Your 4 key env vars are:
- `GEMINI_API_KEY`
- `GEMINI_API_KEY_UNI_1`
- `GEMINI_API_KEY_raja_1`
- `GEMINI_API_KEY_ML_1`

If you want, I can also give you a tiny “rotation test” script that prints which key index is active per retry (without exposing actual key values).