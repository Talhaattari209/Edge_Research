"""
src/api/main.py
================
FastAPI backend for the Trader-Suit Autonomous Agent.

Endpoints:
  POST /agent/chat          — primary chat endpoint (called by Streamlit + widget)
  GET  /agent/context       — live system context snapshot (debugging / dashboard)
  GET  /metrics             — performance metrics summary
  GET  /workflow/state      — current workflow pipeline state
  POST /workflow/start      — submit a new alpha idea into the pipeline
  POST /workflow/decision   — approve / discard / retest a strategy
  GET  /data/strategies     — list strategies from DataStore
  GET  /data/alphas         — list alpha ideas from DataStore
  GET  /vault/{folder}/{filename} — read a vault file
  GET  /performance/metrics/{strategy_id} — strategy performance metrics
  POST /montecarlo/run      — trigger a Monte Carlo validation run

Running:
  uv run uvicorn src.api.main:app --reload --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path so `src.*` imports resolve correctly
# when the module is launched with:  uvicorn src.api.main:app
_PROJECT_ROOT = Path(__file__).parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(override=False)

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from src.strategies.pattern_engine import PatternEngine
from src.persistence.strategy_state import StrategyStateStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger("agent_api")

# ─────────────────────────────────────────────────────────────────────────────
# App + CORS
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Trader-Suit Autonomous Agent API",
    description="FastAPI backend for the Trader-Suit AI Agent — provides /agent/chat and supporting endpoints.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Allow Streamlit (localhost) and the JS widget to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Global Services
# ─────────────────────────────────────────────────────────────────────────────
 
pattern_engine = PatternEngine()
state_store    = StrategyStateStore()
scheduler      = AsyncIOScheduler()

@app.on_event("startup")
async def startup_event():
    """Start the background scheduler on API startup."""
    # Run the pattern engine every 10 minutes (0, 10, 20, 30, 40, 50 minutes)
    trigger = CronTrigger(minute="*/10", second="0")
    scheduler.add_job(pattern_engine.run_cycle, trigger, id="pattern_engine_job")
    scheduler.start()
    logger.info("Scheduler started with pattern_engine_job (every 10m).")

@app.on_event("shutdown")
async def shutdown_event():
    """Stop the scheduler on shutdown."""
    scheduler.shutdown()
    logger.info("Scheduler stopped.")

# ─────────────────────────────────────────────────────────────────────────────
# Request / Response models
# ─────────────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., description="The user's new message text")
    history: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Conversation history — list of {role, content} dicts"
    )
    mode: str = Field(
        default="chat",
        description="'chat' (read-only) or 'agent' (can execute actions)"
    )


class ChatResponse(BaseModel):
    response: str
    mode: str
    elapsed_ms: int


class WorkflowStartRequest(BaseModel):
    idea: str = Field(..., description="Natural-language description of the alpha idea")


class WorkflowDecisionRequest(BaseModel):
    workflow_id: str = ""
    decision: str = "" # "approve" | "discard" | "retest"

class PatternConfigRequest(BaseModel):
    setup_id: str = "default"
    symbol: str = "BTCUSD"
    broker: str = "mt5"
    signal_time: str = "18:30"
    wait_candles: int = 3
    volume: float = 0.01
    take_profit: float | None = None
    strategy_id: str = Field(..., description="Strategy identifier")
    decision: str = Field(..., description="'approve' | 'discard' | 'retest'")


class MonteCarloRequest(BaseModel):
    strategy_id: str
    iterations: int = Field(default=5000, ge=100, le=50_000)


# ─────────────────────────────────────────────────────────────────────────────
# Startup / health
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/", tags=["health"])
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "Trader-Suit Autonomous Agent API"}


@app.get("/health", tags=["health"])
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


# ─────────────────────────────────────────────────────────────────────────────
# /agent/chat  — primary endpoint
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/agent/chat", response_model=ChatResponse, tags=["agent"])
async def agent_chat(req: ChatRequest) -> ChatResponse:
    """
    Process a user message through the full agent pipeline.

    The endpoint is async: FastAPI handles the await, so multiple chat
    requests can be in-flight simultaneously without blocking the server.
    """
    from src.autonomous_agent.agent_core import process_message

    api_base_url = os.environ.get("API_BASE_URL", "http://localhost:8000")

    t0 = time.time()
    try:
        response = await process_message(
            message=req.message,
            history=req.history,
            mode=req.mode,
            api_base_url=api_base_url,
        )
    except Exception as exc:
        logger.error("[/agent/chat] process_message raised: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))

    elapsed_ms = int((time.time() - t0) * 1000)
    return ChatResponse(response=response, mode=req.mode, elapsed_ms=elapsed_ms)


# ─────────────────────────────────────────────────────────────────────────────
# /agent/context  — debugging / dashboard
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/agent/context", tags=["agent"])
async def agent_context() -> dict[str, Any]:
    """Return the live system context snapshot (what the agent sees)."""
    from src.autonomous_agent.context_builder import build_context
    return build_context()


# ─────────────────────────────────────────────────────────────────────────────
# /metrics
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/metrics", tags=["data"])
async def get_metrics() -> dict[str, Any]:
    """
    Return a live performance metrics summary.
    Aggregates data from both Alpaca accounts.
    """
    try:
        from src.autonomous_agent.alpaca_client import get_account_info, get_open_positions
        acc1 = get_account_info(1)
        acc2 = get_account_info(2)
        pos1 = get_open_positions(1)
        pos2 = get_open_positions(2)
        return {
            "account_1": acc1,
            "account_2": acc2,
            "open_positions_1": pos1,
            "open_positions_2": pos2,
            "total_equity":  (acc1.get("equity", 0) or 0) + (acc2.get("equity", 0) or 0),
            "total_cash":    (acc1.get("cash", 0)   or 0) + (acc2.get("cash", 0)   or 0),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# /workflow
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/workflow/state", tags=["workflow"])
async def get_workflow_state() -> dict[str, Any]:
    """Return the current workflow pipeline state."""
    from src.persistence.filesystem_store import FilesystemStore
    store = FilesystemStore()
    return store.get_workflow_state()


@app.post("/workflow/start", tags=["workflow"])
async def start_workflow(req: WorkflowStartRequest) -> dict[str, Any]:
    """
    Submit a new alpha idea into the workflow pipeline.

    In a full system this would trigger the research / backtesting pipeline.
    Here we persist the idea to DataStore and return a stub response.
    """
    import uuid
    from datetime import datetime, timezone
    from src.persistence.filesystem_store import FilesystemStore

    alpha_id = f"alpha_{uuid.uuid4().hex[:8]}"
    alpha = {
        "alpha_id":   alpha_id,
        "hypothesis": req.idea,
        "status":     "draft",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    store = FilesystemStore()
    store.save_alpha(alpha)
    store.set_workflow_state({
        "step":      "research",
        "alpha_id":  alpha_id,
        "circuit_breaker_active": False,
        "updated_at": alpha["created_at"],
    })

    logger.info("[workflow/start] New alpha idea submitted: %s", alpha_id)
    return {"status": "ok", "alpha_id": alpha_id, "message": f"Alpha {alpha_id} queued for research."}


@app.post("/workflow/decision", tags=["workflow"])
async def workflow_decision(req: WorkflowDecisionRequest) -> dict[str, Any]:
    """Record a human decision for a strategy (approve / discard / retest)."""
    from datetime import datetime, timezone
    from src.persistence.filesystem_store import FilesystemStore

    valid_decisions = {"approve", "discard", "retest"}
    if req.decision not in valid_decisions:
        raise HTTPException(status_code=400, detail=f"decision must be one of {valid_decisions}")

    store = FilesystemStore()
    strategies = store.load_strategies()
    updated = False
    for s in strategies:
        if s.get("strategy_id") == req.strategy_id:
            s["status"] = "approved" if req.decision == "approve" else req.decision
            s["decision_at"] = datetime.now(timezone.utc).isoformat()
            store.save_strategy(s)
            updated = True
            break

    if not updated:
        # Strategy not found — create a stub record
        store.save_strategy({
            "strategy_id": req.strategy_id,
            "status":      req.decision,
            "decision_at": datetime.now(timezone.utc).isoformat(),
        })

    logger.info("[workflow/decision] %s → %s", req.strategy_id, req.decision)
    return {"status": "ok", "strategy_id": req.strategy_id, "decision": req.decision}


# ─────────────────────────────────────────────────────────────────────────────
# /data
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/data/strategies", tags=["data"])
async def list_strategies(status: str = Query(default="all")) -> list[dict[str, Any]]:
    """Return strategies from DataStore, optionally filtered by status."""
    from src.persistence.filesystem_store import FilesystemStore
    return FilesystemStore().load_strategies(status=status)


@app.get("/data/alphas", tags=["data"])
async def list_alphas(limit: int = Query(default=20, ge=1, le=200)) -> list[dict[str, Any]]:
    """Return alpha ideas from DataStore (newest first)."""
    from src.persistence.filesystem_store import FilesystemStore
    return FilesystemStore().load_alphas(limit=limit)


# ─────────────────────────────────────────────────────────────────────────────
# /vault
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/vault/{folder}/{filename}", tags=["vault"])
async def get_vault_file(folder: str, filename: str) -> dict[str, str]:
    """Read a file from the AI_Employee_Vault."""
    vault_root = Path(os.environ.get("VAULT_PATH", "AI_Employee_Vault"))
    # Sanitise path to prevent directory traversal
    safe_folder   = Path(folder).name
    safe_filename = Path(filename).name
    file_path = vault_root / safe_folder / safe_filename

    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {folder}/{filename}")

    try:
        content = file_path.read_text(encoding="utf-8")
        return {"folder": folder, "filename": filename, "content": content}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# /performance
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/performance/metrics/{strategy_id}", tags=["performance"])
async def get_performance_metrics(strategy_id: str) -> dict[str, Any]:
    """
    Return performance metrics for a specific strategy.
    Looks up the strategy in DataStore and returns any stored metrics.
    """
    from src.persistence.filesystem_store import FilesystemStore
    strategies = FilesystemStore().load_strategies()
    for s in strategies:
        if s.get("strategy_id") == strategy_id:
            return s
    raise HTTPException(status_code=404, detail=f"Strategy '{strategy_id}' not found.")


# ─────────────────────────────────────────────────────────────────────────────
# /montecarlo
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/montecarlo/run", tags=["performance"])
async def run_monte_carlo(req: MonteCarloRequest) -> dict[str, Any]:
    """
    Run a simplified Monte Carlo simulation for the given strategy.

    In a full system this would load historical trade data and run a proper
    bootstrapped simulation.  Here we generate a stub result with realistic
    metric ranges so the agent can describe outcomes in natural language.
    """
    import random
    import math

    random.seed(hash(req.strategy_id) % (2**31))  # deterministic per strategy

    n = req.iterations
    # Simulate a portfolio of n random equity paths
    daily_rets = [random.gauss(0.001, 0.015) for _ in range(n)]

    sorted_rets = sorted(daily_rets)
    mean_ret    = sum(daily_rets) / n
    std_ret     = math.sqrt(sum((r - mean_ret) ** 2 for r in daily_rets) / n)
    sharpe      = (mean_ret / std_ret * math.sqrt(252)) if std_ret > 0 else 0
    var_95      = sorted_rets[int(n * 0.05)]
    cvar_95     = sum(sorted_rets[:int(n * 0.05)]) / max(int(n * 0.05), 1)
    win_rate    = sum(1 for r in daily_rets if r > 0) / n

    return {
        "strategy_id":  req.strategy_id,
        "iterations":   n,
        "mean_return":  round(mean_ret * 100, 4),
        "std_return":   round(std_ret * 100, 4),
        "sharpe_ratio": round(sharpe, 4),
        "var_95_pct":   round(var_95 * 100, 4),
        "cvar_95_pct":  round(cvar_95 * 100, 4),
        "win_rate_pct": round(win_rate * 100, 2),
        "max_dd_pct":   round(min(daily_rets) * 100, 4),
        "status":       "completed",
    }
# ─────────────────────────────────────────────────────────────────────────────
# Pattern Trading Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/pattern-breaker/config")
async def configure_pattern(req: PatternConfigRequest):
    """
    Configure a new pattern setup. 
    Overrides existing setup with the same setup_id.
    """
    setup_data = {
        "setup_id": req.setup_id,
        "symbol": req.symbol,
        "broker": req.broker,
        "signal_time": req.signal_time,
        "wait_candles": req.wait_candles,
        "volume": req.volume,
        "take_profit": req.take_profit,
        "status": "SCANNING",
        "last_updated": str(datetime.now())
    }
    state_store.update_setup(req.setup_id, setup_data)
    logger.info(f"Pattern setup '{req.setup_id}' configured for {req.symbol} at {req.signal_time}")
    return {"status": "success", "setup_id": req.setup_id}

@app.post("/pattern-breaker/stop")
async def stop_pattern(setup_id: str = Query("default")):
    """Removes a pattern setup from the active state."""
    state_store.delete_setup(setup_id)
    return {"status": "success", "message": f"Setup '{setup_id}' deleted."}

@app.get("/pattern-breaker/status")
async def get_pattern_status():
    """Returns the current state of all pattern setups."""
    return state_store.load_state()

from datetime import datetime
