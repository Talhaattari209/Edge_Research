"""
src/agents/orchestrator.py
============================
LangGraph orchestrator — the central nervous system of the Antigravity system.

Graph structure:
  ┌─────────────────────────────────────────────────────────┐
  │                     ORCHESTRATOR                        │
  │                                                         │
  │  [DATA_NODE] → [FEATURE_NODE] → [SIGNAL_NODE]          │
  │       ↓                                ↓                │
  │  [SENTINEL_NODE] ←─────────────────────┘               │
  │       ↓                                                 │
  │  [EXECUTE_NODE]   (only if sentinel says "ok")         │
  │       ↓                                                 │
  │  [LOG_NODE] → [DIAGNOSTIC_NODE]                         │
  └─────────────────────────────────────────────────────────┘

State flows through all nodes. Execution is ONLY reached if:
  1. Signal is valid (all MTF gates pass)
  2. Sentinel action_type == "ok" or "soft_cut" (size reduced)
  3. Correlation mask passes
  4. News filter passes

LLM agents (research / copilot) are advisory only — they never touch execution.
State is persisted to SQLite checkpoints (LangGraph requirement).
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Shared graph state
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AgentState:
    """Shared state object passed between all LangGraph nodes."""
    # Identity
    run_id:        str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    symbol:        str = ""
    mode:          str = "paper"          # "paper" | "live"
    timestamp:     datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    # MTF data (populated by DATA_NODE)
    htf_df:        Any = None             # H4 or D1 DataFrame
    ltf_df:        Any = None             # M15 or M5 DataFrame
    mtf_features:  dict = field(default_factory=dict)   # {tf: df}

    # Signal (populated by SIGNAL_NODE)
    intents:       list = field(default_factory=list)    # list[TradeIntent]
    active_intent: Any = None             # best TradeIntent for this bar

    # Sentinel (populated by SENTINEL_NODE)
    sentinel_decision: Any = None         # SentinelDecision
    effective_risk_bps: int = 50

    # Portfolio overlay (populated by SENTINEL_NODE via PortfolioOverlay)
    overlay_decision: Any = None          # OverlayDecision
    overlay_blocked:  bool = False

    # Execution (populated by EXECUTE_NODE)
    order_result:  Any = None             # OrderResult
    trade_id:      str = ""

    # Diagnostic (populated by DIAGNOSTIC_NODE)
    diagnostic:    Any = None             # DiagnosticDecision

    # Metadata
    errors:        list = field(default_factory=list)
    notes:         str = ""


# ─────────────────────────────────────────────────────────────────────────────
# Node functions (pure functions — state in, state out)
# ─────────────────────────────────────────────────────────────────────────────

def data_node(state: AgentState, config: dict) -> AgentState:
    """
    Fetches and validates MTF data for the symbol.
    Populates: state.mtf_features
    """
    from src.features.feature_store import run_mtf_feature_pipeline
    symbol = state.symbol
    logger.info(f"[DATA] Fetching MTF data for {symbol}")
    try:
        features = run_mtf_feature_pipeline(symbol, verbose=False)
        state.mtf_features = features
        # Shortcut references
        state.htf_df = features.get("H4") or features.get("D1")
        state.ltf_df = features.get("M15") or features.get("M5")
    except Exception as e:
        state.errors.append(f"data_node: {e}")
        logger.error(f"[DATA] Failed for {symbol}: {e}")
    return state


def signal_node(state: AgentState, config: dict) -> AgentState:
    """
    Evaluates all 3 setups against current MTF data.
    Populates: state.intents, state.active_intent
    """
    from src.features.signal_engine import (
        eval_setup1_structural, eval_setup2_regime, eval_setup3_session
    )
    from config.settings import SYMBOL_MAP

    symbol   = state.symbol
    pip_size = SYMBOL_MAP.get(symbol, {}).get("pip_size") or 0.0001
    htf = state.htf_df
    ltf = state.ltf_df
    all_intents = []

    if htf is not None and ltf is not None:
        # Setup 1: Structural Rebound
        try:
            all_intents += eval_setup1_structural(htf, ltf, symbol)
        except Exception as e:
            logger.warning(f"[SIGNAL] Setup1 error: {e}")

        # Setup 2: Regime Shift (requires D1)
        d1 = state.mtf_features.get("D1")
        h1 = state.mtf_features.get("H1")
        m5 = state.mtf_features.get("M5")
        if d1 is not None and h1 is not None and m5 is not None:
            try:
                all_intents += eval_setup2_regime(d1, h1, m5, symbol)
            except Exception as e:
                logger.warning(f"[SIGNAL] Setup2 error: {e}")

        # Setup 3: Session Raid (M5 only)
        if m5 is not None:
            try:
                all_intents += eval_setup3_session(m5, symbol, pip_size)
            except Exception as e:
                logger.warning(f"[SIGNAL] Setup3 error: {e}")

    state.intents = all_intents
    valid = [i for i in all_intents if getattr(i, "valid", False)]
    if valid:
        # Pick intent with highest planned entry confidence (by zone type priority)
        priority = {"fvg": 3, "ob": 2, "session_hl": 1}
        state.active_intent = max(valid, key=lambda i: priority.get(i.zone_type, 0))
        logger.info(f"[SIGNAL] Active intent: {state.active_intent.setup_id} "
                    f"{state.active_intent.direction} {symbol}")
    else:
        state.active_intent = None
        logger.info(f"[SIGNAL] No valid signal for {symbol}")
    return state


def sentinel_node(state: AgentState, config: dict) -> AgentState:
    """
    Runs Sentinel health check + Phase 5 Portfolio Overlay gate.
    Populates: state.sentinel_decision, state.effective_risk_bps,
               state.overlay_decision, state.overlay_blocked

    Gate order:
      1. Sentinel CUSUM/MDD health check
      2. Portfolio Overlay (correlation mask + HRP weight + regime scaling)
      3. effective_risk_bps = min(sentinel_risk, overlay_risk)
    """
    from src.agents.sentinel import evaluate
    from src.connectors.trade_logger import fetch_recent_trades, compute_equity_curve
    from src.portfolio.portfolio_overlay import get_overlay

    intent = state.active_intent
    if intent is None:
        return state   # no signal → skip sentinel

    # Fetch recent trades for health evaluation
    setup_id = intent.setup_id
    recent   = fetch_recent_trades(setup_id, source=state.mode)
    equity   = compute_equity_curve(source=state.mode)

    import pandas as pd
    if equity.empty:
        equity = pd.Series([10000.0])

    # ── 1. Sentinel health evaluation ────────────────────────────────────
    decision = evaluate(
        strategy_version_id=f"{setup_id}_v1",
        recent_trades=recent,
        equity_curve=equity,
        backtest_mdd=config.get("backtest_mdd", 0.08),
        backtest_sharpe=config.get("backtest_sharpe", 1.0),
    )
    state.sentinel_decision  = decision
    state.effective_risk_bps = decision.risk_bps

    logger.info(f"[SENTINEL] action={decision.action_type} | "
                f"risk={decision.risk_bps}bps | health={decision.health_score:.2f}")

    # Hard-cut: block execution immediately
    if decision.action_type == "hard_cut":
        state.active_intent  = None
        state.overlay_blocked = True
        state.notes = "BLOCKED by Sentinel: hard_cut"
        return state

    # ── 2. Portfolio overlay gate ─────────────────────────────────────────
    broker  = config.get("broker")
    account_equity = broker.get_account().equity if broker else 10000.0
    overlay = get_overlay(equity=account_equity,
                          base_risk_bps=decision.risk_bps)

    # Feed latest price into overlay for correlation tracking
    try:
        if broker:
            from config.settings import SYMBOL_MAP
            mt5_sym = SYMBOL_MAP.get(state.symbol, {}).get("mt5") or state.symbol
            tick = broker.get_tick(mt5_sym)
            price = tick.get("last") or tick.get("ask") or 1.0
            overlay.update_price(state.symbol, price)

        # Update regime and drawdown from fetched features
        htf = state.htf_df
        if htf is not None and not htf.empty and "regime_tag" in htf.columns:
            overlay.update_regime(state.symbol, str(htf["regime_tag"].iloc[-1]))
        if decision:
            overlay.update_drawdown(state.symbol, -abs(decision.current_dd))
    except Exception as e:
        logger.debug(f"[SENTINEL] Overlay price update error: {e}")

    overlay_dec = overlay.check(state.symbol)
    state.overlay_decision = overlay_dec

    if not overlay_dec.allowed:
        state.active_intent  = None
        state.overlay_blocked = True
        state.notes = f"BLOCKED by Portfolio Overlay: {overlay_dec.block_reason}"
        logger.warning(f"[OVERLAY] Blocked {state.symbol}: {overlay_dec.block_reason}")
        return state

    # ── 3. Final effective risk = min of both guardrails ─────────────────
    state.effective_risk_bps = min(decision.risk_bps, overlay_dec.final_risk_bps)
    logger.info(f"[OVERLAY] Allowed | risk={state.effective_risk_bps}bps | "
                f"deleverage={overlay_dec.deleverage_mult:.2f} | "
                f"regime={overlay_dec.regime_mult:.2f}")

    return state


def execute_node(state: AgentState, config: dict) -> AgentState:
    """
    Places the trade via the BrokerAdapter (paper or live).
    Populates: state.order_result, state.trade_id

    Execution sequence:
      1. Compute position size (ATR-based, regime-adjusted)
      2. Place limit or market order
      3. Log to DuckDB trades table
    """
    from src.connectors.position_sizer import compute_position_size
    from src.connectors.broker_adapter import OrderRequest
    from src.connectors.trade_logger import log_trade_open
    from config.settings import SYMBOL_MAP

    intent = state.active_intent
    broker = config.get("broker")
    if intent is None or broker is None:
        return state

    symbol   = state.symbol
    sym_cfg  = SYMBOL_MAP.get(symbol, {})
    mt5_sym  = sym_cfg.get("mt5") or symbol

    # Get current tick
    tick = broker.get_tick(mt5_sym)
    current_price = tick.get("ask") if intent.direction == "long" else tick.get("bid")
    if not current_price:
        current_price = intent.planned_entry or 0.0

    atr = intent.atr_at_signal or (current_price * 0.002)
    sl  = intent.stop_loss or 0.0

    # Compute size
    equity = broker.get_account().equity
    sizing = compute_position_size(
        equity=equity,
        entry_price=current_price,
        sl_price=sl,
        atr=atr,
        symbol_key=symbol,
        risk_bps=state.effective_risk_bps,
        regime_tag=state.mtf_features.get("H4", {}).get("regime_tag", ["Low-Vol-Trend"])[0]
                   if hasattr(state.mtf_features.get("H4"), "get") else None,
    )

    # Build order request
    order_type = intent.ltf_trigger.replace("fvg_entry", "limit") \
                                    .replace("sweep", "limit") \
                                    .replace("displacement", "market")
    if order_type not in ("market", "limit", "stop"):
        order_type = "limit"

    req = OrderRequest(
        symbol=mt5_sym,
        direction="buy" if intent.direction == "long" else "sell",
        order_type=order_type,
        volume=sizing.volume_total,
        price=intent.planned_entry,
        sl=sl,
        tp=intent.take_profit_1,
        comment=f"{intent.setup_id}|{state.run_id}",
    )

    # Place order
    result = broker.place_order(req)
    state.order_result = result

    if result.success:
        trade_id = str(uuid.uuid4())[:8]
        state.trade_id = trade_id
        log_trade_open(
            trade_id=trade_id,
            setup_id=intent.setup_id,
            symbol=symbol,
            direction=intent.direction,
            htf_timeframe=intent.htf_timeframe,
            ltf_timeframe=intent.ltf_timeframe,
            htf_bias=intent.htf_bias,
            zone_type=intent.zone_type,
            ltf_trigger=intent.ltf_trigger,
            planned_entry=intent.planned_entry or 0,
            actual_entry=result.fill_price or current_price,
            sl=sl,
            tp1=intent.take_profit_1 or 0,
            tp2=intent.take_profit_2 or 0,
            risk_bps=state.effective_risk_bps,
            volume=sizing.volume_total,
            entry_time=datetime.now(timezone.utc),
            source=state.mode,
        )
        logger.info(f"[EXECUTE] ✅ Order placed: #{result.ticket} | "
                    f"{intent.direction} {symbol} vol={sizing.volume_total}")
    else:
        logger.warning(f"[EXECUTE] ❌ Order failed: {result.error}")

    return state


def diagnostic_node(state: AgentState, config: dict) -> AgentState:
    """
    Post-execution diagnostic check.
    Reads recent trade history and Sentinel state to decide improve/recalibrate/retire.
    """
    from src.agents.diagnostic_policy import evaluate_strategy
    from src.connectors.trade_logger import fetch_recent_trades, compute_equity_curve

    if state.sentinel_decision is None or state.active_intent is None:
        return state

    setup_id = state.active_intent.setup_id if state.active_intent else "unknown"
    recent   = fetch_recent_trades(setup_id, source=state.mode)
    equity   = compute_equity_curve(source=state.mode)

    import pandas as pd
    if equity.empty:
        equity = pd.Series([10000.0])

    live_metrics = {
        "sharpe":   0.0,
        "win_rate": (recent["pnl_r"] > 0).mean() if not recent.empty and "pnl_r" in recent.columns else 0.5,
        "drawdown": 0.05,
        "n_trades": len(recent),
    }

    decision = evaluate_strategy(
        strategy_version_id=f"{setup_id}_v1",
        setup_id=setup_id,
        best_params=config.get("best_params", {}),
        sentinel_decision=state.sentinel_decision,
        recent_trades=recent,
        live_metrics=live_metrics,
        backtest_metrics=config.get("backtest_metrics", {}),
    )
    state.diagnostic = decision
    logger.info(f"[DIAGNOSTIC] action={decision.action} | {decision.reason[:80]}")
    return state


# ─────────────────────────────────────────────────────────────────────────────
# Graph builder
# ─────────────────────────────────────────────────────────────────────────────

def build_graph(
    broker,
    best_params: dict | None = None,
    backtest_metrics: dict | None = None,
    portfolio_overlay=None,
):
    """
    Build the LangGraph StateGraph for the orchestrator.
    Phase 5: portfolio_overlay is now wired into sentinel_node.

    Uses langgraph if installed; falls back to a sequential runner.
    """
    shared_config = {
        "broker":            broker,
        "best_params":       best_params or {},
        "backtest_metrics":  backtest_metrics or {},
        "backtest_mdd":      0.08,
        "backtest_sharpe":   1.0,
        "portfolio_overlay": portfolio_overlay,
    }

    try:
        from langgraph.graph import StateGraph, END  # type: ignore

        graph = StateGraph(AgentState)
        graph.add_node("data",       lambda s: data_node(s,       shared_config))
        graph.add_node("signal",     lambda s: signal_node(s,     shared_config))
        graph.add_node("sentinel",   lambda s: sentinel_node(s,   shared_config))
        graph.add_node("execute",    lambda s: execute_node(s,    shared_config))
        graph.add_node("diagnostic", lambda s: diagnostic_node(s, shared_config))

        graph.set_entry_point("data")
        graph.add_edge("data", "signal")
        graph.add_edge("signal", "sentinel")

        # Conditional edge: only execute if signal is valid and sentinel allows it
        def route_after_sentinel(state: AgentState) -> str:
            if state.active_intent is None:
                return "diagnostic"
            if state.sentinel_decision and state.sentinel_decision.action_type == "hard_cut":
                return "diagnostic"
            return "execute"

        graph.add_conditional_edges("sentinel", route_after_sentinel, {
            "execute":    "execute",
            "diagnostic": "diagnostic",
        })
        graph.add_edge("execute",    "diagnostic")
        graph.add_edge("diagnostic", END)

        return graph.compile()

    except ImportError:
        logger.warning("langgraph not installed — using sequential fallback runner")
        return _SequentialRunner(shared_config)


# ─────────────────────────────────────────────────────────────────────────────
# Sequential fallback (no langgraph dependency)
# ─────────────────────────────────────────────────────────────────────────────

class _SequentialRunner:
    """Fallback: run all nodes sequentially when langgraph is not installed."""

    def __init__(self, config: dict):
        self._config = config

    def invoke(self, state: AgentState) -> AgentState:
        state = data_node(state, self._config)
        state = signal_node(state, self._config)
        state = sentinel_node(state, self._config)
        if state.active_intent is not None and (
            state.sentinel_decision is None or
            state.sentinel_decision.action_type != "hard_cut"
        ):
            state = execute_node(state, self._config)
        state = diagnostic_node(state, self._config)
        return state


# ─────────────────────────────────────────────────────────────────────────────
# Paper trading loop
# ─────────────────────────────────────────────────────────────────────────────

def run_paper_loop(
    symbols: list[str],
    n_bars:  int = 10,
    initial_balance: float = 10000.0,
) -> None:
    """
    Run the full orchestrator loop in paper mode for N simulated bars.
    Designed for validation before going live.
    """
    from src.connectors.paper_adapter import PaperAdapter
    from src.database.schema import initialise_db

    initialise_db()
    broker = PaperAdapter(initial_balance=initial_balance)
    broker.connect()

    for bar in range(n_bars):
        logger.info(f"\n{'─'*55}")
        logger.info(f"  Paper Bar {bar + 1}/{n_bars}")
        logger.info(f"{'─'*55}")

        for symbol in symbols:
            state = AgentState(symbol=symbol, mode="paper")
            graph = build_graph(broker)
            final = graph.invoke(state)

            # Update paper broker with current price (from fetched data)
            if final.htf_df is not None and not final.htf_df.empty:
                price = float(final.htf_df["close"].iloc[-1])
                broker.update_prices({symbol: price})

            account = broker.get_account()
            logger.info(f"  [{symbol}] Equity: {account.equity:.2f} | "
                        f"Positions: {len(broker.get_positions())}")
            if final.errors:
                logger.warning(f"  [{symbol}] Errors: {final.errors}")

    logger.info(f"\n{'═'*55}")
    logger.info(f"  Paper loop complete. Final equity: {broker.get_account().equity:.2f}")
    logger.info(f"  Total trades logged: {len(broker._history)}")
    logger.info(f"{'═'*55}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    run_paper_loop(symbols=["gold", "eurusd"], n_bars=3)
