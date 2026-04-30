"""
src/autonomous_agent/tools.py
==============================
Tool catalogue for the OpenAI Agents SDK.

Functions in this module are used directly by the Agent class as tools.
The LLM discovers these tools via their names, type hints, and docstrings.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any
import httpx
from openai import AsyncOpenAI
from agents import OpenAIChatCompletionsModel, set_tracing_disabled, function_tool

logger = logging.getLogger("autonomous_agent.tools")

# Global: Used by tools that proxy requests to the FastAPI backend
DEFAULT_API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")

# ─────────────────────────────────────────────────────────────────────────────
# ALPACA READ TOOLS
# ─────────────────────────────────────────────────────────────────────────────

@function_tool
def get_positions(account: int = 1) -> str:
    """Get the current open positions for a given Alpaca account.
    
    Args:
        account: The account index (1 or 2). Defaults to 1.
    """
    from src.connectors.alpaca_connector import get_positions as alpaca_get_pos
    try:
        res = alpaca_get_pos(account=account)
        return json.dumps(res, indent=2, default=str)
    except Exception as e:
        return f"Error getting positions: {e}"

@function_tool
def get_account_info(account: int = 1) -> str:
    """Get equity, cash balance, and buying power for an Alpaca account.
    
    Args:
        account: The account index (1 or 2).
    """
    from src.connectors.alpaca_connector import get_account
    try:
        res = get_account(account=account)
        return json.dumps(res, indent=2, default=str)
    except Exception as e:
        return f"Error getting account info: {e}"

@function_tool
def get_orders(account: int = 1, status: str = "all", limit: int = 20) -> str:
    """List recent orders for an Alpaca account.
    
    Args:
        account: Account index (1 or 2).
        status: Order status (open, closed, or all).
        limit: Max number of orders to return.
    """
    from src.connectors.alpaca_connector import get_orders as alpaca_get_orders
    try:
        res = alpaca_get_orders(account=account, status=status, limit=limit)
        return json.dumps(res, indent=2, default=str)
    except Exception as e:
        return f"Error fetching orders: {e}"

@function_tool
def get_latest_quote(symbol: str) -> str:
    """Get the current bid/ask price for a US ticker symbol.
    
    Args:
        symbol: The ticker symbol (e.g. 'SPY', 'TSLA', 'BTC/USD').
    """
    from src.connectors.alpaca_connector import get_latest_quote as alpaca_quote
    try:
        res = alpaca_quote(symbol=symbol.upper())
        return json.dumps(res, indent=2, default=str)
    except Exception as e:
        return f"Error getting quote for {symbol}: {e}"

@function_tool
def cancel_alpaca_order(order_id: str, account: int = 1) -> str:
    """Cancel an open order on Alpaca. (AGENT MODE ONLY)
    
    Args:
        order_id: The unique ID of the order to cancel.
        account: Account index (1 or 2).
    """
    from src.connectors.alpaca_connector import cancel_order
    try:
        res = cancel_order(order_id=order_id, account=account)
        return json.dumps(res, indent=2)
    except Exception as e:
        return f"Cancel Error: {e}"

@function_tool
def close_alpaca_position(symbol: str, qty: float | None = None, account: int = 1) -> str:
    """Close an open position on Alpaca. (AGENT MODE ONLY)
    
    Args:
        symbol: Symbol to close (e.g. 'AAPL', 'BTC/USD').
        qty: Optional quantity to close (None for full position).
        account: Account index (1 or 2).
    """
    from src.connectors.alpaca_connector import close_position
    try:
        # Try both slash and non-slash for crypto
        try:
            res = close_position(symbol=symbol.upper(), qty=qty, account=account)
        except Exception:
            alt_symbol = symbol.upper().replace("/", "")
            res = close_position(symbol=alt_symbol, qty=qty, account=account)
        return json.dumps(res, indent=2)
    except Exception as e:
        return f"Close Error: {e}"

# ─────────────────────────────────────────────────────────────────────────────
# MT5 READ TOOLS
# ─────────────────────────────────────────────────────────────────────────────

@function_tool
def mt5_get_account() -> str:
    """Get MetaTrader 5 account summary (balance, equity, profit)."""
    from src.connectors.mt5_connector import get_account
    try:
        return json.dumps(get_account(), indent=2, default=str)
    except Exception as e:
        return f"MT5 Error: {e}"

@function_tool
def mt5_get_positions(symbol: str | None = None) -> str:
    """Get current MT5 open positions.
    
    Args:
        symbol: Optional symbol filter (e.g. 'US30', 'BTCUSD').
    """
    from src.connectors.mt5_connector import get_positions
    try:
        return json.dumps(get_positions(symbol=symbol), indent=2, default=str)
    except Exception as e:
        return f"MT5 Error: {e}"

@function_tool
def mt5_place_order(symbol: str, order_type: str, volume: float, price: float | None = None, sl: float | None = None, tp: float | None = None) -> str:
    """Place a market or pending order on MT5. (AGENT MODE ONLY)
    
    Args:
        symbol: Financial instrument (e.g. 'BTCUSD', 'XAUUSD').
        order_type: 'buy', 'sell', 'buy_limit', 'sell_limit', 'buy_stop', 'sell_stop'.
        volume: Trade volume (lots).
        price: Required for pending orders (limit/stop).
        sl: Stop loss price.
        tp: Take profit price.
    """
    from src.connectors.mt5_connector import place_order
    try:
        res = place_order(symbol=symbol.upper(), order_type=order_type.lower(), volume=volume, price=price, sl=sl, tp=tp)
        return json.dumps(res, indent=2)
    except Exception as e:
        return f"MT5 Order Error: {e}"

@function_tool
def mt5_modify_sl_tp(ticket: int, sl: float | None = None, tp: float | None = None) -> str:
    """Modify SL/TP for an open MT5 position. (AGENT MODE ONLY)
    
    Args:
        ticket: The position ticket number.
        sl: New Stop Loss price.
        tp: New Take Profit price.
    """
    from src.connectors.mt5_connector import modify_sl_tp
    try:
        res = modify_sl_tp(ticket=ticket, sl=sl, tp=tp)
        return json.dumps(res, indent=2)
    except Exception as e:
        return f"MT5 Modify Error: {e}"

@function_tool
def mt5_close_position(ticket: int, volume: float | None = None) -> str:
    """Close an open MT5 position by ticket. (AGENT MODE ONLY)
    
    Args:
        ticket: The position ticket number.
        volume: Optional partial volume to close.
    """
    from src.connectors.mt5_connector import close_position
    try:
        res = close_position(ticket=ticket, volume=volume)
        return json.dumps(res, indent=2)
    except Exception as e:
        return f"MT5 Close Error: {e}"

@function_tool
def mt5_cancel_order(ticket: int) -> str:
    """Cancel a pending MT5 order. (AGENT MODE ONLY)
    
    Args:
        ticket: The order ticket number.
    """
    from src.connectors.mt5_connector import cancel_order
    try:
        res = cancel_order(ticket=ticket)
        return json.dumps(res, indent=2)
    except Exception as e:
        return f"MT5 Cancel Error: {e}"

# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM & ANALYTICS TOOLS
# ─────────────────────────────────────────────────────────────────────────────

@function_tool
def get_metrics() -> str:
    """Get live performance metrics and Sharpe ratios from the analytics engine."""
    try:
        r = httpx.get(f"{DEFAULT_API_BASE_URL}/metrics", timeout=15.0)
        return json.dumps(r.json(), indent=2)
    except Exception as e:
        return f"Metrics Error: {e}"

@function_tool
def get_strategies(status: str = "all") -> str:
    """Get a list of strategies defined in the system.
    
    Args:
        status: Filter by status (draft, production, graveyard, or all).
    """
    try:
        r = httpx.get(f"{DEFAULT_API_BASE_URL}/data/strategies", params={"status": status}, timeout=15.0)
        return json.dumps(r.json()[:15], indent=2)
    except Exception as e:
        return f"Strategies Error: {e}"

@function_tool
def get_price_levels(symbol: str = "US30") -> str:
    """Detect liquidity zones and session High/Low levels for a symbol.
    
    Args:
        symbol: The symbol to analyze.
    """
    from src.tools.price_level_detector import detect_all_price_levels
    import pandas as pd
    try:
        csv_path = os.environ.get(f"{symbol}_CSV_PATH") or os.environ.get("US30_CSV_PATH")
        if not csv_path or not Path(csv_path).exists():
            return f"Data source for {symbol} is missing or not configured."
        df = pd.read_csv(csv_path, parse_dates=True, index_col=0).iloc[-5000:]
        return json.dumps(detect_all_price_levels(df), indent=2, default=str)
    except Exception as e:
        return f"Price Level Error: {e}"

# ─────────────────────────────────────────────────────────────────────────────
# ACTION TOOLS (AGENT MODE ONLY)
# ─────────────────────────────────────────────────────────────────────────────

@function_tool
def place_paper_order(symbol: str, qty: float, side: str, order_type: str = "market", limit_price: float | None = None) -> str:
    """Place a paper trade order on Alpaca. 
    Requires user confirmation before execution in the UI.
    
    Args:
        symbol: Ticker symbol.
        qty: Quantity to trade.
        side: 'buy' or 'sell'.
        order_type: 'market' or 'limit'.
        limit_price: Price for limit orders.
    """
    from src.connectors.alpaca_connector import place_order
    try:
        res = place_order(
            symbol=symbol.upper(), side=side.lower(), qty=qty,
            order_type=order_type.lower(), limit_price=limit_price
        )
        return json.dumps(res, indent=2, default=str)
    except Exception as e:
        return f"Order Error: {e}"

@function_tool
def run_monte_carlo(strategy_id: str, iterations: int = 5000) -> str:
    """Run a Monte Carlo validation for a strategy.
    
    Args:
        strategy_id: ID of the strategy to validate.
        iterations: Number of paths to simulate.
    """
    try:
        r = httpx.post(f"{DEFAULT_API_BASE_URL}/montecarlo/run", json={"strategy_id": strategy_id, "iter": iterations}, timeout=120.0)
        result = r.json()
        # Filter out large raw distributions for compact response
        return json.dumps({k: v for k, v in result.items() if k not in ("ending_values", "max_dd_dist")}, indent=2)
    except Exception as e:
        return f"MC Error: {e}"

@function_tool
def start_workflow(idea: str) -> str:
    """Submit a new alpha idea to the research pipeline.
    
    Args:
        idea: Plain text describing the strategy idea.
    """
    try:
        r = httpx.post(f"{DEFAULT_API_BASE_URL}/workflow/start", json={"idea": idea}, timeout=60.0)
        return json.dumps(r.json(), indent=2)
    except Exception as e:
        return f"Workflow Error: {e}"

@function_tool
def configure_pattern_setup(
    setup_id: str,
    symbol: str,
    broker: str,
    signal_time: str,
    wait_candles: int = 3,
    volume: float = 0.01,
    take_profit: float | None = None
) -> str:
    """Configure a dynamic pattern trading setup. (AGENT MODE ONLY)
    
    Args:
        setup_id: Unique name for this setup (e.g. 'morning_breakout').
        symbol: The ticker/symbol (e.g. 'BTC/USD' or 'GOLD').
        broker: 'mt5' or 'alpaca'.
        signal_time: Local time to look for a signal candle (HH:MM).
        wait_candles: Number of candles to wait after signal before marking range.
        volume: Trade volume (lots for MT5, qty for Alpaca).
        take_profit: Optional fixed TP price.
    """
    try:
        payload = {
            "setup_id": setup_id,
            "symbol": symbol,
            "broker": broker,
            "signal_time": signal_time,
            "wait_candles": wait_candles,
            "volume": volume,
            "take_profit": take_profit
        }
        r = httpx.post(f"{DEFAULT_API_BASE_URL}/pattern-breaker/config", json=payload, timeout=60.0)
        return json.dumps(r.json(), indent=2)
    except Exception as e:
        return f"Config Error: {e}"

@function_tool
def get_pattern_status() -> str:
    """Get the current status of all active pattern trading setups.
    
    Returns a JSON mapping of setup IDs to their current state (SCANNING, RANGE_ACTIVE, etc.).
    """
    try:
        r = httpx.get(f"{DEFAULT_API_BASE_URL}/pattern-breaker/status", timeout=60.0)
        return json.dumps(r.json(), indent=2)
    except Exception as e:
        return f"Status Error: {e}"

@function_tool
def delete_pattern_setup(setup_id: str) -> str:
    """Delete an active pattern trading setup. (AGENT MODE ONLY)"""
    try:
        r = httpx.post(f"{DEFAULT_API_BASE_URL}/pattern-breaker/stop", params={"setup_id": setup_id}, timeout=60.0)
        return json.dumps(r.json(), indent=2)
    except Exception as e:
        return f"Delete Error: {e}"

# ─────────────────────────────────────────────────────────────────────────────
# TOOL CATALOGUES FOR THE SDK
# ─────────────────────────────────────────────────────────────────────────────

# List of tools for Chat Mode (READ-ONLY)
CHAT_TOOLS = [
    get_positions,
    get_account_info,
    get_orders,
    get_latest_quote,
    mt5_get_account,
    mt5_get_positions,
    get_metrics,
    get_strategies,
    get_price_levels,
    get_pattern_status,
]

# List of tools for Agent Mode (FULL PERMISSIONS)
AGENT_TOOLS = CHAT_TOOLS + [
    place_paper_order,
    cancel_alpaca_order,
    close_alpaca_position,
    mt5_place_order,
    mt5_modify_sl_tp,
    mt5_close_position,
    mt5_cancel_order,
    run_monte_carlo,
    start_workflow,
    configure_pattern_setup,
    delete_pattern_setup,
]

# Legacy placeholders to prevent immediate breakage if imported elsewhere
def parse_tool_call(text: str) -> None: return None
def execute_tool(*args, **kwargs) -> str: return "REFACTORED: Use the Agents SDK Agent class instead."
