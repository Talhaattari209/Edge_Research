"""
src/connectors/trade_logger.py
================================
Persists trade intents → fills → closed trades to DuckDB `trades` table.
Also feeds MAE/MFE tracking and slippage attribution (Layer E).

Called by the execution engine on every state transition:
  INTENT → FILLED → CLOSED (full or partial)
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

import pandas as pd

from src.database.schema import get_connection, now_utc

logger = logging.getLogger(__name__)


def log_trade_open(
    trade_id:      str,
    setup_id:      str,
    symbol:        str,
    direction:     str,
    htf_timeframe: str,
    ltf_timeframe: str,
    htf_bias:      str,
    zone_type:     str,
    ltf_trigger:   str,
    planned_entry: float,
    actual_entry:  float,
    sl:            float,
    tp1:           float,
    tp2:           float,
    risk_bps:      float,
    volume:        float,
    entry_time:    datetime,
    source:        str = "paper",
    config_hash:   str = "",
) -> None:
    """Write an opened trade to the trades table."""
    slippage = abs(actual_entry - planned_entry) / 0.0001  # rough pips
    conn = get_connection()
    try:
        conn.execute("""
            INSERT OR REPLACE INTO trades (
                trade_id, setup_id, symbol, direction,
                timeframe_htf, timeframe_ltf, htf_bias, zone_type, ltf_trigger,
                planned_entry, actual_entry, stop_loss, take_profit_1, take_profit_2,
                risk_unit_pct, position_size, entry_time_utc, slippage_pips,
                source, config_hash
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, [
            trade_id, setup_id, symbol, direction,
            htf_timeframe, ltf_timeframe, htf_bias, zone_type, ltf_trigger,
            planned_entry, actual_entry, sl, tp1, tp2,
            risk_bps / 10000, volume,
            entry_time or now_utc(),
            round(slippage, 2),
            source, config_hash,
        ])
        conn.commit()
        logger.info(f"[TradeLog] OPEN {trade_id} {symbol} {direction} @ {actual_entry:.5f}")
    except Exception as e:
        logger.error(f"[TradeLog] Open log failed: {e}")
    finally:
        conn.close()


def log_trade_close(
    trade_id:     str,
    actual_exit:  float,
    exit_reason:  str,      # "tp1" | "tp2" | "sl" | "trail" | "time" | "sentinel"
    pnl_usd:      float,
    pnl_r:        float,    # PnL in R-multiples
    mae:          float,    # Maximum Adverse Excursion (negative)
    mfe:          float,    # Maximum Favorable Excursion (positive)
    holding_bars: int,
    exit_time:    datetime | None = None,
) -> None:
    """Update a closed trade with exit data."""
    conn = get_connection()
    try:
        conn.execute("""
            UPDATE trades SET
                actual_exit   = ?,
                exit_reason   = ?,
                pnl_usd       = ?,
                pnl_r         = ?,
                mae           = ?,
                mfe           = ?,
                holding_bars  = ?,
                exit_time_utc = ?
            WHERE trade_id = ?
        """, [
            actual_exit, exit_reason, pnl_usd, pnl_r,
            mae, mfe, holding_bars, exit_time or now_utc(),
            trade_id,
        ])
        conn.commit()
        logger.info(f"[TradeLog] CLOSE {trade_id} @ {actual_exit:.5f} | "
                    f"R={pnl_r:+.2f} | reason={exit_reason}")
    except Exception as e:
        logger.error(f"[TradeLog] Close log failed: {e}")
    finally:
        conn.close()


def fetch_recent_trades(
    setup_id: str | None = None,
    source:   str = "paper",
    n:        int = 100,
) -> pd.DataFrame:
    """Fetch the most recent N closed trades for a setup (or all setups)."""
    conn = get_connection()
    try:
        where = f"WHERE source = '{source}' AND exit_time_utc IS NOT NULL"
        if setup_id:
            where += f" AND setup_id = '{setup_id}'"
        rows = conn.execute(f"""
            SELECT * FROM trades {where}
            ORDER BY entry_time_utc DESC
            LIMIT {n}
        """).fetchdf()
        return rows
    except Exception as e:
        logger.error(f"[TradeLog] Fetch failed: {e}")
        return pd.DataFrame()
    finally:
        conn.close()


def compute_equity_curve(source: str = "paper") -> pd.Series:
    """
    Reconstruct equity curve from closed trade PnL.
    Returns a Series indexed by exit time.
    """
    trades = fetch_recent_trades(source=source, n=10000)
    if trades.empty or "pnl_usd" not in trades.columns:
        return pd.Series(dtype=float)
    trades = trades.dropna(subset=["pnl_usd", "exit_time_utc"]).sort_values("exit_time_utc")
    equity = trades["pnl_usd"].cumsum() + 10000.0   # assume 10k starting equity
    equity.index = pd.to_datetime(trades["exit_time_utc"])
    return equity
