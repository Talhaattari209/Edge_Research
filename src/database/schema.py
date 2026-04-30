"""
src/database/schema.py
======================
DuckDB table creation and helper utilities.
All tables are created on first import — safe to call repeatedly (IF NOT EXISTS).

Tables:
  ohlcv           — raw OHLCV bars from yfinance or MT5
  features        — derived SMC + regime features per bar
  trades          — trade journal (live + paper + backtest)
  optimization_runs — config hash → performance metrics from optuna/RL studies
  strategy_registry — lifecycle state and metadata per strategy version
  sentinel_log    — every Sentinel action (size cut, suspension, reinstate)
"""

from __future__ import annotations
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from config.settings import DB_PATH

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# DDL statements
# ─────────────────────────────────────────────────────────────────────────────
_DDL = """
-- Raw OHLCV bars (source of truth for all research)
CREATE TABLE IF NOT EXISTS ohlcv (
    symbol      VARCHAR NOT NULL,
    timeframe   VARCHAR NOT NULL,       -- "H4", "M15", etc.
    timestamp_utc TIMESTAMPTZ NOT NULL,
    open        DOUBLE NOT NULL,
    high        DOUBLE NOT NULL,
    low         DOUBLE NOT NULL,
    close       DOUBLE NOT NULL,
    volume      DOUBLE NOT NULL,        -- tick_volume for MT5, real volume for yfinance
    source      VARCHAR NOT NULL,       -- "yfinance" | "mt5" | "alpaca"
    PRIMARY KEY (symbol, timeframe, timestamp_utc, source)
);

-- Derived features written by the feature pipeline (Layer A)
CREATE TABLE IF NOT EXISTS features (
    symbol        VARCHAR NOT NULL,
    timeframe     VARCHAR NOT NULL,
    timestamp_utc TIMESTAMPTZ NOT NULL,
    -- Market structure
    bos_up        BOOLEAN,             -- Break of Structure bullish
    bos_down      BOOLEAN,             -- Break of Structure bearish
    choch_up      BOOLEAN,             -- Change of Character bullish
    choch_down    BOOLEAN,             -- Change of Character bearish
    -- Imbalances
    fvg_bull      BOOLEAN,             -- Bullish Fair Value Gap present
    fvg_bear      BOOLEAN,             -- Bearish Fair Value Gap present
    fvg_top       DOUBLE,
    fvg_bottom    DOUBLE,
    -- Order blocks
    ob_bull       BOOLEAN,
    ob_bear       BOOLEAN,
    ob_top        DOUBLE,
    ob_bottom     DOUBLE,
    ob_volume_z   DOUBLE,              -- Volume Z-score at OB formation
    -- Liquidity
    prev_day_high DOUBLE,
    prev_day_low  DOUBLE,
    session_high  DOUBLE,
    session_low   DOUBLE,
    asia_high     DOUBLE,
    asia_low      DOUBLE,
    -- Indicators
    atr           DOUBLE,              -- ATR(14)
    ema50         DOUBLE,
    hurst         DOUBLE,              -- Hurst Exponent (rolling 20)
    garch_vol     DOUBLE,              -- GARCH conditional volatility
    -- Cycle (spectrum)
    dominant_cycle_days  DOUBLE,
    cycle_strength       DOUBLE,
    regime_tag    VARCHAR,             -- "trend_dominant" | "cycle_dominant" | "mixed"
    -- Context
    session_tag   VARCHAR,             -- "asia" | "london" | "ny" | "overlap"
    in_killzone   BOOLEAN,
    PRIMARY KEY (symbol, timeframe, timestamp_utc)
);

-- Trade journal — every entry/exit from backtest, paper, and live
CREATE TABLE IF NOT EXISTS trades (
    trade_id       VARCHAR PRIMARY KEY, -- uuid
    setup_id       VARCHAR NOT NULL,    -- e.g. "structural_rebound_v1"
    symbol         VARCHAR NOT NULL,
    direction      VARCHAR NOT NULL,    -- "long" | "short"
    timeframe_htf  VARCHAR NOT NULL,    -- bias timeframe
    timeframe_ltf  VARCHAR NOT NULL,    -- trigger timeframe
    -- Signal tags
    htf_bias       VARCHAR,
    zone_type      VARCHAR,             -- "fvg" | "ob" | "session_hl"
    ltf_trigger    VARCHAR,             -- "sweep" | "displacement" | "fvg_entry"
    -- Execution
    planned_entry  DOUBLE,
    actual_entry   DOUBLE,
    stop_loss      DOUBLE,
    take_profit_1  DOUBLE,
    take_profit_2  DOUBLE,
    risk_unit_pct  DOUBLE,             -- fraction of equity risked
    position_size  DOUBLE,
    -- Outcomes
    actual_exit    DOUBLE,
    exit_reason    VARCHAR,            -- "tp1" | "tp2" | "sl" | "time" | "sentinel"
    pnl_r          DOUBLE,             -- PnL in R-multiples
    pnl_usd        DOUBLE,
    slippage_pips  DOUBLE,
    mae            DOUBLE,             -- Maximum Adverse Excursion
    mfe            DOUBLE,             -- Maximum Favorable Excursion
    holding_bars   INTEGER,
    -- Timestamps
    entry_time_utc TIMESTAMPTZ,
    exit_time_utc  TIMESTAMPTZ,
    -- Metadata
    source         VARCHAR NOT NULL,   -- "backtest" | "paper" | "live"
    config_hash    VARCHAR,            -- links to optimization_runs
    notes          VARCHAR
);

-- Optimization run registry (links optuna/RL outputs to strategy versions)
CREATE TABLE IF NOT EXISTS optimization_runs (
    run_id         VARCHAR PRIMARY KEY,
    setup_id       VARCHAR NOT NULL,
    config_hash    VARCHAR NOT NULL UNIQUE,
    parameters     JSON NOT NULL,
    -- IS metrics
    sharpe_is      DOUBLE,
    drawdown_is    DOUBLE,
    trades_is      INTEGER,
    -- OOS metrics  
    sharpe_oos     DOUBLE,
    drawdown_oos   DOUBLE,
    trades_oos     INTEGER,
    stability_ratio DOUBLE,            -- sharpe_oos / sharpe_is
    -- Live simulation metrics
    sharpe_live    DOUBLE,
    pnl_live       DOUBLE,
    trades_live    INTEGER,
    -- Validation gates
    passed_safe_to_trade BOOLEAN DEFAULT FALSE,
    -- Timestamps
    created_at     TIMESTAMPTZ DEFAULT NOW(),
    notes          VARCHAR
);

-- Strategy lifecycle registry
CREATE TABLE IF NOT EXISTS strategy_registry (
    strategy_version_id VARCHAR PRIMARY KEY,
    setup_id            VARCHAR NOT NULL,
    version             INTEGER NOT NULL,
    state               VARCHAR NOT NULL,  -- from STRATEGY_STATES
    config_hash         VARCHAR,
    birth_date          TIMESTAMPTZ,
    -- Validation evidence
    validation_sharpe   DOUBLE,
    validation_mdd      DOUBLE,
    validation_trades   INTEGER,
    -- Failure conditions
    failure_condition   VARCHAR,
    retired_at          TIMESTAMPTZ,
    notes               VARCHAR,
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

-- Sentinel action log (every risk-management intervention)
CREATE TABLE IF NOT EXISTS sentinel_log (
    log_id         VARCHAR PRIMARY KEY,
    strategy_version_id VARCHAR,
    timestamp_utc  TIMESTAMPTZ DEFAULT NOW(),
    trigger_type   VARCHAR NOT NULL,   -- "soft_cut" | "hard_cut" | "cusum" | "news" | "corr_mask"
    trigger_value  DOUBLE,             -- the metric value that triggered the action
    threshold      DOUBLE,             -- the configured threshold
    action_taken   VARCHAR NOT NULL,   -- "reduce_50pct" | "suspend" | "reject_entry" | "reinstate"
    previous_state VARCHAR,
    new_state      VARCHAR,
    notes          VARCHAR
);
"""


# ─────────────────────────────────────────────────────────────────────────────
# Public interface
# ─────────────────────────────────────────────────────────────────────────────

def get_connection() -> duckdb.DuckDBPyConnection:
    """Return a DuckDB connection to the project database."""
    conn = duckdb.connect(str(DB_PATH))
    return conn


def initialise_db() -> None:
    """Create all tables if they do not exist. Safe to call on every startup."""
    conn = get_connection()
    try:
        conn.execute(_DDL)
        conn.commit()
        logger.info(f"Database initialised at {DB_PATH}")
    finally:
        conn.close()


def config_hash(params: dict[str, Any]) -> str:
    """Deterministic SHA-256 hash of a parameter dict for deduplication."""
    serialised = json.dumps(params, sort_keys=True, default=str)
    return hashlib.sha256(serialised.encode()).hexdigest()[:16]


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    initialise_db()
    print(f"✅  DB ready: {DB_PATH}")
