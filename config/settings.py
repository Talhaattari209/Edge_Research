"""
config/settings.py
==================
Single source of truth for the Antigravity system.
All symbol maps, sentinel parameters, timeframe grids, and paths live here.
Nothing is hard-coded in business logic — always import from this file.
"""

from __future__ import annotations
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Root paths
# ─────────────────────────────────────────────────────────────────────────────
ROOT_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = ROOT_DIR / "data"
OHLCV_DIR  = DATA_DIR / "ohlcv"
FEAT_DIR   = DATA_DIR / "features"
TRADE_DIR  = DATA_DIR / "trades"
LOGS_DIR   = ROOT_DIR / "logs"
DB_PATH    = ROOT_DIR / "antigravity.db"
CKPT_PATH  = ROOT_DIR / "checkpoints.db"

# Create directories on import (safe — no-op if already exist)
for _d in (OHLCV_DIR, FEAT_DIR, TRADE_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Symbol map
# ─────────────────────────────────────────────────────────────────────────────
# mt5=None means the broker does not offer that symbol; use yfinance proxy only.
SYMBOL_MAP: dict = {
    "gold": {
        "mt5": "XAUUSDr",
        "yfinance": "GC=F",          # alt spot-proxy: "XAUUSD=X"
        "asset_class": "commodity",
        "pip_size": 0.01,
        "sl_method": "atr",          # always ATR-based, never fixed pips
    },
    "us30": {
        "mt5": "US30r",              # alt on some brokers: "US30_x10r"
        "yfinance": "^DJI",
        "asset_class": "index",
        "pip_size": 1.0,
        "sl_method": "atr",
    },
    "ger40": {
        "mt5": None,                 # not on FTMO symbol list — research only
        "yfinance": "^GDAXI",
        "asset_class": "index",
        "pip_size": 1.0,
        "sl_method": "atr",
    },
    "eurusd": {
        "mt5": "EURUSDr",
        "yfinance": "EURUSD=X",
        "asset_class": "forex",
        "pip_size": 0.0001,
        "sl_method": "atr",
    },
    "gbpusd": {
        "mt5": "GBPUSDr",
        "yfinance": "GBPUSD=X",
        "asset_class": "forex",
        "pip_size": 0.0001,
        "sl_method": "atr",
    },
    "usdjpy": {
        "mt5": "USDJPYr",
        "yfinance": "USDJPY=X",
        "asset_class": "forex",
        "pip_size": 0.01,
        "sl_method": "atr",
    },
    "btcusd": {
        "mt5": "BTCUSDr",
        "yfinance": "BTC-USD",
        "asset_class": "crypto",
        "pip_size": 1.0,
        "sl_method": "atr",          # never fixed pips on crypto
    },
    "ethusd": {
        "mt5": "ETHUSDr",
        "yfinance": "ETH-USD",
        "asset_class": "crypto",
        "pip_size": 0.01,
        "sl_method": "atr",
    },
    # Context / filter instruments (research only, no live trading)
    "vix": {
        "mt5": None,
        "yfinance": "^VIX",
        "asset_class": "context",
        "pip_size": None,
        "sl_method": None,
    },
    "dxy": {
        "mt5": None,
        "yfinance": "DX-Y.NYB",
        "asset_class": "context",
        "pip_size": None,
        "sl_method": None,
    },
}

# Symbols cleared for live execution (mt5 key must not be None)
LIVE_SYMBOLS = [k for k, v in SYMBOL_MAP.items() if v["mt5"] is not None]
# Research-only symbols (no live execution)
RESEARCH_SYMBOLS = list(SYMBOL_MAP.keys())


# ─────────────────────────────────────────────────────────────────────────────
# MTF Timeframe Grid
# ─────────────────────────────────────────────────────────────────────────────
# Rule: find alpha on HTF, refine entry on LTF.
TIMEFRAME_GRID = {
    "htf_bias":    ["D1", "H4"],     # Structure, FVG, OB, BOS/CHoCH detection
    "mtf_context": ["H1"],           # Order block validation, session context
    "ltf_trigger": ["M15", "M5"],    # Precision entry: sweep, displacement, FVG entry
}

# yfinance interval strings
YF_INTERVAL_MAP = {
    "M1": "1m", "M5": "5m", "M15": "15m", "M30": "30m",
    "H1": "1h", "H4": "4h",
    "D1": "1d", "W1": "1wk",
}

# MT5 timeframe strings (used with connector)
MT5_TF_MAP = {
    "M1": "1m", "M5": "5m", "M15": "15m", "M30": "30m",
    "H1": "1h", "H4": "4h",
    "D1": "1d", "W1": "1w",
}

# yfinance max lookback days per interval
YF_MAX_DAYS = {
    "1m": 7, "5m": 60, "15m": 60, "30m": 60,
    "1h": 730, "4h": 730,
    "1d": 36500, "1wk": 36500,
}


# ─────────────────────────────────────────────────────────────────────────────
# Session definitions (UTC)
# ─────────────────────────────────────────────────────────────────────────────
SESSIONS = {
    "asia":   {"start": "00:00", "end": "07:00"},
    "london": {"start": "07:00", "end": "16:00"},
    "ny":     {"start": "13:00", "end": "22:00"},
}

# Killzones for Setups 3 (Session Liquidity Raid)
KILLZONES = {
    "london_open": {"start": "07:30", "end": "09:30"},
    "ny_open":     {"start": "13:30", "end": "15:30"},
    # Silver Bullet windows
    "silver_bullet_london": {"start": "08:00", "end": "11:00"},
    "silver_bullet_ny":     {"start": "14:00", "end": "16:00"},
}

# News safety buffer (minutes before/after Red Folder events)
NEWS_BUFFER_MINUTES = {
    "setup_1_structural": 30,
    "setup_2_regime":     60,
    "setup_3_session":    0,  # Session setup: only trade post-news wick
}


# ─────────────────────────────────────────────────────────────────────────────
# Sentinel Configuration (from Risk_sentinel.md)
# ─────────────────────────────────────────────────────────────────────────────
SENTINEL_CONFIG: dict = {
    # Global equity hard stop
    "global_equity_mdd_hard_stop": 0.10,         # 10% total equity → full stop

    "strategy_level": {
        "soft_stop_reduction_factor": 0.50,       # cut size by 50%
        "drawdown_to_backtest_mdd_ratio": 1.5,    # 1.5× historical MDD → soft cut
        "max_flat_equity_drawdown": 0.06,         # 6% equity → soft cut
        "hard_stop_equity_drawdown": 0.10,        # 10% equity → suspend strategy
        "cusum_lookback_trades": 20,              # CUSUM: min trades for failure
        "cusum_confidence": 0.95,                 # 95th-percentile bound
        "consecutive_loss_scale_down": 3,         # 3 losses → drop to 0.25% risk
        "consecutive_win_stay": 3,                # 3 wins → stay at 0.50% risk
    },

    "order_level": {
        "default_risk_bps": 50,                  # 0.50% per trade
        "aggressive_risk_bps": 75,               # 0.75% — only if Sharpe > 2.0
        "safety_risk_bps": 25,                   # 0.25% — paper/rollout & news
        "atr_sl_multiplier": 2.0,                # SL = 2.0 × ATR (all assets)
        "slippage_threshold_pips": 2.5,          # abort if expected slippage > 2.5 pips
    },

    "portfolio_level": {
        "max_pair_correlation": 0.70,            # Portfolio Mask threshold
        "correlation_lookback_days": 30,         # rolling window for corr matrix
        "max_thematic_exposure_risk": 0.02,      # 2% max risk per "theme" cluster
        "max_concurrent_trades": 8,
        "max_concurrent_per_asset_class": {
            "forex": 3,
            "index": 2,
            "commodity": 2,
            "crypto": 2,
        },
    },

    # Asset-specific overrides
    "asset_overrides": {
        "crypto": {
            "news_risk_bps": 25,                 # halve risk during news
            "use_atr_sl": True,                  # mandatory — never fixed pips
        },
        "gold": {
            "news_risk_bps": 25,                 # 10-pip slippage risk during news
        },
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Strategy Lifecycle States
# ─────────────────────────────────────────────────────────────────────────────
STRATEGY_STATES = [
    "research",
    "validated",
    "paper_live",
    "active",
    "decaying",
    "retired",
]

# Safe-to-Trade minimum gates (all must pass before moving to paper_live)
SAFE_TO_TRADE_GATES = {
    "min_sharpe_is":         0.8,
    "min_stability_ratio":   0.5,    # Sharpe_OOS / Sharpe_IS
    "max_drawdown_pct":      0.15,
    "min_trade_count_oos":   30,
    "factor_min_t_stat":     2.0,    # Alphalens gate
    "factor_min_ic":         0.02,
    "execution_max_slippage_ratio": 0.30,  # slippage ≤ 30% of avg trade PnL
}


# ─────────────────────────────────────────────────────────────────────────────
# LangGraph Agent State Schema (shared across all 10 playbooks)
# ─────────────────────────────────────────────────────────────────────────────
AGENT_STATE_SCHEMA = {
    "regime_id":    str,    # e.g. "High-Vol-Trend", "Low-Vol-MeanRev"
    "alpha_score":  float,  # IC / Sharpe proxy of current signal
    "decay_alert":  bool,   # CUSUM / Brier / Drift test failure
    "action_type":  str,    # "Adjust_Size"|"Recalibrate_Logic"|"Abort"|"Promote_Candidate"
    # MTF context (added for our HTF→LTF rule)
    "htf_bias":     str,    # "long" | "short" | "neutral"  (from D1/H4)
    "mtf_zone":     str,    # active zone type: "fvg"|"ob"|"session_hl"|"none"
    "ltf_trigger":  bool,   # True when LTF (M5/M15) confirms entry
    "setup_id":     str,    # e.g. "structural_rebound_v1"
    "news_safe":    bool,   # True if outside news buffer window
}
