"""
src/features/data_ingestion.py
==============================
Unified data layer — fetches OHLCV from yfinance or MT5, validates,
persists to Parquet under /data/ohlcv/, and upserts into DuckDB.

MTF Rule:
  HTF (D1, H4) → bias + zone detection
  LTF (M15, M5) → precision trigger
Both timeframes are fetched and stored in the same schema.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

from config.settings import (
    SYMBOL_MAP,
    YF_INTERVAL_MAP,
    YF_MAX_DAYS,
    OHLCV_DIR,
)
from src.database.schema import get_connection, now_utc

logger = logging.getLogger(__name__)

# Required columns after normalisation
_REQUIRED_COLS = ["timestamp_utc", "open", "high", "low", "close", "volume"]


# ─────────────────────────────────────────────────────────────────────────────
# yfinance adapter
# ─────────────────────────────────────────────────────────────────────────────

def fetch_yfinance(
    symbol_key: str,
    timeframe: str,                     # e.g. "H4", "M15"
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
) -> pd.DataFrame:
    """
    Fetch OHLCV from yfinance and return a normalised DataFrame.

    symbol_key  — key from SYMBOL_MAP (e.g. "gold", "eurusd")
    timeframe   — internal TF string ("D1", "H4", "H1", "M15", "M5")

    Columns returned: timestamp_utc, open, high, low, close, volume
    """
    cfg = SYMBOL_MAP.get(symbol_key)
    if cfg is None:
        raise ValueError(f"Unknown symbol_key: {symbol_key!r}")

    yf_symbol = cfg.get("yfinance")
    if yf_symbol is None:
        raise ValueError(f"No yfinance mapping for {symbol_key!r}")

    yf_interval = YF_INTERVAL_MAP.get(timeframe)
    if yf_interval is None:
        raise ValueError(f"Unsupported timeframe for yfinance: {timeframe!r}")

    # Default lookback if not provided
    if end is None:
        end = datetime.now(timezone.utc)
    if start is None:
        max_days = YF_MAX_DAYS.get(yf_interval, 730)
        start = end - timedelta(days=max_days)

    logger.info(f"Fetching yfinance {symbol_key} ({yf_symbol}) @ {timeframe} "
                f"from {start.date()} to {end.date()}")

    raw = yf.download(
        tickers=yf_symbol,
        start=start,
        end=end,
        interval=yf_interval,
        auto_adjust=True,
        prepost=False,
        progress=False,
    )

    if raw is None or raw.empty:
        logger.warning(f"yfinance returned empty for {symbol_key} @ {timeframe}")
        return pd.DataFrame()

    df = raw.reset_index()

    # Flatten MultiIndex columns (yfinance sometimes returns them)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Rename date column → timestamp_utc
    df = df.rename(columns={"Date": "timestamp_utc", "Datetime": "timestamp_utc"})
    df.columns = [c.lower() for c in df.columns]

    # Ensure timestamp is tz-aware UTC
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)

    # Add volume column if missing (some yfinance assets don't have it)
    if "volume" not in df.columns:
        df["volume"] = 0.0

    # Select and validate required columns
    missing = [c for c in _REQUIRED_COLS if c not in df.columns]
    if missing:
        logger.error(f"Missing columns after normalisation: {missing}")
        return pd.DataFrame()

    df = df[_REQUIRED_COLS].copy()
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# MT5 adapter
# ─────────────────────────────────────────────────────────────────────────────

def fetch_mt5(
    symbol_key: str,
    timeframe: str,
    count: int = 500,
) -> pd.DataFrame:
    """
    Fetch OHLCV from MT5 connector.
    Falls back gracefully if MT5 is not available (non-Windows or not connected).

    Returns the same normalised schema as fetch_yfinance().
    """
    from config.settings import MT5_TF_MAP

    cfg = SYMBOL_MAP.get(symbol_key)
    if cfg is None:
        raise ValueError(f"Unknown symbol_key: {symbol_key!r}")

    mt5_symbol = cfg.get("mt5")
    if mt5_symbol is None:
        logger.warning(f"{symbol_key!r} has no MT5 symbol — skipping MT5 fetch")
        return pd.DataFrame()

    mt5_tf = MT5_TF_MAP.get(timeframe)
    if mt5_tf is None:
        raise ValueError(f"Unsupported timeframe for MT5: {timeframe!r}")

    try:
        from connectors_from_prev_project.connectors import mt5_connector as mt5
        bars = mt5.get_bars(mt5_symbol, mt5_tf, count)
    except Exception as exc:
        logger.warning(f"MT5 fetch failed for {symbol_key} @ {timeframe}: {exc}")
        return pd.DataFrame()

    if not bars or (isinstance(bars, list) and "error" in bars[0]):
        logger.warning(f"MT5 returned error for {symbol_key}: {bars}")
        return pd.DataFrame()

    df = pd.DataFrame(bars)
    df = df.rename(columns={"timestamp": "timestamp_utc"})
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df.columns = [c.lower() for c in df.columns]

    missing = [c for c in _REQUIRED_COLS if c not in df.columns]
    if missing:
        logger.error(f"MT5 missing columns: {missing}")
        return pd.DataFrame()

    df = df[_REQUIRED_COLS].copy()
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Persist to Parquet + DuckDB
# ─────────────────────────────────────────────────────────────────────────────

def save_to_parquet(df: pd.DataFrame, symbol_key: str, timeframe: str, source: str) -> Path:
    """Save normalised OHLCV DataFrame to /data/ohlcv/<symbol>_<tf>_<source>.parquet."""
    path = OHLCV_DIR / f"{symbol_key}_{timeframe}_{source}.parquet"
    df.to_parquet(path, index=False, engine="pyarrow")
    logger.info(f"Saved {len(df)} rows → {path}")
    return path


def upsert_to_db(df: pd.DataFrame, symbol_key: str, timeframe: str, source: str) -> int:
    """
    Upsert normalised OHLCV rows into the DuckDB `ohlcv` table.
    Uses INSERT OR REPLACE semantics via the composite primary key.
    Returns the number of rows written.
    """
    if df.empty:
        return 0

    df = df.copy()
    df["symbol"]    = symbol_key
    df["timeframe"] = timeframe
    df["source"]    = source

    conn = get_connection()
    try:
        # Register the dataframe as a temp view and upsert
        conn.register("_incoming", df)
        conn.execute("""
            INSERT OR REPLACE INTO ohlcv
                (symbol, timeframe, timestamp_utc, open, high, low, close, volume, source)
            SELECT symbol, timeframe, timestamp_utc, open, high, low, close, volume, source
            FROM _incoming
        """)
        conn.commit()
        logger.info(f"Upserted {len(df)} rows into ohlcv for {symbol_key}@{timeframe}")
        return len(df)
    finally:
        conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# High-level pipeline function
# ─────────────────────────────────────────────────────────────────────────────

def ingest(
    symbol_key: str,
    timeframe: str,
    prefer_mt5: bool = False,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
    count: int = 500,
) -> pd.DataFrame:
    """
    Fetch OHLCV for a symbol/timeframe, persist to Parquet + DuckDB, return DataFrame.

    MTF ingest workflow:
        HTF (D1, H4) → typically yfinance (long history)
        LTF (M15, M5) → MT5 preferred (freshest recent data); yfinance fallback

    prefer_mt5=True  → try MT5 first, fall back to yfinance
    prefer_mt5=False → try yfinance first, fall back to MT5 (for LTF < 60 days)
    """
    source = "mt5" if prefer_mt5 else "yfinance"
    df = pd.DataFrame()

    if prefer_mt5:
        df = fetch_mt5(symbol_key, timeframe, count)
        if df.empty:
            logger.info(f"MT5 empty for {symbol_key}@{timeframe}, falling back to yfinance")
            df = fetch_yfinance(symbol_key, timeframe, start, end)
            source = "yfinance"
    else:
        df = fetch_yfinance(symbol_key, timeframe, start, end)
        source = "yfinance"
        if df.empty:
            logger.info(f"yfinance empty for {symbol_key}@{timeframe}, falling back to MT5")
            df = fetch_mt5(symbol_key, timeframe, count)
            source = "mt5"

    if df.empty:
        logger.error(f"All sources failed for {symbol_key}@{timeframe}")
        return pd.DataFrame()

    save_to_parquet(df, symbol_key, timeframe, source)
    upsert_to_db(df, symbol_key, timeframe, source)
    return df


def ingest_mtf(
    symbol_key: str,
    htf_timeframes: list[str] | None = None,
    ltf_timeframes: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Ingest all timeframes for a symbol following the HTF→LTF rule.

    htf_timeframes → use yfinance (long history for bias/structure)
    ltf_timeframes → use MT5 preferred (fresh data for triggers)

    Returns a dict keyed by timeframe: {"D1": df, "H4": df, "M15": df, ...}
    """
    from config.settings import TIMEFRAME_GRID

    htf_tfs = htf_timeframes or TIMEFRAME_GRID["htf_bias"] + TIMEFRAME_GRID["mtf_context"]
    ltf_tfs = ltf_timeframes or TIMEFRAME_GRID["ltf_trigger"]

    result: dict[str, pd.DataFrame] = {}
    for tf in htf_tfs:
        result[tf] = ingest(symbol_key, tf, prefer_mt5=False)
    for tf in ltf_tfs:
        result[tf] = ingest(symbol_key, tf, prefer_mt5=True)

    logger.info(f"MTF ingest complete for {symbol_key}: {list(result.keys())}")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.database.schema import initialise_db
    initialise_db()

    # Quick smoke test: Gold, D1 + M15
    data = ingest_mtf("gold")
    for tf, df in data.items():
        print(f"  {tf}: {len(df)} rows  [{df['timestamp_utc'].min()} → {df['timestamp_utc'].max()}]")
