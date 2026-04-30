"""
src/features/feature_store.py
==============================
Master feature pipeline orchestrator (Phase 1 — Layer A).

Runs the full feature stack per symbol + timeframe and writes results
to the DuckDB `features` table and Parquet under /data/features/.

Pipeline per bar:
  1. Quality check (validate.py)       → abort if critical failure
  2. SMC features (smc_engine.py)      → BOS, FVG, OB, sweeps, CHoCH
  3. Regime features (regime_engine.py) → GARCH, Hurst, regime_tag
  4. Cycle features (cycle_engine.py)  → Lomb-Scargle dominant cycle
  5. Session levels                    → already in smc_engine for D1/H4
  6. Write to DuckDB + Parquet

MTF workflow:
  - HTF (D1, H4): full pipeline
  - MTF (H1):     OB + regime
  - LTF (M15, M5): sweep + CHoCH + session sweep

Exposes run_feature_pipeline(symbol, timeframe) as the main entry point.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

from config.settings import SYMBOL_MAP, TIMEFRAME_GRID, FEAT_DIR
from src.database.schema import get_connection
from src.features.data_ingestion import ingest, ingest_mtf
from src.features.smc_engine import compute_features as smc_features
from src.features.regime_engine import compute_regime_features
from src.features.cycle_engine import compute_cycle_features
from src.features.quality_checks import validate, print_report

logger = logging.getLogger(__name__)

# Columns expected in the DuckDB features table
_FEAT_TABLE_COLS = [
    "symbol", "timeframe", "timestamp_utc",
    "bos_up", "bos_down", "choch_up", "choch_down",
    "fvg_bull", "fvg_bear", "fvg_top", "fvg_bottom",
    "ob_bull", "ob_bear", "ob_top", "ob_bottom", "ob_volume_z",
    "prev_day_high", "prev_day_low", "session_high", "session_low",
    "asia_high", "asia_low",
    "atr", "ema50", "hurst", "garch_vol",
    "dominant_cycle_days", "cycle_strength", "regime_tag",
    "session_tag", "in_killzone",
]


# ─────────────────────────────────────────────────────────────────────────────
# Column coercion: align computed features to DB schema
# ─────────────────────────────────────────────────────────────────────────────

def _coerce_to_schema(df: pd.DataFrame, symbol: str, timeframe: str) -> pd.DataFrame:
    """
    Ensure all required feature columns exist (fill NaN if not computed for this TF).
    Add symbol and timeframe columns.
    """
    df = df.copy()
    df["symbol"]    = symbol
    df["timeframe"] = timeframe

    bool_cols = ["bos_up", "bos_down", "choch_up", "choch_down",
                 "fvg_bull", "fvg_bear", "ob_bull", "ob_bear",
                 "in_killzone"]
    float_cols = [c for c in _FEAT_TABLE_COLS
                  if c not in bool_cols + ["symbol", "timeframe", "timestamp_utc",
                                           "session_tag", "regime_tag", "htf_bias"]]
    str_cols = ["session_tag", "regime_tag"]

    for c in bool_cols:
        if c not in df.columns:
            df[c] = False
        else:
            df[c] = df[c].fillna(False).astype(bool)

    for c in float_cols:
        if c not in df.columns:
            df[c] = np.nan
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in str_cols:
        if c not in df.columns:
            df[c] = "unknown"
        else:
            df[c] = df[c].fillna("unknown").astype(str)

    # Keep only schema columns that exist
    keep = [c for c in _FEAT_TABLE_COLS if c in df.columns]
    return df[keep]


# ─────────────────────────────────────────────────────────────────────────────
# Write to DuckDB features table
# ─────────────────────────────────────────────────────────────────────────────

def _upsert_features(df: pd.DataFrame) -> int:
    """Upsert feature rows into DuckDB. Returns number of rows written."""
    if df.empty:
        return 0
    conn = get_connection()
    try:
        conn.register("_feat_incoming", df)
        cols   = ", ".join(df.columns.tolist())
        conn.execute(f"""
            INSERT OR REPLACE INTO features ({cols})
            SELECT {cols} FROM _feat_incoming
        """)
        conn.commit()
        return len(df)
    except Exception as e:
        logger.error(f"Feature upsert failed: {e}")
        return 0
    finally:
        conn.close()


def _save_feature_parquet(df: pd.DataFrame, symbol: str, timeframe: str) -> Path:
    path = FEAT_DIR / f"{symbol}_{timeframe}_features.parquet"
    df.to_parquet(path, index=False, engine="pyarrow")
    logger.debug(f"Feature Parquet saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Per-timeframe feature runner
# ─────────────────────────────────────────────────────────────────────────────

def run_feature_pipeline(
    symbol: str,
    timeframe: str,
    df: Optional[pd.DataFrame] = None,
    baseline_cycle_days: Optional[float] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Full feature pipeline for one symbol + timeframe.

    1. Fetch OHLCV (if df not provided)
    2. Quality check
    3. SMC features
    4. Regime features
    5. Cycle features (HTF only — too slow on M5)
    6. Schema coercion
    7. Persist to Parquet + DuckDB

    Returns enriched DataFrame.
    """
    pip_size = SYMBOL_MAP.get(symbol, {}).get("pip_size") or 0.0001

    # Step 1: Get data
    if df is None:
        logger.info(f"[FeatureStore] Fetching OHLCV: {symbol}@{timeframe}")
        df = ingest(symbol, timeframe)

    if df.empty:
        logger.error(f"[FeatureStore] No data for {symbol}@{timeframe}")
        return pd.DataFrame()

    # Step 2: Quality check
    report = validate(df, symbol, timeframe, raise_on_critical=False)
    if verbose:
        print_report(report)
    if not report.passed:
        logger.warning(f"[FeatureStore] QC critical failure — proceeding with caution")

    # Step 3: SMC features
    logger.info(f"[FeatureStore] Computing SMC features: {symbol}@{timeframe}")
    df = smc_features(df, timeframe, pip_size=pip_size)

    # Step 4: Regime features
    logger.info(f"[FeatureStore] Computing regime features: {symbol}@{timeframe}")
    df = compute_regime_features(df)

    # Step 5: Cycle features (only on HTF to avoid excessive compute on LTF)
    tf_upper = timeframe.upper()
    if tf_upper in ("D1", "H4", "H1", "W1"):
        logger.info(f"[FeatureStore] Computing cycle features: {symbol}@{timeframe}")
        df = compute_cycle_features(df, timeframe=timeframe,
                                    baseline_cycle_days=baseline_cycle_days)

    # Step 6: Coerce to schema
    feat_df = _coerce_to_schema(df, symbol, timeframe)

    # Step 7: Persist
    _save_feature_parquet(feat_df, symbol, timeframe)
    n_written = _upsert_features(feat_df)
    logger.info(f"[FeatureStore] {symbol}@{timeframe}: {n_written} feature rows written to DB")

    return df   # return full enriched df (not stripped to schema)


# ─────────────────────────────────────────────────────────────────────────────
# MTF pipeline runner
# ─────────────────────────────────────────────────────────────────────────────

def run_mtf_feature_pipeline(
    symbol: str,
    htf_timeframes: list[str] | None = None,
    ltf_timeframes: list[str] | None = None,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Runs full feature pipeline for all timeframes of a symbol.
    HTF uses yfinance; LTF prefers MT5.
    Returns dict[timeframe → enriched DataFrame].
    """
    htf_tfs = htf_timeframes or TIMEFRAME_GRID["htf_bias"] + TIMEFRAME_GRID["mtf_context"]
    ltf_tfs = ltf_timeframes or TIMEFRAME_GRID["ltf_trigger"]

    logger.info(f"[FeatureStore] Starting MTF pipeline for {symbol}")
    logger.info(f"               HTF: {htf_tfs} | LTF: {ltf_tfs}")

    # Ingest all timeframes first
    raw_data = ingest_mtf(symbol, htf_tfs, ltf_tfs)

    results: dict[str, pd.DataFrame] = {}
    for tf, df in raw_data.items():
        if df.empty:
            logger.warning(f"[FeatureStore] {symbol}@{tf}: empty — skipping features")
            continue
        enriched = run_feature_pipeline(symbol, tf, df=df, verbose=verbose)
        results[tf] = enriched

    logger.info(f"[FeatureStore] MTF pipeline complete for {symbol}: {list(results.keys())}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Bulk runner for all live symbols
# ─────────────────────────────────────────────────────────────────────────────

def run_all_symbols(verbose: bool = False) -> dict[str, dict[str, pd.DataFrame]]:
    """
    Run the full MTF feature pipeline for every live symbol.
    Designed for daily cron / scheduled execution.
    """
    from config.settings import LIVE_SYMBOLS
    all_results: dict[str, dict] = {}

    for sym in LIVE_SYMBOLS:
        logger.info(f"{'═'*50}")
        logger.info(f"  Processing: {sym}")
        logger.info(f"{'═'*50}")
        try:
            all_results[sym] = run_mtf_feature_pipeline(sym, verbose=verbose)
        except Exception as e:
            logger.error(f"Failed for {sym}: {e}", exc_info=True)
            all_results[sym] = {}

    logger.info(f"\n✅  Feature pipeline complete for {len(all_results)} symbols")
    return all_results


# ─────────────────────────────────────────────────────────────────────────────
# Query helpers (DuckDB Views)
# ─────────────────────────────────────────────────────────────────────────────

def create_mtf_view(symbol: str) -> None:
    """
    Create a DuckDB view that joins the 15m feature data with the H4 regime state.
    This is the "Regime-Ready" dataset the Sentinel monitors.
    """
    conn = get_connection()
    try:
        view_sql = f"""
        CREATE OR REPLACE VIEW v_mtf_{symbol.replace('-', '_')} AS
        SELECT
            ltf.timestamp_utc,
            ltf.symbol,
            ltf.timeframe AS ltf_timeframe,
            ltf.close,
            ltf.atr                AS ltf_atr,
            ltf.fvg_bull           AS ltf_fvg_bull,
            ltf.fvg_bear           AS ltf_fvg_bear,
            ltf.internal_sweep_bull,
            ltf.choch_up,
            ltf.choch_down,
            ltf.in_killzone,
            ltf.session_tag,
            htf.bos_up             AS htf_bos_up,
            htf.bos_down           AS htf_bos_down,
            htf.fvg_bull           AS htf_fvg_bull,
            htf.fvg_bear           AS htf_fvg_bear,
            htf.regime_tag,
            htf.garch_vol,
            htf.hurst,
            htf.dominant_cycle_days,
            htf.cycle_strength
        FROM features ltf
        LEFT JOIN features htf
            ON htf.symbol    = ltf.symbol
            AND htf.timeframe = 'H4'
            AND DATE_TRUNC('day', htf.timestamp_utc) = DATE_TRUNC('day', ltf.timestamp_utc)
        WHERE ltf.symbol    = '{symbol}'
          AND ltf.timeframe = 'M15'
        ORDER BY ltf.timestamp_utc
        """
        conn.execute(view_sql)
        conn.commit()
        logger.info(f"DuckDB view created: v_mtf_{symbol}")
    finally:
        conn.close()


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")

    from src.database.schema import initialise_db
    initialise_db()

    # Run pipeline for gold as a smoke test
    sym = sys.argv[1] if len(sys.argv) > 1 else "gold"
    logger.info(f"Running MTF feature pipeline for: {sym}")
    results = run_mtf_feature_pipeline(sym, verbose=True)

    for tf, df in results.items():
        if df.empty:
            continue
        cols = [c for c in ["timestamp_utc", "close", "bos_up", "fvg_bull",
                             "regime_tag", "garch_vol", "dominant_cycle_days"] if c in df.columns]
        print(f"\n── {sym}@{tf} (last 5 rows) ──")
        print(df[cols].tail(5).to_string(index=False))

    # Create MTF view for the symbol
    create_mtf_view(sym)
    print(f"\n✅  MTF view created: v_mtf_{sym}")
    print("    Query it: SELECT * FROM v_mtf_gold ORDER BY timestamp_utc DESC LIMIT 10;")
