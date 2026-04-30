"""
src/tools/price_level_detector.py
===================================
Detects key price levels from OHLCV data for the Autonomous Agent context.

Detected level types:
  - session_levels : high, low, mid for the most recent session
  - swing_highs    : recent swing-high pivots (potential resistance)
  - swing_lows     : recent swing-low pivots (potential support)
  - fvg            : Fair Value Gaps (imbalances / price inefficiencies)
  - round_numbers  : psychologically significant round-number levels

All values are returned as plain Python dicts/lists so they can be
JSON-serialised directly for the LLM context.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("autonomous_agent.price_levels")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ensure_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalise column names to lowercase and verify required columns exist.
    Raises KeyError if OHLCV columns cannot be found.
    """
    df = df.copy()
    df.columns = [c.lower().strip() for c in df.columns]

    # Accept both 'close' and 'last' as the close price column
    if "last" in df.columns and "close" not in df.columns:
        df["close"] = df["last"]

    required = {"open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"DataFrame missing columns: {missing}")

    return df


def _swing_pivots(
    series: pd.Series,
    lookback: int = 5,
    is_high: bool = True,
    n_levels: int = 10,
) -> list[float]:
    """
    Identify swing-high or swing-low pivots in a price series.

    A bar is a swing-high if it is the highest of the surrounding `lookback`
    bars on each side.  Symmetric definition for swing-low.

    Returns the `n_levels` most recent pivot prices, deduped within ±0.1%.
    """
    arr = series.values
    pivots: list[float] = []

    for i in range(lookback, len(arr) - lookback):
        window = arr[i - lookback: i + lookback + 1]
        center = arr[i]
        if is_high:
            if center == float(np.max(window)):
                pivots.append(float(center))
        else:
            if center == float(np.min(window)):
                pivots.append(float(center))

    # Deduplicate levels that are within 0.1% of each other
    deduped: list[float] = []
    for p in reversed(pivots):
        if not deduped or abs(p - deduped[-1]) / max(abs(deduped[-1]), 1e-9) > 0.001:
            deduped.append(p)
        if len(deduped) >= n_levels:
            break

    return sorted(deduped)


def _detect_fvg(df: pd.DataFrame, n_gaps: int = 5) -> list[dict[str, Any]]:
    """
    Detect Fair Value Gaps (FVG) — three-bar imbalances.

    Bullish FVG: candle[i-2].high < candle[i].low  (gap upward)
    Bearish FVG: candle[i-2].low  > candle[i].high (gap downward)

    Returns the `n_gaps` most recent gaps with their price range and direction.
    """
    gaps: list[dict[str, Any]] = []

    for i in range(2, len(df)):
        prev2_high = float(df["high"].iloc[i - 2])
        prev2_low  = float(df["low"].iloc[i - 2])
        curr_low   = float(df["low"].iloc[i])
        curr_high  = float(df["high"].iloc[i])

        if prev2_high < curr_low:
            gaps.append({
                "direction": "bullish",
                "top":    curr_low,
                "bottom": prev2_high,
                "midpoint": (curr_low + prev2_high) / 2,
                "bar_index": int(i),
            })
        elif prev2_low > curr_high:
            gaps.append({
                "direction": "bearish",
                "top":    prev2_low,
                "bottom": curr_high,
                "midpoint": (prev2_low + curr_high) / 2,
                "bar_index": int(i),
            })

    return gaps[-n_gaps:] if len(gaps) > n_gaps else gaps


def _round_numbers(price: float, step: float = 100.0, n: int = 6) -> list[float]:
    """Generate round-number levels near the current price."""
    base = round(price / step) * step
    return sorted({base + step * i for i in range(-n // 2, n // 2 + 1)})


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def detect_all_price_levels(df: pd.DataFrame) -> dict[str, Any]:
    """
    Run all level-detection algorithms on the given OHLCV DataFrame.

    Args:
        df: OHLCV DataFrame (any column-name casing).  Index can be datetime
            or integer.  Minimum 20 rows required for meaningful results.

    Returns:
        Dict with keys: session_levels, swing_highs, swing_lows, fvg,
        round_numbers.  Each value is JSON-serialisable.
    """
    if df is None or len(df) < 5:
        return {"error": "Insufficient data for price level detection (< 5 bars)"}

    try:
        df = _ensure_ohlcv(df)
    except KeyError as exc:
        return {"error": str(exc)}

    result: dict[str, Any] = {}

    # ── Session levels (last complete session = last 24 h of bars) ────────────
    try:
        last_session = df.tail(288)   # ~24 h at 5-min granularity
        result["session_levels"] = {
            "high":    float(last_session["high"].max()),
            "low":     float(last_session["low"].min()),
            "open":    float(last_session["open"].iloc[0]),
            "close":   float(last_session["close"].iloc[-1]),
            "midpoint": float((last_session["high"].max() + last_session["low"].min()) / 2),
        }
    except Exception as exc:
        logger.debug("[PriceLevel] session_levels error: %s", exc)
        result["session_levels"] = {}

    # ── Swing pivots ──────────────────────────────────────────────────────────
    try:
        result["swing_highs"] = _swing_pivots(df["high"], is_high=True)
        result["swing_lows"]  = _swing_pivots(df["low"],  is_high=False)
    except Exception as exc:
        logger.debug("[PriceLevel] swing pivots error: %s", exc)
        result["swing_highs"] = []
        result["swing_lows"]  = []

    # ── Fair Value Gaps ───────────────────────────────────────────────────────
    try:
        result["fvg"] = _detect_fvg(df)
    except Exception as exc:
        logger.debug("[PriceLevel] FVG error: %s", exc)
        result["fvg"] = []

    # ── Round numbers near current price ─────────────────────────────────────
    try:
        current_price = float(df["close"].iloc[-1])
        step = 100.0 if current_price > 1000 else (10.0 if current_price > 100 else 1.0)
        result["round_numbers"] = _round_numbers(current_price, step=step)
        result["current_price"] = current_price
    except Exception as exc:
        logger.debug("[PriceLevel] round numbers error: %s", exc)
        result["round_numbers"] = []

    return result
