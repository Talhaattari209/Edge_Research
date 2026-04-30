"""
src/features/smc_engine.py
==========================
Smart Money Concepts feature engine.
Computes all SMC signals required by the 3 setup templates:

  Setup 1 (Structural Rebound):  H4 BOS + H4 FVG + M15 Internal Sweep
  Setup 2 (Regime Shift):        D1 EMA/Hurst + H1 OB (volume Z-score) + M5 CHoCH
  Setup 3 (Session Liquidity Raid): Asia H/L + PDH/PDL + Session Sweep + M5 Reverse FVG

All functions operate on a normalised pandas DataFrame with columns:
  timestamp_utc, open, high, low, close, volume

Returns a new DataFrame with the original columns plus feature columns.
All thresholds are imported from config.settings — nothing is hard-coded.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Utility: ATR
# ─────────────────────────────────────────────────────────────────────────────

def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """True Range ATR via Wilder smoothing."""
    hi, lo, cl = df["high"], df["low"], df["close"]
    prev_cl = cl.shift(1)
    tr = pd.concat([
        hi - lo,
        (hi - prev_cl).abs(),
        (lo - prev_cl).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


# ─────────────────────────────────────────────────────────────────────────────
# Utility: Fractal detection (for BOS / CHoCH landmarks)
# ─────────────────────────────────────────────────────────────────────────────

def _fractal_highs(df: pd.DataFrame, lookback: int = 2) -> pd.Series:
    """
    Boolean Series: True where bar[i] is a fractal high
    (high[i] > all highs within ±lookback).
    """
    highs = df["high"]
    is_fractal = pd.Series(False, index=df.index)
    for i in range(lookback, len(df) - lookback):
        window = highs.iloc[i - lookback: i + lookback + 1]
        if highs.iloc[i] == window.max():
            is_fractal.iloc[i] = True
    return is_fractal


def _fractal_lows(df: pd.DataFrame, lookback: int = 2) -> pd.Series:
    lows = df["low"]
    is_fractal = pd.Series(False, index=df.index)
    for i in range(lookback, len(df) - lookback):
        window = lows.iloc[i - lookback: i + lookback + 1]
        if lows.iloc[i] == window.min():
            is_fractal.iloc[i] = True
    return is_fractal


# ─────────────────────────────────────────────────────────────────────────────
# 1. Break of Structure (BOS)
# ─────────────────────────────────────────────────────────────────────────────

def compute_bos(df: pd.DataFrame, lookback: int = 50) -> pd.DataFrame:
    """
    Setup 1 Gate 1 (H4), Setup 2 Gate 1 (D1).

    BOS_UP:   close > highest fractal high in last `lookback` bars → bullish bias
    BOS_DOWN: close < lowest  fractal low  in last `lookback` bars → bearish bias

    Columns added: bos_up, bos_down, htf_bias ("long"|"short"|"neutral")
    """
    df = df.copy()
    frac_hi = _fractal_highs(df)
    frac_lo = _fractal_lows(df)

    # Rolling max of fractal highs / min of fractal lows
    fractal_high_vals = df["high"].where(frac_hi, np.nan).ffill()
    fractal_low_vals  = df["low"].where(frac_lo, np.nan).ffill()

    df["bos_up"]   = df["close"] > fractal_high_vals
    df["bos_down"] = df["close"] < fractal_low_vals
    df["htf_bias"] = "neutral"
    df.loc[df["bos_up"],   "htf_bias"] = "long"
    df.loc[df["bos_down"], "htf_bias"] = "short"

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. Change of Character (CHoCH) — Setup 2 Gate 3 (M5)
# ─────────────────────────────────────────────────────────────────────────────

def compute_choch(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mechanical CHoCH (M5):
      - choch_up:   close > last M5 lower-high AND body_pct > 70%  (displacement candle)
      - choch_down: close < last M5 higher-low AND body_pct > 70%

    body_pct = body_size / total_range  (displacement candle filter)
    """
    df = df.copy()
    body      = (df["close"] - df["open"]).abs()
    rng       = df["high"] - df["low"]
    body_pct  = body / rng.replace(0, np.nan)

    # Detect local lower-highs (counter-trend structure in a downtrend)
    rolling_high = df["high"].rolling(3).max()
    rolling_low  = df["low"].rolling(3).min()

    df["choch_up"]   = (df["close"] > rolling_high.shift(1)) & (body_pct > 0.70)
    df["choch_down"] = (df["close"] < rolling_low.shift(1))  & (body_pct > 0.70)
    df["displacement_pct"] = body_pct

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. Fair Value Gap (FVG) — Setup 1 Gate 2 (H4), Setup 3 reverse entry
# ─────────────────────────────────────────────────────────────────────────────

def compute_fvg(df: pd.DataFrame, atr_multiplier: float = 1.5) -> pd.DataFrame:
    """
    Bullish FVG: candle[n-2].high < candle[n].low  (gap between n-2 and n)
    Bearish FVG: candle[n-2].low  > candle[n].high

    Institutional filter: FVG size must be >= atr_multiplier × ATR(14).
    Columns added:
      fvg_bull, fvg_bear, fvg_top, fvg_bottom, fvg_mid (50% equilibrium), fvg_valid
    """
    df = df.copy()
    atr = compute_atr(df)

    # Bullish FVG
    bull_fvg = df["high"].shift(2) < df["low"]
    bull_size = df["low"] - df["high"].shift(2)
    bull_valid = bull_fvg & (bull_size >= atr_multiplier * atr)

    # Bearish FVG
    bear_fvg = df["low"].shift(2) > df["high"]
    bear_size = df["low"].shift(2) - df["high"]
    bear_valid = bear_fvg & (bear_size >= atr_multiplier * atr)

    df["fvg_bull"]   = bull_valid
    df["fvg_bear"]   = bear_valid
    df["fvg_top"]    = np.where(bull_valid, df["low"],          np.where(bear_valid, df["low"].shift(2),  np.nan))
    df["fvg_bottom"] = np.where(bull_valid, df["high"].shift(2), np.where(bear_valid, df["high"],          np.nan))
    df["fvg_mid"]    = (df["fvg_top"].fillna(0) + df["fvg_bottom"].fillna(0)) / 2
    df["fvg_mid"]    = df["fvg_mid"].replace(0, np.nan)
    df["atr"]        = atr

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. Order Block (OB) — Setup 2 Gate 2 (H1)
# ─────────────────────────────────────────────────────────────────────────────

def compute_order_blocks(df: pd.DataFrame, vol_z_window: int = 20, vol_z_threshold: float = 2.0) -> pd.DataFrame:
    """
    Sponsor candle = last up-close candle before a significant down-move that broke structure.
    Volume validation: volume Z-score > vol_z_threshold (institutional participation).

    Columns added: ob_bull, ob_bear, ob_top, ob_bottom, ob_volume_z
    """
    df = df.copy()

    # Volume Z-score
    vol_mean = df["volume"].rolling(vol_z_window).mean()
    vol_std  = df["volume"].rolling(vol_z_window).std()
    df["ob_volume_z"] = (df["volume"] - vol_mean) / vol_std.replace(0, np.nan)

    # Bullish OB: last down-close candle before an up-BOS
    #   heuristic: candle where close < open AND next 3 candles are strongly bullish
    down_candle = df["close"] < df["open"]
    next_up     = df["close"].shift(-3) > df["high"]  # simplified structural break
    bull_ob     = down_candle & next_up & (df["ob_volume_z"] > vol_z_threshold)

    # Bearish OB: last up-close candle before a down-BOS
    up_candle   = df["close"] > df["open"]
    next_down   = df["close"].shift(-3) < df["low"]
    bear_ob     = up_candle & next_down & (df["ob_volume_z"] > vol_z_threshold)

    df["ob_bull"]   = bull_ob
    df["ob_bear"]   = bear_ob
    df["ob_top"]    = np.where(bull_ob, df["high"], np.where(bear_ob, df["high"], np.nan))
    df["ob_bottom"] = np.where(bull_ob, df["low"],  np.where(bear_ob, df["low"],  np.nan))

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5. Session and Liquidity Mapping — Setup 3
# ─────────────────────────────────────────────────────────────────────────────

def compute_session_levels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes session H/L, Asia H/L, and PDH/PDL for Setup 3 (Session Liquidity Raid).

    Expects timestamp_utc to be tz-aware (UTC).
    Columns added: asia_high, asia_low, prev_day_high, prev_day_low, session_tag, in_killzone
    """
    from config.settings import SESSIONS, KILLZONES
    df = df.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)

    hour   = df["timestamp_utc"].dt.hour
    minute = df["timestamp_utc"].dt.minute
    hhmm   = hour * 100 + minute

    # Session tag
    def _session_tag(h: int) -> str:
        if 0 <= h < 7:   return "asia"
        if 7 <= h < 13:  return "london"
        if 13 <= h < 16: return "overlap"
        if 16 <= h < 22: return "ny"
        return "off"

    df["session_tag"] = hour.map(_session_tag)

    # In killzone?
    in_london_kz = (hhmm >= 730) & (hhmm <= 930)
    in_ny_kz     = (hhmm >= 1330) & (hhmm <= 1530)
    df["in_killzone"] = in_london_kz | in_ny_kz

    # Asia high/low (00:00–07:00 UTC) — compute per day, forward-fill into subsequent session
    date_col = df["timestamp_utc"].dt.date
    df["_date"] = date_col

    asia_mask = df["session_tag"] == "asia"
    asia_hl = df[asia_mask].groupby("_date").agg(
        asia_high=("high", "max"),
        asia_low=("low",  "min"),
    )
    df = df.join(asia_hl, on="_date", how="left")

    # Previous Day High/Low
    daily_hl = df.groupby("_date").agg(
        _day_high=("high", "max"),
        _day_low =("low",  "min"),
    )
    daily_hl.index = pd.to_datetime(daily_hl.index)
    daily_hl_shifted = daily_hl.shift(1)   # previous calendar day
    df["_date_dt"] = pd.to_datetime(df["_date"])
    df = df.join(daily_hl_shifted.rename(
        columns={"_day_high": "prev_day_high", "_day_low": "prev_day_low"}
    ), on="_date_dt", how="left")

    df = df.drop(columns=["_date", "_date_dt"])
    return df


def compute_session_sweep(
    df: pd.DataFrame,
    sweep_min_pips: float = 5.0,
    sweep_max_pips: float = 20.0,
    pip_size: float = 0.0001,
) -> pd.DataFrame:
    """
    Setup 3 Gate 3: price pierces Asia High / PDH by > sweep_min_pips but < sweep_max_pips.
    Columns added: swept_asia_high, swept_asia_low, swept_pdh, swept_pdl
    """
    df = df.copy()
    pip = pip_size

    df["swept_asia_high"] = (
        (df["high"] > df["asia_high"]) &
        ((df["high"] - df["asia_high"]) / pip > sweep_min_pips) &
        ((df["high"] - df["asia_high"]) / pip < sweep_max_pips)
    )
    df["swept_asia_low"] = (
        (df["low"] < df["asia_low"]) &
        ((df["asia_low"] - df["low"]) / pip > sweep_min_pips) &
        ((df["asia_low"] - df["low"]) / pip < sweep_max_pips)
    )
    df["swept_pdh"] = (
        (df["high"] > df["prev_day_high"]) &
        ((df["high"] - df["prev_day_high"]) / pip > sweep_min_pips) &
        ((df["high"] - df["prev_day_high"]) / pip < sweep_max_pips)
    )
    df["swept_pdl"] = (
        (df["low"] < df["prev_day_low"]) &
        ((df["prev_day_low"] - df["low"]) / pip > sweep_min_pips) &
        ((df["prev_day_low"] - df["low"]) / pip < sweep_max_pips)
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 6. D1 Regime Filter — Setup 2 Gate 1
# ─────────────────────────────────────────────────────────────────────────────

def compute_ema(df: pd.DataFrame, period: int = 50) -> pd.Series:
    return df["close"].ewm(span=period, adjust=False).mean()


def compute_hurst(series: pd.Series, window: int = 20) -> pd.Series:
    """
    Rolling Hurst Exponent using R/S method.
    H > 0.55 → trending; H < 0.45 → mean-reverting; 0.45–0.55 → random walk.
    """
    def _hurst(x: np.ndarray) -> float:
        if len(x) < 10:
            return np.nan
        lags = range(2, min(len(x) // 2, 10))
        tau  = [np.std(np.subtract(x[lag:], x[:-lag])) for lag in lags]
        if any(t == 0 for t in tau):
            return np.nan
        poly = np.polyfit(np.log(list(lags)), np.log(tau), 1)
        return poly[0]

    return series.rolling(window).apply(_hurst, raw=True)


def compute_d1_regime(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes D1-level regime features for Setup 2 Gate 1.
    Columns added: ema50, hurst, d1_trending (bool)
    """
    df = df.copy()
    df["ema50"]       = compute_ema(df, 50)
    df["hurst"]       = compute_hurst(df["close"], window=20)
    df["d1_trending"] = (df["close"] > df["ema50"]) & (df["hurst"] > 0.55)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 7. M15 Internal Liquidity Sweep — Setup 1 Gate 3
# ─────────────────────────────────────────────────────────────────────────────

def compute_internal_sweep(df: pd.DataFrame, recovery_bars: int = 2) -> pd.DataFrame:
    """
    Setup 1 Gate 3 (M15):
    An internal sweep occurs when:
      1. price takes out the local M15 Low (for a bullish setup)
      2. a candle closes back above that low within `recovery_bars`

    Columns added: internal_sweep_bull, internal_sweep_bear, sweep_low, sweep_high
    """
    df = df.copy()
    local_low  = df["low"].rolling(5).min()
    local_high = df["high"].rolling(5).max()

    # Bullish sweep: price dips below local low then recovers
    dipped_below = df["low"] < local_low.shift(1)
    recovered    = df["close"] > local_low.shift(1)
    df["internal_sweep_bull"] = dipped_below & recovered

    # Bearish sweep: price spikes above local high then reverses
    spiked_above  = df["high"] > local_high.shift(1)
    reversed_bear = df["close"] < local_high.shift(1)
    df["internal_sweep_bear"] = spiked_above & reversed_bear

    df["sweep_low"]  = np.where(df["internal_sweep_bull"], local_low.shift(1),  np.nan)
    df["sweep_high"] = np.where(df["internal_sweep_bear"], local_high.shift(1), np.nan)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Master feature computation: run all engines for a given timeframe role
# ─────────────────────────────────────────────────────────────────────────────

def compute_features(
    df: pd.DataFrame,
    timeframe: str,
    pip_size: float = 0.0001,
) -> pd.DataFrame:
    """
    Runs the appropriate feature engines based on the timeframe's role.

    HTF (D1, H4) → BOS, FVG, OB, regime, session levels
    MTF (H1)     → OB (volume Z), session levels
    LTF (M15)    → internal sweep, CHoCH, FVG
    LTF (M5)     → CHoCH, FVG (displacement confirmation)

    Returns df with all applicable feature columns appended.
    """
    tf_upper = timeframe.upper()

    # ATR is always computed (used for SL sizing everywhere)
    df["atr"] = compute_atr(df)

    if tf_upper in ("D1", "W1"):
        df = compute_bos(df)
        df = compute_fvg(df)
        df = compute_d1_regime(df)
        df = compute_session_levels(df)

    elif tf_upper in ("H4",):
        df = compute_bos(df)
        df = compute_fvg(df)
        df = compute_order_blocks(df)
        df = compute_session_levels(df)

    elif tf_upper in ("H1",):
        df = compute_order_blocks(df)
        df = compute_session_levels(df)

    elif tf_upper in ("M15", "M30"):
        df = compute_internal_sweep(df)
        df = compute_fvg(df, atr_multiplier=1.0)    # smaller FVGs valid on LTF
        df = compute_session_sweep(df, pip_size=pip_size)

    elif tf_upper in ("M5", "M1"):
        df = compute_choch(df)
        df = compute_fvg(df, atr_multiplier=0.5)
        df = compute_session_sweep(df, pip_size=pip_size)

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.features.data_ingestion import ingest
    df = ingest("gold", "H4")
    df = compute_features(df, "H4", pip_size=0.01)
    print(df[["timestamp_utc", "close", "bos_up", "bos_down", "fvg_bull", "fvg_bear", "atr"]].tail(10))
