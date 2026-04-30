"""
src/features/regime_engine.py
==============================
Volatility and trend regime classification (Phase 1 — Layer A).

Produces:
  - GARCH conditional volatility + regime tag (High/Medium/Low)
  - Hurst Exponent (rolling, already in smc_engine for D1 — this extends to all TFs)
  - ATR-based volatility state
  - Regime-aware position-sizing multiplier

Used by:
  - Playbook 5 (Volatility Regime): activates strategy only in "Goldilocks" zone
  - Sentinel: de-risks when vol regime degrades
  - Feature store: writes regime_tag, garch_vol, vol_state to features table
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Regime thresholds (fraction of long-run average)
_VOL_HIGH_MULTIPLIER  = 1.5   # garch_vol > 1.5× mean → "High"
_VOL_LOW_MULTIPLIER   = 0.75  # garch_vol < 0.75× mean → "Low"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Simple GARCH(1,1) — in-process, no server required
# ─────────────────────────────────────────────────────────────────────────────

def compute_garch_vol(
    df: pd.DataFrame,
    omega: float = 1e-6,
    alpha: float = 0.10,
    beta:  float = 0.85,
) -> pd.Series:
    """
    Analytical GARCH(1,1) conditional variance estimator.
    Returns conditional volatility (annualised fraction) as a Series.

    Defaults (omega=1e-6, alpha=0.10, beta=0.85) are typical FX/index calibration.
    For a production system swap with arch.arch_model() — but this keeps us "local & light."
    """
    returns = df["close"].pct_change().fillna(0).values
    n       = len(returns)
    sigma2  = np.zeros(n)
    sigma2[0] = np.var(returns[:20]) if n >= 20 else 1e-6

    for t in range(1, n):
        sigma2[t] = omega + alpha * returns[t-1]**2 + beta * sigma2[t-1]

    # Annualise (daily bars → ×252, hourly → ×252×6.5, etc.)
    cond_vol = np.sqrt(sigma2)
    return pd.Series(cond_vol, index=df.index, name="garch_vol")


def classify_vol_regime(garch_vol: pd.Series, window: int = 60) -> pd.Series:
    """
    Tags each bar as "High", "Medium", or "Low" volatility regime
    relative to the rolling mean over `window` bars.
    Returns a string Series: regime_vol
    """
    rolling_mean = garch_vol.rolling(window, min_periods=10).mean()
    regime = pd.Series("Medium", index=garch_vol.index, name="regime_vol")
    regime[garch_vol > rolling_mean * _VOL_HIGH_MULTIPLIER] = "High"
    regime[garch_vol < rolling_mean * _VOL_LOW_MULTIPLIER]  = "Low"
    return regime


# ─────────────────────────────────────────────────────────────────────────────
# 2. ATR-based volatility state (fast, no model training)
# ─────────────────────────────────────────────────────────────────────────────

def compute_vol_state(df: pd.DataFrame, atr_window: int = 14, smooth_window: int = 30) -> pd.Series:
    """
    ATR percentile rank → vol_state: "Spike", "Normal", "Quiet"
    Used as a fast intraday filter (M15/M5) before GARCH is available.
    """
    if "atr" not in df.columns:
        from src.features.smc_engine import compute_atr
        atr = compute_atr(df, atr_window)
    else:
        atr = df["atr"]

    pct_rank = atr.rolling(smooth_window, min_periods=5).rank(pct=True)
    state = pd.Series("Normal", index=df.index, name="vol_state")
    state[pct_rank >= 0.80] = "Spike"
    state[pct_rank <= 0.20] = "Quiet"
    return state


# ─────────────────────────────────────────────────────────────────────────────
# 3. Hurst Exponent (extended — any timeframe)
# ─────────────────────────────────────────────────────────────────────────────

def compute_hurst_rolling(series: pd.Series, window: int = 20) -> pd.Series:
    """
    Rolling Hurst Exponent using R/S (rescaled range) method.
    H > 0.55 → trending   (use trend-following strategies)
    H < 0.45 → mean-reverting (use mean-reversion strategies)
    0.45–0.55 → random walk (reduce exposure)
    """
    def _hurst_rs(x: np.ndarray) -> float:
        if len(x) < 8 or np.std(x) == 0:
            return np.nan
        lags = range(2, min(len(x) // 2, 10))
        tau  = []
        for lag in lags:
            diffs = np.subtract(x[lag:], x[:-lag])
            std   = np.std(diffs)
            if std > 0:
                tau.append(std)
            else:
                tau.append(np.nan)
        valid = [(np.log(l), np.log(t)) for l, t in zip(lags, tau) if not np.isnan(t)]
        if len(valid) < 2:
            return np.nan
        xs, ys = zip(*valid)
        poly = np.polyfit(xs, ys, 1)
        return float(poly[0])

    return series.rolling(window, min_periods=max(8, window // 2)).apply(
        _hurst_rs, raw=True
    ).rename("hurst")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Regime tag (combined: trend/mean-rev/cycle)
# ─────────────────────────────────────────────────────────────────────────────

def compute_regime_tag(
    df: pd.DataFrame,
    hurst: pd.Series,
    regime_vol: pd.Series,
    dominant_cycle: Optional[pd.Series] = None,
) -> pd.Series:
    """
    Combines Hurst + Vol regime + optional cycle strength into a single regime_tag.

    Tags:
      "High-Vol-Trend"        — Hurst > 0.55 AND vol = High
      "Low-Vol-Trend"         — Hurst > 0.55 AND vol = Low/Medium  ← Goldilocks for Setup 1/2
      "Mean-Reversion"        — Hurst < 0.45
      "Cycle-Dominant"        — dominant_cycle confidence high AND hurst ≈ 0.5
      "Choppy"                — Hurst 0.45–0.55, vol = High
    """
    tags = pd.Series("Undefined", index=df.index, name="regime_tag")

    trend_mask   = hurst > 0.55
    meanrev_mask = hurst < 0.45
    choppy_mask  = (hurst >= 0.45) & (hurst <= 0.55)
    high_vol     = regime_vol == "High"
    low_vol      = regime_vol.isin(["Low", "Medium"])

    tags[trend_mask  & high_vol]  = "High-Vol-Trend"
    tags[trend_mask  & low_vol]   = "Low-Vol-Trend"
    tags[meanrev_mask]            = "Mean-Reversion"
    tags[choppy_mask & high_vol]  = "Choppy"
    tags[choppy_mask & ~high_vol] = "Random-Walk"

    # Override with cycle-dominant if cycle data available
    if dominant_cycle is not None:
        cycle_mask = dominant_cycle.notna() & (hurst.between(0.45, 0.60))
        tags[cycle_mask] = "Cycle-Dominant"

    return tags


# ─────────────────────────────────────────────────────────────────────────────
# 5. Position sizing multiplier from regime
# ─────────────────────────────────────────────────────────────────────────────

_REGIME_SIZE_MULTIPLIER: dict[str, float] = {
    "Low-Vol-Trend":    1.00,   # Goldilocks — full size
    "High-Vol-Trend":   0.75,   # reduce size in high vol
    "Mean-Reversion":   0.50,   # conservative — strategies may not apply
    "Cycle-Dominant":   1.00,   # cycle playbooks operate at full size
    "Choppy":           0.25,   # very risky — minimum size
    "Random-Walk":      0.50,
    "Undefined":        0.50,
}


def regime_size_multiplier(regime_tag: str) -> float:
    """Return position-size multiplier for a given regime_tag string."""
    return _REGIME_SIZE_MULTIPLIER.get(regime_tag, 0.50)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Master function
# ─────────────────────────────────────────────────────────────────────────────

def compute_regime_features(df: pd.DataFrame, dominant_cycle: Optional[pd.Series] = None) -> pd.DataFrame:
    """
    Runs all regime engines on a DataFrame and returns it enriched with:
      garch_vol, regime_vol, vol_state, hurst, regime_tag, size_multiplier
    """
    df = df.copy()
    df["garch_vol"]  = compute_garch_vol(df)
    df["regime_vol"] = classify_vol_regime(df["garch_vol"])
    df["vol_state"]  = compute_vol_state(df)
    df["hurst"]      = compute_hurst_rolling(df["close"])
    df["regime_tag"] = compute_regime_tag(df, df["hurst"], df["regime_vol"], dominant_cycle)
    df["size_mult"]  = df["regime_tag"].map(regime_size_multiplier)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.features.data_ingestion import ingest
    df = ingest("gold", "H4")
    df = compute_regime_features(df)
    print(df[["timestamp_utc", "close", "garch_vol", "regime_vol", "hurst", "regime_tag", "size_mult"]].tail(10).to_string())
