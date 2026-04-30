"""
src/features/cycle_engine.py
==============================
Cycle detection via Lomb-Scargle periodogram (Playbook 3 — Frequency Shift).
Uses the `spectrum` library for spectral analysis.

Outputs per bar:
  dominant_cycle_days  — dominant period in calendar days
  cycle_strength       — normalised power at the dominant frequency
  cycle_stability      — consistency of dominant cycle over rolling windows
  phase_offset         — lead/lag of price vs. cycle prediction (decay monitor)
  regime_tag_cycle     — "Trend-Dominant" | "Cycle-Dominant" | "Mixed"

Decay monitoring (Playbook 3):
  If phase_offset consistently > threshold → "Phase Decay" alert
  If dominant_cycle_days shifts > 20% from baseline → "Frequency Drift" alert
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Lomb-Scargle periodogram via spectrum
# ─────────────────────────────────────────────────────────────────────────────

def _lomb_scargle_spectrum(
    times: np.ndarray,     # timestamps as float (e.g. Unix seconds or bar index)
    values: np.ndarray,    # price or returns
    min_period: float = 3,
    max_period: float = 200,
    n_freqs: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes Lomb-Scargle power spectrum.
    Returns (periods, powers) arrays.

    Falls back to a numpy FFT proxy if `spectrum` is not installed.
    """
    try:
        from spectrum import CORRELOGRAMPSD
        # Spectrum's Lomb-Scargle via lombscargle wrapper
        from astropy.timeseries import LombScargle   # type: ignore
        ls = LombScargle(times, values)
        freqs = np.linspace(1 / max_period, 1 / min_period, n_freqs)
        powers = ls.power(freqs)
        periods = 1.0 / freqs
        return periods, powers
    except ImportError:
        pass

    # Fallback: try astropy directly
    try:
        from astropy.timeseries import LombScargle   # type: ignore
        ls = LombScargle(times, values - np.mean(values))
        freqs = np.linspace(1 / max_period, 1 / min_period, n_freqs)
        powers = ls.power(freqs)
        periods = 1.0 / freqs
        return periods, powers
    except ImportError:
        pass

    # Final fallback: numpy FFT (evenly-spaced only but acceptable for OHLCV bars)
    logger.warning("spectrum + astropy not available — using numpy FFT proxy")
    n = len(values)
    fft_vals = np.abs(np.fft.rfft(values - np.mean(values))) ** 2
    freqs    = np.fft.rfftfreq(n, d=1.0)
    with np.errstate(divide="ignore"):
        periods = np.where(freqs > 0, 1.0 / freqs, np.nan)
    mask = (periods >= min_period) & (periods <= max_period)
    return periods[mask], fft_vals[mask]


def dominant_frequency(
    times: np.ndarray,
    values: np.ndarray,
    min_period: float = 3,
    max_period: float = 200,
) -> tuple[float, float]:
    """
    Returns (dominant_period_bars, normalised_power).
    normalised_power in [0, 1] — closer to 1 = stronger cycle.
    """
    periods, powers = _lomb_scargle_spectrum(times, values, min_period, max_period)
    if len(powers) == 0 or np.all(np.isnan(powers)):
        return np.nan, 0.0

    peak_idx  = int(np.nanargmax(powers))
    dom_period = float(periods[peak_idx])
    norm_power = float(powers[peak_idx] / (np.nansum(powers) + 1e-10))
    return dom_period, norm_power


# ─────────────────────────────────────────────────────────────────────────────
# Rolling cycle detection
# ─────────────────────────────────────────────────────────────────────────────

def compute_dominant_cycle(
    df: pd.DataFrame,
    window: int = 60,
    step: int = 10,
    bars_per_day: float = 6.0,     # H4 = 6 bars/day, D1 = 1, M15 = 96
    min_period_days: float = 3,
    max_period_days: float = 90,
) -> pd.DataFrame:
    """
    Rolling Lomb-Scargle over `window` bars, re-computed every `step` bars.
    Converts dominant period from bars → calendar days.

    Columns added:
      dominant_cycle_days  — dominant period in calendar days
      cycle_strength       — normalised power [0,1]
      cycle_stability      — rolling std of dominant_cycle_days (low = stable)
    """
    df = df.copy()
    n = len(df)

    dom_periods = np.full(n, np.nan)
    dom_powers  = np.full(n, 0.0)

    returns = df["close"].pct_change().fillna(0).values
    times   = np.arange(n, dtype=float)

    min_period_bars = max(3, min_period_days * bars_per_day)
    max_period_bars = min(n // 2, max_period_days * bars_per_day)

    for i in range(window, n, step):
        seg_t = times[i - window: i]
        seg_v = returns[i - window: i]
        if np.std(seg_v) < 1e-10:
            continue
        dom_p, dom_pw = dominant_frequency(seg_t, seg_v, min_period_bars, max_period_bars)
        # Fill forward until next step
        end = min(i + step, n)
        dom_periods[i:end] = dom_p / bars_per_day  # convert to days
        dom_powers[i:end]  = dom_pw

    df["dominant_cycle_days"] = dom_periods
    df["cycle_strength"]      = dom_powers

    # Stability: rolling std of dominant cycle days (lower = more stable cycle)
    df["cycle_stability"] = (
        pd.Series(dom_periods, index=df.index)
        .rolling(window=max(5, step * 3), min_periods=2)
        .std()
    )

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Phase offset — decay monitor for Playbook 3
# ─────────────────────────────────────────────────────────────────────────────

def compute_phase_offset(
    df: pd.DataFrame,
    baseline_cycle_days: Optional[float] = None,
    tolerance_pct: float = 0.20,
) -> pd.DataFrame:
    """
    Computes phase_offset: how much the current dominant cycle deviates
    from the baseline (backtest-calibrated) cycle period.

    If |phase_offset| > tolerance_pct of baseline_cycle_days → decay_alert = True.

    Columns added: phase_offset, frequency_drift_alert
    """
    df = df.copy()
    if "dominant_cycle_days" not in df.columns:
        df["phase_offset"]          = np.nan
        df["frequency_drift_alert"] = False
        return df

    if baseline_cycle_days is None:
        # Use the median of first half as baseline
        half = len(df) // 2
        baseline = df["dominant_cycle_days"].iloc[:half].median()
    else:
        baseline = baseline_cycle_days

    df["phase_offset"] = df["dominant_cycle_days"] - baseline
    tolerance = tolerance_pct * baseline if baseline and not np.isnan(baseline) else np.nan
    df["frequency_drift_alert"] = df["phase_offset"].abs() > tolerance

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Regime tag from cycle
# ─────────────────────────────────────────────────────────────────────────────

def classify_cycle_regime(df: pd.DataFrame, strength_threshold: float = 0.15) -> pd.Series:
    """
    Tags cycle-vs-trend regime based on cycle_strength.
    cycle_strength > threshold → Cycle-Dominant
    else → Trend-Dominant or Mixed (defers to Hurst)
    """
    if "cycle_strength" not in df.columns:
        return pd.Series("Mixed", index=df.index, name="cycle_regime")

    regime = pd.Series("Trend-Dominant", index=df.index, name="cycle_regime")
    regime[df["cycle_strength"] > strength_threshold] = "Cycle-Dominant"
    regime[
        (df["cycle_strength"] > strength_threshold * 0.5) &
        (df["cycle_strength"] <= strength_threshold)
    ] = "Mixed"
    return regime


# ─────────────────────────────────────────────────────────────────────────────
# Master function
# ─────────────────────────────────────────────────────────────────────────────

def compute_cycle_features(
    df: pd.DataFrame,
    timeframe: str = "H4",
    baseline_cycle_days: Optional[float] = None,
) -> pd.DataFrame:
    """
    Runs full cycle detection pipeline.
    Returns df enriched with cycle columns.

    bars_per_day depends on timeframe:
      D1=1, H4=6, H1=24, M15=96, M5=288
    """
    bars_per_day_map = {
        "D1": 1.0, "W1": 0.2,
        "H4": 6.0, "H1": 24.0,
        "M30": 48.0, "M15": 96.0, "M5": 288.0, "M1": 1440.0,
    }
    bpd = bars_per_day_map.get(timeframe.upper(), 6.0)

    if len(df) < 30:
        logger.warning(f"Insufficient bars ({len(df)}) for cycle detection — skipping")
        df["dominant_cycle_days"]  = np.nan
        df["cycle_strength"]       = 0.0
        df["cycle_stability"]      = np.nan
        df["phase_offset"]         = np.nan
        df["frequency_drift_alert"] = False
        df["cycle_regime"]         = "Undefined"
        return df

    df = compute_dominant_cycle(df, bars_per_day=bpd)
    df = compute_phase_offset(df, baseline_cycle_days)
    df["cycle_regime"] = classify_cycle_regime(df)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.features.data_ingestion import ingest
    df = ingest("gold", "D1")
    df = compute_cycle_features(df, timeframe="D1")
    cols = ["timestamp_utc", "close", "dominant_cycle_days", "cycle_strength",
            "cycle_stability", "frequency_drift_alert", "cycle_regime"]
    print(df[cols].tail(15).to_string())
