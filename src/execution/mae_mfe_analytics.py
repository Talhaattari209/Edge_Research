"""
src/execution/mae_mfe_analytics.py
====================================
MAE / MFE analytics engine (Phase 4 — Playbook 5: MAE/MFE Health).

Implements:
  1. Bayesian "bail-out" point: optimal early exit given MAE distribution
  2. Time-based exit detection: stalled swings that should be cut early
  3. Heat Index drift alerts: live heat_index degrading vs. backtest baseline
  4. MFE capture ratio: how much of the maximum move we actually captured

Feeds into:
  - Sentinel v1: health score degradation input
  - Ghost curve comparison: is live MAE distribution matching backtest?
  - Diagnostic policy: if heat_index > 1.0 for 5 consecutive trades → decay alert
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class MAEMFEReport:
    setup_id:            str
    n_trades:            int
    # MAE stats (Maximum Adverse Excursion — how far price went against us)
    mae_mean:            float
    mae_p50:             float
    mae_p75:             float
    mae_p90:             float
    # MFE stats (Maximum Favorable Excursion — how far price went in our favour)
    mfe_mean:            float
    mfe_p50:             float
    mfe_p75:             float
    mfe_p90:             float
    # Composite metrics
    heat_index:          float    # mae_mean / mfe_mean — lower = better
    mfe_capture_ratio:   float    # actual pnl / mfe_mean — higher = better
    optimal_bail_r:      float    # R-multiple at which exit > hold expectancy
    # Alerts
    stalled_pct:         float    # % of trades with < 0.5× ATR MFE after N bars
    heat_drift_alert:    bool     # live heat_index > 1.5× backtest heat_index


# ─────────────────────────────────────────────────────────────────────────────
# 1. Core MAE/MFE stats
# ─────────────────────────────────────────────────────────────────────────────

def compute_mae_mfe_stats(trades: pd.DataFrame) -> dict:
    """
    Compute MAE/MFE percentile distributions.
    Expects columns: mae (negative), mfe (positive), pnl_r, holding_bars
    """
    df = trades.dropna(subset=["mae", "mfe"])
    if df.empty:
        return {}

    mae_abs = df["mae"].abs()
    mfe     = df["mfe"].clip(lower=0)

    return {
        "mae_mean": mae_abs.mean(),
        "mae_p50":  mae_abs.quantile(0.50),
        "mae_p75":  mae_abs.quantile(0.75),
        "mae_p90":  mae_abs.quantile(0.90),
        "mfe_mean": mfe.mean(),
        "mfe_p50":  mfe.quantile(0.50),
        "mfe_p75":  mfe.quantile(0.75),
        "mfe_p90":  mfe.quantile(0.90),
        "heat_index":        mae_abs.mean() / (mfe.mean() + 1e-8),
        "mfe_capture_ratio": df["pnl_r"].mean() / (mfe.mean() + 1e-8) if "pnl_r" in df else 0.0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. Bayesian bail-out point
# ─────────────────────────────────────────────────────────────────────────────

def compute_optimal_bail_point(
    trades: pd.DataFrame,
    r_grid: list[float] | None = None,
) -> float:
    """
    Finds the optimal early-exit R-multiple at which expected value of exiting
    exceeds expected value of holding.

    Method: for each candidate bail-out R level, compute:
      E[exit at R] = R × fill_rate(R)
      E[hold]      = mean(pnl_r)
    Return the R where E[exit] > E[hold].

    r_grid — list of candidate bail-out R multiples to test
    """
    if trades.empty or "pnl_r" not in trades.columns or "mfe" not in trades.columns:
        return 1.0

    r_grid = r_grid or [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
    mean_pnl = trades["pnl_r"].mean()

    best_r   = 1.0
    best_ev  = mean_pnl

    for r in r_grid:
        # Trades where MFE reached at least R
        reached = (trades["mfe"] >= r).mean()
        ev_exit = r * reached   # expected value if we always exit at R

        if ev_exit > best_ev:
            best_ev = ev_exit
            best_r  = r

    logger.info(f"[MAE/MFE] Optimal bail-out R: {best_r} (EV={best_ev:.3f} vs hold={mean_pnl:.3f})")
    return best_r


# ─────────────────────────────────────────────────────────────────────────────
# 3. Stalled swing detector (time-based exit)
# ─────────────────────────────────────────────────────────────────────────────

def detect_stalled_trades(
    trades: pd.DataFrame,
    stall_threshold_atr_mult: float = 0.5,
    stall_bars: int = 12,
) -> pd.Series:
    """
    A trade is "stalled" if:
      - holding_bars >= stall_bars (e.g. 12 M15 bars = 3 hours)
      - mfe < stall_threshold_atr_mult × atr (barely moved in our favour)

    Returns a boolean Series (True = stalled).
    Stalled trades should be cut at a time-based exit to free up margin.
    """
    if "holding_bars" not in trades.columns or "mfe" not in trades.columns:
        return pd.Series(False, index=trades.index)

    stall = (
        (trades.get("holding_bars", 0) >= stall_bars) &
        (trades.get("mfe", 0) < stall_threshold_atr_mult * trades.get("atr_at_signal", 1.0))
    )
    stall_pct = stall.mean()
    logger.info(f"[MAE/MFE] Stalled trades: {stall.sum()} ({stall_pct:.1%})")
    return stall


# ─────────────────────────────────────────────────────────────────────────────
# 4. Heat index drift alert
# ─────────────────────────────────────────────────────────────────────────────

def heat_index_drift_alert(
    live_trades:      pd.DataFrame,
    baseline_heat_index: float,
    threshold_mult:   float = 1.5,
    min_trades:       int   = 10,
) -> bool:
    """
    Returns True if live heat_index has degraded beyond threshold_mult × baseline.
    Triggers a Sentinel decay alert.
    """
    if len(live_trades) < min_trades:
        return False

    stats = compute_mae_mfe_stats(live_trades)
    live_heat = stats.get("heat_index", 0)
    alert     = live_heat > baseline_heat_index * threshold_mult

    if alert:
        logger.warning(f"[MAE/MFE] ⚠️  Heat index drift: live={live_heat:.2f} "
                       f"> {threshold_mult}× baseline={baseline_heat_index:.2f}")
    return alert


# ─────────────────────────────────────────────────────────────────────────────
# 5. Master report
# ─────────────────────────────────────────────────────────────────────────────

def build_mae_mfe_report(
    trades:              pd.DataFrame,
    setup_id:            str,
    baseline_heat_index: Optional[float] = None,
) -> MAEMFEReport:
    """
    Full MAE/MFE report for a setup. Computes all metrics and alerts.
    """
    stats      = compute_mae_mfe_stats(trades)
    bail_r     = compute_optimal_bail_point(trades)
    stalled    = detect_stalled_trades(trades)
    heat_alert = heat_index_drift_alert(
        trades, baseline_heat_index or stats.get("heat_index", 0.5)
    )

    rpt = MAEMFEReport(
        setup_id=setup_id,
        n_trades=len(trades),
        mae_mean=stats.get("mae_mean", 0),
        mae_p50=stats.get("mae_p50",  0),
        mae_p75=stats.get("mae_p75",  0),
        mae_p90=stats.get("mae_p90",  0),
        mfe_mean=stats.get("mfe_mean", 0),
        mfe_p50=stats.get("mfe_p50",  0),
        mfe_p75=stats.get("mfe_p75",  0),
        mfe_p90=stats.get("mfe_p90",  0),
        heat_index=stats.get("heat_index",        0),
        mfe_capture_ratio=stats.get("mfe_capture_ratio", 0),
        optimal_bail_r=bail_r,
        stalled_pct=stalled.mean() if len(stalled) > 0 else 0.0,
        heat_drift_alert=heat_alert,
    )

    logger.info(f"[MAE/MFE] {setup_id} | heat={rpt.heat_index:.2f} | "
                f"bail_r={rpt.optimal_bail_r} | stalled={rpt.stalled_pct:.1%} | "
                f"drift_alert={'YES' if rpt.heat_drift_alert else 'NO'}")
    return rpt


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Synthetic test
    np.random.seed(42)
    n = 100
    trades = pd.DataFrame({
        "pnl_r":        np.random.normal(0.3, 1.2, n),
        "mae":          np.random.uniform(-2.0, 0, n),
        "mfe":          np.random.uniform(0, 3.5, n),
        "holding_bars": np.random.randint(3, 50, n),
        "atr_at_signal": 0.5,
    })
    rpt = build_mae_mfe_report(trades, "structural_rebound_v1", baseline_heat_index=0.5)
    print(f"\nMAE/MFE Report:")
    print(f"  Heat index:       {rpt.heat_index:.3f}")
    print(f"  Optimal bail R:   {rpt.optimal_bail_r}")
    print(f"  Stalled %:        {rpt.stalled_pct:.1%}")
    print(f"  Drift alert:      {'⚠️  YES' if rpt.heat_drift_alert else '✅  NO'}")
    print(f"  MFE capture:      {rpt.mfe_capture_ratio:.2f}")
