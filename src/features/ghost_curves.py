"""
src/features/ghost_curves.py
==============================
Ghost Curve baseline artifact generator (Phase 1 — Layer A).

A "Ghost Curve" is the expected performance band for a strategy
based on historical backtest data. The Sentinel compares live equity
against this curve to detect decay (Playbook 8 — Bayesian Alpha Decay).

Produces per setup:
  - Expected return band (mean ± 1σ, mean ± 2σ) by setup + regime
  - Expected MAE/MFE distribution per setup
  - "95th Percentile Confidence Backtest Curve" (used in Playbook 10)
  - Session-relative profit heatmap (time-of-day alpha, Playbook 9)

All artifacts persisted as Parquet in /data/features/ghost_curves/
and cross-referenced in DuckDB optimization_runs table.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import FEAT_DIR

logger = logging.getLogger(__name__)

GHOST_DIR = FEAT_DIR / "ghost_curves"
GHOST_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Expected return band
# ─────────────────────────────────────────────────────────────────────────────

def build_return_band(
    trades: pd.DataFrame,
    setup_id: str,
    group_by: list[str] | None = None,
) -> pd.DataFrame:
    """
    Computes expected return statistics from historical trade records.

    trades must have columns: pnl_r, setup_id, regime_tag (optional), session_tag (optional)
    group_by — list of columns to stratify by (e.g. ["regime_tag", "session_tag"])

    Returns a DataFrame with:
      mean_r, std_r, q05_r, q25_r, q75_r, q95_r, win_rate, n_trades
    per group.
    """
    df = trades[trades["setup_id"] == setup_id].copy() if "setup_id" in trades.columns else trades.copy()

    if df.empty:
        logger.warning(f"No trades for setup_id={setup_id}")
        return pd.DataFrame()

    group_by = group_by or []
    agg = {
        "pnl_r": [
            ("mean_r",    "mean"),
            ("std_r",     "std"),
            ("q05_r",     lambda x: x.quantile(0.05)),
            ("q25_r",     lambda x: x.quantile(0.25)),
            ("q75_r",     lambda x: x.quantile(0.75)),
            ("q95_r",     lambda x: x.quantile(0.95)),
            ("n_trades",  "count"),
        ]
    }

    if group_by:
        valid_groups = [g for g in group_by if g in df.columns]
        result = df.groupby(valid_groups)["pnl_r"].agg(
            mean_r=("mean"), std_r=("std"),
            q05_r=lambda x: x.quantile(0.05),
            q25_r=lambda x: x.quantile(0.25),
            q75_r=lambda x: x.quantile(0.75),
            q95_r=lambda x: x.quantile(0.95),
            n_trades=("count"),
        ).reset_index()
    else:
        r = df["pnl_r"]
        result = pd.DataFrame([{
            "mean_r":    r.mean(),
            "std_r":     r.std(),
            "q05_r":     r.quantile(0.05),
            "q25_r":     r.quantile(0.25),
            "q75_r":     r.quantile(0.75),
            "q95_r":     r.quantile(0.95),
            "n_trades":  len(r),
        }])

    # Win rate
    win_rate_df = df.groupby(group_by)["pnl_r"].apply(lambda x: (x > 0).mean()).reset_index(name="win_rate") if group_by else pd.DataFrame({"win_rate": [(df["pnl_r"] > 0).mean()]})
    if group_by and not win_rate_df.empty:
        result = result.merge(win_rate_df, on=group_by, how="left")
    else:
        result["win_rate"] = win_rate_df["win_rate"].iloc[0] if not win_rate_df.empty else np.nan

    result["setup_id"] = setup_id
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 2. MAE / MFE distribution
# ─────────────────────────────────────────────────────────────────────────────

def build_mae_mfe_distribution(
    trades: pd.DataFrame,
    setup_id: str,
) -> pd.DataFrame:
    """
    Builds MAE/MFE percentile distributions per setup.
    Used by Playbook 5 (MAE/MFE Health) to detect "heat index" drift.

    Returns:
      mae_p50, mae_p75, mae_p90 — adverse excursion percentiles
      mfe_p50, mfe_p75, mfe_p90 — favorable excursion percentiles
      heat_index_mean            — mean(MAE) / mean(MFE) — lower is better
    """
    df = trades[trades["setup_id"] == setup_id].copy() if "setup_id" in trades.columns else trades.copy()
    df = df.dropna(subset=["mae", "mfe"])

    if df.empty:
        logger.warning(f"No MAE/MFE data for {setup_id}")
        return pd.DataFrame()

    result = pd.DataFrame([{
        "setup_id":      setup_id,
        "mae_p50":       df["mae"].abs().quantile(0.50),
        "mae_p75":       df["mae"].abs().quantile(0.75),
        "mae_p90":       df["mae"].abs().quantile(0.90),
        "mfe_p50":       df["mfe"].quantile(0.50),
        "mfe_p75":       df["mfe"].quantile(0.75),
        "mfe_p90":       df["mfe"].quantile(0.90),
        "heat_index":    df["mae"].abs().mean() / (df["mfe"].mean() + 1e-8),
        "n_trades":      len(df),
    }])
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 3. Equity confidence curve (95th percentile ghost curve)
# ─────────────────────────────────────────────────────────────────────────────

def build_ghost_equity_curve(
    trades: pd.DataFrame,
    setup_id: str,
    n_simulations: int = 1000,
    initial_equity: float = 10000.0,
    risk_bps: float = 50.0,
) -> pd.DataFrame:
    """
    Monte Carlo simulation of equity curves from trade PnL_R distribution.
    Returns percentile bands: p5, p25, p50 (median), p75, p95.

    Used by Sentinel v1 (Playbook 8): if live equity falls below p5 curve
    for > 5 consecutive bars → CUSUM failure trigger.
    """
    df = trades[trades["setup_id"] == setup_id].copy() if "setup_id" in trades.columns else trades.copy()

    if len(df) < 10:
        logger.warning(f"Insufficient trades ({len(df)}) for ghost curve simulation")
        return pd.DataFrame()

    pnl_r = df["pnl_r"].dropna().values
    risk  = risk_bps / 10000.0   # fraction of equity per trade
    n_trades = len(pnl_r)

    # Monte Carlo: resample trades with replacement
    rng = np.random.default_rng(42)
    all_curves = np.zeros((n_simulations, n_trades + 1))
    all_curves[:, 0] = initial_equity

    for sim in range(n_simulations):
        sampled = rng.choice(pnl_r, size=n_trades, replace=True)
        equity  = initial_equity
        for t, r in enumerate(sampled):
            equity  = equity * (1 + risk * r)
            all_curves[sim, t + 1] = equity

    # Compute percentile bands
    percentiles = [5, 25, 50, 75, 95]
    result = pd.DataFrame(
        np.percentile(all_curves, percentiles, axis=0).T,
        columns=[f"p{p}" for p in percentiles],
    )
    result.index.name    = "trade_number"
    result["setup_id"]   = setup_id
    result["initial_eq"] = initial_equity
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 4. Session-relative profit heatmap (Playbook 9 — Time-of-Day Alpha)
# ─────────────────────────────────────────────────────────────────────────────

def build_session_heatmap(
    trades: pd.DataFrame,
    setup_id: Optional[str] = None,
) -> pd.DataFrame:
    """
    Builds hour-of-day × day-of-week profit heatmap.
    Reveals "Profit-per-Hour" across 5 years (Playbook 9 research input).

    Expects: entry_time_utc (datetime), pnl_r
    Returns a pivot table: index=hour (0–23), columns=weekday (0=Mon..4=Fri)
    """
    df = trades.copy()
    if setup_id and "setup_id" in df.columns:
        df = df[df["setup_id"] == setup_id]

    df = df.dropna(subset=["entry_time_utc", "pnl_r"])
    if df.empty:
        return pd.DataFrame()

    df["entry_time_utc"] = pd.to_datetime(df["entry_time_utc"], utc=True)
    df["hour"]    = df["entry_time_utc"].dt.hour
    df["weekday"] = df["entry_time_utc"].dt.weekday

    pivot = df.pivot_table(
        values="pnl_r",
        index="hour",
        columns="weekday",
        aggfunc="mean",
    ).round(4)
    pivot.columns = ["Mon", "Tue", "Wed", "Thu", "Fri"][:len(pivot.columns)]
    return pivot


# ─────────────────────────────────────────────────────────────────────────────
# 5. Persist and load ghost curves
# ─────────────────────────────────────────────────────────────────────────────

def save_ghost_curve(df: pd.DataFrame, artifact_name: str) -> Path:
    path = GHOST_DIR / f"{artifact_name}.parquet"
    df.to_parquet(path, index=True, engine="pyarrow")
    logger.info(f"Ghost curve saved: {path}")
    return path


def load_ghost_curve(artifact_name: str) -> pd.DataFrame:
    path = GHOST_DIR / f"{artifact_name}.parquet"
    if not path.exists():
        logger.warning(f"Ghost curve not found: {path}")
        return pd.DataFrame()
    return pd.read_parquet(path)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Master builder — run all artifacts for a setup
# ─────────────────────────────────────────────────────────────────────────────

def build_all_ghost_artifacts(
    trades: pd.DataFrame,
    setup_id: str,
    initial_equity: float = 10000.0,
    risk_bps: float = 50.0,
) -> dict[str, pd.DataFrame]:
    """
    Builds and saves all ghost curve artifacts for a given setup_id.
    Returns a dict of {artifact_name: DataFrame}.
    """
    artifacts = {}

    # Return band (by regime and session)
    rb = build_return_band(trades, setup_id, group_by=["regime_tag", "session_tag"])
    if not rb.empty:
        save_ghost_curve(rb, f"{setup_id}_return_band")
        artifacts["return_band"] = rb

    # MAE/MFE distribution
    mae_mfe = build_mae_mfe_distribution(trades, setup_id)
    if not mae_mfe.empty:
        save_ghost_curve(mae_mfe, f"{setup_id}_mae_mfe")
        artifacts["mae_mfe"] = mae_mfe

    # Ghost equity curve
    ghost = build_ghost_equity_curve(trades, setup_id, initial_equity=initial_equity, risk_bps=risk_bps)
    if not ghost.empty:
        save_ghost_curve(ghost, f"{setup_id}_equity_curve")
        artifacts["equity_curve"] = ghost

    # Session heatmap
    heatmap = build_session_heatmap(trades, setup_id)
    if not heatmap.empty:
        save_ghost_curve(heatmap, f"{setup_id}_session_heatmap")
        artifacts["session_heatmap"] = heatmap

    logger.info(f"Ghost artifacts built for {setup_id}: {list(artifacts.keys())}")
    return artifacts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Synthetic test
    np.random.seed(42)
    n = 200
    test_trades = pd.DataFrame({
        "setup_id":      ["structural_rebound_v1"] * n,
        "pnl_r":         np.random.normal(0.35, 1.1, n),
        "mae":           np.random.uniform(-1.5, 0, n),
        "mfe":           np.random.uniform(0, 3.0, n),
        "regime_tag":    np.random.choice(["Low-Vol-Trend", "High-Vol-Trend"], n),
        "session_tag":   np.random.choice(["london", "ny", "asia"], n),
        "entry_time_utc": pd.date_range("2024-01-01", periods=n, freq="4H", tz="UTC"),
    })
    artifacts = build_all_ghost_artifacts(test_trades, "structural_rebound_v1")
    for name, df in artifacts.items():
        print(f"\n{name}:\n{df.head(3)}")
