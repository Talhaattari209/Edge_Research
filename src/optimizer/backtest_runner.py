"""
src/optimizer/backtest_runner.py
=================================
VectorBT-based vectorized backtest runner for the 3 setup templates.

Design:
  - Each setup has a `generate_signals(df, params)` function that produces
    entry/exit boolean Series from feature-enriched DataFrames.
  - `run_backtest(signals, prices, params)` applies those signals with
    realistic stop/target logic using VectorBT's Portfolio API.
  - Returns a metrics dict: sharpe, drawdown, n_trades, win_rate, pnl, expectancy.
  - Used by both the Optuna objective function and the walk-forward validator.

MTF signal generation:
  - HTF features (H4/D1) are forward-filled to align with LTF bars (M15/M5).
  - Entry signals are only valid on LTF bars; HTF provides the context filter.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Metrics extraction
# ─────────────────────────────────────────────────────────────────────────────

def _extract_metrics(pf) -> dict[str, float]:
    """Extract standard metrics from a VectorBT Portfolio object."""
    try:
        stats = pf.stats()
        return {
            "sharpe":        float(stats.get("Sharpe Ratio",      0) or 0),
            "sortino":       float(stats.get("Sortino Ratio",     0) or 0),
            "drawdown":      float(stats.get("Max Drawdown [%]",  0) or 0) / 100,
            "n_trades":      int(stats.get("Total Trades",        0) or 0),
            "win_rate":      float(stats.get("Win Rate [%]",      0) or 0) / 100,
            "pnl":           float(stats.get("Total Return [%]",  0) or 0) / 100,
            "calmar":        float(stats.get("Calmar Ratio",      0) or 0),
        }
    except Exception as e:
        logger.warning(f"Metrics extraction failed: {e}")
        return {"sharpe": 0.0, "drawdown": 1.0, "n_trades": 0,
                "win_rate": 0.0, "pnl": 0.0, "calmar": 0.0}


def _compute_expectancy(trades_df: pd.DataFrame) -> float:
    """Expectancy = (win_rate × avg_win) - (loss_rate × avg_loss) in R."""
    if trades_df is None or trades_df.empty:
        return 0.0
    pnl = trades_df.get("pnl_net", trades_df.iloc[:, 0])
    winners = pnl[pnl > 0]
    losers  = pnl[pnl < 0]
    if len(pnl) == 0:
        return 0.0
    wr    = len(winners) / len(pnl)
    lr    = 1 - wr
    avg_w = winners.mean() if len(winners) > 0 else 0
    avg_l = abs(losers.mean()) if len(losers) > 0 else 1e-8
    return wr * avg_w - lr * avg_l


# ─────────────────────────────────────────────────────────────────────────────
# Signal generators — one per setup
# ─────────────────────────────────────────────────────────────────────────────

def signals_structural_rebound(df: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.Series, pd.Series]:
    """
    Setup 1: H4 BOS + H4 FVG + M15 Internal Sweep.

    df   — LTF (M15) DataFrame with HTF features merged/forward-filled.
    params — from Optuna trial or YAML config.

    Returns (long_entries, short_entries) as boolean Series.
    """
    entry_level_pct = params.get("entry_level_pct", 0.50)
    price_tol_atr   = params.get("price_tolerance_atr", 0.5)

    # HTF gate: BOS must be present
    htf_long  = df.get("htf_bos_up",   df.get("bos_up",   False))
    htf_short = df.get("htf_bos_down", df.get("bos_down", False))

    # Zone gate: near FVG equilibrium
    fvg_mid  = df.get("fvg_mid",    np.nan)
    atr      = df.get("atr",        0.001)
    near_fvg = (df["close"] - fvg_mid).abs() < (price_tol_atr * atr)

    # Trigger: LTF internal sweep
    ltf_long  = df.get("internal_sweep_bull", False)
    ltf_short = df.get("internal_sweep_bear", False)

    # Regime filter
    regime_ok = df.get("regime_tag", "Low-Vol-Trend").isin(
        ["Low-Vol-Trend", "High-Vol-Trend", "Cycle-Dominant"]
    ) if hasattr(df.get("regime_tag", ""), "isin") else True

    long_entries  = htf_long  & near_fvg & ltf_long  & regime_ok
    short_entries = htf_short & near_fvg & ltf_short & regime_ok

    return long_entries.astype(bool), short_entries.astype(bool)


def signals_regime_shift(df: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.Series, pd.Series]:
    """
    Setup 2: D1 EMA+Hurst + H1 OB Volume + M5 CHoCH.
    df — LTF (M5) DataFrame with HTF features merged/forward-filled.
    """
    hurst_threshold = params.get("hurst_threshold", 0.55)
    vol_z_threshold = params.get("volume_z_threshold", 2.0)
    body_pct        = params.get("displacement_body_pct", 0.70)

    htf_long  = (df["close"] > df.get("ema50", df["close"])) & (df.get("hurst", 0.5) > hurst_threshold)
    ob_long   = df.get("ob_bull", False) & (df.get("ob_volume_z", 0) >= vol_z_threshold)
    choch_up  = df.get("choch_up", False) & (df.get("displacement_pct", 0) >= body_pct)

    htf_short = (df["close"] < df.get("ema50", df["close"])) & (df.get("hurst", 0.5) > hurst_threshold)
    ob_short  = df.get("ob_bear", False) & (df.get("ob_volume_z", 0) >= vol_z_threshold)
    choch_dn  = df.get("choch_down", False) & (df.get("displacement_pct", 0) >= body_pct)

    regime_ok = df.get("regime_tag", "Low-Vol-Trend").isin(
        ["Low-Vol-Trend", "High-Vol-Trend"]
    ) if hasattr(df.get("regime_tag", ""), "isin") else True

    long_entries  = htf_long  & ob_long  & choch_up & regime_ok
    short_entries = htf_short & ob_short & choch_dn & regime_ok
    return long_entries.astype(bool), short_entries.astype(bool)


def signals_session_raid(df: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.Series, pd.Series]:
    """
    Setup 3: Session Liquidity Raid.
    df — M5 DataFrame with session sweep features.
    """
    in_kz       = df.get("in_killzone", False)
    swept_hi    = df.get("swept_asia_high", False) | df.get("swept_pdh", False)
    swept_lo    = df.get("swept_asia_low",  False) | df.get("swept_pdl", False)
    fvg_bear    = df.get("fvg_bear", False)
    fvg_bull    = df.get("fvg_bull", False)

    # Short after high sweep + reverse FVG forms
    short_entries = in_kz & swept_hi & fvg_bear
    # Long after low sweep + reverse FVG forms
    long_entries  = in_kz & swept_lo & fvg_bull
    return long_entries.astype(bool), short_entries.astype(bool)


SIGNAL_GENERATORS = {
    "structural_rebound_v1":    signals_structural_rebound,
    "regime_shift_v1":          signals_regime_shift,
    "session_liquidity_raid_v1": signals_session_raid,
}


# ─────────────────────────────────────────────────────────────────────────────
# Stop / target computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_sl_tp(
    entries: pd.Series,
    prices:  pd.Series,
    atr:     pd.Series,
    direction: str,       # "long" | "short"
    sl_atr_mult:  float = 2.0,
    tp1_rr:       float = 1.5,
    tp2_rr:       float = 2.5,
) -> tuple[pd.Series, pd.Series]:
    """Returns (sl_prices, tp_prices) aligned to entries."""
    risk = sl_atr_mult * atr
    if direction == "long":
        sl = prices - risk
        tp = prices + tp1_rr * risk
    else:
        sl = prices + risk
        tp = prices - tp1_rr * risk
    return sl, tp


# ─────────────────────────────────────────────────────────────────────────────
# Core backtest runner
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest(
    df: pd.DataFrame,
    setup_id: str,
    params: dict[str, Any],
    initial_cash: float = 10000.0,
    fees_pct: float = 0.0002,    # 0.02% per side (typical CFD cost)
    slippage_pct: float = 0.0001,
) -> dict[str, float]:
    """
    Runs a vectorized backtest for a given setup and parameter set.
    Returns metrics dict: sharpe, drawdown, n_trades, win_rate, pnl, expectancy.
    """
    try:
        import vectorbt as vbt   # type: ignore
    except ImportError:
        logger.error("vectorbt not installed — run: pip install vectorbt")
        return {"sharpe": 0.0, "drawdown": 1.0, "n_trades": 0, "win_rate": 0.0,
                "pnl": 0.0, "expectancy": 0.0}

    sig_fn = SIGNAL_GENERATORS.get(setup_id)
    if sig_fn is None:
        raise ValueError(f"No signal generator for setup_id: {setup_id!r}")

    long_entries, short_entries = sig_fn(df, params)
    prices = df["close"]
    atr    = df.get("atr", prices * 0.002)

    sl_atr = params.get("sl_atr_multiplier", 2.0)
    tp_rr  = params.get("tp1_rr_fallback",   1.5)

    # VectorBT Portfolio
    sl_stop = sl_atr * atr / prices       # SL as fraction of price
    tp_stop = tp_rr  * sl_atr * atr / prices   # TP as fraction of price

    try:
        pf_long = vbt.Portfolio.from_signals(
            close=prices,
            entries=long_entries,
            exits=~long_entries,   # exit when signal flips
            sl_stop=sl_stop,
            tp_stop=tp_stop,
            fees=fees_pct,
            slippage=slippage_pct,
            init_cash=initial_cash,
            freq="auto",
        )
        pf_short = vbt.Portfolio.from_signals(
            close=prices,
            entries=short_entries,
            exits=~short_entries,
            short_entries=True,
            sl_stop=sl_stop,
            tp_stop=tp_stop,
            fees=fees_pct,
            slippage=slippage_pct,
            init_cash=initial_cash,
            freq="auto",
        )
        # Combine metrics (simple average weighted by trade count)
        m_long  = _extract_metrics(pf_long)
        m_short = _extract_metrics(pf_short)
        n_l = max(m_long["n_trades"],  1)
        n_s = max(m_short["n_trades"], 1)
        total = n_l + n_s

        combined = {
            "sharpe":    (m_long["sharpe"]   * n_l + m_short["sharpe"]   * n_s) / total,
            "drawdown":  max(m_long["drawdown"], m_short["drawdown"]),
            "n_trades":  total,
            "win_rate":  (m_long["win_rate"] * n_l + m_short["win_rate"] * n_s) / total,
            "pnl":       (m_long["pnl"]      + m_short["pnl"]) / 2,
            "calmar":    (m_long["calmar"]   * n_l + m_short["calmar"]   * n_s) / total,
        }
        combined["expectancy"] = combined["win_rate"] * 1.5 - (1 - combined["win_rate"])
        return combined

    except Exception as e:
        logger.warning(f"VectorBT backtest error ({setup_id}): {e}")
        return {"sharpe": 0.0, "drawdown": 1.0, "n_trades": 0,
                "win_rate": 0.0, "pnl": 0.0, "expectancy": 0.0}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.database.schema import initialise_db
    from src.features.feature_store import run_feature_pipeline
    initialise_db()

    df = run_feature_pipeline("gold", "H4", verbose=False)
    if not df.empty:
        params = {"entry_level_pct": 0.50, "sl_atr_multiplier": 2.0, "tp1_rr_fallback": 1.5}
        metrics = run_backtest(df, "structural_rebound_v1", params)
        print("\nBacktest metrics:")
        for k, v in metrics.items():
            print(f"  {k:15s}: {v:.4f}")
