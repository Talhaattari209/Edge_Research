"""
src/optimizer/factor_validator.py
==================================
Alphalens factor quality gate (Phase 2 — Layer C2).

Implements Playbook 1 (Factor Significance) gate:
  - Information Coefficient (IC) must be > 0.02
  - IC t-statistic must be > 2.0 (prevent ghost-pattern research)
  - If no factor passes → halt and log (never proceed to backtest)

Adapted for CFD swing trading (not equity long/short):
  - Forward returns are computed over 4, 8, 24 bars (configurable)
  - Factors tested: BOS signal, FVG size, OB volume Z, ATR regime, Hurst

Uses alphalens-reloaded (open-source fork) if available;
falls back to a clean in-house IC computation if not installed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import SAFE_TO_TRADE_GATES

logger = logging.getLogger(__name__)

MIN_IC         = SAFE_TO_TRADE_GATES["factor_min_ic"]
MIN_T_STAT     = SAFE_TO_TRADE_GATES["factor_min_t_stat"]
FORWARD_PERIODS = [4, 8, 24]   # bars ahead


# ─────────────────────────────────────────────────────────────────────────────
# Output dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FactorReport:
    factor_name:    str
    ic_mean:        float
    ic_std:         float
    t_stat:         float
    passed:         bool
    best_horizon:   int       # bar horizon with highest |IC|
    ic_by_horizon:  dict      # {4: ic, 8: ic, 24: ic}
    reason:         str = ""

    def __str__(self) -> str:
        status = "✅ PASS" if self.passed else "❌ FAIL"
        return (f"{status} | {self.factor_name:30s} | "
                f"IC={self.ic_mean:.4f} | t={self.t_stat:.2f} | "
                f"best_horizon={self.best_horizon}bars")


# ─────────────────────────────────────────────────────────────────────────────
# In-house IC computation (no alphalens dependency required)
# ─────────────────────────────────────────────────────────────────────────────

def compute_ic(
    factor: pd.Series,
    prices: pd.Series,
    period: int = 8,
) -> pd.Series:
    """
    Compute rolling Rank Information Coefficient (Spearman) between
    a factor value at bar t and the forward return over `period` bars.

    IC > 0: factor predicts positive returns
    IC < 0: factor has inverse predictive power
    |IC| > 0.02 with t-stat > 2.0 → factor is useful
    """
    fwd_returns = prices.pct_change(period).shift(-period)
    df = pd.DataFrame({"factor": factor, "fwd_ret": fwd_returns}).dropna()

    if len(df) < 30:
        return pd.Series(dtype=float)

    # Rolling 60-bar IC using Spearman rank correlation
    window = min(60, len(df) // 3)
    ic_series = df["factor"].rolling(window).corr(df["fwd_ret"], method="spearman")
    return ic_series.dropna()


def ic_stats(ic_series: pd.Series) -> tuple[float, float, float]:
    """Returns (ic_mean, ic_std, t_stat)."""
    if ic_series.empty or len(ic_series) < 3:
        return 0.0, 1.0, 0.0
    mean = float(ic_series.mean())
    std  = float(ic_series.std()) or 1e-8
    t    = mean / (std / np.sqrt(len(ic_series)))
    return mean, std, float(t)


# ─────────────────────────────────────────────────────────────────────────────
# Try alphalens (best-effort)
# ─────────────────────────────────────────────────────────────────────────────

def _alphalens_ic(
    factor: pd.Series,
    prices: pd.DataFrame,
    periods: list[int],
) -> dict[int, float]:
    """
    Attempt to use alphalens for IC computation.
    Returns {period: ic_mean} or falls back to in-house implementation.
    """
    try:
        import alphalens as al  # type: ignore
        # alphalens expects MultiIndex (date, asset)
        factor_mi = factor.copy()
        factor_mi.index = pd.MultiIndex.from_tuples(
            [(t, "asset") for t in factor.index], names=["date", "asset"]
        )
        prices_al = prices.copy()
        prices_al.columns = ["asset"]

        factor_data = al.utils.get_clean_factor_and_forward_returns(
            factor_mi, prices_al, periods=periods, quantiles=5, max_loss=0.35
        )
        ic = al.performance.factor_information_coefficient(factor_data)
        return {p: float(ic[p].mean()) for p in periods if p in ic.columns}
    except Exception:
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# Validate a single factor
# ─────────────────────────────────────────────────────────────────────────────

def validate_factor(
    factor: pd.Series,
    prices: pd.Series,
    factor_name: str,
    periods: list[int] | None = None,
) -> FactorReport:
    """
    Validates a single factor against the IC / t-stat gates.

    factor  — the raw signal values (numeric Series aligned with prices)
    prices  — close price Series
    Returns FactorReport with pass/fail and full statistics.
    """
    periods = periods or FORWARD_PERIODS
    ic_by_period: dict[int, float] = {}

    for p in periods:
        ic_series = compute_ic(factor, prices, p)
        mean, std, t = ic_stats(ic_series)
        ic_by_period[p] = mean

    # Best horizon by absolute IC
    best_p   = max(ic_by_period, key=lambda x: abs(ic_by_period[x]))
    best_ic  = ic_by_period[best_p]

    # Compute t-stat at best horizon
    ic_series = compute_ic(factor, prices, best_p)
    ic_mean, ic_std, t_stat = ic_stats(ic_series)

    passed = abs(ic_mean) >= MIN_IC and abs(t_stat) >= MIN_T_STAT
    reason = ""
    if abs(ic_mean) < MIN_IC:
        reason = f"IC={ic_mean:.4f} < threshold {MIN_IC}"
    elif abs(t_stat) < MIN_T_STAT:
        reason = f"t-stat={t_stat:.2f} < threshold {MIN_T_STAT}"

    report = FactorReport(
        factor_name=factor_name,
        ic_mean=ic_mean,
        ic_std=ic_std,
        t_stat=t_stat,
        passed=passed,
        best_horizon=best_p,
        ic_by_horizon=ic_by_period,
        reason=reason,
    )
    logger.info(str(report))
    return report


# ─────────────────────────────────────────────────────────────────────────────
# Validate all setup factors
# ─────────────────────────────────────────────────────────────────────────────

def validate_setup_factors(
    df: pd.DataFrame,
    setup_id: str,
    halt_if_none_pass: bool = True,
) -> list[FactorReport]:
    """
    Runs the factor gate for all relevant features in a feature DataFrame.

    Tested factors per setup:
      structural_rebound_v1 → bos_up/down, fvg_bull/bear, fvg_mid distance
      regime_shift_v1       → d1_trending, ob_volume_z, hurst
      session_liquidity_raid_v1 → in_killzone, swept_asia_high/low

    Returns list of FactorReport.
    If halt_if_none_pass=True and no factor passes → raises ValueError.
    """
    prices = df["close"]
    reports: list[FactorReport] = []

    # Map of factor_column → descriptive name
    factor_candidates = {
        # SMC structure
        "bos_up":            "BOS_Bullish",
        "bos_down":          "BOS_Bearish",
        "fvg_bull":          "FVG_Bullish",
        "fvg_bear":          "FVG_Bearish",
        "ob_volume_z":       "OB_Volume_ZScore",
        # Regime
        "garch_vol":         "GARCH_Volatility",
        "hurst":             "Hurst_Exponent",
        "dominant_cycle_days": "Dominant_Cycle_Days",
        # Session
        "in_killzone":       "In_Killzone",
        "swept_asia_high":   "Asia_High_Sweep",
        "swept_pdh":         "PDH_Sweep",
        # ATR
        "atr":               "ATR",
    }

    for col, name in factor_candidates.items():
        if col not in df.columns:
            continue
        factor = pd.to_numeric(df[col], errors="coerce").dropna()
        if factor.std() < 1e-10 or len(factor) < 50:
            logger.debug(f"Skipping {name}: zero variance or insufficient data")
            continue
        # Align with prices
        aligned = factor.reindex(prices.index)
        rpt = validate_factor(aligned, prices, name)
        reports.append(rpt)

    passed = [r for r in reports if r.passed]
    logger.info(f"\n[FactorGate] {setup_id}: {len(passed)}/{len(reports)} factors passed")

    if halt_if_none_pass and len(passed) == 0:
        raise ValueError(
            f"FactorGate HALT: No factor has IC > {MIN_IC} AND t-stat > {MIN_T_STAT} "
            f"for {setup_id}. Do not proceed to backtest — this is a ghost pattern."
        )

    return reports


def print_factor_report(reports: list[FactorReport]) -> None:
    print(f"\n{'═'*70}")
    print(f"  Factor Validation Report  ({len([r for r in reports if r.passed])}/{len(reports)} passed)")
    print(f"{'═'*70}")
    for r in sorted(reports, key=lambda x: abs(x.ic_mean), reverse=True):
        print(f"  {r}")
    print(f"{'═'*70}\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.database.schema import initialise_db
    from src.features.feature_store import run_feature_pipeline
    initialise_db()

    df = run_feature_pipeline("gold", "H4", verbose=False)
    if not df.empty:
        reports = validate_setup_factors(df, "structural_rebound_v1", halt_if_none_pass=False)
        print_factor_report(reports)
