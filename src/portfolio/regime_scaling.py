"""
src/portfolio/regime_scaling.py
=================================
Regime-aware position scaling (Phase 5).

Implements:
  1. Per-sleeve risk budget scaling based on current regime quality
  2. Drawdown-triggered de-risking across all sleeves simultaneously
  3. Exposure cap enforcement when drift metrics deteriorate
  4. "Goldilocks" regime detection: only full risk allowed in Low-Vol-Trend

Regime risk multipliers (aligned with regime_engine.py):
  Low-Vol-Trend     → 1.00 (full risk)
  High-Vol-Trend    → 0.75 (reduce 25%)
  Cycle-Dominant    → 0.90 (slight reduction)
  Mean-Reversion    → 0.50 (halved)
  Random-Walk       → 0.25 (minimal)
  Choppy            → 0.00 (no new entries)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import numpy as np

from config.settings import SENTINEL_CONFIG

logger = logging.getLogger(__name__)

S_PORT = SENTINEL_CONFIG["portfolio_level"]

# Per-regime risk multipliers (must match regime_engine.py)
REGIME_RISK_MULT: dict[str, float] = {
    "Low-Vol-Trend":   1.00,
    "High-Vol-Trend":  0.75,
    "Cycle-Dominant":  0.90,
    "Mean-Reversion":  0.50,
    "Random-Walk":     0.25,
    "Choppy":          0.00,
    "Undefined":       0.25,
}


@dataclass
class ScalingDecision:
    symbol:          str
    base_risk_bps:   int
    scaled_risk_bps: int
    regime_mult:     float
    drawdown_mult:   float
    drift_mult:      float
    final_mult:      float
    block:           bool        # True if effective risk = 0
    reason:          str


# ─────────────────────────────────────────────────────────────────────────────
# Regime multiplier
# ─────────────────────────────────────────────────────────────────────────────

def get_regime_mult(regime_tag: str) -> float:
    return REGIME_RISK_MULT.get(regime_tag, 0.25)


# ─────────────────────────────────────────────────────────────────────────────
# Drawdown de-risking multiplier
# ─────────────────────────────────────────────────────────────────────────────

def get_drawdown_mult(
    current_dd:    float,    # as negative fraction, e.g. -0.08 = 8% drawdown
    soft_cut_dd:   float = -0.06,
    hard_cut_dd:   float = -0.10,
) -> float:
    """
    Returns a drawdown-based multiplier:
      |DD| < |soft_cut| → 1.0
      |DD| between cuts → 0.50
      |DD| > |hard_cut| → 0.0 (hard stop)
    """
    dd = abs(current_dd)
    if dd < abs(soft_cut_dd):
        return 1.0
    elif dd >= abs(hard_cut_dd):
        return 0.0
    else:
        return 0.50


# ─────────────────────────────────────────────────────────────────────────────
# Drift deterioration multiplier
# ─────────────────────────────────────────────────────────────────────────────

def get_drift_mult(n_critical_drifts: int) -> float:
    """
    Returns a drift-based multiplier:
      0 critical alerts → 1.0
      1 critical alert  → 0.75
      2+ critical alerts → 0.50
    """
    if n_critical_drifts == 0:
        return 1.0
    elif n_critical_drifts == 1:
        return 0.75
    else:
        return 0.50


# ─────────────────────────────────────────────────────────────────────────────
# Per-sleeve scaling
# ─────────────────────────────────────────────────────────────────────────────

def scale_sleeve(
    symbol:              str,
    base_risk_bps:       int,
    regime_tag:          str,
    current_dd:          float,
    n_critical_drifts:   int = 0,
    hard_floor_bps:      int = 25,
) -> ScalingDecision:
    """
    Compute the final effective risk allocation for one sleeve (symbol).

    Multipliers are compounded:
      final_risk = base × regime_mult × drawdown_mult × drift_mult
    Floor: never go below hard_floor_bps unless hard-stopped.
    """
    regime_mult   = get_regime_mult(regime_tag)
    drawdown_mult = get_drawdown_mult(current_dd)
    drift_mult    = get_drift_mult(n_critical_drifts)

    final_mult     = regime_mult * drawdown_mult * drift_mult
    raw_risk       = base_risk_bps * final_mult
    scaled_risk    = max(hard_floor_bps, int(raw_risk)) if final_mult > 0 else 0

    block = (final_mult == 0 or regime_tag == "Choppy")

    reasons = []
    if regime_mult < 1.0:
        reasons.append(f"regime={regime_tag}({regime_mult:.0%})")
    if drawdown_mult < 1.0:
        reasons.append(f"dd_mult={drawdown_mult:.0%}")
    if drift_mult < 1.0:
        reasons.append(f"drift={drift_mult:.0%}")

    return ScalingDecision(
        symbol=symbol,
        base_risk_bps=base_risk_bps,
        scaled_risk_bps=scaled_risk,
        regime_mult=regime_mult,
        drawdown_mult=drawdown_mult,
        drift_mult=drift_mult,
        final_mult=round(final_mult, 4),
        block=block,
        reason=" | ".join(reasons) if reasons else "all_clear",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Portfolio-level regime scaling
# ─────────────────────────────────────────────────────────────────────────────

def scale_portfolio(
    sleeves: dict[str, dict],     # {symbol: {regime_tag, current_dd, n_critical_drifts}}
    base_risk_bps: int = 50,
    hrp_weights: dict[str, float] | None = None,
) -> dict[str, ScalingDecision]:
    """
    Scale all sleeves simultaneously.

    sleeves format:
      {"gold": {"regime_tag": "Low-Vol-Trend", "current_dd": -0.03, "n_critical_drifts": 0}, ...}

    hrp_weights: if provided, scales base_risk_bps proportionally to HRP weights.
    Returns: {symbol: ScalingDecision}
    """
    decisions = {}

    for sym, info in sleeves.items():
        # Adjust base risk by HRP weight if provided
        hrp_w    = hrp_weights.get(sym, 1.0 / len(sleeves)) if hrp_weights else 1.0 / len(sleeves)
        sleeve_base = int(base_risk_bps * hrp_w * len(sleeves))   # normalised to total

        decision = scale_sleeve(
            symbol=sym,
            base_risk_bps=sleeve_base,
            regime_tag=info.get("regime_tag", "Undefined"),
            current_dd=info.get("current_dd", 0.0),
            n_critical_drifts=info.get("n_critical_drifts", 0),
        )
        decisions[sym] = decision
        logger.info(f"[Scaling] {sym}: {decision.base_risk_bps}bps → "
                    f"{decision.scaled_risk_bps}bps | mult={decision.final_mult:.2f} | "
                    f"{'BLOCKED' if decision.block else decision.reason}")

    return decisions


# ─────────────────────────────────────────────────────────────────────────────
# Correlation-adjusted portfolio de-leverage (Playbook 7 integration)
# ─────────────────────────────────────────────────────────────────────────────

def apply_correlation_deleverage(
    decisions:        dict[str, ScalingDecision],
    portfolio_avg_corr: float,
) -> dict[str, ScalingDecision]:
    """
    Apply the portfolio-level de-leverage factor (from correlation_mask.py)
    on top of regime-scaled decisions.
    """
    from src.portfolio.correlation_mask import compute_deleverage_factor
    dl_factor = compute_deleverage_factor(portfolio_avg_corr)

    if dl_factor < 1.0:
        logger.warning(f"[Scaling] Portfolio avg corr={portfolio_avg_corr:.2f} → "
                       f"de-leverage factor={dl_factor:.2f}")

    adjusted = {}
    for sym, dec in decisions.items():
        new_risk = max(25, int(dec.scaled_risk_bps * dl_factor)) if not dec.block else 0
        adjusted[sym] = ScalingDecision(
            symbol=sym,
            base_risk_bps=dec.base_risk_bps,
            scaled_risk_bps=new_risk,
            regime_mult=dec.regime_mult,
            drawdown_mult=dec.drawdown_mult,
            drift_mult=dec.drift_mult * dl_factor,
            final_mult=round(dec.final_mult * dl_factor, 4),
            block=dec.block or (new_risk == 0),
            reason=dec.reason + (f" | corr_dl={dl_factor:.0%}" if dl_factor < 1.0 else ""),
        )
    return adjusted


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sleeves = {
        "gold":   {"regime_tag": "Low-Vol-Trend",  "current_dd": -0.03, "n_critical_drifts": 0},
        "eurusd": {"regime_tag": "High-Vol-Trend", "current_dd": -0.07, "n_critical_drifts": 1},
        "btcusd": {"regime_tag": "Choppy",         "current_dd": -0.12, "n_critical_drifts": 2},
    }
    decisions = scale_portfolio(sleeves, base_risk_bps=50)
    print(f"\nPortfolio scaling:")
    for sym, d in decisions.items():
        print(f"  {sym:10s}: {d.base_risk_bps}bps → {d.scaled_risk_bps}bps | "
              f"{'BLOCKED' if d.block else d.reason}")
