"""
src/portfolio/correlation_mask.py
====================================
Playbook 7 — Correlation Cluster (Phase 5).

Implements:
  1. Pairwise rolling correlation matrix across all open/pending positions
  2. Portfolio mask: if any pair > 0.70 → block the newer entry
  3. Dynamic de-leveraging: when portfolio avg correlation > 0.80 → reduce
     all sleeves simultaneously by proportional factor
  4. Thematic exposure cap: limits total risk on correlated "themes"
     (e.g. USD-based: EURUSD + USDJPY + GBPUSD → max 2% combined risk)
  5. Per-asset-class exposure cap from SENTINEL_CONFIG

All decisions are deterministic rule-engine outputs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import SENTINEL_CONFIG, SYMBOL_MAP

logger = logging.getLogger(__name__)

S_PORT = SENTINEL_CONFIG["portfolio_level"]
MAX_PAIR_CORR   = S_PORT["max_pair_correlation"]        # 0.70
MAX_THEME_RISK  = S_PORT["max_thematic_exposure_risk"]  # 0.02 (2%)
MAX_CONCURRENT  = S_PORT["max_concurrent_trades"]       # 8


# ─────────────────────────────────────────────────────────────────────────────
# Thematic groupings (correlated buckets)
# ─────────────────────────────────────────────────────────────────────────────

THEMATIC_GROUPS: dict[str, list[str]] = {
    "usd_bloc":      ["eurusd", "gbpusd", "usdjpy", "usdchf", "usdcad", "audusd", "nzdusd"],
    "safe_haven":    ["gold", "usdjpy", "usdchf"],
    "risk_on_crypto":["btcusd", "ethusd"],
    "us_indices":    ["us30", "nas100", "spx500"],
    "eu_indices":    ["ger40", "uk100", "fra40"],
    "commodity":     ["gold", "silver", "oil_wti"],
}


def get_theme(symbol: str) -> list[str]:
    """Returns all themes that include this symbol."""
    return [t for t, syms in THEMATIC_GROUPS.items() if symbol.lower() in syms]


# ─────────────────────────────────────────────────────────────────────────────
# Correlation computation
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CorrelationResult:
    matrix:           pd.DataFrame    # pairwise corr matrix
    max_pair:         float           # highest pairwise correlation
    max_pair_symbols: tuple           # (sym1, sym2) of max pair
    portfolio_avg:    float           # mean off-diagonal correlation
    n_breaches:       int             # pairs > MAX_PAIR_CORR


def compute_returns_correlation(
    price_data: dict[str, pd.Series],
    window:     int = 20,
) -> CorrelationResult:
    """
    Compute rolling pairwise correlation from a dict of price Series.
    Uses the last `window` bars of returns.
    """
    returns = {}
    for sym, prices in price_data.items():
        if len(prices) >= 2:
            returns[sym] = prices.pct_change().dropna().tail(window)

    if len(returns) < 2:
        empty = pd.DataFrame()
        return CorrelationResult(empty, 0.0, ("", ""), 0.0, 0)

    ret_df = pd.DataFrame(returns).dropna()
    if ret_df.empty or len(ret_df) < 5:
        empty = pd.DataFrame()
        return CorrelationResult(empty, 0.0, ("", ""), 0.0, 0)

    corr = ret_df.corr()

    # Extract off-diagonal elements
    mask    = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    upper   = corr.where(pd.DataFrame(mask, index=corr.index, columns=corr.columns))
    flat    = upper.stack()
    max_val = float(flat.abs().max()) if not flat.empty else 0.0
    max_pair = flat.abs().idxmax() if not flat.empty else ("", "")
    avg_corr = float(flat.abs().mean()) if not flat.empty else 0.0
    n_breach = int((flat.abs() > MAX_PAIR_CORR).sum())

    return CorrelationResult(
        matrix=corr,
        max_pair=max_val,
        max_pair_symbols=max_pair,
        portfolio_avg=avg_corr,
        n_breaches=n_breach,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Portfolio mask check (new entry gate)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MaskDecision:
    allowed:         bool
    block_reason:    str = ""
    corr_with:       str = ""
    corr_value:      float = 0.0
    deleverage_pct:  float = 0.0   # 0 = no deleveraging, 0.5 = halve all positions


def check_new_entry_mask(
    candidate_symbol:  str,
    open_symbols:      list[str],
    price_data:        dict[str, pd.Series],
    candidate_risk_pct: float = 0.005,
    open_risks:        dict[str, float] | None = None,
) -> MaskDecision:
    """
    Gate for a new entry. Blocks if:
      a) Max concurrent positions reached
      b) Any existing open position is correlated > MAX_PAIR_CORR with candidate
      c) Adding this trade would push thematic exposure > MAX_THEME_RISK

    Returns MaskDecision with allowed=True/False and reason.
    """
    open_risks = open_risks or {s: 0.005 for s in open_symbols}

    # ── Gate 1: Max concurrent ────────────────────────────────────────────
    if len(open_symbols) >= MAX_CONCURRENT:
        return MaskDecision(
            allowed=False,
            block_reason=f"Max concurrent trades reached ({MAX_CONCURRENT})",
        )

    # ── Gate 2: Pairwise correlation ─────────────────────────────────────
    if candidate_symbol in price_data:
        all_syms = list(set(open_symbols + [candidate_symbol]))
        sub_data = {s: price_data[s] for s in all_syms if s in price_data}
        result   = compute_returns_correlation(sub_data)

        if not result.matrix.empty and candidate_symbol in result.matrix:
            cand_corrs = result.matrix[candidate_symbol].drop(candidate_symbol, errors="ignore")
            for sym, corr_val in cand_corrs.items():
                if abs(corr_val) > MAX_PAIR_CORR:
                    return MaskDecision(
                        allowed=False,
                        block_reason=f"Correlation breach: {candidate_symbol}↔{sym} = {corr_val:.2f} > {MAX_PAIR_CORR}",
                        corr_with=sym,
                        corr_value=corr_val,
                    )

    # ── Gate 3: Thematic exposure ─────────────────────────────────────────
    candidate_themes = get_theme(candidate_symbol)
    for theme in candidate_themes:
        theme_syms    = THEMATIC_GROUPS[theme]
        current_risk  = sum(open_risks.get(s, 0) for s in open_symbols if s in theme_syms)
        total_risk    = current_risk + candidate_risk_pct
        if total_risk > MAX_THEME_RISK:
            return MaskDecision(
                allowed=False,
                block_reason=f"Thematic cap breached: {theme} exposure {total_risk:.2%} > {MAX_THEME_RISK:.2%}",
            )

    return MaskDecision(allowed=True)


# ─────────────────────────────────────────────────────────────────────────────
# Dynamic de-leveraging (portfolio avg correlation → 1.0)
# ─────────────────────────────────────────────────────────────────────────────

def compute_deleverage_factor(
    portfolio_avg_corr:  float,
    warn_threshold:      float = 0.65,
    critical_threshold:  float = 0.80,
) -> float:
    """
    Returns a de-leverage multiplier [0.25, 1.0]:
      corr < warn_threshold → 1.0 (no deleveraging)
      corr in [warn, crit]  → linear scale from 1.0 → 0.50
      corr > crit_threshold → 0.25 (emergency deleveraging)
    """
    if portfolio_avg_corr < warn_threshold:
        return 1.0
    elif portfolio_avg_corr > critical_threshold:
        return 0.25
    else:
        # Linear interpolation
        frac = (portfolio_avg_corr - warn_threshold) / (critical_threshold - warn_threshold)
        return round(1.0 - frac * 0.50, 4)


# ─────────────────────────────────────────────────────────────────────────────
# Asset-class caps
# ─────────────────────────────────────────────────────────────────────────────

ASSET_CLASS_CAPS: dict[str, float] = {
    "forex":     0.06,    # max 6% total equity across all FX positions
    "commodity": 0.04,    # max 4% (gold is volatile)
    "index":     0.04,    # max 4% (correlated instruments)
    "crypto":    0.03,    # max 3% (extreme volatility)
}


def check_asset_class_cap(
    candidate_symbol: str,
    candidate_risk:   float,
    open_risks:       dict[str, float],
) -> tuple[bool, str]:
    """
    Returns (allowed, reason).
    Checks if adding candidate_risk would breach the per-asset-class cap.
    """
    asset_class = SYMBOL_MAP.get(candidate_symbol, {}).get("asset_class", "forex")
    cap         = ASSET_CLASS_CAPS.get(asset_class, 0.06)

    current_class_risk = sum(
        r for sym, r in open_risks.items()
        if SYMBOL_MAP.get(sym, {}).get("asset_class") == asset_class
    )
    if current_class_risk + candidate_risk > cap:
        return False, (f"Asset-class cap: {asset_class} exposure "
                       f"{current_class_risk + candidate_risk:.2%} > {cap:.2%}")
    return True, ""


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Synthetic correlation test
    np.random.seed(42)
    n = 50
    prices = {
        "gold":   pd.Series(np.cumprod(1 + np.random.normal(0, 0.01, n)) * 2000),
        "eurusd": pd.Series(np.cumprod(1 + np.random.normal(0, 0.005, n)) * 1.10),
        "gbpusd": pd.Series(np.cumprod(1 + np.random.normal(0, 0.006, n)) * 1.25),
        "usdjpy": pd.Series(np.cumprod(1 + np.random.normal(0, 0.007, n)) * 150),
        "btcusd": pd.Series(np.cumprod(1 + np.random.normal(0, 0.025, n)) * 60000),
    }

    result = compute_returns_correlation(prices)
    print(f"\nCorrelation matrix:\n{result.matrix.round(3)}")
    print(f"\nMax pair: {result.max_pair_symbols} = {result.max_pair:.3f}")
    print(f"Portfolio avg corr: {result.portfolio_avg:.3f}")
    print(f"Pairs > {MAX_PAIR_CORR}: {result.n_breaches}")

    # Mask check
    decision = check_new_entry_mask("gbpusd", ["eurusd", "gold"], prices)
    print(f"\nNew entry mask (gbpusd): allowed={decision.allowed} | {decision.block_reason}")

    # De-leverage
    factor = compute_deleverage_factor(result.portfolio_avg)
    print(f"De-leverage factor: {factor}")
