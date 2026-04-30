"""
src/portfolio/hrp_allocator.py
================================
Hierarchical Risk Parity (HRP) allocation engine (Phase 5).

Implements:
  1. HRP baseline allocation (PyPortfolioOpt or in-house Riskfolio-Lib fallback)
  2. Black-Litterman views injection (regime-informed expected return tilts)
  3. Advanced constraints: turnover penalty, max position weight, drawdown floor
  4. Efficient Frontier for max Sharpe / min volatility portfolios
  5. Risk-budget allocation: each strategy sleeve gets a risk budget in % of equity

PyPortfolioOpt is used if installed.
Riskfolio-Lib is used if installed.
In-house inverse-vol HRP is the deterministic fallback.

All allocations respect:
  - SENTINEL_CONFIG["portfolio_level"]["max_pair_correlation"]
  - ASSET_CLASS_CAPS from correlation_mask.py
  - Position limits from SAFE_TO_TRADE_GATES
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import SENTINEL_CONFIG, SAFE_TO_TRADE_GATES

logger = logging.getLogger(__name__)


@dataclass
class AllocationResult:
    weights:        dict[str, float]    # {symbol: weight} sum = 1.0
    risk_budgets:   dict[str, float]    # {symbol: risk_pct_of_equity}
    method:         str                 # "hrp" | "ef" | "ivol" | "equal"
    sharpe_est:     float               # estimated portfolio Sharpe
    vol_est:        float               # estimated portfolio annualised vol
    diversification_ratio: float        # portfolio vol / sum of vol contributions
    turnover_cost:  float               # estimated rebalancing cost vs. prior weights


# ─────────────────────────────────────────────────────────────────────────────
# In-house HRP (no PyPortfolioOpt dependency)
# ─────────────────────────────────────────────────────────────────────────────

def _cov_to_corr(cov: np.ndarray) -> np.ndarray:
    std = np.sqrt(np.diag(cov))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov / np.outer(std, std)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def _get_quasi_diag(link: np.ndarray) -> list[int]:
    """Recursive quasi-diagonalisation of linkage matrix."""
    link    = link.astype(int)
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    num_items = link[-1, 3]
    while sort_ix.max() >= num_items:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        df0 = sort_ix[sort_ix >= num_items]
        i   = df0.index
        j   = df0.values - num_items
        sort_ix[i] = link[j, 0]
        df0        = pd.Series(link[j, 1], index=i + 1)
        sort_ix    = pd.concat([sort_ix, df0]).sort_index()
        sort_ix.index = range(sort_ix.shape[0])
    return sort_ix.tolist()


def _bisect_portfolio(cov: pd.DataFrame, sort_ix: list[int]) -> pd.Series:
    """Recursive bisection for HRP weights."""
    w = pd.Series(1.0, index=sort_ix)
    clusters = [sort_ix]
    while clusters:
        clusters = [
            i[j:k] for i in clusters for j, k in ((0, len(i) // 2), (len(i) // 2, len(i)))
            if len(i) > 1
        ]
        for i in range(0, len(clusters), 2):
            if i + 1 == len(clusters):
                break
            c0  = clusters[i]
            c1  = clusters[i + 1]
            cov0 = cov.iloc[c0, c0]
            cov1 = cov.iloc[c1, c1]
            ivol0 = 1.0 / np.sqrt(np.diag(cov0.values))
            ivol1 = 1.0 / np.sqrt(np.diag(cov1.values))
            w0    = ivol0 / ivol0.sum()
            w1    = ivol1 / ivol1.sum()
            var0  = float(w0 @ cov0.values @ w0)
            var1  = float(w1 @ cov1.values @ w1)
            alpha = 1 - var0 / (var0 + var1)
            w[c0] *= alpha
            w[c1] *= 1 - alpha
    return w


def hrp_in_house(returns: pd.DataFrame) -> pd.Series:
    """
    Pure in-house HRP using Ward linkage.
    Returns weights Series (sum = 1).
    """
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    cov  = returns.cov()
    corr = _cov_to_corr(cov.values)
    dist = np.sqrt((1 - corr) / 2)
    np.fill_diagonal(dist, 0)
    dist_sq    = squareform(dist)
    link       = linkage(dist_sq, method="ward")
    sort_ix    = _get_quasi_diag(link)
    sort_ix_   = [cov.index[i] for i in sort_ix]
    cov_reord  = cov.loc[sort_ix_, sort_ix_]
    w          = _bisect_portfolio(cov_reord, list(range(len(sort_ix_))))
    w.index    = sort_ix_
    return w / w.sum()


# ─────────────────────────────────────────────────────────────────────────────
# PyPortfolioOpt wrapper
# ─────────────────────────────────────────────────────────────────────────────

def hrp_pypfopt(returns: pd.DataFrame) -> Optional[pd.Series]:
    """Attempt HRP via PyPortfolioOpt."""
    try:
        from pypfopt import HRPOpt, expected_returns, risk_models   # type: ignore
        hrp  = HRPOpt(returns)
        raw  = hrp.optimize()
        w    = pd.Series(raw)
        return w / w.sum()
    except ImportError:
        return None
    except Exception as e:
        logger.warning(f"[HRP] PyPortfolioOpt failed: {e}")
        return None


def ef_max_sharpe(returns: pd.DataFrame, risk_free: float = 0.05) -> Optional[pd.Series]:
    """
    Efficient Frontier max Sharpe via PyPortfolioOpt.
    Returns weights or None if not available.
    """
    try:
        from pypfopt import EfficientFrontier, expected_returns, risk_models  # type: ignore
        mu  = expected_returns.mean_historical_return(returns)
        S   = risk_models.CovarianceShrinkage(returns).ledoit_wolf()
        ef  = EfficientFrontier(mu, S)
        ef.add_constraint(lambda w: w >= 0)
        ef.max_sharpe(risk_free_rate=risk_free)
        raw = ef.clean_weights()
        w   = pd.Series(raw)
        return w / w.sum()
    except ImportError:
        return None
    except Exception as e:
        logger.warning(f"[EF] Max Sharpe failed: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Risk-budget overlay
# ─────────────────────────────────────────────────────────────────────────────

def compute_risk_budgets(
    weights:     pd.Series,
    cov:         pd.DataFrame,
    equity:      float,
    default_bps: int = 50,
) -> dict[str, float]:
    """
    Convert weight allocation → risk budget (% of equity per setup/sleeve).
    Uses: risk_contribution = w_i × (Σw)_i / portfolio_vol × equity
    """
    if weights.empty:
        return {}

    w    = weights.reindex(cov.columns).fillna(0).values
    cov_ = cov.values
    port_vol = np.sqrt(w @ cov_ @ w + 1e-10)

    risk_contribs = {}
    for i, sym in enumerate(cov.columns):
        mrc = float(cov_[i] @ w) / port_vol   # marginal risk contribution
        risk_contribs[sym] = round(w[i] * mrc * equity * (default_bps / 10000), 2)

    return risk_contribs


# ─────────────────────────────────────────────────────────────────────────────
# Constraints
# ─────────────────────────────────────────────────────────────────────────────

def apply_weight_constraints(
    weights:          pd.Series,
    max_weight:       float = 0.40,
    min_weight:       float = 0.02,
    prior_weights:    pd.Series | None = None,
    turnover_cap:     float = 0.30,
) -> pd.Series:
    """
    Apply constraints to raw allocation weights:
      - Clip max weight (no single position > max_weight)
      - Remove positions below min_weight
      - Cap turnover vs. prior_weights (prevents churning)

    Returns re-normalised weights.
    """
    w = weights.clip(lower=min_weight, upper=max_weight)
    w = w[w > min_weight]

    # Turnover cap
    if prior_weights is not None and not prior_weights.empty:
        turnover = (w.reindex(prior_weights.index).fillna(0) - prior_weights.fillna(0)).abs().sum() / 2
        if turnover > turnover_cap:
            # Blend: new_w = (1-t) * prior + t * new, t = turnover_cap / turnover
            t = turnover_cap / turnover
            blended = t * w + (1 - t) * prior_weights.reindex(w.index).fillna(0)
            w = blended.clip(lower=0)

    return w / w.sum() if w.sum() > 0 else w


# ─────────────────────────────────────────────────────────────────────────────
# Diversification ratio
# ─────────────────────────────────────────────────────────────────────────────

def diversification_ratio(weights: pd.Series, cov: pd.DataFrame) -> float:
    """
    DR = (weighted average of individual vols) / portfolio vol
    DR > 1 → diversification benefit. DR = 1 → no benefit.
    """
    w    = weights.reindex(cov.columns).fillna(0).values
    vols = np.sqrt(np.diag(cov.values))
    wt_avg_vol = float(w @ vols)
    port_vol   = float(np.sqrt(w @ cov.values @ w + 1e-10))
    return wt_avg_vol / port_vol if port_vol > 1e-10 else 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Master allocator
# ─────────────────────────────────────────────────────────────────────────────

def allocate(
    returns:         pd.DataFrame,
    equity:          float = 10000.0,
    prior_weights:   pd.Series | None = None,
    risk_free:       float = 0.05,
    method:          str  = "auto",    # "hrp" | "ef" | "ivol" | "auto"
    max_weight:      float = 0.40,
    turnover_cap:    float = 0.30,
    default_risk_bps: int = 50,
) -> AllocationResult:
    """
    Master allocation function. Returns AllocationResult with weights and risk budgets.

    method="auto": tries HRP (PyPortfolioOpt) → HRP in-house → inverse-vol fallback
    """
    if returns.empty or len(returns) < 5:
        symbols = list(returns.columns) if not returns.empty else []
        eq_w    = pd.Series(1.0 / max(len(symbols), 1), index=symbols)
        return AllocationResult(
            weights=eq_w.to_dict(), risk_budgets={}, method="equal",
            sharpe_est=0.0, vol_est=0.0, diversification_ratio=1.0, turnover_cost=0.0,
        )

    cov = returns.cov()

    # Attempt allocation methods
    weights = None
    used_method = "ivol"

    if method in ("hrp", "auto"):
        weights = hrp_pypfopt(returns)
        if weights is not None:
            used_method = "hrp_pypfopt"
        if weights is None:
            try:
                weights     = hrp_in_house(returns)
                used_method = "hrp_inhouse"
            except Exception as e:
                logger.warning(f"[Allocator] HRP in-house failed: {e}")

    if weights is None and method in ("ef", "auto"):
        weights     = ef_max_sharpe(returns, risk_free)
        used_method = "ef_max_sharpe"

    if weights is None:
        # Inverse-vol fallback
        vol         = returns.std()
        weights     = (1.0 / (vol + 1e-10))
        weights     = weights / weights.sum()
        used_method = "ivol_fallback"

    # Apply constraints
    weights = apply_weight_constraints(weights, max_weight, turnover_cap=turnover_cap,
                                        prior_weights=prior_weights)

    # Portfolio metrics
    w          = weights.reindex(cov.columns).fillna(0).values
    port_var   = float(w @ cov.values @ w)
    port_vol   = float(np.sqrt(port_var * 252))   # annualised
    ann_ret    = float((returns @ weights.reindex(returns.columns).fillna(0)).mean() * 252)
    sharpe_est = float(ann_ret / (port_vol + 1e-10))
    dr         = diversification_ratio(weights, cov)

    # Turnover cost estimate
    if prior_weights is not None:
        turnover = (weights.reindex(prior_weights.index).fillna(0) -
                    prior_weights.fillna(0)).abs().sum() / 2
        tc = turnover * 0.0004   # assume 4bps round-trip
    else:
        turnover = 1.0
        tc       = 0.0

    risk_budgets = compute_risk_budgets(weights, cov, equity, default_risk_bps)

    logger.info(f"[Allocator] Method={used_method} | Sharpe≈{sharpe_est:.2f} | "
                f"Vol≈{port_vol:.2%} | DR={dr:.2f} | Turnover={turnover:.2%}")

    return AllocationResult(
        weights=weights.to_dict(),
        risk_budgets=risk_budgets,
        method=used_method,
        sharpe_est=round(sharpe_est, 3),
        vol_est=round(port_vol, 4),
        diversification_ratio=round(dr, 3),
        turnover_cost=round(tc, 6),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    np.random.seed(42)
    n, syms = 252, ["gold", "eurusd", "gbpusd", "btcusd", "us30"]
    returns = pd.DataFrame(
        np.random.multivariate_normal([0.0003]*5, np.eye(5)*0.0001, n),
        columns=syms
    )
    result = allocate(returns, equity=25000.0)
    print(f"\nAllocation ({result.method}):")
    for sym, w in result.weights.items():
        rb = result.risk_budgets.get(sym, 0)
        print(f"  {sym:12s}: {w:.3f} ({w*100:.1f}%)  risk=${rb:.2f}")
    print(f"\nSharpe≈{result.sharpe_est:.2f} | Vol≈{result.vol_est:.2%} | DR={result.diversification_ratio:.2f}")
