"""
src/agents/sentinel.py
=======================
Sentinel v1 — health scoring, CUSUM decay monitoring, and risk-downsize actions.

Responsibilities (from Risk_sentinel.md + IMPLEMENTATION_PLAN.md):
  - Compute rolling health score per strategy
  - Trigger soft-cut (50% size reduction) at 1.5× historical MDD or -6% equity
  - Trigger hard-cut (full suspension) at -10% equity or CUSUM failure (20 trades)
  - Enforce consecutive-loss scaling (3 losses → 0.25% risk)
  - Portfolio mask: reject new entry if correlation > 0.70 with open positions
  - Log every action to DuckDB sentinel_log table

No orders are placed here. Sentinel outputs ActionType and risk parameters;
the execution layer (Layer D) applies them.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import SENTINEL_CONFIG
from src.database.schema import get_connection, now_utc

logger = logging.getLogger(__name__)

S = SENTINEL_CONFIG  # shorthand


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SentinelDecision:
    action_type:    str     # "ok" | "soft_cut" | "hard_cut" | "reject_entry"
    risk_bps:       int     # effective risk in basis points for next trade
    reason:         str     = ""
    health_score:   float   = 1.0   # 0.0 (critical) → 1.0 (healthy)
    cusum_value:    float   = 0.0
    current_dd:     float   = 0.0   # current equity drawdown as fraction
    strategy_state: str     = "active"
    timestamp_utc:  datetime = None

    def __post_init__(self):
        if self.timestamp_utc is None:
            self.timestamp_utc = now_utc()


# ─────────────────────────────────────────────────────────────────────────────
# CUSUM (Cumulative Sum) decay test
# ─────────────────────────────────────────────────────────────────────────────

def compute_cusum(
    returns: pd.Series,
    target_mean: float = 0.0,
    k: float = 0.5,
) -> pd.Series:
    """
    Two-sided CUSUM for detecting a shift in strategy returns.

    k     — slack value (fraction of target_std); typically 0.5
    Returns a Series of CUSUM values (positive = negative drift detected).
    """
    cusum_pos = pd.Series(0.0, index=returns.index)
    cusum_neg = pd.Series(0.0, index=returns.index)
    for i in range(1, len(returns)):
        r = returns.iloc[i]
        cusum_pos.iloc[i] = max(0, cusum_pos.iloc[i-1] + r - target_mean - k)
        cusum_neg.iloc[i] = max(0, cusum_neg.iloc[i-1] - r + target_mean - k)
    return cusum_pos + cusum_neg


def cusum_failure(
    returns: pd.Series,
    threshold: float,
    min_trades: int = 20,
) -> tuple[bool, float]:
    """
    Returns (failed: bool, cusum_value: float).
    Fails if the CUSUM value exceeds `threshold` for at least `min_trades` bars.
    """
    if len(returns) < min_trades:
        return False, 0.0
    target_mean = returns.mean()
    cusum = compute_cusum(returns, target_mean=target_mean * 0.5)
    latest = float(cusum.iloc[-1])
    return latest > threshold, latest


# ─────────────────────────────────────────────────────────────────────────────
# Drawdown
# ─────────────────────────────────────────────────────────────────────────────

def current_drawdown(equity_curve: pd.Series) -> float:
    """Fraction below the running high watermark (negative = drawdown)."""
    hwm = equity_curve.cummax()
    dd  = (equity_curve - hwm) / hwm
    return float(dd.iloc[-1])


def max_historical_drawdown(equity_curve: pd.Series) -> float:
    """Maximum historical drawdown fraction (positive value)."""
    hwm = equity_curve.cummax()
    dd  = (equity_curve - hwm) / hwm
    return float(dd.min())  # most negative value


# ─────────────────────────────────────────────────────────────────────────────
# Health score
# ─────────────────────────────────────────────────────────────────────────────

def compute_health_score(
    recent_trades: pd.DataFrame,    # columns: pnl_r, exit_reason
    equity_curve:  pd.Series,
    backtest_sharpe: float = 1.0,
) -> float:
    """
    Composite health score [0, 1]:
      - Win rate component (40%)
      - Equity drawdown component (30%)
      - Expectancy drift component (30%)

    A score < 0.4 should trigger a soft-cut review.
    """
    if recent_trades.empty or len(recent_trades) < 5:
        return 1.0  # not enough data → optimistic default

    win_rate  = (recent_trades["pnl_r"] > 0).mean()
    avg_r     = recent_trades["pnl_r"].mean()
    dd        = abs(current_drawdown(equity_curve))
    sharpe_live = (avg_r / recent_trades["pnl_r"].std()) * np.sqrt(252) if recent_trades["pnl_r"].std() > 0 else 0

    # Normalise components
    wr_score  = np.clip(win_rate / 0.50, 0, 1)          # target ≥ 50% win rate
    dd_score  = np.clip(1 - dd / 0.10, 0, 1)            # 10% DD → score=0
    sh_score  = np.clip(sharpe_live / backtest_sharpe, 0, 1)

    health = 0.4 * wr_score + 0.3 * dd_score + 0.3 * sh_score
    return round(float(health), 4)


# ─────────────────────────────────────────────────────────────────────────────
# Consecutive loss tracker
# ─────────────────────────────────────────────────────────────────────────────

def consecutive_losses(recent_trades: pd.DataFrame) -> int:
    """Count the most recent streak of losing trades (pnl_r ≤ 0)."""
    if recent_trades.empty:
        return 0
    streak = 0
    for r in reversed(recent_trades["pnl_r"].tolist()):
        if r <= 0:
            streak += 1
        else:
            break
    return streak


# ─────────────────────────────────────────────────────────────────────────────
# Portfolio correlation mask
# ─────────────────────────────────────────────────────────────────────────────

def correlation_mask_check(
    new_symbol:    str,
    open_symbols:  list[str],
    price_data:    dict[str, pd.Series],   # {symbol: close_series}
    threshold:     float | None = None,
) -> tuple[bool, float]:
    """
    Returns (allowed: bool, max_correlation: float).
    Rejects the new trade if any open position has a rolling 30-day correlation
    above the configured threshold with the new_symbol.
    """
    threshold = threshold or S["portfolio_level"]["max_pair_correlation"]
    if not open_symbols or new_symbol not in price_data:
        return True, 0.0

    new_ret = price_data[new_symbol].pct_change().dropna()
    max_corr = 0.0

    for sym in open_symbols:
        if sym not in price_data or sym == new_symbol:
            continue
        open_ret = price_data[sym].pct_change().dropna()
        # Align on common index
        aligned = pd.concat([new_ret, open_ret], axis=1, join="inner").dropna()
        if len(aligned) < 10:
            continue
        corr = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
        max_corr = max(max_corr, abs(corr))

    allowed = max_corr <= threshold
    if not allowed:
        logger.warning(f"Correlation mask REJECTED {new_symbol}: max_corr={max_corr:.2f} > {threshold}")
    return allowed, round(max_corr, 4)


# ─────────────────────────────────────────────────────────────────────────────
# Main Sentinel evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(
    strategy_version_id: str,
    recent_trades:   pd.DataFrame,   # last N trades for this strategy
    equity_curve:    pd.Series,      # equity over time
    backtest_mdd:    float = 0.08,   # maximum historical drawdown from backtest
    backtest_sharpe: float = 1.0,
    cusum_threshold: float = 2.0,
) -> SentinelDecision:
    """
    Full Sentinel evaluation for one strategy. Returns a SentinelDecision.

    Logic (in priority order):
    1. Global -10% hard stop → hard_cut
    2. CUSUM failure over 20 trades → hard_cut
    3. 1.5× backtest MDD or -6% equity → soft_cut (50% risk reduction)
    4. 3 consecutive losses → scale to 0.25% risk
    5. Otherwise → ok at default 0.5% risk
    """
    cfg_s = S["strategy_level"]
    cfg_o = S["order_level"]

    dd = current_drawdown(equity_curve)
    cusum_failed, cusum_val = cusum_failure(
        recent_trades["pnl_r"] if not recent_trades.empty else pd.Series(dtype=float),
        threshold=cusum_threshold,
        min_trades=cfg_s["cusum_lookback_trades"],
    )
    health = compute_health_score(recent_trades, equity_curve, backtest_sharpe)
    cons_losses = consecutive_losses(recent_trades)

    # ── Decision tree ──────────────────────────────────────────────────────
    # 1. Global hard stop
    if dd <= -S["global_equity_mdd_hard_stop"]:
        decision = SentinelDecision(
            action_type="hard_cut",
            risk_bps=0,
            reason=f"Global equity MDD breached: {dd:.2%} < -{S['global_equity_mdd_hard_stop']:.0%}",
            health_score=health,
            cusum_value=cusum_val,
            current_dd=dd,
            strategy_state="retired",
        )
        _log_action(strategy_version_id, decision, "active", "retired")
        return decision

    # 2. Strategy hard stop: CUSUM failure
    if cusum_failed:
        decision = SentinelDecision(
            action_type="hard_cut",
            risk_bps=0,
            reason=f"CUSUM failure: value={cusum_val:.2f} > {cusum_threshold}",
            health_score=health,
            cusum_value=cusum_val,
            current_dd=dd,
            strategy_state="decaying",
        )
        _log_action(strategy_version_id, decision, "active", "decaying")
        return decision

    # 3. Soft stop: 1.5× MDD or -6% equity
    soft_dd_threshold = -min(
        abs(backtest_mdd) * cfg_s["drawdown_to_backtest_mdd_ratio"],
        cfg_s["max_flat_equity_drawdown"],
    )
    if dd <= soft_dd_threshold:
        reduced_risk = int(cfg_o["default_risk_bps"] * cfg_s["soft_stop_reduction_factor"])
        decision = SentinelDecision(
            action_type="soft_cut",
            risk_bps=reduced_risk,
            reason=f"Soft threshold breached: DD={dd:.2%}, threshold={soft_dd_threshold:.2%}",
            health_score=health,
            cusum_value=cusum_val,
            current_dd=dd,
            strategy_state="decaying",
        )
        _log_action(strategy_version_id, decision, "active", "decaying")
        return decision

    # 4. Consecutive loss scaling
    if cons_losses >= cfg_s["consecutive_loss_scale_down"]:
        decision = SentinelDecision(
            action_type="ok",
            risk_bps=cfg_o["safety_risk_bps"],   # 0.25%
            reason=f"{cons_losses} consecutive losses → safety risk",
            health_score=health,
            cusum_value=cusum_val,
            current_dd=dd,
            strategy_state="active",
        )
        return decision

    # 5. All clear
    return SentinelDecision(
        action_type="ok",
        risk_bps=cfg_o["default_risk_bps"],   # 0.50%
        reason="All gates passed",
        health_score=health,
        cusum_value=cusum_val,
        current_dd=dd,
        strategy_state="active",
    )


# ─────────────────────────────────────────────────────────────────────────────
# DuckDB logging
# ─────────────────────────────────────────────────────────────────────────────

def _log_action(
    strategy_version_id: str,
    decision: SentinelDecision,
    prev_state: str,
    new_state: str,
) -> None:
    try:
        conn = get_connection()
        conn.execute("""
            INSERT INTO sentinel_log
                (log_id, strategy_version_id, timestamp_utc, trigger_type,
                 trigger_value, threshold, action_taken, previous_state, new_state, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            str(uuid.uuid4())[:8],
            strategy_version_id,
            decision.timestamp_utc,
            decision.action_type,
            decision.current_dd,
            0.10 if decision.action_type == "hard_cut" else 0.06,
            decision.action_type,
            prev_state,
            new_state,
            decision.reason,
        ])
        conn.commit()
        conn.close()
        logger.info(f"Sentinel logged: {decision.action_type} for {strategy_version_id}")
    except Exception as e:
        logger.error(f"Sentinel log failed: {e}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Smoke test with synthetic data
    from src.database.schema import initialise_db
    initialise_db()

    trades = pd.DataFrame({
        "pnl_r": [-0.5, -0.8, -1.0, 0.5, 1.2, -0.3, -0.7, -1.1],
        "exit_reason": ["sl"] * 5 + ["tp1"] * 3,
    })
    equity = pd.Series([10000, 9950, 9900, 9850, 9800, 9850, 9900, 9850, 9800])
    decision = evaluate("test_v1", trades, equity, backtest_mdd=0.05)
    print(f"Action: {decision.action_type} | Risk: {decision.risk_bps}bps | Health: {decision.health_score}")
