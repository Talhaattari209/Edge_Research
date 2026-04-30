"""
src/portfolio/portfolio_overlay.py
=====================================
Master portfolio overlay (Phase 5 — Layer F).

This is the final pre-execution gate before any order is placed.
The Orchestrator calls portfolio_overlay.check() for every TradeIntent
before routing to the broker adapter.

Full pipeline per new trade intent:
  1. Correlation mask → block if pairwise corr > 0.70
  2. Asset-class cap → block if class exposure breached
  3. Concurrent position limit → block if at max
  4. HRP allocation → compute target weights for all sleeves
  5. Regime scaling → apply regime/drawdown/drift multipliers
  6. De-leverage → apply portfolio correlation factor
  7. Risk budget → compute final risk_bps for this trade
  8. Persist rebalancing state to DuckDB portfolio_state table

All state is written to DuckDB and readable by the Streamlit dashboard.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import SYMBOL_MAP
from src.database.schema import get_connection, now_utc
from src.portfolio.correlation_mask import (
    check_new_entry_mask, compute_returns_correlation,
    compute_deleverage_factor, check_asset_class_cap,
)
from src.portfolio.regime_scaling import scale_portfolio, apply_correlation_deleverage
from src.portfolio.hrp_allocator import allocate

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# DuckDB portfolio_state table
# ─────────────────────────────────────────────────────────────────────────────

_PSTATE_DDL = """
CREATE TABLE IF NOT EXISTS portfolio_state (
    state_id        VARCHAR PRIMARY KEY,
    timestamp_utc   TIMESTAMPTZ NOT NULL,
    symbol          VARCHAR,
    risk_bps        INTEGER,
    hrp_weight      DOUBLE,
    regime_tag      VARCHAR,
    drawdown        DOUBLE,
    correlation_avg DOUBLE,
    deleverage_mult DOUBLE,
    final_mult      DOUBLE,
    block           BOOLEAN,
    block_reason    VARCHAR,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);
"""

def _ensure_portfolio_table() -> None:
    conn = get_connection()
    try:
        conn.execute(_PSTATE_DDL)
        conn.commit()
    finally:
        conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Overlay decision
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class OverlayDecision:
    allowed:         bool
    final_risk_bps:  int
    block_reason:    str = ""
    hrp_weight:      float = 0.0
    regime_mult:     float = 1.0
    drawdown_mult:   float = 1.0
    deleverage_mult: float = 1.0
    correlation_avg: float = 0.0
    details:         dict = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# Portfolio state tracker (in-memory, refreshed each check)
# ─────────────────────────────────────────────────────────────────────────────

class PortfolioOverlay:
    """
    Stateful portfolio overlay. Maintained across the trading session.
    Instantiated once at startup; updated after each trade event.
    """

    def __init__(
        self,
        equity:          float = 10000.0,
        base_risk_bps:   int   = 50,
        hrp_window_bars: int   = 60,
    ):
        self._equity          = equity
        self._base_risk_bps   = base_risk_bps
        self._hrp_window      = hrp_window_bars
        self._open_positions: dict[str, float] = {}   # {symbol: risk_pct}
        self._price_series:   dict[str, pd.Series] = {}
        self._hrp_weights:    dict[str, float] = {}
        self._regime_tags:    dict[str, str] = {}
        self._drawdowns:      dict[str, float] = {}
        self._drift_alerts:   dict[str, int] = {}
        _ensure_portfolio_table()

    def update_price(self, symbol: str, price: float) -> None:
        """Append latest price to the rolling window for correlation computation."""
        if symbol not in self._price_series:
            self._price_series[symbol] = pd.Series(dtype=float)
        s = self._price_series[symbol]
        self._price_series[symbol] = pd.concat(
            [s, pd.Series([price])]
        ).tail(self._hrp_window)

    def update_regime(self, symbol: str, regime_tag: str) -> None:
        self._regime_tags[symbol] = regime_tag

    def update_drawdown(self, symbol: str, dd: float) -> None:
        self._drawdowns[symbol] = dd

    def update_drift(self, symbol: str, n_critical: int) -> None:
        self._drift_alerts[symbol] = n_critical

    def on_trade_open(self, symbol: str, risk_pct: float) -> None:
        self._open_positions[symbol] = risk_pct

    def on_trade_close(self, symbol: str) -> None:
        self._open_positions.pop(symbol, None)

    def refresh_hrp(self, returns_df: pd.DataFrame) -> None:
        """Recompute HRP weights. Call periodically (e.g. daily)."""
        if returns_df.empty or len(returns_df) < 10:
            return
        result = allocate(returns_df, equity=self._equity,
                          default_risk_bps=self._base_risk_bps)
        self._hrp_weights = result.weights
        logger.info(f"[Overlay] HRP weights refreshed: {self._hrp_weights}")

    # ── Main gate ──────────────────────────────────────────────────────────

    def check(
        self,
        candidate_symbol:  str,
        candidate_risk_pct: float | None = None,
    ) -> OverlayDecision:
        """
        Full portfolio gate for a new entry.
        Returns OverlayDecision with allowed=True/False and final_risk_bps.
        """
        base_risk = self._base_risk_bps
        cand_risk = candidate_risk_pct or (base_risk / 10000)

        # ── 1. Correlation mask ────────────────────────────────────────────
        mask = check_new_entry_mask(
            candidate_symbol,
            list(self._open_positions.keys()),
            self._price_series,
            candidate_risk_pct=cand_risk,
            open_risks=self._open_positions,
        )
        if not mask.allowed:
            return OverlayDecision(
                allowed=False, final_risk_bps=0,
                block_reason=mask.block_reason,
            )

        # ── 2. Asset-class cap ─────────────────────────────────────────────
        ok, reason = check_asset_class_cap(
            candidate_symbol, cand_risk, self._open_positions
        )
        if not ok:
            return OverlayDecision(
                allowed=False, final_risk_bps=0, block_reason=reason,
            )

        # ── 3. Regime / drawdown / drift scaling ───────────────────────────
        sleeves = {
            candidate_symbol: {
                "regime_tag":       self._regime_tags.get(candidate_symbol, "Low-Vol-Trend"),
                "current_dd":       self._drawdowns.get(candidate_symbol, 0.0),
                "n_critical_drifts": self._drift_alerts.get(candidate_symbol, 0),
            }
        }
        hrp_weights = {candidate_symbol: self._hrp_weights.get(candidate_symbol, 0.5)}
        scaling = scale_portfolio(sleeves, base_risk_bps=base_risk, hrp_weights=hrp_weights)
        sleeve_decision = scaling[candidate_symbol]

        if sleeve_decision.block:
            return OverlayDecision(
                allowed=False, final_risk_bps=0,
                block_reason=f"Regime/drawdown block: {sleeve_decision.reason}",
                regime_mult=sleeve_decision.regime_mult,
                drawdown_mult=sleeve_decision.drawdown_mult,
            )

        # ── 4. Portfolio correlation de-leverage ───────────────────────────
        corr_result = compute_returns_correlation(self._price_series)
        dl_factor   = compute_deleverage_factor(corr_result.portfolio_avg)

        final_risk  = max(25, int(sleeve_decision.scaled_risk_bps * dl_factor))

        # Persist state
        self._persist_state(
            candidate_symbol, final_risk,
            self._hrp_weights.get(candidate_symbol, 0.5),
            sleeve_decision.regime_mult, sleeve_decision.drawdown_mult,
            dl_factor, corr_result.portfolio_avg,
            sleeve_decision.final_mult * dl_factor,
        )

        return OverlayDecision(
            allowed=True,
            final_risk_bps=final_risk,
            hrp_weight=self._hrp_weights.get(candidate_symbol, 0.5),
            regime_mult=sleeve_decision.regime_mult,
            drawdown_mult=sleeve_decision.drawdown_mult,
            deleverage_mult=dl_factor,
            correlation_avg=corr_result.portfolio_avg,
            details={
                "sleeve_risk_bps": sleeve_decision.scaled_risk_bps,
                "corr_max_pair":   corr_result.max_pair,
                "n_corr_breaches": corr_result.n_breaches,
                "regime_tag":      self._regime_tags.get(candidate_symbol),
            },
        )

    def _persist_state(
        self, symbol, risk_bps, hrp_w, reg_mult, dd_mult, dl_mult, corr_avg, final_mult
    ) -> None:
        conn = get_connection()
        try:
            conn.execute("""
                INSERT OR REPLACE INTO portfolio_state
                    (state_id, timestamp_utc, symbol, risk_bps, hrp_weight,
                     regime_tag, drawdown, correlation_avg, deleverage_mult,
                     final_mult, block, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, [
                str(uuid.uuid4())[:8], now_utc(), symbol, risk_bps, hrp_w,
                self._regime_tags.get(symbol, ""), self._drawdowns.get(symbol, 0),
                corr_avg, dl_mult, final_mult, False, now_utc(),
            ])
            conn.commit()
        except Exception as e:
            logger.error(f"[Overlay] Persist failed: {e}")
        finally:
            conn.close()

    # ── Rebalancing report ─────────────────────────────────────────────────

    def get_portfolio_summary(self) -> dict:
        corr = compute_returns_correlation(self._price_series)
        return {
            "n_open_positions":  len(self._open_positions),
            "open_symbols":      list(self._open_positions.keys()),
            "portfolio_avg_corr": corr.portfolio_avg,
            "max_pair_corr":     corr.max_pair,
            "max_pair_symbols":  corr.max_pair_symbols,
            "n_corr_breaches":   corr.n_breaches,
            "hrp_weights":       self._hrp_weights,
            "deleverage_factor": compute_deleverage_factor(corr.portfolio_avg),
            "total_risk_pct":    sum(self._open_positions.values()),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: standalone portfolio check (for orchestrator integration)
# ─────────────────────────────────────────────────────────────────────────────

_GLOBAL_OVERLAY: Optional[PortfolioOverlay] = None


def get_overlay(equity: float = 10000.0, base_risk_bps: int = 50) -> PortfolioOverlay:
    """Return or create the global PortfolioOverlay singleton."""
    global _GLOBAL_OVERLAY
    if _GLOBAL_OVERLAY is None:
        _GLOBAL_OVERLAY = PortfolioOverlay(equity=equity, base_risk_bps=base_risk_bps)
    return _GLOBAL_OVERLAY


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.database.schema import initialise_db
    initialise_db()

    overlay = PortfolioOverlay(equity=25000.0, base_risk_bps=50)

    # Simulate some open positions with price history
    np.random.seed(42)
    n = 60
    for sym, base in [("gold", 2000), ("eurusd", 1.10), ("gbpusd", 1.25)]:
        prices = pd.Series(np.cumprod(1 + np.random.normal(0, 0.005, n)) * base)
        for p in prices:
            overlay.update_price(sym, p)
        overlay.update_regime(sym, "Low-Vol-Trend")
        overlay.update_drawdown(sym, -0.03)

    # Open gold and eurusd
    overlay.on_trade_open("gold", 0.005)
    overlay.on_trade_open("eurusd", 0.005)

    # Check new entry for gbpusd (likely correlated with eurusd)
    decision = overlay.check("gbpusd")
    print(f"\nOverlay decision for gbpusd:")
    print(f"  Allowed:       {decision.allowed}")
    print(f"  Final risk:    {decision.final_risk_bps}bps")
    print(f"  Block reason:  {decision.block_reason}")
    print(f"  Deleverage:    {decision.deleverage_mult:.2f}")
    print(f"  Regime mult:   {decision.regime_mult:.2f}")
    print(f"\nPortfolio summary:")
    for k, v in overlay.get_portfolio_summary().items():
        print(f"  {k}: {v}")
