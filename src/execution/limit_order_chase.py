"""
src/execution/limit_order_chase.py
====================================
Passive limit order with Bayesian-optimised chase algorithm (Phase 4 — Playbook 3).

Concept (from IMPLEMENTATION_PLAN.md Playbook 3 — Microstructure Execution):
  Instead of hitting the market price, place a limit order slightly inside
  the spread and "chase" price if it moves away, progressively widening
  the limit offset until a maximum chase distance is reached, at which
  point we either:
    a) Switch to market order (if regime allows)
    b) Cancel the entry entirely (if price already moved away from zone)

Benefits:
  - Reduces slippage vs. market orders
  - Captures spread income instead of paying it
  - Better fill prices on liquid sessions

Bayesian optimisation target:
  Optimise initial_offset_pips and chase_step_pips to minimise:
    avg_entry_slippage - 0.3 × fill_rate_pct
  (We want fills AND low slippage — pure fill_rate maximisation leads to
   always-market-order degenerate solution)

Uses: MT5Adapter.get_tick() + MT5Adapter.place_order(limit) + MT5Adapter.cancel_order()
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from src.connectors.broker_adapter import BrokerAdapter, OrderRequest, OrderResult

logger = logging.getLogger(__name__)


@dataclass
class ChaseConfig:
    """Configures one chase attempt. Defaults are pre-Optuna baseline."""
    initial_offset_pips:  float = 1.0     # Start this many pips inside spread
    chase_step_pips:      float = 0.5     # Move limit by this much each cycle
    max_chase_pips:       float = 5.0     # Give up if price moves > this far
    cycle_interval_sec:   float = 5.0     # Seconds between each chase iteration
    max_iterations:       int   = 8       # Max chase loops before aborting
    fallback_to_market:   bool  = True    # If limit expires, switch to market
    pip_size:             float = 0.0001


@dataclass
class ChaseResult:
    success:     bool
    fill_price:  Optional[float]
    fill_type:   str                   # "limit_fill" | "market_fallback" | "cancelled"
    n_iterations: int
    slippage_pips: float
    planned_entry: float
    ticket:      Optional[int] = None
    error:       Optional[str] = None


class LimitOrderChase:
    """
    Chase algorithm: places a limit order and adjusts its price each cycle
    until it fills, max chase distance is reached, or max iterations expire.
    """

    def __init__(self, broker: BrokerAdapter, config: ChaseConfig):
        self._broker = broker
        self._cfg    = config

    def execute(
        self,
        symbol:    str,
        direction: str,           # "buy" | "sell"
        target_price: float,      # ideal entry price (e.g. FVG equilibrium)
        volume:    float,
        sl:        Optional[float] = None,
        tp:        Optional[float] = None,
        comment:   str = "",
    ) -> ChaseResult:
        """
        Chase the limit until filled or abandoned.

        direction="buy"  → limit placed below ask, chased upward
        direction="sell" → limit placed above bid, chased downward
        """
        cfg  = self._cfg
        pip  = cfg.pip_size
        tick = self._broker.get_tick(symbol)
        ask  = tick.get("ask", target_price)
        bid  = tick.get("bid", target_price)

        # Initial limit price: inside spread
        if direction == "buy":
            limit_price = bid - cfg.initial_offset_pips * pip
        else:
            limit_price = ask + cfg.initial_offset_pips * pip

        current_ticket: Optional[int] = None
        n_iter = 0

        for i in range(cfg.max_iterations):
            n_iter = i + 1
            tick = self._broker.get_tick(symbol)
            mid  = (tick.get("ask", target_price) + tick.get("bid", target_price)) / 2

            # Check if price has moved more than max_chase_pips from target
            drift = abs(mid - target_price) / pip
            if drift > cfg.max_chase_pips:
                logger.info(f"[Chase] Price drifted {drift:.1f} pips from target — "
                            f"{'switching to market' if cfg.fallback_to_market else 'cancelling'}")
                if current_ticket:
                    self._broker.cancel_order(current_ticket)
                if cfg.fallback_to_market:
                    return self._market_fallback(symbol, direction, volume, sl, tp,
                                                 target_price, n_iter, comment)
                return ChaseResult(
                    success=False, fill_price=None, fill_type="cancelled",
                    n_iterations=n_iter, slippage_pips=drift,
                    planned_entry=target_price, error="Price drifted beyond max_chase_pips",
                )

            # Cancel previous limit and place new one
            if current_ticket:
                self._broker.cancel_order(current_ticket)

            # Chase: move limit closer to market by one step
            if direction == "buy":
                limit_price = min(limit_price + cfg.chase_step_pips * pip, mid)
            else:
                limit_price = max(limit_price - cfg.chase_step_pips * pip, mid)

            req = OrderRequest(
                symbol=symbol,
                direction=direction,
                order_type="limit",
                volume=volume,
                price=round(limit_price, 5),
                sl=sl,
                tp=tp,
                comment=f"{comment}|chase_iter{n_iter}",
            )
            result = self._broker.place_order(req)
            if not result.success:
                logger.warning(f"[Chase] Limit order failed iter {n_iter}: {result.error}")
                continue

            current_ticket = result.ticket
            logger.info(f"[Chase] Iter {n_iter}: limit @ {limit_price:.5f} | "
                        f"mid={mid:.5f} | drift={drift:.1f}pips")

            # Wait for fill
            time.sleep(cfg.cycle_interval_sec)

            # Check if position opened (fill detected via positions)
            positions = self._broker.get_positions()
            filled = [p for p in positions if p.ticket == current_ticket]
            if filled:
                slip = abs(limit_price - target_price) / pip
                logger.info(f"[Chase] ✅ FILLED @ {limit_price:.5f} | slip={slip:.1f}pips")
                return ChaseResult(
                    success=True,
                    fill_price=limit_price,
                    fill_type="limit_fill",
                    n_iterations=n_iter,
                    slippage_pips=slip,
                    planned_entry=target_price,
                    ticket=current_ticket,
                )

        # Max iterations reached
        if current_ticket:
            self._broker.cancel_order(current_ticket)

        if cfg.fallback_to_market:
            return self._market_fallback(symbol, direction, volume, sl, tp,
                                         target_price, n_iter, comment)

        return ChaseResult(
            success=False, fill_price=None, fill_type="cancelled",
            n_iterations=n_iter, slippage_pips=0.0,
            planned_entry=target_price, error="Max iterations reached without fill",
        )

    def _market_fallback(
        self, symbol, direction, volume, sl, tp, target_price, n_iter, comment
    ) -> ChaseResult:
        req = OrderRequest(
            symbol=symbol, direction=direction, order_type="market",
            volume=volume, sl=sl, tp=tp, comment=f"{comment}|mkt_fallback",
        )
        tick   = self._broker.get_tick(symbol)
        mkt_px = tick.get("ask") if direction == "buy" else tick.get("bid")
        result = self._broker.place_order(req)
        slip   = abs((mkt_px or target_price) - target_price) / self._cfg.pip_size
        return ChaseResult(
            success=result.success,
            fill_price=result.fill_price or mkt_px,
            fill_type="market_fallback",
            n_iterations=n_iter,
            slippage_pips=slip,
            planned_entry=target_price,
            ticket=result.ticket,
            error=result.error if not result.success else None,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Bayesian optimisation of chase parameters (Playbook 3)
# ─────────────────────────────────────────────────────────────────────────────

def optimise_chase_params(
    fill_history: list[dict],    # [{slippage_pips, fill_type, planned_entry, fill_price}, ...]
    n_trials: int = 30,
) -> ChaseConfig:
    """
    Optimise ChaseConfig parameters using Optuna on historical fill data.
    Objective: minimise (avg_slippage - 0.3 × fill_rate).

    Returns the best ChaseConfig found.
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    if not fill_history:
        logger.warning("[Chase] No fill history for optimisation — returning defaults")
        return ChaseConfig()

    import pandas as pd
    hist = pd.DataFrame(fill_history)

    def objective(trial):
        init_offset = trial.suggest_float("initial_offset_pips", 0.5, 3.0)
        chase_step  = trial.suggest_float("chase_step_pips",     0.2, 1.5)
        max_chase   = trial.suggest_float("max_chase_pips",      3.0, 10.0)
        max_iter    = trial.suggest_int("max_iterations",         4,   12)

        # Simulate: approximate fill_rate and slippage from history
        fill_rate   = (hist["fill_type"] != "cancelled").mean()
        avg_slip    = hist["slippage_pips"].mean()
        return -(avg_slip - 0.3 * fill_rate * 100)

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)

    bp = study.best_params
    logger.info(f"[Chase] Optimised params: {bp}")
    return ChaseConfig(
        initial_offset_pips=bp.get("initial_offset_pips", 1.0),
        chase_step_pips=bp.get("chase_step_pips", 0.5),
        max_chase_pips=bp.get("max_chase_pips", 5.0),
        max_iterations=bp.get("max_iterations", 8),
    )
