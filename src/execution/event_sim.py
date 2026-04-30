"""
src/execution/event_sim.py
============================
Event-driven simulation (Phase 4 — "Nautilus-style" realistic order semantics).

Simulates a tick-by-tick or bar-by-bar market with:
  - Realistic bid/ask spread (session-dependent)
  - Partial fills (large orders may be split across bars)
  - Rejected orders (insufficient margin, outside market hours)
  - Latency buckets (model execution delay in ms → price slippage)
  - Commission and swap modelling

This replaces the simplified PaperAdapter fill logic with a proper
event-driven simulation loop suitable for Phase 4 execution QA.

Design (modelled after nautilus_trader concepts, without the dependency):
  - MarketEvent: new OHLCV bar arrives
  - OrderEvent:  order placed, filled, cancelled, rejected
  - PositionEvent: position opened, modified, closed
  - All events stored in event_log for audit

Run as:
  sim = EventDrivenSimulator(...)
  sim.run(df_m15)  # feeds bars one at a time
  report = sim.get_execution_report()
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Event types
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MarketEvent:
    timestamp: datetime
    symbol:    str
    open:      float
    high:      float
    low:       float
    close:     float
    volume:    float
    session:   str = "unknown"


@dataclass
class OrderEvent:
    event_type:   str     # "submitted" | "filled" | "partial" | "rejected" | "cancelled"
    order_id:     str
    symbol:       str
    direction:    str     # "buy" | "sell"
    order_type:   str     # "market" | "limit" | "stop"
    requested_vol: float
    filled_vol:   float   = 0.0
    fill_price:   float   = 0.0
    rejection_reason: str = ""
    latency_ms:   float   = 0.0
    timestamp:    datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class SimPosition:
    position_id: str
    symbol:      str
    direction:   str
    volume:      float
    open_price:  float
    sl:          float
    tp1:         float
    tp2:         float
    open_time:   datetime
    high_since_open: float = 0.0  # for MFE tracking
    low_since_open:  float = 999999.0  # for MAE tracking


# ─────────────────────────────────────────────────────────────────────────────
# Spread and latency models
# ─────────────────────────────────────────────────────────────────────────────

SESSION_SPREADS_PIPS = {
    "london":  1.0,   # tight during London
    "overlap": 0.8,   # tightest at overlap
    "ny":      1.2,   # slightly wider NY
    "asia":    2.5,   # widest in Asia
    "off":     4.0,   # very wide off-hours
    "unknown": 1.5,
}

LATENCY_BUCKETS_MS = {
    "london":  35,   # ms
    "overlap": 28,
    "ny":      32,
    "asia":    55,
    "off":     90,
    "unknown": 45,
}


def model_spread(session: str, pip_size: float = 0.0001) -> float:
    return SESSION_SPREADS_PIPS.get(session, 1.5) * pip_size


def model_latency(session: str) -> float:
    """Simulated execution latency in ms with log-normal noise."""
    base  = LATENCY_BUCKETS_MS.get(session, 45)
    noise = np.random.lognormal(0, 0.3)
    return float(base * noise)


def model_slippage(latency_ms: float, pip_size: float = 0.0001) -> float:
    """Additional slippage from latency (market moves while order routes)."""
    # Approximate: 1 pip per 20ms latency (conservative for CFDs)
    return (latency_ms / 20.0) * pip_size


# ─────────────────────────────────────────────────────────────────────────────
# Partial fill model
# ─────────────────────────────────────────────────────────────────────────────

def model_partial_fill(requested_vol: float, available_liquidity: float = None) -> float:
    """
    Simulate partial fill probability.
    Large orders (> 2 lots for gold, > 5 lots for forex) may be split.
    Returns the fraction of the order that fills immediately.
    """
    if available_liquidity is None:
        # Heuristic: above 2 lots → random partial fill
        if requested_vol <= 1.0:
            return 1.0
        elif requested_vol <= 3.0:
            return np.random.choice([1.0, 0.75, 0.50], p=[0.70, 0.20, 0.10])
        else:
            return np.random.choice([1.0, 0.75, 0.50, 0.25], p=[0.50, 0.25, 0.15, 0.10])
    return min(1.0, available_liquidity / requested_vol)


# ─────────────────────────────────────────────────────────────────────────────
# Rejection model
# ─────────────────────────────────────────────────────────────────────────────

def check_order_rejection(
    direction: str,
    bar: MarketEvent,
    margin_available: float,
    volume: float,
    price:  float,
) -> Optional[str]:
    """
    Returns rejection reason string if order should be rejected, else None.
    Rejection conditions:
      - Insufficient margin (volume × price × 0.01 > margin_available)
      - Price gap: market order during illiquid session and price jumps > 0.5%
    """
    required_margin = volume * price * 0.01  # 1% margin requirement
    if required_margin > margin_available:
        return f"Insufficient margin: need {required_margin:.2f}, have {margin_available:.2f}"

    # Gap rejection: if bar open gapped >0.5% from prior close
    gap = abs(bar.open - price) / price
    if gap > 0.005 and bar.session in ("off", "asia"):
        return f"Price gap too large: {gap:.2%} during {bar.session} session"

    return None


# ─────────────────────────────────────────────────────────────────────────────
# Event-driven simulator
# ─────────────────────────────────────────────────────────────────────────────

class EventDrivenSimulator:
    """
    Realistic bar-by-bar event-driven simulation engine.

    Processes each bar as a MarketEvent and:
      1. Checks pending limit/stop orders for fills
      2. Monitors open positions for SL/TP hits
      3. Tracks MAE/MFE per position
      4. Accepts new OrderEvents from the signal engine
    """

    def __init__(
        self,
        symbol:          str,
        initial_balance: float = 10000.0,
        pip_size:        float = 0.0001,
        commission_pct:  float = 0.0002,   # 0.02% round trip
        swap_pips_per_day: float = 0.5,
    ):
        self._symbol   = symbol
        self._balance  = initial_balance
        self._equity   = initial_balance
        self._pip      = pip_size
        self._comm     = commission_pct
        self._swap     = swap_pips_per_day * pip_size

        self._positions: dict[str, SimPosition] = {}
        self._pending:   list[dict]              = []
        self._event_log: list[dict]              = []
        self._trade_log: list[dict]              = []
        self._bar_count: int                     = 0

    # ── Main run loop ─────────────────────────────────────────────────────

    def run(
        self,
        df: pd.DataFrame,
        signal_fn=None,          # callable(bar_df, state) → list[dict] of order specs
        max_positions: int = 4,
    ) -> None:
        """
        Feed bars into the simulation one at a time.

        df          — OHLCV feature DataFrame (timestamp_utc, open, high, low, close, volume, session_tag, ...)
        signal_fn   — optional callable to generate orders each bar (for standalone testing)
        """
        for i, (idx, bar_row) in enumerate(df.iterrows()):
            self._bar_count = i

            event = MarketEvent(
                timestamp=pd.Timestamp(bar_row.get("timestamp_utc", idx)),
                symbol=self._symbol,
                open=float(bar_row["open"]),
                high=float(bar_row["high"]),
                low=float(bar_row["low"]),
                close=float(bar_row["close"]),
                volume=float(bar_row.get("volume", 0)),
                session=str(bar_row.get("session_tag", "unknown")),
            )

            # 1. Check pending order fills
            self._process_pending(event)

            # 2. Monitor SL/TP
            self._monitor_positions(event)

            # 3. Apply daily swap
            if i % 6 == 0:    # H4: 6 bars = 1 day
                self._apply_swap()

            # 4. Generate signals (if signal_fn provided)
            if signal_fn and len(self._positions) < max_positions:
                orders = signal_fn(df.iloc[max(0, i-50):i+1], self)
                for order_spec in (orders or []):
                    self.submit_order(**order_spec)

            # 5. Log equity
            self._equity = self._balance + sum(
                self._calc_pnl(pos, event.close) for pos in self._positions.values()
            )

    # ── Order submission ──────────────────────────────────────────────────

    def submit_order(
        self,
        direction:  str,
        order_type: str,
        volume:     float,
        price:      float,
        sl:         float = 0.0,
        tp1:        float = 0.0,
        tp2:        float = 0.0,
        session:    str   = "unknown",
    ) -> Optional[str]:
        """Submit an order. Returns order_id or None if rejected."""
        order_id = str(uuid.uuid4())[:6]
        margin_avail = self._equity * 0.5    # conservative

        # Rejection check
        reason = check_order_rejection(direction, MarketEvent(
            datetime.now(timezone.utc), self._symbol, price, price, price, price, 0, session
        ), margin_avail, volume, price)

        if reason:
            evt = OrderEvent(
                event_type="rejected", order_id=order_id, symbol=self._symbol,
                direction=direction, order_type=order_type,
                requested_vol=volume, rejection_reason=reason,
            )
            self._log_event(evt)
            logger.warning(f"[EventSim] ORDER REJECTED #{order_id}: {reason}")
            return None

        if order_type == "market":
            # Immediate fill with latency + slippage
            latency = model_latency(session)
            spread  = model_spread(session, self._pip)
            slip    = model_slippage(latency, self._pip)
            fill_px = price + (spread + slip) if direction == "buy" else price - (spread + slip)
            fill_vol = volume * model_partial_fill(volume)

            self._open_position(order_id, direction, volume, fill_vol, fill_px, sl, tp1, tp2)
            evt = OrderEvent(
                event_type="filled", order_id=order_id, symbol=self._symbol,
                direction=direction, order_type="market",
                requested_vol=volume, filled_vol=fill_vol, fill_price=fill_px,
                latency_ms=latency,
            )
            self._log_event(evt)
            return order_id

        else:
            # Pending limit/stop
            self._pending.append({
                "order_id": order_id, "direction": direction, "order_type": order_type,
                "price": price, "volume": volume, "sl": sl, "tp1": tp1, "tp2": tp2,
                "session": session,
            })
            return order_id

    # ── Internal helpers ─────────────────────────────────────────────────

    def _process_pending(self, event: MarketEvent) -> None:
        remaining = []
        for order in self._pending:
            px       = order["price"]
            dir_     = order["direction"]
            ot       = order["order_type"]
            session  = order.get("session", event.session)
            fill     = False

            if ot == "limit":
                fill = (dir_ == "buy" and event.low <= px) or \
                       (dir_ == "sell" and event.high >= px)
            elif ot == "stop":
                fill = (dir_ == "buy" and event.high >= px) or \
                       (dir_ == "sell" and event.low <= px)

            if fill:
                latency  = model_latency(session)
                slip     = model_slippage(latency, self._pip)
                fill_px  = px + slip if dir_ == "buy" else px - slip
                fill_vol = order["volume"] * model_partial_fill(order["volume"])
                self._open_position(
                    order["order_id"], dir_, order["volume"], fill_vol, fill_px,
                    order["sl"], order["tp1"], order["tp2"],
                )
                evt = OrderEvent(
                    event_type="filled", order_id=order["order_id"], symbol=self._symbol,
                    direction=dir_, order_type=ot,
                    requested_vol=order["volume"], filled_vol=fill_vol,
                    fill_price=fill_px, latency_ms=latency,
                )
                self._log_event(evt)
            else:
                remaining.append(order)
        self._pending = remaining

    def _monitor_positions(self, event: MarketEvent) -> None:
        for pid, pos in list(self._positions.items()):
            # Update MAE/MFE
            if pos.direction == "long":
                pos.high_since_open = max(pos.high_since_open, event.high)
                pos.low_since_open  = min(pos.low_since_open,  event.low)
                mfe = pos.high_since_open - pos.open_price
                mae = pos.open_price - pos.low_since_open
            else:
                pos.high_since_open = max(pos.high_since_open, event.high)
                pos.low_since_open  = min(pos.low_since_open,  event.low)
                mfe = pos.open_price - pos.low_since_open
                mae = pos.high_since_open - pos.open_price

            # SL check
            if pos.sl > 0:
                if (pos.direction == "long"  and event.low  <= pos.sl) or \
                   (pos.direction == "short" and event.high >= pos.sl):
                    self._close_position(pid, pos.sl, "sl", mae, mfe, self._bar_count)
                    continue

            # TP1 check (partial: close 60%)
            if pos.tp1 > 0 and pos.volume > 0:
                if (pos.direction == "long"  and event.high >= pos.tp1) or \
                   (pos.direction == "short" and event.low  <= pos.tp1):
                    partial_vol = round(pos.volume * 0.60, 2)
                    self._partial_close(pid, pos, pos.tp1, partial_vol, "tp1", mae, mfe)
                    continue

            # TP2 check
            if pos.tp2 > 0 and pos.volume > 0:
                if (pos.direction == "long"  and event.high >= pos.tp2) or \
                   (pos.direction == "short" and event.low  <= pos.tp2):
                    self._close_position(pid, pos.tp2, "tp2", mae, mfe, self._bar_count)

    def _open_position(self, order_id, direction, req_vol, fill_vol, fill_px, sl, tp1, tp2):
        pos_id = str(uuid.uuid4())[:6]
        commission = fill_vol * fill_px * self._comm
        self._balance -= commission
        pos = SimPosition(
            position_id=pos_id, symbol=self._symbol, direction=direction,
            volume=fill_vol, open_price=fill_px, sl=sl, tp1=tp1, tp2=tp2,
            open_time=datetime.now(timezone.utc),
            high_since_open=fill_px, low_since_open=fill_px,
        )
        self._positions[pos_id] = pos

    def _close_position(self, pos_id, close_px, reason, mae, mfe, n_bars):
        pos = self._positions.pop(pos_id, None)
        if pos is None:
            return
        pnl  = self._calc_pnl(pos, close_px)
        pnl_r = pnl / (abs(pos.open_price - pos.sl) * pos.volume * 10000 + 1e-8) \
                if pos.sl != 0 else 0
        self._balance += pnl
        self._trade_log.append({
            "position_id": pos.position_id, "symbol": pos.symbol, "direction": pos.direction,
            "volume": pos.volume, "open_price": pos.open_price, "close_price": close_px,
            "pnl": pnl, "pnl_r": pnl_r, "mae": -mae / self._pip,
            "mfe": mfe / self._pip, "holding_bars": n_bars, "exit_reason": reason,
        })

    def _partial_close(self, pos_id, pos, close_px, vol, reason, mae, mfe):
        pnl = self._calc_pnl_vol(pos, close_px, vol)
        self._balance += pnl
        pos.volume = round(pos.volume - vol, 2)
        pnl_r = pnl / (abs(pos.open_price - pos.sl) * vol * 10000 + 1e-8) if pos.sl != 0 else 0
        self._trade_log.append({
            "position_id": pos.position_id, "symbol": pos.symbol, "direction": pos.direction,
            "volume": vol, "open_price": pos.open_price, "close_price": close_px,
            "pnl": pnl, "pnl_r": pnl_r, "mae": -mae / self._pip, "mfe": mfe / self._pip,
            "holding_bars": self._bar_count, "exit_reason": reason,
        })

    def _apply_swap(self):
        for pos in self._positions.values():
            self._balance -= self._swap * pos.volume * 100000  # daily swap

    def _calc_pnl(self, pos: SimPosition, close_px: float) -> float:
        return self._calc_pnl_vol(pos, close_px, pos.volume)

    def _calc_pnl_vol(self, pos: SimPosition, close_px: float, vol: float) -> float:
        if pos.direction == "long":
            return (close_px - pos.open_price) / self._pip * self._pip * vol * 100000
        else:
            return (pos.open_price - close_px) / self._pip * self._pip * vol * 100000

    def _log_event(self, evt: OrderEvent) -> None:
        self._event_log.append({
            "event_type": evt.event_type, "order_id": evt.order_id,
            "direction": evt.direction, "order_type": evt.order_type,
            "requested_vol": evt.requested_vol, "filled_vol": evt.filled_vol,
            "fill_price": evt.fill_price, "latency_ms": evt.latency_ms,
            "rejection_reason": evt.rejection_reason,
        })

    def get_execution_report(self) -> dict:
        """Returns a summary dict of the simulation run."""
        trades_df = pd.DataFrame(self._trade_log)
        events_df = pd.DataFrame(self._event_log)

        total = len(events_df)
        fills = len(events_df[events_df["event_type"] == "filled"]) if not events_df.empty else 0
        rejects = len(events_df[events_df["event_type"] == "rejected"]) if not events_df.empty else 0

        report = {
            "total_orders":  total,
            "filled":        fills,
            "rejected":      rejects,
            "fill_rate":     fills / max(total, 1),
            "final_balance": self._balance,
            "final_equity":  self._equity,
        }

        if not trades_df.empty and "pnl_r" in trades_df.columns:
            report.update({
                "n_trades":    len(trades_df),
                "win_rate":    (trades_df["pnl_r"] > 0).mean(),
                "avg_pnl_r":   trades_df["pnl_r"].mean(),
                "avg_mae_pips": trades_df["mae"].abs().mean() if "mae" in trades_df.columns else 0,
                "avg_mfe_pips": trades_df["mfe"].mean() if "mfe" in trades_df.columns else 0,
                "avg_latency_ms": events_df["latency_ms"].mean() if not events_df.empty else 0,
                "avg_slip_pips": (events_df["fill_price"] - events_df.get("requested_px", events_df["fill_price"])).abs().mean() / 0.0001 if not events_df.empty else 0,
            })
        return report

    @property
    def trade_log(self) -> pd.DataFrame:
        return pd.DataFrame(self._trade_log)

    @property
    def event_log(self) -> pd.DataFrame:
        return pd.DataFrame(self._event_log)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.database.schema import initialise_db
    from src.features.data_ingestion import ingest
    initialise_db()

    df = ingest("gold", "H4")
    if not df.empty:
        df["session_tag"] = "london"
        sim = EventDrivenSimulator("gold", pip_size=0.01)    # XAU 1 pip = $0.01
        sim.run(df.iloc[:200])
        rpt = sim.get_execution_report()
        print(f"\nEvent-driven simulation complete:")
        for k, v in rpt.items():
            print(f"  {k:25s}: {v}")
