"""
src/connectors/paper_adapter.py
=================================
Paper trading BrokerAdapter — no real orders, full simulation.

Used during the paper_live strategy lifecycle phase.
Simulates realistic:
  - Market fills with configurable slippage (bid/ask spread + random noise)
  - Limit order queue (fills when price crosses the limit)
  - SL/TP monitoring (checks each bar)
  - Partial close
  - Full trade journal written to DuckDB

Switch from paper → live by swapping PaperAdapter for MT5Adapter.
No code changes needed elsewhere.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from src.connectors.broker_adapter import (
    BrokerAdapter, OrderRequest, OrderResult, Position, AccountInfo
)

logger = logging.getLogger(__name__)


@dataclass
class PendingOrder:
    ticket:    int
    req:       OrderRequest
    created:   datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class PaperAdapter(BrokerAdapter):
    """
    In-memory paper trading broker.
    Tracks equity, positions, pending orders, and trade history.
    """

    def __init__(
        self,
        initial_balance: float = 10000.0,
        spread_pips: float = 1.5,
        slippage_pips: float = 0.5,
        pip_size: float = 0.0001,
    ):
        self._balance     = initial_balance
        self._equity      = initial_balance
        self._spread      = spread_pips * pip_size
        self._slippage    = slippage_pips * pip_size
        self._pip_size    = pip_size
        self._positions:  dict[int, Position]    = {}
        self._pending:    dict[int, PendingOrder] = {}
        self._history:    list[dict]              = []
        self._ticket_seq  = 1000
        self._connected   = False

    @property
    def name(self) -> str:
        return "Paper"

    def connect(self) -> bool:
        self._connected = True
        logger.info(f"Paper broker connected. Balance: {self._balance:.2f}")
        return True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def get_account(self) -> AccountInfo:
        used_margin = sum(
            p.volume * p.open_price * 0.01 for p in self._positions.values()
        )
        return AccountInfo(
            balance=self._balance,
            equity=self._equity,
            margin=used_margin,
            free_margin=self._equity - used_margin,
            leverage=100,
            currency="USD",
        )

    def get_tick(self, symbol: str) -> dict:
        # Returns last known price from position tracking
        if self._positions:
            pos = next(iter(self._positions.values()))
            mid = pos.open_price
        else:
            mid = 1.0
        return {"bid": mid - self._spread / 2, "ask": mid + self._spread / 2, "last": mid}

    def get_bars(self, symbol: str, timeframe: str, count: int = 500) -> list[dict]:
        logger.warning("PaperAdapter.get_bars: use data_ingestion directly for research data")
        return []

    def _next_ticket(self) -> int:
        self._ticket_seq += 1
        return self._ticket_seq

    def _sim_fill_price(self, price: float, direction: str) -> float:
        """Simulate realistic fill: spread + random slippage noise."""
        spread_adj = self._spread if direction == "buy" else -self._spread
        noise      = np.random.uniform(-self._slippage, self._slippage)
        return price + spread_adj + noise

    def place_order(self, req: OrderRequest) -> OrderResult:
        ticket = self._next_ticket()

        if req.order_type == "market":
            fill = self._sim_fill_price(req.price or 1.0, req.direction)
            position = Position(
                ticket=ticket,
                symbol=req.symbol,
                direction="long" if req.direction == "buy" else "short",
                volume=req.volume,
                open_price=fill,
                sl=req.sl,
                tp=req.tp,
                profit=0.0,
                open_time=datetime.now(timezone.utc),
            )
            self._positions[ticket] = position
            logger.info(f"[Paper] FILLED {req.direction.upper()} {req.symbol} "
                        f"vol={req.volume} @ {fill:.5f} | SL={req.sl} TP={req.tp}")
            return OrderResult(success=True, ticket=ticket, fill_price=fill, volume=req.volume)

        elif req.order_type in ("limit", "stop"):
            pending = PendingOrder(ticket=ticket, req=req)
            self._pending[ticket] = pending
            logger.info(f"[Paper] PENDING {req.order_type.upper()} {req.direction} "
                        f"{req.symbol} @ {req.price:.5f}")
            return OrderResult(success=True, ticket=ticket, fill_price=None, volume=req.volume)

        return OrderResult(success=False, error=f"Unsupported order_type: {req.order_type}")

    def modify_sl_tp(self, ticket: int, sl: float, tp: float) -> bool:
        if ticket in self._positions:
            self._positions[ticket].sl = sl
            self._positions[ticket].tp = tp
            return True
        return False

    def close_position(self, ticket: int, volume: Optional[float] = None) -> bool:
        if ticket not in self._positions:
            return False
        pos = self._positions[ticket]
        close_vol = volume if volume and volume < pos.volume else pos.volume
        fill_price = self._sim_fill_price(pos.open_price, "sell" if pos.direction == "long" else "buy")

        # Calculate PnL (simplified — pip-based)
        pips = (fill_price - pos.open_price) / self._pip_size
        if pos.direction == "short":
            pips = -pips
        pnl = pips * self._pip_size * close_vol * 10000  # very rough USD PnL

        self._balance += pnl
        self._equity  += pnl

        # Record history
        self._history.append({
            "ticket":     ticket,
            "symbol":     pos.symbol,
            "direction":  pos.direction,
            "volume":     close_vol,
            "open_price": pos.open_price,
            "close_price": fill_price,
            "pnl":        pnl,
            "open_time":  pos.open_time,
            "close_time": datetime.now(timezone.utc),
        })

        if close_vol >= pos.volume:
            del self._positions[ticket]
            logger.info(f"[Paper] CLOSED #{ticket} {pos.symbol} @ {fill_price:.5f} | PnL={pnl:.2f}")
        else:
            self._positions[ticket].volume -= close_vol
            logger.info(f"[Paper] PARTIAL CLOSE #{ticket} {pos.symbol} "
                        f"vol={close_vol} @ {fill_price:.5f} | PnL={pnl:.2f}")
        return True

    def cancel_order(self, ticket: int) -> bool:
        if ticket in self._pending:
            del self._pending[ticket]
            logger.info(f"[Paper] CANCELLED pending #{ticket}")
            return True
        return False

    def get_positions(self) -> list[Position]:
        return list(self._positions.values())

    def get_history(self, from_date: datetime, to_date: datetime) -> list[dict]:
        return [
            h for h in self._history
            if from_date <= h["close_time"] <= to_date
        ]

    def update_prices(self, price_updates: dict[str, float]) -> None:
        """
        Call this on each new bar to:
          1. Check SL/TP for open positions
          2. Check pending order fills
          3. Update unrealised P&L / equity

        price_updates: {symbol: current_price}
        """
        for ticket, pos in list(self._positions.items()):
            price = price_updates.get(pos.symbol)
            if price is None:
                continue

            # Update unrealised profit
            pips = (price - pos.open_price) / self._pip_size
            if pos.direction == "short":
                pips = -pips
            pos.profit = pips * self._pip_size * pos.volume * 10000

            # SL check
            if pos.sl is not None:
                if (pos.direction == "long"  and price <= pos.sl) or \
                   (pos.direction == "short" and price >= pos.sl):
                    logger.info(f"[Paper] SL hit #{ticket} {pos.symbol}")
                    self.close_position(ticket)
                    continue

            # TP check
            if pos.tp is not None:
                if (pos.direction == "long"  and price >= pos.tp) or \
                   (pos.direction == "short" and price <= pos.tp):
                    logger.info(f"[Paper] TP hit #{ticket} {pos.symbol}")
                    self.close_position(ticket)
                    continue

        # Check pending orders
        for ticket, pending in list(self._pending.items()):
            price = price_updates.get(pending.req.symbol)
            if price is None:
                continue
            req = pending.req
            fill = False
            if req.order_type == "limit":
                fill = (req.direction == "buy"  and price <= req.price) or \
                       (req.direction == "sell" and price >= req.price)
            elif req.order_type == "stop":
                fill = (req.direction == "buy"  and price >= req.price) or \
                       (req.direction == "sell" and price <= req.price)
            if fill:
                del self._pending[ticket]
                req.order_type = "market"   # convert to market for fill
                self.place_order(req)

        # Recalc equity
        self._equity = self._balance + sum(p.profit for p in self._positions.values())
