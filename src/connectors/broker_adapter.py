"""
src/connectors/broker_adapter.py
==================================
Abstract BrokerAdapter interface (Layer D).

All broker connectors (MT5, Alpaca, paper) implement this interface.
The Sentinel and execution layer ONLY interact with this abstraction —
never with a concrete broker directly.

This ensures:
  - Broker-agnostic signal routing
  - Safe paper/live mode toggle
  - Uniform slippage and position tracking
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Shared data contracts
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class OrderRequest:
    symbol:      str
    direction:   str          # "buy" | "sell"
    order_type:  str          # "market" | "limit" | "stop" | "stop_limit"
    volume:      float        # lot size
    price:       Optional[float] = None   # required for limit/stop
    sl:          Optional[float] = None
    tp:          Optional[float] = None
    comment:     str = ""
    magic:       int = 20250430          # strategy identifier


@dataclass
class OrderResult:
    success:    bool
    ticket:     Optional[int]  = None
    fill_price: Optional[float] = None
    volume:     Optional[float] = None
    error:      Optional[str]  = None
    timestamp:  datetime       = field(default_factory=datetime.utcnow)


@dataclass
class Position:
    ticket:    int
    symbol:    str
    direction: str            # "long" | "short"
    volume:    float
    open_price: float
    sl:        Optional[float]
    tp:        Optional[float]
    profit:    float
    open_time: datetime


@dataclass
class AccountInfo:
    balance:  float
    equity:   float
    margin:   float
    free_margin: float
    leverage: int
    currency: str


# ─────────────────────────────────────────────────────────────────────────────
# Abstract interface
# ─────────────────────────────────────────────────────────────────────────────

class BrokerAdapter(ABC):
    """Abstract base for all broker connectors."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Broker identifier string."""

    @abstractmethod
    def connect(self) -> bool:
        """Establish broker connection. Returns True on success."""

    @abstractmethod
    def disconnect(self) -> None:
        """Clean disconnect."""

    @abstractmethod
    def is_connected(self) -> bool:
        """Return current connection state."""

    @abstractmethod
    def get_account(self) -> AccountInfo:
        """Return current account state."""

    @abstractmethod
    def get_tick(self, symbol: str) -> dict:
        """Return latest tick: {bid, ask, last, timestamp}."""

    @abstractmethod
    def get_bars(self, symbol: str, timeframe: str, count: int = 500) -> list[dict]:
        """Return OHLCV bars as list of dicts."""

    @abstractmethod
    def place_order(self, req: OrderRequest) -> OrderResult:
        """Place an order. Returns OrderResult."""

    @abstractmethod
    def modify_sl_tp(self, ticket: int, sl: float, tp: float) -> bool:
        """Modify SL/TP of an open position."""

    @abstractmethod
    def close_position(self, ticket: int, volume: Optional[float] = None) -> bool:
        """Close position fully or partially (volume=None → full close)."""

    @abstractmethod
    def cancel_order(self, ticket: int) -> bool:
        """Cancel a pending order."""

    @abstractmethod
    def get_positions(self) -> list[Position]:
        """Return all open positions."""

    @abstractmethod
    def get_history(self, from_date: datetime, to_date: datetime) -> list[dict]:
        """Return closed trade history."""
