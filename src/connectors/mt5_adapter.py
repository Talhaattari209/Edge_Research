"""
src/connectors/mt5_adapter.py
==============================
MT5 BrokerAdapter implementation wrapping the existing mt5_connector.py.

All raw MT5 logic lives in connectors_from_prev_project/connectors/mt5_connector.py.
This adapter translates between our canonical OrderRequest/OrderResult schema
and the MT5 connector's interface, without duplicating any MT5 logic.

Key behaviours:
  - Reads credentials from .env (MT5_LOGIN, MT5_PASSWORD, MT5_SERVER, MT5_PATH)
  - Partial close: close_position(ticket, volume=0.5) → closes 50% of position
  - All order placement routes through place_order() → TRADE_ACTION_DEAL / PENDING
  - Slippage is captured at fill_price vs planned_entry and stored for logging
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv

from src.connectors.broker_adapter import (
    BrokerAdapter, OrderRequest, OrderResult, Position, AccountInfo
)

load_dotenv()
logger = logging.getLogger(__name__)


class MT5Adapter(BrokerAdapter):
    """
    Wraps connectors_from_prev_project/connectors/mt5_connector.py
    behind the BrokerAdapter interface.
    """

    def __init__(self):
        self._connected = False
        self._mt5 = None

    @property
    def name(self) -> str:
        return "MT5"

    def _load_connector(self):
        """Lazy-load the MT5 connector (Windows-only check handled inside)."""
        if self._mt5 is None:
            try:
                import importlib.util, sys
                from pathlib import Path
                root = Path(__file__).resolve().parents[2]
                connector_path = root / "connectors_from_prev_project" / "connectors" / "mt5_connector.py"
                spec   = importlib.util.spec_from_file_location("mt5_connector", connector_path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self._mt5 = module
            except Exception as e:
                logger.error(f"MT5 connector load failed: {e}")
                self._mt5 = None
        return self._mt5

    def connect(self) -> bool:
        mt5 = self._load_connector()
        if mt5 is None:
            return False
        result = mt5.connect()
        if isinstance(result, dict) and result.get("error"):
            logger.error(f"MT5 connect failed: {result['error']}")
            self._connected = False
            return False
        self._connected = True
        logger.info("MT5 connected")
        return True

    def disconnect(self) -> None:
        mt5 = self._load_connector()
        if mt5:
            try:
                mt5.disconnect()
            except Exception:
                pass
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def get_account(self) -> AccountInfo:
        mt5  = self._load_connector()
        info = mt5.get_account() if mt5 else {}
        return AccountInfo(
            balance=info.get("balance", 0),
            equity=info.get("equity",  0),
            margin=info.get("margin",  0),
            free_margin=info.get("free_margin", 0),
            leverage=info.get("leverage", 1),
            currency=info.get("currency", "USD"),
        )

    def get_tick(self, symbol: str) -> dict:
        mt5 = self._load_connector()
        if mt5 is None:
            return {}
        return mt5.get_latest_tick(symbol) or {}

    def get_bars(self, symbol: str, timeframe: str, count: int = 500) -> list[dict]:
        mt5 = self._load_connector()
        if mt5 is None:
            return []
        result = mt5.get_bars(symbol, timeframe, count)
        if isinstance(result, list) and result and "error" in result[0]:
            logger.warning(f"MT5 get_bars error for {symbol}: {result[0]['error']}")
            return []
        return result or []

    def place_order(self, req: OrderRequest) -> OrderResult:
        mt5 = self._load_connector()
        if mt5 is None:
            return OrderResult(success=False, error="MT5 connector not available")

        side = req.direction  # "buy" | "sell"
        order_type_map = {
            "market":     side,
            "limit":      f"{side}_limit",
            "stop":       f"{side}_stop",
            "stop_limit": f"{side}_stop_limit",
        }
        mt5_order_type = order_type_map.get(req.order_type, side)

        try:
            result = mt5.place_order(
                symbol=req.symbol,
                order_type=mt5_order_type,
                volume=req.volume,
                price=req.price,
                sl=req.sl,
                tp=req.tp,
                comment=req.comment,
                magic=req.magic,
            )
        except Exception as e:
            return OrderResult(success=False, error=str(e))

        if isinstance(result, dict) and result.get("error"):
            return OrderResult(success=False, error=result["error"])

        ticket     = result.get("order") or result.get("ticket") if isinstance(result, dict) else None
        fill_price = result.get("price") if isinstance(result, dict) else None
        return OrderResult(success=True, ticket=ticket, fill_price=fill_price, volume=req.volume)

    def modify_sl_tp(self, ticket: int, sl: float, tp: float) -> bool:
        mt5 = self._load_connector()
        if mt5 is None:
            return False
        result = mt5.modify_sl_tp(ticket, sl, tp)
        return not (isinstance(result, dict) and result.get("error"))

    def close_position(self, ticket: int, volume: Optional[float] = None) -> bool:
        mt5 = self._load_connector()
        if mt5 is None:
            return False
        result = mt5.close_position(ticket, volume)
        return not (isinstance(result, dict) and result.get("error"))

    def cancel_order(self, ticket: int) -> bool:
        mt5 = self._load_connector()
        if mt5 is None:
            return False
        result = mt5.cancel_order(ticket)
        return not (isinstance(result, dict) and result.get("error"))

    def get_positions(self) -> list[Position]:
        mt5 = self._load_connector()
        if mt5 is None:
            return []
        raw = mt5.get_positions() or []
        positions = []
        for p in raw:
            if isinstance(p, dict) and "error" in p:
                continue
            positions.append(Position(
                ticket=p.get("ticket", 0),
                symbol=p.get("symbol", ""),
                direction="long" if p.get("type", 0) == 0 else "short",
                volume=p.get("volume", 0),
                open_price=p.get("price_open", 0),
                sl=p.get("sl"),
                tp=p.get("tp"),
                profit=p.get("profit", 0),
                open_time=datetime.utcfromtimestamp(p.get("time", 0)),
            ))
        return positions

    def get_history(self, from_date: datetime, to_date: datetime) -> list[dict]:
        mt5 = self._load_connector()
        if mt5 is None:
            return []
        return mt5.get_history(from_date, to_date) or []
