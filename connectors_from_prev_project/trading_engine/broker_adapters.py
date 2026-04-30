"""
src/trading_engine/broker_adapters.py
======================================
Unified interface for MT5 and Alpaca.
Standardizes data fetching and order execution for the Pattern Strategy Engine.
"""

from abc import ABC, abstractmethod
from typing import Any, List, Dict
import pandas as pd
import logging

from src.connectors import mt5_connector as mt5
from src.connectors import alpaca_connector as alpaca

logger = logging.getLogger("autonomous_agent.broker_adapters")

class BaseAdapter(ABC):
    @abstractmethod
    def fetch_bars(self, symbol: str, timeframe: str, count: int = 100) -> pd.DataFrame:
        """Fetch OHLCV historical candle data as a pandas DataFrame."""
        pass

    @abstractmethod
    def execute_order(self, symbol: str, volume: float, side: str, sl: float = None, tp: float = None, comment: str = "") -> dict:
        """Execute a market order buy/sell."""
        pass

    @abstractmethod
    def get_latest_price(self, symbol: str) -> float:
        """Fetch the most recent bid or last price for a symbol."""
        pass

class MT5Adapter(BaseAdapter):
    def fetch_bars(self, symbol: str, timeframe: str, count: int = 100) -> pd.DataFrame:
        tf_map = {"1h": "1h", "10m": "1h", "1m": "1m"} # MT5 doesn't have native 10m; we'll aggregate as needed.
        # Actually, MT5 M10 exists but our connector defaults if mapping is missing.
        # Let's ensure '10m' mapping in the connector if possible.
        bars = mt5.get_bars(symbol, timeframe=timeframe, count=count)
        if not bars or "error" in bars[0]:
            return pd.DataFrame()
        df = pd.DataFrame(bars)
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
        df.set_index('timestamp', inplace=True)
        return df

    def execute_order(self, symbol: str, volume: float, side: str, sl: float = None, tp: float = None, comment: str = "") -> dict:
        return mt5.place_order(symbol=symbol, order_type=side, volume=volume, sl=sl, tp=tp, comment=comment)

    def get_latest_price(self, symbol: str) -> float:
        res = mt5.get_latest_tick(symbol)
        if "error" in res:
            logger.error(f"MT5 price check error: {res}")
            return 0.0
        return float(res.get("ask" if "buy" else "bid", res.get("last", 0))) # Simplification

class AlpacaAdapter(BaseAdapter):
    def fetch_bars(self, symbol: str, timeframe: str, count: int = 100) -> pd.DataFrame:
        # Standardize timeframe to Alpaca format
        tf_map = {"10m": "10Min", "1m": "1Min", "1h": "1Hour", "1d": "1Day"}
        alpaca_tf = tf_map.get(timeframe.lower(), "10Min")
        
        bars = alpaca.get_bars(symbol, timeframe=alpaca_tf, limit=count)
        if not bars:
            return pd.DataFrame()
        df = pd.DataFrame(bars)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
        return df

    def execute_order(self, symbol: str, volume: float, side: str, sl: float = None, tp: float = None, comment: str = "") -> dict:
        # Alpaca crypto must use GTC, handled in connector.
        # Note: volumes/qty on Alpaca vary (fractional lots) compared to MT5 (lots).
        return alpaca.place_order(symbol=symbol, qty=volume, side=side, order_type="market")

    def get_latest_price(self, symbol: str) -> float:
        res = alpaca.get_latest_quote(symbol)
        if "error" in res:
            logger.error(f"Alpaca price check error: {res}")
            return 0.0
        return float(res.get("mid", 0))

def get_adapter(broker: str) -> BaseAdapter:
    if broker.lower() == "mt5":
        return MT5Adapter()
    elif broker.lower() == "alpaca":
        return AlpacaAdapter()
    else:
        raise ValueError(f"Unknown broker: {broker}")
