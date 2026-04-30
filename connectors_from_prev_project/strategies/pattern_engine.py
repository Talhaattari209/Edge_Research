"""
src/strategies/pattern_engine.py
=================================
Generic multi-candle pattern trading engine.
Evaluates user-defined rules, marks ranges, and executes trades across brokers.
"""

import logging
import asyncio
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
import pandas as pd

from src.trading_engine.time_sync import TimeSyncEngine
from src.trading_engine.broker_adapters import get_adapter
from src.persistence.strategy_state import StrategyStateStore
from src.tools.indicators import custom_macd

logger = logging.getLogger("autonomous_agent.pattern_engine")

class PatternEngine:
    def __init__(self):
        self.time_sync = TimeSyncEngine()
        self.state_store = StrategyStateStore()
        # Cache for broker adapters to avoid repeated initialization
        self.adapters = {}

    def get_adapter(self, broker: str):
        if broker not in self.adapters:
            self.adapters[broker] = get_adapter(broker)
        return self.adapters[broker]

    async def run_cycle(self):
        """
        Main execution cycle. Called on every 10-minute candle boundary.
        """
        logger.info("Pattern Engine: Starting execution cycle...")
        state = self.state_store.load_state()
        
        for setup_id, setup in list(state.items()):
            try:
                await self.process_setup(setup_id, setup)
            except Exception as e:
                logger.error(f"Error processing setup {setup_id}: {e}", exc_info=True)

    async def process_setup(self, setup_id: str, setup: Dict[str, Any]):
        """
        Processes a single pattern setup through its state machine.
        States: SCANNING -> SIGNAL_DETECTED -> WAITING_FOR_MARK -> RANGE_ACTIVE -> IN_TRADE
        """
        current_state = setup.get("status", "SCANNING")
        broker_name = setup.get("broker", "mt5")
        symbol = setup.get("symbol")
        adapter = self.get_adapter(broker_name)

        logger.info(f"Processing {setup_id} ({symbol} on {broker_name}) - State: {current_state}")

        if current_state == "SCANNING":
            await self._handle_scanning(setup_id, setup, adapter)
        
        elif current_state == "WAITING_FOR_MARK":
            await self._handle_waiting_for_mark(setup_id, setup, adapter)
            
        elif current_state == "RANGE_ACTIVE":
            await self._handle_range_active(setup_id, setup, adapter)
            
        elif current_state == "IN_TRADE":
            await self._handle_in_trade(setup_id, setup, adapter)

    async def _handle_scanning(self, setup_id: str, setup: Dict[str, Any], adapter):
        """Checks for the signal candle at the specified signal_time."""
        signal_time_str = setup.get("signal_time")
        if not signal_time_str:
            return

        # Check if current time matches signal_time (local)
        now_local = self.time_sync.get_local_now()
        expected_hour, expected_min = map(int, signal_time_str.split(":"))
        
        # We only check if we are on the exact 10m boundary of the signal time
        if now_local.hour == expected_hour and now_local.minute == expected_min:
            logger.info(f"Signal time reached for {setup_id}. Validating candle...")
            
            # Fetch last 2 candles to check body ratio
            df = adapter.fetch_bars(setup["symbol"], "10m", count=5)
            if df.empty or len(df) < 2:
                logger.warning(f"Could not fetch enough bars for {setup_id} validation.")
                return

            curr_candle = df.iloc[-1]
            prev_candle = df.iloc[-2]
            
            curr_body = abs(curr_candle['close'] - curr_candle['open'])
            prev_body = abs(prev_candle['close'] - prev_candle['open'])
            
            multiplier = setup.get("signal_condition", {}).get("multiplier", 1.5)
            
            if curr_body >= prev_body * multiplier:
                logger.info(f"SIGNAL CONFIRMED for {setup_id}. Transitioning to WAITING_FOR_MARK.")
                setup["status"] = "WAITING_FOR_MARK"
                setup["signal_candle_time"] = str(curr_candle.name)
                setup["wait_count"] = 0
                self.state_store.update_setup(setup_id, setup)
            else:
                logger.info(f"Signal criteria not met for {setup_id} (Body: {curr_body:.2f} < {prev_body*multiplier:.2f})")

    async def _handle_waiting_for_mark(self, setup_id: str, setup: Dict[str, Any], adapter):
        """Waits for N candles after signal to mark the reference range."""
        wait_candles = setup.get("wait_candles", 3)
        setup["wait_count"] = setup.get("wait_count", 0) + 1
        
        if setup["wait_count"] >= wait_candles:
            logger.info(f"Wait period finished for {setup_id}. Marking range.")
            
            df = adapter.fetch_bars(setup["symbol"], "10m", count=2)
            if df.empty: return
            
            ref_candle = df.iloc[-1]
            setup["ref_high"] = float(ref_candle['high'])
            setup["ref_low"] = float(ref_candle['low'])
            setup["status"] = "RANGE_ACTIVE"
            self.state_store.update_setup(setup_id, setup)
        else:
            logger.info(f"Setup {setup_id} waiting: {setup['wait_count']}/{wait_candles} candles.")
            self.state_store.update_setup(setup_id, setup)

    async def _handle_range_active(self, setup_id: str, setup: Dict[str, Any], adapter):
        """Checks for breakout of the marked reference range."""
        symbol = setup["symbol"]
        ref_high = setup["ref_high"]
        ref_low = setup["ref_low"]
        
        current_price = adapter.get_latest_price(symbol)
        if current_price == 0: return

        side = None
        if current_price > ref_high:
            side = "buy"
        elif current_price < ref_low:
            side = "sell"

        if side:
            logger.info(f"BREAKOUT DETECTED for {setup_id} ({side}) at {current_price}. Executing trade...")
            
            # SL is opposite boundary
            sl = ref_low if side == "buy" else ref_high
            # TP could be higher timeframe S/R as requested, we'll implement a simple multiplier for now or user-defined
            tp = setup.get("take_profit") # User defined if exists
            
            result = adapter.execute_order(
                symbol=symbol,
                volume=setup.get("volume", 0.01),
                side=side,
                sl=sl,
                tp=tp,
                comment=f"Pattern {side} breakout"
            )
            
            if "error" not in result:
                setup["status"] = "IN_TRADE"
                setup["order_id"] = result.get("order_id") or result.get("order")
                setup["entry_price"] = current_price
                self.state_store.update_setup(setup_id, setup)
            else:
                logger.error(f"Order failed for {setup_id}: {result['error']}")

    async def _handle_in_trade(self, setup_id: str, setup: Dict[str, Any], adapter):
        """Monitor open position. (Future work: manual or HTF exit logic)."""
        # For now, we assume the broker handles SL/TP attached to the order.
        # We can implement higher-timeframe S/R checks here if requested later.
        logger.info(f"Setup {setup_id} is currently IN_TRADE.")
        # If position closed (checked via adapter), we could reset the setup to SCANNING.
        pass
