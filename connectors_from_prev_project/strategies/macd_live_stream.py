import sys
import time
import pandas as pd
# Removed pandas-ta to avoid dependency issues
import logging
from datetime import datetime
from pathlib import Path

# Add project root to sys.path
_PROJECT_ROOT = str(Path(__file__).parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.connectors import mt5_connector as mt5
from src.connectors import alpaca_connector as alpaca
from src.tools.indicators import custom_macd

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("MACDStrategy")

class MACDLiveStrategy:
    def __init__(self, symbol_mt5="BTCUSD", symbol_alpaca="BTC/USD", timeframe="1m", volume_mt5=0.01, qty_alpaca=0.001):
        self.symbol_mt5 = symbol_mt5
        self.symbol_alpaca = symbol_alpaca
        self.timeframe = timeframe
        self.volume_mt5 = volume_mt5
        self.qty_alpaca = qty_alpaca
        self.last_signal = None  # 'buy', 'sell', or None
        self.is_running = False

    def get_data(self):
        """Fetch bars from MT5 and calculate MACD."""
        try:
            bars = mt5.get_bars(self.symbol_mt5, timeframe=self.timeframe, count=100)
            if not bars or "error" in bars[0]:
                logger.error(f"Error fetching bars: {bars}")
                return None
            
            df = pd.DataFrame(bars)
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
            df.set_index('timestamp', inplace=True)
            
            # Calculate MACD using custom implementation
            df = custom_macd(df, fast_period=12, slow_period=26, signal_period=9)
            return df
        except Exception as e:
            logger.error(f"Data calculation error: {e}")
            return None

    def check_signal(self, df):
        """Detect MACD Line vs Signal Line crossover."""
        if df is None or len(df) < 2:
            return None

        # Get last two rows
        curr = df.iloc[-1]
        prev = df.iloc[-2]

        macd_col = "macd"
        signal_col = "macd_signal"

        if macd_col not in df.columns or signal_col not in df.columns:
            return None

        # Bullish Cross: MACD crosses ABOVE Signal
        if prev[macd_col] <= prev[signal_col] and curr[macd_col] > curr[signal_col]:
            return "buy"
        
        # Bearish Cross: MACD crosses BELOW Signal
        if prev[macd_col] >= prev[signal_col] and curr[macd_col] < curr[signal_col]:
            return "sell"

        return None

    def execute_trade(self, signal):
        """Execute orders on both Alpaca and MT5."""
        logger.info(f"🚀 SIGNAL DETECTED: {signal.upper()}! Executing on both platforms...")
        
        # 1. MT5 Execution
        logger.info(f"[MT5] Placing {signal} order for {self.symbol_mt5}...")
        mt5_res = mt5.place_order(
            symbol=self.symbol_mt5,
            order_type=signal,
            volume=self.volume_mt5,
            comment=f"MACD Strategy {signal}"
        )
        logger.info(f"[MT5] Result: {mt5_res.get('status', 'error')}")

        # 2. Alpaca Execution
        logger.info(f"[Alpaca] Placing {signal} order for {self.symbol_alpaca}...")
        alpaca_res = alpaca.place_order(
            symbol=self.symbol_alpaca,
            side=signal,
            qty=self.qty_alpaca,
            order_type="market"
        )
        logger.info(f"[Alpaca] Result: {alpaca_res.get('status', 'error')}")

    def run_once(self):
        """Single iteration of the strategy."""
        df = self.get_data()
        signal = self.check_signal(df)
        
        if signal and signal != self.last_signal:
            logger.info(f"Signal Change Detected: {self.last_signal} -> {signal}")
            self.execute_trade(signal)
            self.last_signal = signal
        elif signal:
            logger.debug(f"Signal active ({signal}), but already executed.")
        else:
            # logger.debug("No signal detected.")
            pass

    def start(self, interval_sec=10):
        """Start the live streaming loop."""
        logger.info(f"Starting MACD Live Stream on {self.symbol_mt5}...")
        self.is_running = True
        mt5.connect()
        
        try:
            while self.is_running:
                self.run_once()
                time.sleep(interval_sec)
        except KeyboardInterrupt:
            self.stop()
        except Exception as e:
            logger.error(f"Strategy Loop Error: {e}")
            self.stop()

    def stop(self):
        """Stop the strategy."""
        logger.info("Stopping MACD Live Stream.")
        self.is_running = False
        mt5.disconnect()

if __name__ == "__main__":
    strategy = MACDLiveStrategy()
    strategy.start()
