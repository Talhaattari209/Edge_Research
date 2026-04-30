"""
src/tools/indicators.py
========================
Custom indicator implementations with zero external library dependencies (besides pandas/numpy).
"""

import pandas as pd

def custom_macd(
    df: pd.DataFrame,
    price_col: str = "close",
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9
) -> pd.DataFrame:
    """
    Custom MACD Indicator Implementation (Zero Dependencies)
    Works by calculating EMA lines and subtracting them.
    """
    data = df.copy()
    
    # Fast EMA
    data["ema_fast"] = data[price_col].ewm(
        span=fast_period,
        adjust=False
    ).mean()

    # Slow EMA
    data["ema_slow"] = data[price_col].ewm(
        span=slow_period,
        adjust=False
    ).mean()

    # MACD Line
    data["macd"] = data["ema_fast"] - data["ema_slow"]

    # Signal Line
    data["macd_signal"] = data["macd"].ewm(
        span=signal_period,
        adjust=False
    ).mean()

    # Histogram
    data["macd_histogram"] = data["macd"] - data["macd_signal"]

    # Cross signals
    data["macd_buy"] = (
        (data["macd"] > data["macd_signal"]) &
        (data["macd"].shift(1) <= data["macd_signal"].shift(1))
    )

    data["macd_sell"] = (
        (data["macd"] < data["macd_signal"]) &
        (data["macd"].shift(1) >= data["macd_signal"].shift(1))
    )

    return data
