"""
src/trading_engine/time_sync.py
===============================
Handles timezone synchronization between user local time and broker server times.
Ensures precise 10-minute candle boundary alignment.
"""

from datetime import datetime, timedelta
import pytz
import logging

logger = logging.getLogger("autonomous_agent.time_sync")

class TimeSyncEngine:
    def __init__(self, user_tz_str: str = "Asia/Karachi"):
        """
        Initialize the sync engine.
        Defaults to Pakistan Time (PKT) if no timezone is provided.
        """
        try:
            self.user_tz = pytz.timezone(user_tz_str)
        except Exception as e:
            logger.warning(f"Invalid timezone {user_tz_str}, defaulting to Asia/Karachi. Error: {e}")
            self.user_tz = pytz.timezone("Asia/Karachi")
        
        # Commonly used timezones
        self.utc = pytz.UTC
        self.alpaca_tz = pytz.timezone("America/New_York") # Alpaca Market Time
        # MT5 Time is usually related to the broker; we'll treat it as UTC or offset as needed.
        # Most MT5 brokers use UTC+2 or UTC+3.

    def get_local_now(self) -> datetime:
        """Returns the current time in the user's local timezone."""
        return datetime.now(self.user_tz)

    def normalize_to_utc(self, dt: datetime) -> datetime:
        """Ensures a datetime is timezone-aware and converted to UTC."""
        if dt.tzinfo is None:
            dt = self.user_tz.localize(dt)
        return dt.astimezone(self.utc)

    def user_to_broker_time(self, user_time_str: str, broker_type: str = "mt5") -> datetime:
        """
        Converts a user's local time string (HH:MM) to a broker-aware datetime.
        Assumes the time refers to 'today' in user's local time.
        """
        now = self.get_local_now()
        hour, minute = map(int, user_time_str.split(":"))
        
        local_dt = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        
        if broker_type.lower() == "alpaca":
            return local_dt.astimezone(self.alpaca_tz)
        else:
            # For MT5, we default to UTC or broker-specific offset.
            # In production, this might need a 'broker_offset_hours' config.
            return local_dt.astimezone(self.utc)

    def get_next_candle_boundary(self, timeframe_min: int = 10) -> datetime:
        """
        Calculates the next exact candle boundary (e.g., 10:00, 10:10, 10:20).
        """
        now = self.get_local_now()
        minutes_to_add = timeframe_min - (now.minute % timeframe_min)
        next_boundary = now.replace(second=0, microsecond=0) + timedelta(minutes=minutes_to_add)
        return next_boundary

    def is_on_boundary(self, dt: datetime, timeframe_min: int = 10) -> bool:
        """Checks if a given datetime falls exactly on a 10-minute boundary."""
        return dt.minute % timeframe_min == 0 and dt.second == 0

    def align_to_candle_start(self, dt: datetime, timeframe_min: int = 10) -> datetime:
        """Rolls back a datetime to the start of its 10-minute candle."""
        minutes_to_subtract = dt.minute % timeframe_min
        return dt.replace(second=0, microsecond=0) - timedelta(minutes=minutes_to_subtract)

if __name__ == "__main__":
    # Quick test
    sync = TimeSyncEngine()
    print(f"Local Now: {sync.get_local_now()}")
    print(f"Next 10m Boundary: {sync.get_next_candle_boundary(10)}")
    print(f"6:30 PM PKT to Alpaca: {sync.user_to_broker_time('18:30', 'alpaca')}")
