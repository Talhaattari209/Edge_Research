"""
src/features/signal_engine.py
==============================
Rule-based signal engine for the 3 setup templates.
Evaluates MTF feature DataFrames and produces trade intents.

HTF → LTF Rule:
  1. Evaluate HTF (H4/D1) to determine bias + active zone.
  2. Only proceed to LTF check when HTF gate passes.
  3. LTF (M15/M5) confirms the trigger.
  4. Output a structured TradeIntent — passed to execution or paper log.

Each function returns a list of TradeIntent dicts.
No orders are placed here — this is signal generation only (Layer B).
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import SENTINEL_CONFIG, NEWS_BUFFER_MINUTES

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Trade Intent dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TradeIntent:
    """
    Output of the signal engine. Passed to execution layer (Layer D).
    All fields are populated before any order is placed.
    """
    # Identity
    trade_id:       str   = field(default_factory=lambda: str(uuid.uuid4())[:8])
    setup_id:       str   = ""
    symbol:         str   = ""

    # MTF context
    direction:      str   = ""          # "long" | "short"
    htf_timeframe:  str   = ""          # e.g. "H4"
    ltf_timeframe:  str   = ""          # e.g. "M15"
    htf_bias:       str   = "neutral"
    zone_type:      str   = ""          # "fvg" | "ob" | "session_hl"
    ltf_trigger:    str   = ""          # "sweep" | "displacement" | "fvg_entry"

    # Price levels (populated by signal engine; SL confirmed by risk engine)
    planned_entry:  Optional[float] = None
    stop_loss:      Optional[float] = None  # based on 2.0 × ATR
    take_profit_1:  Optional[float] = None  # TP1: structural level
    take_profit_2:  Optional[float] = None  # TP2: 2.5:1 R/R

    # Risk
    risk_unit_pct:  float = 0.005       # 0.5% default
    atr_at_signal:  Optional[float] = None

    # Validation flags
    htf_gate_pass:  bool = False
    ltf_gate_pass:  bool = False
    news_safe:      bool = True
    in_killzone:    bool = False
    valid:          bool = False        # True only when ALL gates pass

    # Metadata
    signal_time_utc: Optional[datetime] = None
    notes:          str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: compute SL and TP levels from ATR
# ─────────────────────────────────────────────────────────────────────────────

def _atr_sl(entry: float, direction: str, atr: float) -> float:
    mult = SENTINEL_CONFIG["order_level"]["atr_sl_multiplier"]
    return entry - (mult * atr) if direction == "long" else entry + (mult * atr)


def _tp_from_rr(entry: float, sl: float, rr: float = 2.5) -> float:
    risk = abs(entry - sl)
    return entry + (rr * risk) if entry > sl else entry - (rr * risk)


# ─────────────────────────────────────────────────────────────────────────────
# Setup 1: Structural Rebound (H4 BOS + H4 FVG + M15 Internal Sweep)
# ─────────────────────────────────────────────────────────────────────────────

def eval_setup1_structural(
    htf_df: pd.DataFrame,   # H4 with BOS + FVG features
    ltf_df: pd.DataFrame,   # M15 with internal_sweep features
    symbol: str,
    atr_fvg_multiplier: float = 1.5,
) -> list[TradeIntent]:
    """
    Setup 1: Structural Rebound

    Gate 1 (H4): BOS_UP → bullish bias, BOS_DOWN → bearish bias
    Gate 2 (H4): Active FVG (size ≥ 1.5 × ATR) with price at 50% equilibrium
    Gate 3 (M15): Internal sweep (price takes M15 low then closes back above)
    """
    intents = []

    # Only look at the latest H4 bar for live signals
    last_htf = htf_df.iloc[-1]
    htf_bias = last_htf.get("htf_bias", "neutral")

    if htf_bias == "neutral":
        return intents

    direction = "long" if htf_bias == "long" else "short"

    # Gate 2: Find active FVG near current price
    fvg_col = "fvg_bull" if direction == "long" else "fvg_bear"
    active_fvgs = htf_df[htf_df.get(fvg_col, False) == True].tail(5)

    if active_fvgs.empty:
        return intents

    latest_fvg = active_fvgs.iloc[-1]
    fvg_mid    = latest_fvg.get("fvg_mid", np.nan)
    current_price = last_htf["close"]

    if np.isnan(fvg_mid):
        return intents

    # Price must be near the FVG equilibrium (within 0.5 ATR)
    atr_h4 = last_htf.get("atr", 0)
    near_fvg = abs(current_price - fvg_mid) < (0.5 * atr_h4)

    intent = TradeIntent(
        setup_id="structural_rebound_v1",
        symbol=symbol,
        direction=direction,
        htf_timeframe="H4",
        ltf_timeframe="M15",
        htf_bias=htf_bias,
        zone_type="fvg",
        htf_gate_pass=near_fvg,
        atr_at_signal=atr_h4,
    )

    if not near_fvg:
        intent.notes = "Price not near FVG equilibrium"
        return [intent]

    # Gate 3: Check M15 for internal sweep
    ltf_sweep_col = "internal_sweep_bull" if direction == "long" else "internal_sweep_bear"
    recent_ltf = ltf_df.tail(3)
    sweep_confirmed = recent_ltf.get(ltf_sweep_col, pd.Series(False)).any()

    intent.ltf_trigger   = "sweep"
    intent.ltf_gate_pass = bool(sweep_confirmed)
    intent.in_killzone   = bool(ltf_df.iloc[-1].get("in_killzone", False))

    if sweep_confirmed:
        entry = ltf_df.iloc[-1]["close"]
        sl    = _atr_sl(entry, direction, atr_h4)
        tp1_col = "fvg_top" if direction == "long" else "fvg_bottom"
        tp1   = float(latest_fvg.get(tp1_col, _tp_from_rr(entry, sl, 1.5)))
        tp2   = _tp_from_rr(entry, sl, 2.5)

        intent.planned_entry  = entry
        intent.stop_loss      = sl
        intent.take_profit_1  = tp1
        intent.take_profit_2  = tp2
        intent.valid          = True
        intent.signal_time_utc = datetime.now(timezone.utc)
        intent.notes          = f"M15 internal sweep confirmed. FVG mid={fvg_mid:.4f}"
    else:
        intent.notes = "M15 sweep not yet confirmed"

    intents.append(intent)
    return intents


# ─────────────────────────────────────────────────────────────────────────────
# Setup 2: Regime Shift (D1 Bias + H1 OB + M5 CHoCH)
# ─────────────────────────────────────────────────────────────────────────────

def eval_setup2_regime(
    d1_df:  pd.DataFrame,   # D1 with d1_trending, ema50, hurst
    h1_df:  pd.DataFrame,   # H1 with OB + volume Z-score
    m5_df:  pd.DataFrame,   # M5 with CHoCH
    symbol: str,
) -> list[TradeIntent]:
    """
    Setup 2: Regime Shift

    Gate 1 (D1): price > EMA50 AND Hurst > 0.55 → trending long
    Gate 2 (H1): Active OB with volume Z-score > 2.0, price inside OB
    Gate 3 (M5): CHoCH displacement candle (body > 70% of range)
    """
    intents = []
    last_d1 = d1_df.iloc[-1]

    # Gate 1: D1 trending regime
    d1_trending = bool(last_d1.get("d1_trending", False))
    direction   = "long" if d1_trending else "short"

    # For simplicity, only run long setup if trending; short requires separate D1 short regime
    htf_bias = "long" if d1_trending else "neutral"
    if htf_bias == "neutral":
        return intents

    # Gate 2: H1 Order Block in price range
    ob_col    = "ob_bull" if direction == "long" else "ob_bear"
    active_obs = h1_df[h1_df.get(ob_col, False) == True].tail(5)

    if active_obs.empty:
        return intents

    last_h1_price = h1_df.iloc[-1]["close"]
    atr_h1        = float(h1_df.iloc[-1].get("atr", 0))
    valid_ob      = None

    for _, ob_bar in active_obs.iterrows():
        ob_top    = ob_bar.get("ob_top", np.nan)
        ob_bottom = ob_bar.get("ob_bottom", np.nan)
        vol_z     = ob_bar.get("ob_volume_z", 0)
        if np.isnan(ob_top) or np.isnan(ob_bottom):
            continue
        if ob_bottom <= last_h1_price <= ob_top and vol_z >= 2.0:
            valid_ob = ob_bar
            break

    intent = TradeIntent(
        setup_id="regime_shift_v1",
        symbol=symbol,
        direction=direction,
        htf_timeframe="D1",
        ltf_timeframe="M5",
        htf_bias=htf_bias,
        zone_type="ob",
        htf_gate_pass=valid_ob is not None,
        atr_at_signal=atr_h1,
    )

    if valid_ob is None:
        intent.notes = "No valid H1 OB with volume confirmation"
        return [intent]

    # Gate 3: M5 CHoCH
    choch_col = "choch_up" if direction == "long" else "choch_down"
    recent_m5 = m5_df.tail(3)
    choch_confirmed = recent_m5.get(choch_col, pd.Series(False)).any()

    intent.ltf_trigger   = "displacement"
    intent.ltf_gate_pass = bool(choch_confirmed)
    intent.in_killzone   = bool(m5_df.iloc[-1].get("in_killzone", False))

    if choch_confirmed:
        entry = m5_df.iloc[-1]["close"]
        sl_buffer = 0.0002   # 2 pips below OB
        ob_bottom = float(valid_ob["ob_bottom"])
        sl  = ob_bottom - sl_buffer if direction == "long" else ob_bottom + sl_buffer
        tp1 = _tp_from_rr(entry, sl, 2.0)  # trailing to D1 high, estimate 2R
        tp2 = _tp_from_rr(entry, sl, 3.5)

        intent.planned_entry  = entry
        intent.stop_loss      = sl
        intent.take_profit_1  = tp1
        intent.take_profit_2  = tp2
        intent.valid          = True
        intent.signal_time_utc = datetime.now(timezone.utc)
        intent.notes          = f"M5 CHoCH confirmed. OB={ob_bottom:.4f}-{float(valid_ob['ob_top']):.4f}"
    else:
        intent.notes = "M5 CHoCH not yet confirmed"

    intents.append(intent)
    return intents


# ─────────────────────────────────────────────────────────────────────────────
# Setup 3: Session Liquidity Raid (London/NY Open Fade)
# ─────────────────────────────────────────────────────────────────────────────

def eval_setup3_session(
    m5_df:  pd.DataFrame,   # M5 with session sweep + FVG
    symbol: str,
    pip_size: float = 0.0001,
) -> list[TradeIntent]:
    """
    Setup 3: Session Liquidity Raid

    Gate 1 (pre-market): Asia H/L and PDH/PDL mapped
    Gate 2 (time):       Only within London Open or NY Open killzone
    Gate 3 (M5):         Price sweeps Asia High/PDH by 5–20 pips then reverses;
                         first M5 FVG in opposite direction = entry (Silver Bullet)
    """
    intents = []
    last = m5_df.iloc[-1]

    # Gate 2: must be in killzone
    if not bool(last.get("in_killzone", False)):
        return intents

    # Gate 3: detect sweep
    swept_high = bool(last.get("swept_asia_high", False)) or bool(last.get("swept_pdh", False))
    swept_low  = bool(last.get("swept_asia_low",  False)) or bool(last.get("swept_pdl", False))

    if not swept_high and not swept_low:
        return intents

    direction = "short" if swept_high else "long"

    # Look for reverse FVG in the last 3 bars
    fvg_col = "fvg_bear" if direction == "short" else "fvg_bull"
    recent  = m5_df.tail(3)
    fvg_confirmed = recent.get(fvg_col, pd.Series(False)).any()

    atr_m5 = float(last.get("atr", 0))

    intent = TradeIntent(
        setup_id="session_liquidity_raid_v1",
        symbol=symbol,
        direction=direction,
        htf_timeframe="H1",     # session-level bias
        ltf_timeframe="M5",
        htf_bias="neutral",     # session-relative, not trend-following
        zone_type="session_hl",
        ltf_trigger="fvg_entry",
        htf_gate_pass=True,
        ltf_gate_pass=bool(fvg_confirmed),
        in_killzone=True,
        atr_at_signal=atr_m5,
    )

    if fvg_confirmed:
        entry = last["close"]
        # SL above the raid high (or below raid low)
        raid_ref = (
            max(float(last.get("asia_high", entry)), float(last.get("prev_day_high", entry)))
            if direction == "short"
            else min(float(last.get("asia_low", entry)), float(last.get("prev_day_low", entry)))
        )
        sl_buffer = 3 * pip_size  # 3 pips beyond the raid point
        sl  = raid_ref + sl_buffer if direction == "short" else raid_ref - sl_buffer

        # TP: opposite session side
        tp1 = (
            float(last.get("asia_low",  entry - abs(entry - sl) * 1.5)) if direction == "short"
            else float(last.get("asia_high", entry + abs(entry - sl) * 1.5))
        )
        tp2 = _tp_from_rr(entry, sl, 2.5)

        intent.planned_entry  = entry
        intent.stop_loss      = sl
        intent.take_profit_1  = tp1
        intent.take_profit_2  = tp2
        intent.valid          = True
        intent.signal_time_utc = datetime.now(timezone.utc)
        intent.notes = f"Session sweep confirmed. Dir={direction}, Entry={entry:.4f}, SL={sl:.4f}"
    else:
        intent.notes = "Sweep detected but reverse FVG not yet formed"

    intents.append(intent)
    return intents


# ─────────────────────────────────────────────────────────────────────────────
# News filter gate
# ─────────────────────────────────────────────────────────────────────────────

def apply_news_filter(
    intents: list[TradeIntent],
    news_events: list[dict],          # [{"time_utc": datetime, "impact": "red"|"orange"}]
    now: Optional[datetime] = None,
) -> list[TradeIntent]:
    """
    Marks intent.news_safe = False if a Red Folder event is within the buffer window.
    If news_safe=False and setup is not a post-news wick setup, sets valid=False.
    """
    if not news_events:
        return intents

    now = now or datetime.now(timezone.utc)
    for intent in intents:
        buffer_min = NEWS_BUFFER_MINUTES.get(intent.setup_id.split("_v")[0], 30)
        for ev in news_events:
            ev_time = ev.get("time_utc")
            if ev_time is None:
                continue
            delta = abs((now - ev_time).total_seconds() / 60)
            if ev.get("impact") == "red" and delta < buffer_min:
                intent.news_safe = False
                if intent.setup_id != "session_liquidity_raid_v1":
                    intent.valid = False
                    intent.notes += f" | BLOCKED: Red news in {delta:.0f}m (buffer={buffer_min}m)"
    return intents


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Signal engine loaded. Import eval_setup1_structural / eval_setup2_regime / eval_setup3_session.")
