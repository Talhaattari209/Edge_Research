"""
src/connectors/position_sizer.py
==================================
Position sizing engine (Layer D).

Implements the risk-per-trade rules from Risk_sentinel.md:
  - Default: 0.50% (50bps) of equity
  - Aggressive (Sharpe > 2.0): 0.75%
  - Safety (paper/rollout / 3 consecutive losses): 0.25%
  - News: 0.25% during Red Folder events
  - Regime multiplier: from regime_engine size_mult

All calculations use ATR-based SL distance (never fixed pips).
Returns position volume in lots (or units for crypto).

Partial exit plan: 60% at TP1, 20% at TP2, 20% trail → volumes computed here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from config.settings import SENTINEL_CONFIG, SYMBOL_MAP

logger = logging.getLogger(__name__)

S_ORDER = SENTINEL_CONFIG["order_level"]
S_PORT  = SENTINEL_CONFIG["portfolio_level"]


@dataclass
class SizingResult:
    volume_total:  float    # full intended lot size
    volume_tp1:    float    # 60% — close at TP1
    volume_tp2:    float    # 20% — close at TP2
    volume_trail:  float    # 20% — trailing remainder
    risk_bps:      int      # effective risk in basis points
    risk_usd:      float    # dollar risk on this trade
    sl_distance:   float    # SL distance in price units
    sl_distance_pips: float
    atr_used:      float
    regime_mult:   float


def compute_position_size(
    equity:          float,
    entry_price:     float,
    sl_price:        float,
    atr:             float,
    symbol_key:      str,
    risk_bps:        int | None = None,
    regime_tag:      str | None = None,
    is_news:         bool = False,
    sharp_ratio:     float = 0.0,
    consecutive_losses: int = 0,
    min_volume:      float = 0.01,
    max_volume:      float = 10.0,
) -> SizingResult:
    """
    Compute full position size and partial exit volumes.

    Args:
        equity:           current account equity in USD
        entry_price:      intended entry price
        sl_price:         stop loss price (already ATR-adjusted)
        atr:              current ATR value (for logging only)
        symbol_key:       key from SYMBOL_MAP (e.g. "gold")
        risk_bps:         override risk level (None → auto from conditions)
        regime_tag:       from regime_engine (adjusts size)
        is_news:          True → forces 0.25% risk
        sharp_ratio:      strategy Sharpe → unlocks aggressive mode
        consecutive_losses: from Sentinel consecutive loss tracker
    """
    from src.features.regime_engine import regime_size_multiplier

    pip_size = SYMBOL_MAP.get(symbol_key, {}).get("pip_size") or 0.0001

    # ── Determine effective risk level ─────────────────────────────────────
    if risk_bps is not None:
        eff_risk_bps = risk_bps
    elif is_news:
        eff_risk_bps = S_ORDER["safety_risk_bps"]           # 0.25%
        logger.info(f"[Sizer] News mode → risk reduced to {eff_risk_bps}bps")
    elif consecutive_losses >= 3:
        eff_risk_bps = S_ORDER["safety_risk_bps"]           # 0.25%
        logger.info(f"[Sizer] {consecutive_losses} consecutive losses → safety risk {eff_risk_bps}bps")
    elif sharp_ratio >= 2.0:
        eff_risk_bps = S_ORDER["aggressive_risk_bps"]        # 0.75%
        logger.info(f"[Sizer] Sharpe={sharp_ratio:.2f} → aggressive risk {eff_risk_bps}bps")
    else:
        eff_risk_bps = S_ORDER["default_risk_bps"]           # 0.50%

    # ── Regime size multiplier ─────────────────────────────────────────────
    regime_mult = regime_size_multiplier(regime_tag or "Low-Vol-Trend")
    logger.debug(f"[Sizer] Regime={regime_tag}, mult={regime_mult}")

    # ── USD risk ───────────────────────────────────────────────────────────
    risk_usd = equity * (eff_risk_bps / 10000) * regime_mult

    # ── SL distance ────────────────────────────────────────────────────────
    sl_distance = abs(entry_price - sl_price)
    if sl_distance < pip_size:
        logger.warning(f"[Sizer] SL distance too small ({sl_distance:.6f}) — using 1× ATR")
        sl_distance = atr

    sl_pips = sl_distance / pip_size

    # ── Volume (lot size) ──────────────────────────────────────────────────
    # For forex/gold: 1 lot = 100,000 units; pip value per lot ≈ $10 for USD pairs
    # For indices: 1 lot = 1 unit of the index
    # Simplified: volume = risk_usd / (sl_distance / pip_size × pip_value)
    # pip_value ≈ pip_size × 100000 for standard forex (approx $10 per lot per pip)
    # For broader compatibility we use: volume = risk_usd / sl_distance
    asset_class = SYMBOL_MAP.get(symbol_key, {}).get("asset_class", "forex")
    if asset_class == "forex":
        pip_value_per_lot = 10.0            # USD per pip per standard lot
        volume = risk_usd / (sl_pips * pip_value_per_lot)
    elif asset_class in ("commodity",):     # gold
        pip_value_per_lot = 1.0             # XAU/USD: $1 per pip per lot (approx)
        volume = risk_usd / (sl_pips * pip_value_per_lot)
    elif asset_class == "index":
        pip_value_per_lot = 1.0             # 1 point per lot
        volume = risk_usd / sl_distance
    elif asset_class == "crypto":
        volume = risk_usd / sl_distance     # size in coins
    else:
        volume = risk_usd / sl_distance

    # Clamp to broker limits
    volume = max(min_volume, min(max_volume, round(volume, 2)))

    # ── Partial exit volumes (60 / 20 / 20 rule) ──────────────────────────
    vol_tp1   = round(volume * 0.60, 2)
    vol_tp2   = round(volume * 0.20, 2)
    vol_trail = round(volume - vol_tp1 - vol_tp2, 2)
    # Ensure total doesn't exceed volume due to rounding
    vol_trail = max(0.01, round(volume - vol_tp1 - vol_tp2, 2))

    logger.info(
        f"[Sizer] {symbol_key} | equity={equity:.0f} | risk={eff_risk_bps}bps "
        f"| sl_pips={sl_pips:.1f} | vol_total={volume:.2f} "
        f"(TP1={vol_tp1} TP2={vol_tp2} Trail={vol_trail})"
    )

    return SizingResult(
        volume_total=volume,
        volume_tp1=vol_tp1,
        volume_tp2=vol_tp2,
        volume_trail=vol_trail,
        risk_bps=eff_risk_bps,
        risk_usd=round(risk_usd, 2),
        sl_distance=sl_distance,
        sl_distance_pips=round(sl_pips, 1),
        atr_used=atr,
        regime_mult=regime_mult,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    result = compute_position_size(
        equity=10000,
        entry_price=2300.0,
        sl_price=2295.0,
        atr=5.0,
        symbol_key="gold",
        regime_tag="Low-Vol-Trend",
        is_news=False,
        consecutive_losses=0,
    )
    print(f"\nPosition sizing result:")
    print(f"  Total volume: {result.volume_total} lots")
    print(f"  TP1 volume:   {result.volume_tp1}")
    print(f"  TP2 volume:   {result.volume_tp2}")
    print(f"  Trail volume: {result.volume_trail}")
    print(f"  Risk USD:     ${result.risk_usd:.2f}")
    print(f"  SL pips:      {result.sl_distance_pips}")
