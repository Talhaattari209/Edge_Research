"""
run_phase3.py
=============
Phase 3 runner: paper trading validation loop.

Usage:
  python run_phase3.py [symbol,...] [n_bars] [balance]

  Examples:
    python run_phase3.py                          # gold, 5 bars, $10k
    python run_phase3.py gold,eurusd 10 25000     # 2 symbols, 10 bars, $25k
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase3")


def main():
    raw_syms = sys.argv[1].split(",") if len(sys.argv) > 1 else ["gold"]
    n_bars   = int(sys.argv[2])       if len(sys.argv) > 2 else 5
    balance  = float(sys.argv[3])     if len(sys.argv) > 3 else 10000.0

    logger.info("═" * 65)
    logger.info(f"  Phase 3 — Paper Trading Loop")
    logger.info(f"  Symbols: {raw_syms} | Bars: {n_bars} | Balance: ${balance:,.0f}")
    logger.info("═" * 65)

    from src.database.schema import initialise_db
    initialise_db()

    from src.agents.orchestrator import run_paper_loop
    run_paper_loop(symbols=raw_syms, n_bars=n_bars, initial_balance=balance)

    # Post-run equity summary
    from src.connectors.trade_logger import fetch_recent_trades, compute_equity_curve
    equity = compute_equity_curve(source="paper")
    trades = fetch_recent_trades(source="paper")

    logger.info(f"\n{'─'*55}")
    logger.info(f"  Post-run summary")
    logger.info(f"  Total trades:  {len(trades)}")
    if not equity.empty:
        logger.info(f"  Final equity:  ${equity.iloc[-1]:,.2f}")
        logger.info(f"  Peak equity:   ${equity.max():,.2f}")
        logger.info(f"  Min equity:    ${equity.min():,.2f}")
    if not trades.empty and "pnl_r" in trades.columns:
        closed = trades.dropna(subset=["pnl_r"])
        if not closed.empty:
            logger.info(f"  Win rate:      {(closed['pnl_r'] > 0).mean():.1%}")
            logger.info(f"  Avg R:         {closed['pnl_r'].mean():.2f}")
    logger.info(f"{'─'*55}")
    logger.info("  Next: python run_phase3.py → promote to live when ready")
    logger.info("═" * 65)


if __name__ == "__main__":
    main()
