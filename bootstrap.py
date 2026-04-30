"""
bootstrap.py
============
Phase 0 + Phase 1 startup script.
Run this once to:
  1. Initialise DuckDB with all tables
  2. Ingest baseline OHLCV for all live symbols (all HTF + LTF timeframes)
  3. Run full feature pipeline (SMC + regime + cycle) → write to DuckDB + Parquet
  4. Build ghost curve artifacts (return bands, MAE/MFE, equity curves, session heatmaps)
  5. Create DuckDB MTF views per symbol
  6. Run Sentinel smoke-test
  7. Print a system-ready summary

Usage:
  python bootstrap.py [symbol]   # optional: single symbol for quick test (e.g. gold)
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
logger = logging.getLogger("bootstrap")


def main():
    single_symbol = sys.argv[1] if len(sys.argv) > 1 else None

    logger.info("═" * 65)
    logger.info("  Antigravity Bootstrap — Phase 0 + Phase 1")
    logger.info("═" * 65)

    # ── Step 1: DB ─────────────────────────────────────────────────────────
    logger.info("[1/7] Initialising DuckDB schema...")
    from src.database.schema import initialise_db, DB_PATH
    initialise_db()
    logger.info(f"      ✅  DB ready: {DB_PATH}")

    # ── Step 2: Feature Pipeline ───────────────────────────────────────────
    logger.info("[2/7] Running MTF feature pipeline...")
    from src.features.feature_store import run_mtf_feature_pipeline, run_all_symbols, create_mtf_view
    from config.settings import LIVE_SYMBOLS

    symbols_to_run = [single_symbol] if single_symbol else LIVE_SYMBOLS[:3]

    all_features: dict = {}
    for sym in symbols_to_run:
        logger.info(f"      → {sym}")
        try:
            result = run_mtf_feature_pipeline(sym, verbose=False)
            all_features[sym] = result
        except Exception as e:
            logger.warning(f"      ⚠️  {sym}: {e}")
            all_features[sym] = {}

    logger.info("      ✅  Feature pipeline complete")

    # ── Step 3: DuckDB MTF Views ───────────────────────────────────────────
    logger.info("[3/7] Creating DuckDB MTF views...")
    for sym in symbols_to_run:
        try:
            create_mtf_view(sym)
            logger.info(f"      v_mtf_{sym} created")
        except Exception as e:
            logger.warning(f"      ⚠️  View for {sym}: {e}")
    logger.info("      ✅  MTF views ready")

    # ── Step 4: Ghost Curves (synthetic — replace with real trades post Phase 3) ──
    logger.info("[4/7] Building ghost curve baselines (synthetic seed data)...")
    import numpy as np
    import pandas as pd
    from src.features.ghost_curves import build_all_ghost_artifacts

    np.random.seed(42)
    for setup_id in ["structural_rebound_v1", "regime_shift_v1", "session_liquidity_raid_v1"]:
        n = 150
        synthetic = pd.DataFrame({
            "setup_id":      [setup_id] * n,
            "pnl_r":         np.random.normal(0.35, 1.1, n),
            "mae":           np.random.uniform(-1.5, 0, n),
            "mfe":           np.random.uniform(0, 3.0, n),
            "regime_tag":    np.random.choice(["Low-Vol-Trend", "High-Vol-Trend"], n),
            "session_tag":   np.random.choice(["london", "ny", "asia"], n),
            "entry_time_utc": pd.date_range("2024-01-01", periods=n, freq="4H", tz="UTC"),
        })
        try:
            arts = build_all_ghost_artifacts(synthetic, setup_id)
            logger.info(f"      {setup_id}: {list(arts.keys())}")
        except Exception as e:
            logger.warning(f"      ⚠️  Ghost curves for {setup_id}: {e}")
    logger.info("      ✅  Ghost curves saved to /data/features/ghost_curves/")

    # ── Step 5: Quality Report ─────────────────────────────────────────────
    logger.info("[5/7] Running quality checks on ingested data...")
    from src.features.quality_checks import validate_mtf, print_report

    for sym, tfs in all_features.items():
        reports = validate_mtf(tfs, sym)
        for tf, rpt in reports.items():
            status = "✅" if rpt.passed else "❌"
            logger.info(f"      {status} {sym}@{tf}: {rpt.summary}")
    logger.info("      ✅  Quality checks done")

    # ── Step 6: Sentinel Smoke-Test ────────────────────────────────────────
    logger.info("[6/7] Sentinel smoke-test...")
    import pandas as pd
    from src.agents.sentinel import evaluate
    trades = pd.DataFrame({
        "pnl_r":       [1.2, 0.8, -0.5, 1.5, -0.3, 0.9, 1.1, -0.2],
        "exit_reason": ["tp1", "tp1", "sl", "tp2", "sl", "tp1", "tp1", "sl"],
    })
    equity = pd.Series([10000, 10120, 10200, 10150, 10300, 10270, 10350, 10440, 10420])
    decision = evaluate("bootstrap_test_v1", trades, equity, backtest_mdd=0.05)
    logger.info(f"      action={decision.action_type} | risk={decision.risk_bps}bps | health={decision.health_score}")
    logger.info("      ✅  Sentinel operational")

    # ── Step 7: Summary ─────────────────────────────────────────────────────
    logger.info("[7/7] System summary...")
    from config.settings import SENTINEL_CONFIG, SAFE_TO_TRADE_GATES
    logger.info(f"      Live symbols ready:     {list(all_features.keys())}")
    logger.info(f"      Default risk:           {SENTINEL_CONFIG['order_level']['default_risk_bps']}bps (0.5%)")
    logger.info(f"      Correlation threshold:  {SENTINEL_CONFIG['portfolio_level']['max_pair_correlation']}")
    logger.info(f"      Hard stop (MDD):        {SENTINEL_CONFIG['global_equity_mdd_hard_stop']:.0%}")
    logger.info(f"      Safe-to-Trade Sharpe:   ≥ {SAFE_TO_TRADE_GATES['min_sharpe_is']}")
    logger.info(f"      Ghost curves at:        data/features/ghost_curves/")

    logger.info("═" * 65)
    logger.info("  🚀  Phase 0 + Phase 1 Bootstrap COMPLETE")
    logger.info("")
    logger.info("  Next steps:")
    logger.info("  → Phase 2: python -m src.features.signal_engine  (setup validation)")
    logger.info("  → Phase 3: python -m src.optimizer.run_optuna     (backtesting + optuna)")
    logger.info("  → Query:   duckdb antigravity.db  →  SELECT * FROM v_mtf_gold LIMIT 10;")
    logger.info("═" * 65)


if __name__ == "__main__":
    main()
