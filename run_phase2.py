"""
run_phase2.py
=============
Phase 2 runner: validates factors, runs Optuna studies, evaluates diagnostic policy.

Usage:
  python run_phase2.py [symbol] [setup_id] [n_trials]

  Examples:
    python run_phase2.py                                 # all setups on gold
    python run_phase2.py gold structural_rebound_v1 30  # specific setup, 30 trials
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
logger = logging.getLogger("phase2")

ALL_SETUPS = [
    "structural_rebound_v1",
    "regime_shift_v1",
    "session_liquidity_raid_v1",
]

TF_MAP = {
    "structural_rebound_v1":    "H4",
    "regime_shift_v1":          "D1",
    "session_liquidity_raid_v1": "M15",
}


def main():
    sym      = sys.argv[1] if len(sys.argv) > 1 else "gold"
    setups   = [sys.argv[2]] if len(sys.argv) > 2 else ALL_SETUPS
    n_trials = int(sys.argv[3]) if len(sys.argv) > 3 else 30

    logger.info("═" * 65)
    logger.info(f"  Phase 2 — Factor Validation + Optuna Studies")
    logger.info(f"  Symbol: {sym} | Setups: {setups} | Trials: {n_trials}")
    logger.info("═" * 65)

    from src.database.schema import initialise_db
    initialise_db()

    from src.features.feature_store import run_feature_pipeline
    from src.optimizer.factor_validator import validate_setup_factors, print_factor_report
    from src.optimizer.optuna_study import run_study, load_setup_config

    all_results = {}

    for setup_id in setups:
        tf = TF_MAP.get(setup_id, "H4")
        logger.info(f"\n{'─'*55}")
        logger.info(f"  Setup: {setup_id} @ {tf}")
        logger.info(f"{'─'*55}")

        # ── Feature pipeline ─────────────────────────────────────────────
        logger.info(f"[1] Running feature pipeline: {sym}@{tf}")
        df = run_feature_pipeline(sym, tf, verbose=False)

        if df.empty:
            logger.error(f"No data for {sym}@{tf} — skipping")
            continue

        # ── Factor validation ─────────────────────────────────────────────
        logger.info("[2] Factor validation gate...")
        try:
            factor_reports = validate_setup_factors(df, setup_id, halt_if_none_pass=False)
            print_factor_report(factor_reports)
            n_passed = len([r for r in factor_reports if r.passed])
            if n_passed == 0:
                logger.warning(f"⚠️  No factors passed for {setup_id} — skipping Optuna study")
                continue
        except Exception as e:
            logger.error(f"Factor gate error: {e}")
            continue

        # ── Optuna study ──────────────────────────────────────────────────
        logger.info(f"[3] Running Optuna study ({n_trials} trials)...")
        try:
            config  = load_setup_config(setup_id)
            results = run_study(setup_id, df, config, n_trials=n_trials, verbose=False)
        except Exception as e:
            logger.error(f"Optuna study failed: {e}")
            continue

        all_results[setup_id] = results

        # ── Print summary ─────────────────────────────────────────────────
        logger.info(f"\n  ── {setup_id} Results ──")
        logger.info(f"  Run ID:          {results.get('run_id', 'N/A')}")
        logger.info(f"  Best params:     {results.get('best_params', {})}")
        logger.info(f"  IS  Sharpe:      {results.get('is_metrics',  {}).get('sharpe', 0):.3f}")
        logger.info(f"  OOS Sharpe:      {results.get('oos_metrics', {}).get('sharpe', 0):.3f}")
        logger.info(f"  Stability ratio: {results.get('stability_ratio', 0):.3f}")
        logger.info(f"  Safe-to-Trade:   {'✅ PASSED' if results.get('passed') else '❌ FAILED'}")

    logger.info("\n" + "═" * 65)
    logger.info(f"  Phase 2 complete | {len(all_results)}/{len(setups)} setups processed")
    logger.info("  Next: python run_phase3.py  (execution simulation + Sentinel v1)")
    logger.info("═" * 65)


if __name__ == "__main__":
    main()
