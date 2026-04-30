"""
run_phase4.py
=============
Phase 4 runner: execution quality QA + Sentinel v1 production mode.

Usage:
  python run_phase4.py [source] [setup_id]

  Examples:
    python run_phase4.py                                   # all setups, paper
    python run_phase4.py paper structural_rebound_v1       # single setup
    python run_phase4.py live   structural_rebound_v1      # live mode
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
logger = logging.getLogger("phase4")


def main():
    source   = sys.argv[1] if len(sys.argv) > 1 else "paper"
    setup_id = sys.argv[2] if len(sys.argv) > 2 else None

    logger.info("═" * 65)
    logger.info(f"  Phase 4 — Execution QA + Sentinel v1")
    logger.info(f"  Source: {source} | Setup: {setup_id or 'ALL'}")
    logger.info("═" * 65)

    from src.database.schema import initialise_db
    initialise_db()

    # ── Daily KPI snapshot ─────────────────────────────────────────────────
    logger.info("\n[1/3] Building daily execution KPI snapshot...")
    from src.execution.execution_quality import build_daily_kpi_snapshot, print_kpi_report
    kpi = build_daily_kpi_snapshot(source=source)
    if not kpi.empty:
        print_kpi_report(kpi)
    else:
        logger.warning("      No trades found — KPI snapshot empty")

    # ── MAE/MFE analytics ─────────────────────────────────────────────────
    logger.info("\n[2/3] MAE/MFE analytics...")
    from src.execution.mae_mfe_analytics import build_mae_mfe_report
    from src.connectors.trade_logger import fetch_recent_trades

    setups = [setup_id] if setup_id else [
        "structural_rebound_v1", "regime_shift_v1", "session_liquidity_raid_v1"
    ]
    for sid in setups:
        trades = fetch_recent_trades(sid, source=source)
        if trades.empty:
            logger.warning(f"      No trades for {sid}")
            continue
        rpt = build_mae_mfe_report(trades, sid, baseline_heat_index=0.5)
        logger.info(f"      {sid}: heat={rpt.heat_index:.3f} | "
                    f"bail_r={rpt.optimal_bail_r} | stalled={rpt.stalled_pct:.1%} | "
                    f"drift={'⚠️' if rpt.heat_drift_alert else '✅'}")

    # ── Sentinel v1 Daily Health Check ─────────────────────────────────────
    logger.info("\n[3/3] Sentinel v1 daily health check...")
    from src.execution.sentinel_v1 import run_all_setups_daily, run_daily_health_check

    if setup_id:
        snap = run_daily_health_check(setup_id, source=source)
        snapshots = {setup_id: snap}
    else:
        snapshots = run_all_setups_daily(source=source)

    # ── Summary ────────────────────────────────────────────────────────────
    logger.info(f"\n{'═'*65}")
    logger.info(f"  Phase 4 Summary")
    logger.info(f"{'═'*65}")
    for sid, snap in snapshots.items():
        status = "🔴 BLOCKED" if snap.block_entries else \
                 ("🟡 REDUCED" if snap.reduce_risk else "✅ ACTIVE")
        logger.info(f"  {status} | {sid}")
        logger.info(f"    Health: {snap.health_score:.2f} | "
                    f"Risk: {snap.new_risk_bps}bps | "
                    f"Drift alerts: {snap.n_critical_drifts} critical | "
                    f"Heat: {snap.heat_index:.2f}")

    logger.info(f"\n  Sentinel snapshots: data/features/sentinel_snapshots/")
    logger.info(f"  KPI Parquet:        data/features/execution_kpi/")
    logger.info(f"\n  Next: python run_phase5.py  (Portfolio overlay + HRP allocation)")
    logger.info("═" * 65)


if __name__ == "__main__":
    main()
