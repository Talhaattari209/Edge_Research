"""
run_phase4_full.py
==================
Complete Phase 4 runner including Meta-Labeling, Event-Driven Simulation,
Performance Reports, and Streamlit dashboard launch.

Usage:
  python run_phase4_full.py [source] [--meta] [--sim] [--dashboard]

  Examples:
    python run_phase4_full.py                          # all steps, paper
    python run_phase4_full.py paper --meta             # include meta-model training
    python run_phase4_full.py paper --sim              # include event-driven sim
    python run_phase4_full.py paper --dashboard        # launch Streamlit after run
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
logger = logging.getLogger("phase4_full")

ALL_SETUPS = [
    "structural_rebound_v1",
    "regime_shift_v1",
    "session_liquidity_raid_v1",
]


def main():
    args        = sys.argv[1:]
    source      = args[0] if args and not args[0].startswith("--") else "paper"
    do_meta     = "--meta" in args
    do_sim      = "--sim" in args
    do_dash     = "--dashboard" in args

    logger.info("═" * 65)
    logger.info(f"  Phase 4 Full — Execution QA + Meta-Labeling + Reports")
    logger.info(f"  Source: {source} | Meta: {do_meta} | Sim: {do_sim}")
    logger.info("═" * 65)

    from src.database.schema import initialise_db
    initialise_db()

    # ── 1. Core Phase 4 (KPI + Sentinel) ─────────────────────────────────
    logger.info("\n[1/5] Core Phase 4: KPI + Sentinel v1...")
    from src.execution.execution_quality import build_daily_kpi_snapshot
    from src.execution.sentinel_v1 import run_all_setups_daily

    build_daily_kpi_snapshot(source=source)
    snapshots = run_all_setups_daily(source=source)

    # ── 2. Meta-Labeling ──────────────────────────────────────────────────
    if do_meta:
        logger.info("\n[2/5] Meta-labeling: training models...")
        from src.optimizer.meta_labeling import train_meta_model, _ensure_meta_table
        from src.connectors.trade_logger import fetch_recent_trades
        from src.features.feature_store import run_feature_pipeline
        _ensure_meta_table()

        for sid in ALL_SETUPS:
            trades = fetch_recent_trades(sid, source=source, n=500)
            if trades.empty:
                logger.warning(f"      No trades for {sid} — skip meta training")
                continue
            try:
                feat_df = run_feature_pipeline("gold", "H4", verbose=False)
                if not feat_df.empty:
                    meta = train_meta_model(trades, feat_df, sid)
                    if meta:
                        logger.info(f"      {sid}: Brier={meta.train_brier:.4f}")
            except Exception as e:
                logger.warning(f"      {sid} meta failed: {e}")
    else:
        logger.info("\n[2/5] Meta-labeling: skipped (use --meta to enable)")

    # ── 3. Event-driven simulation ────────────────────────────────────────
    if do_sim:
        logger.info("\n[3/5] Event-driven simulation...")
        from src.execution.event_sim import EventDrivenSimulator
        from src.features.data_ingestion import ingest

        df = ingest("gold", "H4")
        if not df.empty:
            df["session_tag"] = "london"
            sim = EventDrivenSimulator("gold", pip_size=0.01)
            sim.run(df.iloc[:500])
            rpt = sim.get_execution_report()
            logger.info(f"      Sim complete: {rpt.get('n_trades', 0)} trades | "
                        f"fill_rate={rpt.get('fill_rate', 0):.1%} | "
                        f"final_equity={rpt.get('final_equity', 0):.2f}")
    else:
        logger.info("\n[3/5] Event-driven simulation: skipped (use --sim to enable)")

    # ── 4. Performance Reports ────────────────────────────────────────────
    logger.info("\n[4/5] Generating performance reports...")
    from src.execution.performance_report import run_full_report
    results = run_full_report(source=source)

    for sid, r in results.items():
        health = r.get("health", {}).get("status", "?")
        m      = r.get("metrics", {})
        logger.info(f"      {'✅' if health == 'PASS' else '❌'} {sid}: "
                    f"Sharpe={m.get('sharpe', 0):.2f} | "
                    f"WR={m.get('win_rate', 0):.1%}")

    # ── 5. Summary ────────────────────────────────────────────────────────
    logger.info(f"\n{'═'*65}")
    logger.info("  Phase 4 Full — COMPLETE")
    logger.info(f"  Reports:   {Path('data/reports/').resolve()}")
    logger.info(f"  Snapshots: {Path('data/features/sentinel_snapshots/').resolve()}")
    logger.info(f"  KPI:       {Path('data/features/execution_kpi/').resolve()}")
    logger.info("═" * 65)

    if do_dash:
        logger.info("\n  🚀 Launching Streamlit dashboard...")
        import subprocess
        subprocess.run(["streamlit", "run", "src/dashboard/app.py"])


if __name__ == "__main__":
    main()
