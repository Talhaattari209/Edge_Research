"""
run_phase6.py
=============
Phase 6 — Deployment, Monitoring, and Continuous Improvement.

Steps:
  1. Edge Registry: register/verify active strategy versions
  2. Sentinel v1 daily health check
  3. Self-healing escalation evaluation (all setups)
  4. Weekly governance report generation
  5. Recalibration loop (Sunday mode: run every Sunday or --recal flag)
  6. Experiment registry audit

Usage:
  python run_phase6.py [source] [--recal] [--weekly]

  Examples:
    python run_phase6.py                           # daily run, paper
    python run_phase6.py paper --recal             # include recalibration
    python run_phase6.py paper --recal --weekly    # full Sunday cycle
    python run_phase6.py live  --weekly            # governance only, live
"""

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase6")

ALL_SETUPS = [
    "structural_rebound_v1",
    "regime_shift_v1",
    "session_liquidity_raid_v1",
]


def main():
    args     = sys.argv[1:]
    source   = args[0] if args and not args[0].startswith("--") else "paper"
    do_recal = "--recal" in args
    do_weekly = "--weekly" in args

    # Auto-detect Sunday
    is_sunday = datetime.now(timezone.utc).weekday() == 6
    if is_sunday:
        do_recal  = True
        do_weekly = True

    logger.info("═" * 65)
    logger.info(f"  Phase 6 — Governance & Continuous Improvement")
    logger.info(f"  Source: {source} | Recal: {do_recal} | Weekly: {do_weekly}")
    logger.info(f"  {'[SUNDAY CYCLE]' if is_sunday else ''}")
    logger.info("═" * 65)

    from src.database.schema import initialise_db
    initialise_db()

    from src.governance.edge_registry import ensure_edge_registry
    from src.governance.weekly_governance import ensure_experiment_registry
    ensure_edge_registry()
    ensure_experiment_registry()

    # ── 1. Edge Registry bootstrap ────────────────────────────────────────
    logger.info("\n[1/5] Edge Registry: verifying active versions...")
    from src.governance.edge_registry import (
        get_active_versions, register_version, transition_state
    )

    active = get_active_versions()
    if active.empty:
        logger.info("      No registered versions — bootstrapping defaults...")
        for sid in ALL_SETUPS:
            vid = register_version(
                setup_id=sid,
                config={"entry_atr_mult": 1.5, "fvg_min_pips": 5, "ob_vol_z": 1.5},
                backtest_sharpe=1.0, backtest_mdd=-0.07, backtest_wr=0.55,
                ic_mean=0.035, ic_tstat=2.1,
                initial_state="paper",
                notes="Auto-bootstrapped by run_phase6.py",
            )
            logger.info(f"      Registered: {vid}")
    else:
        logger.info(f"      {len(active)} versions found:")
        for _, row in active.iterrows():
            logger.info(f"        {row['version_id']:30s} | {row['lifecycle_state']:10s} | "
                        f"hash={row.get('config_hash','')[:8]}")

    # ── 2. Sentinel v1 daily health check ─────────────────────────────────
    logger.info("\n[2/5] Sentinel v1 daily health check...")
    from src.execution.sentinel_v1 import run_all_setups_daily
    snapshots = run_all_setups_daily(source=source)

    # ── 3. Self-healing escalation ────────────────────────────────────────
    logger.info("\n[3/5] Self-healing escalation...")
    from src.governance.self_healing import run_self_healing

    healing_results = {}
    for sid in ALL_SETUPS:
        action = run_self_healing(sid, source=source)
        healing_results[sid] = action
        icon = {0: "✅", 1: "🟡", 2: "🟠", 3: "🔴", 4: "💀"}.get(action.tier, "?")
        logger.info(f"      {icon} {sid}: tier={action.tier} | {action.action} | "
                    f"{action.reason[:50]}")

    # ── 4. Recalibration loop (Sunday / --recal) ──────────────────────────
    if do_recal:
        logger.info("\n[4/5] Recalibration loop (Playbook 10)...")
        from src.governance.recalibration_loop import run_all_recalibrations
        recal_results = run_all_recalibrations(source=source)
        for sid, r in recal_results.items():
            icon = "🔁" if r.hot_swap_triggered else ("🔒" if r.param_freeze else "⬜")
            logger.info(f"      {icon} {sid}: {r.outcome} | IR: {r.active_ir:.3f} → "
                        f"candidate={r.candidate_ir:.3f}")
    else:
        logger.info("\n[4/5] Recalibration: skipped (use --recal or run on Sunday)")

    # ── 5. Weekly governance report ────────────────────────────────────────
    if do_weekly:
        logger.info("\n[5/5] Weekly governance report...")
        from src.governance.weekly_governance import generate_weekly_report
        report = generate_weekly_report(source=source)
        s = report.get("governance_summary", {})
        logger.info(f"      Active: {s.get('n_active',0)} | Suspended: {s.get('n_suspended',0)} | "
                    f"Promoted this week: {s.get('n_promoted',0)} | Retired: {s.get('n_retired',0)}")
        logger.info(f"      Report: {Path('data/reports/governance/').resolve()}")
    else:
        logger.info("\n[5/5] Weekly report: skipped (use --weekly or run on Sunday)")

    # ── Summary ────────────────────────────────────────────────────────────
    logger.info(f"\n{'═'*65}")
    logger.info(f"  Phase 6 — COMPLETE")

    blocked = [sid for sid, snap in snapshots.items() if snap.block_entries]
    reduced = [sid for sid, snap in snapshots.items() if snap.reduce_risk and not snap.block_entries]
    logger.info(f"  Sentinel: {len(blocked)} blocked | {len(reduced)} risk-reduced | "
                f"{len(snapshots) - len(blocked) - len(reduced)} active")

    tier2_plus = [sid for sid, a in healing_results.items() if a.tier >= 2]
    if tier2_plus:
        logger.warning(f"  ⚠️  Self-healing tier 2+: {tier2_plus}")

    logger.info(f"\n  Edge Registry:     DuckDB:edge_registry + edge_transitions")
    logger.info(f"  Experiment Reg:    DuckDB:experiment_registry")
    logger.info(f"  Governance docs:   data/reports/governance/")
    logger.info(f"  Sentinel snaps:    data/features/sentinel_snapshots/")
    logger.info(f"\n  [Governance] No LLM sits on the execution path.")
    logger.info(f"  [Governance] All state transitions require rule-engine confirmation.")
    logger.info("═" * 65)


if __name__ == "__main__":
    main()
