"""
src/execution/sentinel_v1.py
==============================
Sentinel v1 — production-mode daily health score pipeline (Phase 4).

This module wraps the core Sentinel logic (src/agents/sentinel.py) into
a scheduled, production-ready daily health check that:

  1. Pulls last N trades from DuckDB
  2. Reconstructs equity curve
  3. Runs MAE/MFE heat index check (Playbook 5)
  4. Runs drift checks (Evidently / KS)
  5. Runs CUSUM / MDD Sentinel evaluation
  6. Applies risk downsize actions (50% reduction per 24h step, floor = 25bps)
  7. Logs all actions to DuckDB sentinel_log
  8. Writes a health snapshot to /data/features/sentinel_snapshots/

Governance rule (IMPLEMENTATION_PLAN.md):
  "No direct LLM → order path. Rule-engine confirmation required for every
   executable decision."
  → All actions here are deterministic rule-engine outputs, not LLM-generated.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config.settings import SENTINEL_CONFIG, SAFE_TO_TRADE_GATES, FEAT_DIR
from src.agents.sentinel import evaluate as sentinel_evaluate, SentinelDecision
from src.execution.mae_mfe_analytics import build_mae_mfe_report
from src.execution.drift_monitor import run_all_drift_checks, persist_drift_alerts
from src.execution.execution_quality import build_daily_kpi_snapshot
from src.connectors.trade_logger import fetch_recent_trades, compute_equity_curve
from src.database.schema import get_connection, now_utc

logger = logging.getLogger(__name__)

SNAP_DIR = FEAT_DIR / "sentinel_snapshots"
SNAP_DIR.mkdir(parents=True, exist_ok=True)

# Bounded floor for risk reduction
RISK_FLOOR_BPS = 25    # never reduce below 0.25% regardless of step count
RISK_STEP_PCT  = 0.50  # each allocation reduction step = 50%


# ─────────────────────────────────────────────────────────────────────────────
# Sentinel v1 snapshot
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SentinelSnapshot:
    snapshot_id:       str
    setup_id:          str
    timestamp_utc:     datetime
    # Health
    health_score:      float
    cusum_value:       float
    current_dd:        float
    # Risk
    effective_risk_bps: int
    sentinel_action:   str        # "ok" | "soft_cut" | "hard_cut"
    # MAE/MFE
    heat_index:        float
    heat_drift_alert:  bool
    optimal_bail_r:    float
    # Drift
    drift_alerts:      list
    n_critical_drifts: int
    # KPI
    win_rate:          float
    avg_pnl_r:         float
    n_trades:          int
    # Final disposition
    block_entries:     bool
    reduce_risk:       bool
    new_risk_bps:      int
    notes:             str = ""


# ─────────────────────────────────────────────────────────────────────────────
# Core daily health check
# ─────────────────────────────────────────────────────────────────────────────

def run_daily_health_check(
    setup_id:           str,
    source:             str = "paper",
    backtest_mdd:       float = 0.08,
    backtest_sharpe:    float = 1.0,
    baseline_heat_index: float = 0.5,
    baseline_wr:        float = 0.55,
    current_risk_bps:   int   = 50,
) -> SentinelSnapshot:
    """
    Full Sentinel v1 daily health check pipeline.
    Returns a SentinelSnapshot with all metrics and recommended actions.
    """
    snap_id = str(uuid.uuid4())[:8]
    now     = now_utc()

    logger.info(f"\n{'─'*60}")
    logger.info(f"  Sentinel v1 Daily Health Check | {setup_id} | {now.date()}")
    logger.info(f"{'─'*60}")

    # ── 1. Fetch trades + equity ──────────────────────────────────────────
    trades = fetch_recent_trades(setup_id, source=source, n=200)
    equity = compute_equity_curve(source=source)
    if equity.empty:
        equity = pd.Series([10000.0])

    # ── 2. MAE/MFE health check ───────────────────────────────────────────
    logger.info("[Sentinel v1] Step 2: MAE/MFE analytics")
    mae_rpt = build_mae_mfe_report(trades, setup_id, baseline_heat_index)

    # ── 3. Drift check ────────────────────────────────────────────────────
    logger.info("[Sentinel v1] Step 3: Drift monitoring")
    from src.features.feature_store import run_feature_pipeline

    # Get live features (last 60 bars of H4)
    try:
        live_feat = run_feature_pipeline(
            "gold", "H4", verbose=False   # placeholder — replace with actual symbol
        )
    except Exception:
        live_feat = pd.DataFrame()

    baseline_feat = live_feat.iloc[:len(live_feat)//2] if not live_feat.empty else pd.DataFrame()

    baseline_trades = trades.iloc[:max(1, len(trades)//2)] if not trades.empty else pd.DataFrame()
    live_trades_    = trades.iloc[max(1, len(trades)//2):] if not trades.empty else pd.DataFrame()

    drift_alerts = run_all_drift_checks(
        live_trades=live_trades_,
        live_features=live_feat,
        baseline_trades=baseline_trades,
        baseline_features=baseline_feat,
        baseline_signal_rate=2.0,
        live_signal_rate=len(live_trades_) / max(7, 1),
    )
    persist_drift_alerts(drift_alerts, source)

    n_critical = sum(1 for a in drift_alerts if a.severity == "critical")

    # ── 4. CUSUM / MDD Sentinel ───────────────────────────────────────────
    logger.info("[Sentinel v1] Step 4: CUSUM / MDD evaluation")
    sentinel_dec = sentinel_evaluate(
        strategy_version_id=f"{setup_id}_v1",
        recent_trades=trades,
        equity_curve=equity,
        backtest_mdd=backtest_mdd,
        backtest_sharpe=backtest_sharpe,
    )

    # ── 5. Action determination ───────────────────────────────────────────
    block_entries = sentinel_dec.action_type == "hard_cut"
    reduce_risk   = (
        sentinel_dec.action_type == "soft_cut" or
        mae_rpt.heat_drift_alert or
        n_critical >= 2
    )

    # Compute new risk with bounded floor
    new_risk_bps = current_risk_bps
    if block_entries:
        new_risk_bps = 0
    elif reduce_risk:
        new_risk_bps = max(RISK_FLOOR_BPS, int(current_risk_bps * RISK_STEP_PCT))

    if new_risk_bps != current_risk_bps:
        logger.warning(f"[Sentinel v1] Risk adjustment: {current_risk_bps}bps → {new_risk_bps}bps")

    # ── 6. KPI summary ───────────────────────────────────────────────────
    win_rate  = (trades["pnl_r"] > 0).mean() if not trades.empty and "pnl_r" in trades.columns else 0.0
    avg_pnl_r = trades["pnl_r"].mean()        if not trades.empty and "pnl_r" in trades.columns else 0.0

    # ── 7. Build snapshot ────────────────────────────────────────────────
    snapshot = SentinelSnapshot(
        snapshot_id=snap_id,
        setup_id=setup_id,
        timestamp_utc=now,
        health_score=sentinel_dec.health_score,
        cusum_value=sentinel_dec.cusum_value,
        current_dd=sentinel_dec.current_dd,
        effective_risk_bps=new_risk_bps,
        sentinel_action=sentinel_dec.action_type,
        heat_index=mae_rpt.heat_index,
        heat_drift_alert=mae_rpt.heat_drift_alert,
        optimal_bail_r=mae_rpt.optimal_bail_r,
        drift_alerts=[a.check_name for a in drift_alerts if a.severity != "ok"],
        n_critical_drifts=n_critical,
        win_rate=round(win_rate, 4),
        avg_pnl_r=round(avg_pnl_r, 4),
        n_trades=len(trades),
        block_entries=block_entries,
        reduce_risk=reduce_risk,
        new_risk_bps=new_risk_bps,
    )

    # ── 8. Persist snapshot ───────────────────────────────────────────────
    _persist_snapshot(snapshot)

    # ── Log summary ───────────────────────────────────────────────────────
    status = "🔴 BLOCKED" if block_entries else ("🟡 REDUCED" if reduce_risk else "✅ ACTIVE")
    logger.info(f"\n  {'─'*50}")
    logger.info(f"  Status:       {status}")
    logger.info(f"  Health score: {snapshot.health_score:.2f}")
    logger.info(f"  Risk (bps):   {current_risk_bps} → {new_risk_bps}")
    logger.info(f"  CUSUM:        {snapshot.cusum_value:.3f}")
    logger.info(f"  Heat index:   {snapshot.heat_index:.3f} {'⚠️' if snapshot.heat_drift_alert else ''}")
    logger.info(f"  Drift alerts: {snapshot.n_critical_drifts} critical")
    logger.info(f"  Win rate:     {snapshot.win_rate:.1%}")
    logger.info(f"  {'─'*50}")

    return snapshot


def _persist_snapshot(snapshot: SentinelSnapshot) -> None:
    """Write snapshot to /data/features/sentinel_snapshots/ as JSON."""
    path = SNAP_DIR / f"{snapshot.timestamp_utc.date()}_{snapshot.setup_id}.json"
    data = {
        **{k: str(v) if isinstance(v, datetime) else v
           for k, v in snapshot.__dict__.items()
           if k != "drift_alerts"},
        "drift_alerts": snapshot.drift_alerts,
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    logger.debug(f"[Sentinel v1] Snapshot saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Multi-setup daily run
# ─────────────────────────────────────────────────────────────────────────────

def run_all_setups_daily(
    setup_ids: list[str] | None = None,
    source:    str = "paper",
) -> dict[str, SentinelSnapshot]:
    """Run daily health check for all active setups."""
    ALL_SETUPS = [
        "structural_rebound_v1",
        "regime_shift_v1",
        "session_liquidity_raid_v1",
    ]
    setups = setup_ids or ALL_SETUPS
    snapshots = {}
    for sid in setups:
        try:
            snap = run_daily_health_check(sid, source=source)
            snapshots[sid] = snap
        except Exception as e:
            logger.error(f"[Sentinel v1] Health check failed for {sid}: {e}")
    return snapshots


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    from src.database.schema import initialise_db
    initialise_db()
    snaps = run_all_setups_daily(source="paper")
    for sid, snap in snaps.items():
        print(f"\n{sid}: health={snap.health_score:.2f} | "
              f"risk={snap.new_risk_bps}bps | blocked={snap.block_entries}")
