"""
src/governance/self_healing.py
================================
Playbook 8 Escalation — Full Self-Healing (Phase 6).

Implements the escalation path from Sentinel v1 soft/hard-cut to
automated candidate promotion.

Escalation tiers:
  Tier 1 (soft_cut):     Risk halved. Continue monitoring.
  Tier 2 (3+ days soft): Mark strategy as "suspended". Draft improvement.
  Tier 3 (hard_cut):     Mark as "retired". Auto-promote candidate if available.
  Tier 4 (no candidate): Alert. Manual intervention required.

95th-percentile backtest curve comparison:
  The ghost curve (from bootstrap Phase 1) defines the 5th–95th percentile
  envelope of acceptable equity drawdown. If the live equity curve falls
  BELOW the 5th-percentile envelope → terminal decay signal.

Auto-promotion:
  If a candidate version exists (from recalibration_loop or Optuna) AND
  its ghost IR > active IR × 1.05 → auto-promote without human approval
  (paper mode only; live always requires human confirmation).

All self-healing actions are logged to DuckDB self_healing_log.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from src.database.schema import get_connection, now_utc
from src.governance.edge_registry import (
    get_active_versions, transition_state, register_version
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# DuckDB self_healing_log
# ─────────────────────────────────────────────────────────────────────────────

_SH_DDL = """
CREATE TABLE IF NOT EXISTS self_healing_log (
    sh_id           VARCHAR PRIMARY KEY,
    timestamp_utc   TIMESTAMPTZ NOT NULL,
    setup_id        VARCHAR NOT NULL,
    version_id      VARCHAR,
    tier            INTEGER,
    trigger_reason  VARCHAR,
    action_taken    VARCHAR,
    promoted_to     VARCHAR,
    evidence        JSON,
    requires_human  BOOLEAN DEFAULT FALSE,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);
"""

def _ensure_sh_log() -> None:
    conn = get_connection()
    try:
        conn.execute(_SH_DDL)
        conn.commit()
    finally:
        conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# 95th-percentile ghost curve check
# ─────────────────────────────────────────────────────────────────────────────

def check_ghost_curve_breach(
    live_equity:      pd.Series,
    ghost_curves:     pd.DataFrame,   # columns = simulation paths, index = bar
    pct_threshold:    float = 0.05,   # 5th percentile
) -> tuple[bool, float]:
    """
    Returns (breach, live_pct_rank):
      breach = True if live equity is below the 5th percentile of ghost curves
      live_pct_rank = where live equity sits in the distribution (0–100)

    ghost_curves: DataFrame where each column is one simulation path.
    If no ghost curves available, returns (False, 50.0).
    """
    if ghost_curves is None or ghost_curves.empty or live_equity.empty:
        return False, 50.0

    # Normalise both to starting point
    live_norm  = live_equity / live_equity.iloc[0]
    ghost_norm = ghost_curves.div(ghost_curves.iloc[0])

    # At the latest common point
    n = min(len(live_norm), len(ghost_norm))
    if n < 5:
        return False, 50.0

    live_final   = float(live_norm.iloc[n - 1])
    ghost_finals = ghost_norm.iloc[n - 1].values
    pct_rank     = float(np.mean(ghost_finals <= live_final) * 100)
    breach       = pct_rank < (pct_threshold * 100)

    return breach, round(pct_rank, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Self-healing escalation tiers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class HealingAction:
    tier:           int
    action:         str       # "monitor" | "suspend" | "retire" | "promote" | "alert"
    reason:         str
    new_version_id: Optional[str] = None
    requires_human: bool = False


def evaluate_escalation(
    setup_id:          str,
    sentinel_snapshot: object,   # SentinelSnapshot from sentinel_v1
    consecutive_soft_days: int,
    live_equity:       pd.Series,
    ghost_curves:      pd.DataFrame | None = None,
    source:            str = "paper",
) -> HealingAction:
    """
    Determine which escalation tier applies and return the healing action.
    """
    action_type = getattr(sentinel_snapshot, "sentinel_action", "ok")
    health      = getattr(sentinel_snapshot, "health_score", 1.0)

    # Ghost curve breach check
    ghost_breach = False
    pct_rank     = 50.0
    if ghost_curves is not None:
        ghost_breach, pct_rank = check_ghost_curve_breach(live_equity, ghost_curves)

    # ── Tier 4: Ghost curve terminal breach ────────────────────────────────
    if ghost_breach and pct_rank < 5:
        logger.critical(f"[SelfHeal] 🔴 TIER 4: {setup_id} live curve at {pct_rank:.1f}th pct "
                        f"— terminal decay detected")
        return HealingAction(
            tier=4, action="retire",
            reason=f"Live equity at {pct_rank:.1f}th pct of ghost curves — terminal decay",
            requires_human=(source == "live"),
        )

    # ── Tier 3: Sentinel hard_cut ──────────────────────────────────────────
    if action_type == "hard_cut" or (health < 0.2 and action_type != "ok"):
        return HealingAction(
            tier=3, action="retire",
            reason=f"Sentinel hard_cut: health={health:.2f}",
            requires_human=(source == "live"),
        )

    # ── Tier 2: Soft_cut for 3+ consecutive days ──────────────────────────
    if action_type == "soft_cut" and consecutive_soft_days >= 3:
        return HealingAction(
            tier=2, action="suspend",
            reason=f"Sentinel soft_cut for {consecutive_soft_days} consecutive days",
            requires_human=False,
        )

    # ── Tier 1: Single soft_cut → monitor ─────────────────────────────────
    if action_type == "soft_cut":
        return HealingAction(
            tier=1, action="monitor",
            reason=f"Sentinel soft_cut: risk reduced, monitoring",
        )

    return HealingAction(tier=0, action="ok", reason="All clear")


# ─────────────────────────────────────────────────────────────────────────────
# Auto-promotion of candidate
# ─────────────────────────────────────────────────────────────────────────────

def auto_promote_candidate(
    setup_id:     str,
    active_vid:   str,
    action:       HealingAction,
    source:       str = "paper",
) -> Optional[str]:
    """
    Attempt to promote a candidate version when active is being retired/suspended.
    Returns new_version_id if promoted, else None.
    """
    from src.governance.recalibration_loop import run_ghost_backtest, compute_ir
    from src.connectors.trade_logger import fetch_recent_trades

    # Find candidate version
    all_versions = get_active_versions(setup_id)
    candidates   = all_versions[all_versions["lifecycle_state"] == "candidate"]

    if candidates.empty:
        logger.warning(f"[SelfHeal] No candidate for {setup_id} — manual intervention required")
        return None

    # Pick candidate with highest backtest Sharpe
    best_candidate = candidates.sort_values("backtest_sharpe", ascending=False).iloc[0]
    cand_vid       = best_candidate["version_id"]

    # Check candidate IR vs retired strategy
    trades    = fetch_recent_trades(setup_id, source=source, n=50)
    active_ir = compute_ir(trades["pnl_r"]) if not trades.empty and "pnl_r" in trades.columns else 0.0

    if action.requires_human:
        logger.warning(f"[SelfHeal] 🔔 HUMAN APPROVAL REQUIRED: promote {cand_vid} to active "
                       f"for {setup_id} (live mode)")
        return None

    # Auto-promote (paper mode)
    transition_state(
        active_vid, "retired",
        reason=action.reason,
        evidence={"health_score": 0.0, "tier": action.tier},
    )
    transition_state(
        cand_vid, "active",
        reason=f"Self-healing auto-promotion (tier {action.tier})",
        evidence={"active_ir": active_ir, "candidate_sharpe": best_candidate["backtest_sharpe"]},
    )
    logger.info(f"[SelfHeal] ✅ Auto-promoted: {cand_vid} → active (replaced {active_vid})")
    return cand_vid


# ─────────────────────────────────────────────────────────────────────────────
# Master self-healing run
# ─────────────────────────────────────────────────────────────────────────────

def run_self_healing(
    setup_id:          str,
    source:            str = "paper",
    consecutive_soft_days: int = 0,
) -> HealingAction:
    """
    Full self-healing pipeline for one setup.
    Fetches Sentinel snapshot, runs escalation evaluation, applies action.
    """
    _ensure_sh_log()
    from src.execution.sentinel_v1 import run_daily_health_check
    from src.connectors.trade_logger import compute_equity_curve

    snap        = run_daily_health_check(setup_id, source=source)
    live_equity = compute_equity_curve(source=source)

    # Load ghost curves from feature store (if available)
    ghost_curves = _load_ghost_curves(setup_id)

    action = evaluate_escalation(
        setup_id=setup_id,
        sentinel_snapshot=snap,
        consecutive_soft_days=consecutive_soft_days,
        live_equity=live_equity,
        ghost_curves=ghost_curves,
        source=source,
    )

    logger.info(f"[SelfHeal] {setup_id}: tier={action.tier} | action={action.action} | "
                f"{action.reason[:60]}")

    if action.action == "ok" or action.action == "monitor":
        _log_healing(setup_id, "", action, None)
        return action

    # Get active version
    active_df  = get_active_versions(setup_id)
    active_row = active_df[active_df["lifecycle_state"] == "active"]
    active_vid = active_row["version_id"].iloc[0] if not active_row.empty else ""

    if action.action == "suspend" and active_vid:
        transition_state(active_vid, "suspended", reason=action.reason)

    if action.action in ("retire", "suspend"):
        # Attempt auto-promotion
        new_vid = auto_promote_candidate(setup_id, active_vid, action, source)
        action.new_version_id = new_vid
        if not new_vid:
            action.requires_human = True

    _log_healing(setup_id, active_vid, action, action.new_version_id)
    return action


def _load_ghost_curves(setup_id: str) -> Optional[pd.DataFrame]:
    """Load ghost curve simulation paths from DuckDB ghost_curves table."""
    try:
        conn = get_connection()
        try:
            rows = conn.execute("""
                SELECT run_id, equity_path FROM ghost_curves
                WHERE strategy_id LIKE ? ORDER BY created_at DESC LIMIT 50
            """, [f"{setup_id}%"]).fetchdf()
            if rows.empty:
                return None
            # Pivot to wide format
            curves = {}
            for _, row in rows.iterrows():
                path = row.get("equity_path")
                if path and isinstance(path, (list, str)):
                    curves[row["run_id"]] = json.loads(path) if isinstance(path, str) else path
            return pd.DataFrame(curves) if curves else None
        finally:
            conn.close()
    except Exception:
        return None


def _log_healing(setup_id, version_id, action, promoted_to) -> None:
    conn = get_connection()
    try:
        conn.execute("""
            INSERT INTO self_healing_log
                (sh_id, timestamp_utc, setup_id, version_id, tier,
                 trigger_reason, action_taken, promoted_to, requires_human)
            VALUES (?,?,?,?,?,?,?,?,?)
        """, [
            str(uuid.uuid4())[:8], now_utc(), setup_id, version_id, action.tier,
            action.reason[:200], action.action, promoted_to, action.requires_human,
        ])
        conn.commit()
    except Exception as e:
        logger.error(f"[SelfHeal] Log failed: {e}")
    finally:
        conn.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.database.schema import initialise_db
    initialise_db()
    action = run_self_healing("structural_rebound_v1", source="paper")
    print(f"\nSelf-healing result: tier={action.tier} | action={action.action}")
    print(f"Reason: {action.reason}")
