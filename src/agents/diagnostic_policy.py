"""
src/agents/diagnostic_policy.py
=================================
Diagnostic decision engine (Phase 2 — Layer B3).

Encodes the improve / recalibrate / retire decision policy as explicit code rules.
Called after each Sentinel health check or optimization run.

Decision tree:
  CUSUM failure + no passing surrogate draft → RETIRE
  CUSUM failure + passing draft exists       → RECALIBRATE (hot-swap candidate)
  Stability ratio drop + drift detected      → IMPROVE (tighten filters or add factor)
  Health score degrading but not breached    → IMPROVE (targeted adjustment)
  All gates healthy                          → MAINTAIN (no action)

Each decision is logged to strategy_registry and sentinel_log.

Implements:
  - Playbook 8  (Bayesian Alpha Decay): CUSUM → retire or recalibrate
  - Playbook 10 (Recalibration Loop):   Sunday ghost backtest → hot-swap if IR higher
  - Phase 6     (Self-Healing):         auto-draft 5 improvement variants when decay detected
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from config.settings import SAFE_TO_TRADE_GATES
from src.database.schema import get_connection, now_utc

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Decision dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DiagnosticDecision:
    strategy_version_id: str
    action:     str          # "maintain" | "improve" | "recalibrate" | "retire"
    reason:     str
    evidence:   dict         = field(default_factory=dict)
    draft_ids:  list[str]    = field(default_factory=list)   # candidate run_ids for recalibration
    new_state:  str          = "active"
    timestamp:  datetime     = field(default_factory=lambda: datetime.now(timezone.utc))


# ─────────────────────────────────────────────────────────────────────────────
# Improvement draft generator (5 targeted variants)
# ─────────────────────────────────────────────────────────────────────────────

def generate_improvement_drafts(
    setup_id:    str,
    best_params: dict,
    decay_cause: str,    # "drawdown" | "win_rate" | "expectancy" | "slippage" | "regime"
) -> list[dict]:
    """
    Auto-generate 5 candidate parameter sets targeting the specific decay cause.
    Returns list of param dicts. Each will be backtested separately.

    Analogous to Playbook 10: "agent creates 5 draft improvements."
    """
    drafts = []
    p = best_params.copy()

    if decay_cause in ("drawdown", "slippage"):
        # Tighten SL (reduce risk per trade)
        drafts.append({**p, "sl_atr_multiplier": max(1.0, p.get("sl_atr_multiplier", 2.0) * 0.8),
                       "_draft_note": "Tighten SL: -20%"})
        # Reduce TP target (take profit earlier)
        drafts.append({**p, "tp1_rr_fallback": max(0.8, p.get("tp1_rr_fallback", 1.5) * 0.85),
                       "_draft_note": "Earlier TP1"})

    if decay_cause in ("win_rate", "expectancy"):
        # Add volume filter (stricter entry)
        drafts.append({**p, "volume_z_threshold": p.get("volume_z_threshold", 2.0) + 0.5,
                       "_draft_note": "Add volume filter: +0.5σ"})
        # Tighten FVG size requirement
        drafts.append({**p, "min_size_atr_multiplier": p.get("min_size_atr_multiplier", 1.5) + 0.3,
                       "_draft_note": "Stricter FVG gate"})

    if decay_cause == "regime":
        # Restrict to Goldilocks regime only
        drafts.append({**p, "_draft_note": "Goldilocks-only regime filter",
                       "_regime_override": ["Low-Vol-Trend"]})

    # Always add one "regularisation" draft (remove weakest filter)
    drafts.append({**p, "entry_level_pct": 0.50, "price_tolerance_atr": 0.3,
                   "_draft_note": "Regularise: tighten entry tolerance"})

    # Pad to 5 drafts
    while len(drafts) < 5:
        drafts.append({**p, "_draft_note": f"Variation {len(drafts)+1}"})

    return drafts[:5]


# ─────────────────────────────────────────────────────────────────────────────
# Decay cause classifier
# ─────────────────────────────────────────────────────────────────────────────

def classify_decay_cause(
    sentinel_decision,    # SentinelDecision from sentinel.py
    recent_trades: pd.DataFrame,
    live_metrics:  dict,
    backtest_metrics: dict,
) -> str:
    """
    Determines the primary root cause of decay.
    Returns one of: "drawdown" | "win_rate" | "expectancy" | "slippage" | "regime" | "unknown"
    """
    if recent_trades.empty:
        return "unknown"

    # Slippage: if live slippage > backtest assumption
    avg_slippage = recent_trades.get("slippage_pips", pd.Series([0])).mean()
    if avg_slippage > 3.0:
        return "slippage"

    # Win rate collapse
    live_wr   = live_metrics.get("win_rate", 0.5)
    bt_wr     = backtest_metrics.get("win_rate", 0.5)
    if live_wr < bt_wr * 0.70:
        return "win_rate"

    # Drawdown expansion
    live_dd = live_metrics.get("drawdown", 0)
    bt_dd   = backtest_metrics.get("drawdown", 0)
    if live_dd > bt_dd * 1.5:
        return "drawdown"

    # Expectancy collapse
    if "pnl_r" in recent_trades.columns:
        live_exp = recent_trades["pnl_r"].mean()
        if live_exp < 0:
            return "expectancy"

    return "regime"


# ─────────────────────────────────────────────────────────────────────────────
# Core decision logic
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_strategy(
    strategy_version_id: str,
    setup_id:            str,
    best_params:         dict,
    sentinel_decision,            # SentinelDecision from sentinel.py
    recent_trades:       pd.DataFrame,
    live_metrics:        dict,
    backtest_metrics:    dict,
    candidate_run_ids:   list[str] | None = None,  # from optimization_runs table
) -> DiagnosticDecision:
    """
    Full diagnostic evaluation. Implements the improve/recalibrate/retire decision tree.

    Called:
    - After every Sentinel hard_cut
    - On the weekly governance review cadence
    - After Playbook 10 Sunday ghost backtest
    """
    action_type = sentinel_decision.action_type
    health      = sentinel_decision.health_score
    cusum_val   = sentinel_decision.cusum_value

    evidence = {
        "health_score":    health,
        "cusum_value":     cusum_val,
        "current_dd":      sentinel_decision.current_dd,
        "live_sharpe":     live_metrics.get("sharpe", 0),
        "backtest_sharpe": backtest_metrics.get("sharpe", 0),
        "live_win_rate":   live_metrics.get("win_rate", 0),
        "bt_win_rate":     backtest_metrics.get("win_rate", 0),
    }

    # ── RETIRE ──────────────────────────────────────────────────────────────
    if action_type == "hard_cut" and not candidate_run_ids:
        decision = DiagnosticDecision(
            strategy_version_id=strategy_version_id,
            action="retire",
            reason=(f"Hard cut triggered (health={health:.2f}, CUSUM={cusum_val:.2f}) "
                    f"and no candidate strategy available to replace."),
            evidence=evidence,
            new_state="retired",
        )
        _persist(decision, setup_id, best_params)
        return decision

    # ── RECALIBRATE (hot-swap candidate) ────────────────────────────────────
    if action_type == "hard_cut" and candidate_run_ids:
        # Find the best candidate from optimization_runs
        best_candidate = _fetch_best_candidate(setup_id, candidate_run_ids)
        decision = DiagnosticDecision(
            strategy_version_id=strategy_version_id,
            action="recalibrate",
            reason=(f"Hard cut + candidate available. Hot-swapping to run_id={best_candidate}."),
            evidence={**evidence, "promoted_run_id": best_candidate},
            draft_ids=[best_candidate] if best_candidate else [],
            new_state="paper_live",
        )
        _persist(decision, setup_id, best_params)
        return decision

    # ── IMPROVE (soft_cut or degrading health) ───────────────────────────────
    if action_type == "soft_cut" or health < 0.55:
        decay_cause = classify_decay_cause(
            sentinel_decision, recent_trades, live_metrics, backtest_metrics
        )
        drafts = generate_improvement_drafts(setup_id, best_params, decay_cause)
        draft_ids = [f"draft_{i+1}_{uuid.uuid4().hex[:4]}" for i in range(len(drafts))]

        decision = DiagnosticDecision(
            strategy_version_id=strategy_version_id,
            action="improve",
            reason=(f"Decay detected (health={health:.2f}, cause={decay_cause}). "
                    f"Generated {len(drafts)} improvement drafts for backtesting."),
            evidence={**evidence, "decay_cause": decay_cause, "drafts": drafts},
            draft_ids=draft_ids,
            new_state="decaying",
        )
        _persist(decision, setup_id, best_params)
        return decision

    # ── MAINTAIN ─────────────────────────────────────────────────────────────
    return DiagnosticDecision(
        strategy_version_id=strategy_version_id,
        action="maintain",
        reason=f"All gates healthy. Health={health:.2f}, CUSUM={cusum_val:.2f}",
        evidence=evidence,
        new_state="active",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Sunday Recalibration Loop (Playbook 10)
# ─────────────────────────────────────────────────────────────────────────────

def sunday_recalibration_check(
    setup_id:       str,
    strategy_version_id: str,
    df_recent:      pd.DataFrame,
    active_params:  dict,
    config:         dict,
    ir_improvement_threshold: float = 0.15,   # candidate IR must be > 15% better
) -> DiagnosticDecision:
    """
    Playbook 10: Every Sunday, runs a ghost backtest on the last 4 weeks of data.
    If a recalibrated version outperforms by > ir_improvement_threshold, hot-swap.

    ir_improvement_threshold: candidate sharpe must exceed active by this fraction.
    """
    from src.optimizer.optuna_study import run_study
    from src.optimizer.backtest_runner import run_backtest

    logger.info(f"[Sunday Recal] Starting ghost backtest for {setup_id}")

    # Current active performance on recent data
    active_metrics = run_backtest(df_recent, setup_id, active_params)
    active_sharpe  = active_metrics.get("sharpe", 0.0)

    # Run a quick Optuna study on recent data (reduced trials for speed)
    results = run_study(setup_id, df_recent, config, n_trials=20, verbose=False)
    cand_sharpe = results.get("oos_metrics", {}).get("sharpe", 0.0)

    ir_current   = active_sharpe
    ir_candidate = cand_sharpe
    ir_ratio     = (ir_candidate - ir_current) / max(abs(ir_current), 1e-8)

    logger.info(f"[Sunday Recal] Active IR={ir_current:.2f} | Candidate IR={ir_candidate:.2f} | "
                f"Improvement={ir_ratio:.2%}")

    if ir_ratio > ir_improvement_threshold and results.get("passed"):
        logger.info("[Sunday Recal] ✅ Hot-swapping to candidate params")
        decision = DiagnosticDecision(
            strategy_version_id=strategy_version_id,
            action="recalibrate",
            reason=(f"Sunday recal: candidate IR {ir_ratio:.2%} better than active. "
                    f"Nested WFA passed. Hot-swapping."),
            evidence={
                "active_sharpe": ir_current,
                "candidate_sharpe": ir_candidate,
                "ir_improvement": ir_ratio,
                "candidate_run_id": results.get("run_id"),
            },
            draft_ids=[results.get("run_id", "")],
            new_state="paper_live",
        )
    else:
        logger.info("[Sunday Recal] ✋ No hot-swap — candidate not significantly better")
        decision = DiagnosticDecision(
            strategy_version_id=strategy_version_id,
            action="maintain",
            reason=f"Sunday recal: candidate IR improvement={ir_ratio:.2%} below threshold {ir_improvement_threshold:.2%}",
            evidence={"active_sharpe": ir_current, "candidate_sharpe": ir_candidate},
            new_state="active",
        )

    _persist(decision, setup_id, active_params)
    return decision


# ─────────────────────────────────────────────────────────────────────────────
# DB helpers
# ─────────────────────────────────────────────────────────────────────────────

def _persist(decision: DiagnosticDecision, setup_id: str, params: dict) -> None:
    """Write the decision to strategy_registry and sentinel_log."""
    conn = get_connection()
    try:
        version_id = decision.strategy_version_id
        conn.execute("""
            INSERT OR REPLACE INTO strategy_registry
                (strategy_version_id, setup_id, version, state, failure_condition, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, [
            version_id, setup_id, 1,
            decision.new_state,
            decision.reason if decision.action in ("retire", "recalibrate") else None,
            json.dumps({"action": decision.action, "evidence": decision.evidence}, default=str),
            decision.timestamp,
        ])
        conn.execute("""
            INSERT INTO sentinel_log
                (log_id, strategy_version_id, timestamp_utc, trigger_type,
                 trigger_value, threshold, action_taken, previous_state, new_state, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            str(uuid.uuid4())[:8], version_id, decision.timestamp,
            "diagnostic_policy",
            decision.evidence.get("health_score", 0),
            0.55,
            decision.action,
            "active",
            decision.new_state,
            decision.reason,
        ])
        conn.commit()
    except Exception as e:
        logger.error(f"Diagnostic persist failed: {e}")
    finally:
        conn.close()


def _fetch_best_candidate(setup_id: str, candidate_run_ids: list[str]) -> Optional[str]:
    """Return the run_id of the best candidate from optimization_runs."""
    if not candidate_run_ids:
        return None
    conn = get_connection()
    try:
        ids_str = ", ".join([f"'{r}'" for r in candidate_run_ids])
        result = conn.execute(f"""
            SELECT run_id FROM optimization_runs
            WHERE setup_id = '{setup_id}'
              AND run_id IN ({ids_str})
              AND passed_safe_to_trade = TRUE
            ORDER BY stability_ratio DESC
            LIMIT 1
        """).fetchone()
        return result[0] if result else None
    finally:
        conn.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Diagnostic policy loaded.")
    print("Call evaluate_strategy() after each Sentinel check.")
    print("Call sunday_recalibration_check() on weekly governance cadence.")
