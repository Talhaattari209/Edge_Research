"""
src/governance/edge_registry.py
==================================
Edge Registry — DuckDB-backed version control for all strategy configurations.
(Phase 6 — Functional Gap #4 from IMPLEMENTATION_PLAN.md)

Every strategy version has:
  - birth_date:          when it was first promoted to paper/live
  - config_hash:         SHA-256 of the YAML config at promotion time
  - validation_evidence: Sharpe, IC, Brier, WF stability at promotion
  - failure_conditions:  what conditions would trigger retirement
  - lifecycle_state:     research → paper → active → retired | suspended

State transitions (from IMPLEMENTATION_PLAN.md):
  research → paper      (Optuna + IC gates passed)
  paper    → active     (paper Sharpe > 0.8, n_trades ≥ 30 without Sentinel block)
  active   → retired    (Sentinel hard_cut + no recovery in 2 weeks)
  active   → suspended  (Sentinel soft_cut for > 5 consecutive days)
  suspended → active    (Recalibration loop promotes candidate → becomes new active)
  any      → retired    (Explicit governance decision)

Config hashes prevent parameter drift and enable audit trail.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml

from src.database.schema import get_connection, now_utc

logger = logging.getLogger(__name__)

VALID_STATES = frozenset({"research", "paper", "active", "retired", "suspended", "candidate"})


# ─────────────────────────────────────────────────────────────────────────────
# DuckDB schema
# ─────────────────────────────────────────────────────────────────────────────

_EDGE_REG_DDL = """
CREATE TABLE IF NOT EXISTS edge_registry (
    version_id          VARCHAR PRIMARY KEY,
    setup_id            VARCHAR NOT NULL,
    version_number      INTEGER NOT NULL DEFAULT 1,
    lifecycle_state     VARCHAR NOT NULL DEFAULT 'research',
    config_hash         VARCHAR NOT NULL,
    config_snapshot     JSON,
    -- Promotion evidence
    birth_date          DATE,
    promotion_date      TIMESTAMPTZ,
    promoted_by         VARCHAR DEFAULT 'system',  -- 'system' | 'human'
    -- Validation evidence
    backtest_sharpe     DOUBLE,
    backtest_mdd        DOUBLE,
    backtest_wr         DOUBLE,
    ic_mean             DOUBLE,
    ic_tstat            DOUBLE,
    brier_score         DOUBLE,
    wf_stability_ratio  DOUBLE,
    optuna_trial_id     INTEGER,
    -- Live performance (updated on retirement)
    live_sharpe         DOUBLE,
    live_mdd            DOUBLE,
    live_n_trades       INTEGER,
    -- Failure conditions
    failure_conditions  JSON,    -- {"max_dd": 0.10, "min_wr": 0.40, ...}
    retirement_reason   VARCHAR,
    retirement_date     TIMESTAMPTZ,
    -- Metadata
    notes               VARCHAR,
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    updated_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS edge_transitions (
    transition_id       VARCHAR PRIMARY KEY,
    version_id          VARCHAR NOT NULL,
    setup_id            VARCHAR NOT NULL,
    from_state          VARCHAR NOT NULL,
    to_state            VARCHAR NOT NULL,
    reason              VARCHAR,
    triggered_by        VARCHAR DEFAULT 'system',
    evidence            JSON,
    timestamp_utc       TIMESTAMPTZ NOT NULL,
    created_at          TIMESTAMPTZ DEFAULT NOW()
);
"""

def ensure_edge_registry() -> None:
    conn = get_connection()
    try:
        conn.execute(_EDGE_REG_DDL)
        conn.commit()
    finally:
        conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Config hashing
# ─────────────────────────────────────────────────────────────────────────────

def compute_config_hash(config: dict) -> str:
    """Deterministic SHA-256 of a config dict (sorted keys)."""
    canonical = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def load_config_from_yaml(yaml_path: Path) -> dict:
    with open(yaml_path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Registry operations
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EdgeVersion:
    version_id:         str
    setup_id:           str
    version_number:     int
    lifecycle_state:    str
    config_hash:        str
    config_snapshot:    dict
    birth_date:         Optional[datetime]
    backtest_sharpe:    float
    backtest_mdd:       float
    failure_conditions: dict


def register_version(
    setup_id:           str,
    config:             dict,
    backtest_sharpe:    float = 0.0,
    backtest_mdd:       float = 0.0,
    backtest_wr:        float = 0.0,
    ic_mean:            float = 0.0,
    ic_tstat:           float = 0.0,
    brier_score:        float = 0.25,
    wf_stability_ratio: float = 0.0,
    optuna_trial_id:    Optional[int] = None,
    initial_state:      str = "research",
    failure_conditions: Optional[dict] = None,
    notes:              str = "",
) -> str:
    """
    Register a new strategy version in the edge registry.
    Returns the version_id.
    """
    ensure_edge_registry()

    config_hash = compute_config_hash(config)

    # Check if this exact config hash already exists
    conn = get_connection()
    try:
        existing = conn.execute(
            "SELECT version_id FROM edge_registry WHERE config_hash = ? AND setup_id = ?",
            [config_hash, setup_id]
        ).fetchone()
        if existing:
            logger.info(f"[Registry] Config already registered: {existing[0]}")
            return existing[0]

        # Get next version number
        last_v = conn.execute(
            "SELECT MAX(version_number) FROM edge_registry WHERE setup_id = ?", [setup_id]
        ).fetchone()
        version_number = (last_v[0] or 0) + 1

        version_id = f"{setup_id}_v{version_number}"
        fail_conds = failure_conditions or {
            "max_dd":        0.10,
            "min_wr":        0.40,
            "min_sharpe":    0.50,
            "max_cusum":     5.0,
            "min_n_trades":  10,
        }

        conn.execute("""
            INSERT INTO edge_registry
                (version_id, setup_id, version_number, lifecycle_state, config_hash,
                 config_snapshot, birth_date, backtest_sharpe, backtest_mdd, backtest_wr,
                 ic_mean, ic_tstat, brier_score, wf_stability_ratio, optuna_trial_id,
                 failure_conditions, notes, created_at, updated_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, [
            version_id, setup_id, version_number, initial_state, config_hash,
            json.dumps(config), datetime.now(timezone.utc).date(),
            backtest_sharpe, backtest_mdd, backtest_wr,
            ic_mean, ic_tstat, brier_score, wf_stability_ratio, optuna_trial_id,
            json.dumps(fail_conds), notes, now_utc(), now_utc(),
        ])
        conn.commit()
        logger.info(f"[Registry] Registered: {version_id} | state={initial_state} | hash={config_hash}")
        return version_id
    finally:
        conn.close()


def transition_state(
    version_id:   str,
    to_state:     str,
    reason:       str,
    evidence:     dict | None = None,
    triggered_by: str = "system",
) -> bool:
    """
    Transition a strategy version to a new lifecycle state.
    Logs the transition to edge_transitions.
    Returns True if successful.
    """
    ensure_edge_registry()
    if to_state not in VALID_STATES:
        logger.error(f"[Registry] Invalid state: {to_state}")
        return False

    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT lifecycle_state, setup_id FROM edge_registry WHERE version_id = ?",
            [version_id]
        ).fetchone()
        if not row:
            logger.error(f"[Registry] Version not found: {version_id}")
            return False

        from_state, setup_id = row[0], row[1]
        if from_state == to_state:
            return True

        # Apply transition
        now = now_utc()
        conn.execute("""
            UPDATE edge_registry SET
                lifecycle_state = ?,
                updated_at      = ?,
                promotion_date  = CASE WHEN ? IN ('paper','active') THEN ? ELSE promotion_date END,
                retirement_date = CASE WHEN ? = 'retired' THEN ? ELSE retirement_date END,
                retirement_reason = CASE WHEN ? = 'retired' THEN ? ELSE retirement_reason END
            WHERE version_id = ?
        """, [
            to_state, now,
            to_state, now,
            to_state, now,
            to_state, reason,
            version_id,
        ])

        # Log transition
        conn.execute("""
            INSERT INTO edge_transitions
                (transition_id, version_id, setup_id, from_state, to_state,
                 reason, triggered_by, evidence, timestamp_utc)
            VALUES (?,?,?,?,?,?,?,?,?)
        """, [
            str(uuid.uuid4())[:8], version_id, setup_id,
            from_state, to_state, reason, triggered_by,
            json.dumps(evidence or {}), now,
        ])
        conn.commit()
        logger.info(f"[Registry] {version_id}: {from_state} → {to_state} | {reason}")
        return True
    finally:
        conn.close()


def get_active_versions(setup_id: str | None = None) -> pd.DataFrame:
    """Return all active (non-retired) strategy versions."""
    ensure_edge_registry()
    conn = get_connection()
    try:
        where = "WHERE lifecycle_state != 'retired'"
        if setup_id:
            where += f" AND setup_id = '{setup_id}'"
        return conn.execute(f"""
            SELECT version_id, setup_id, version_number, lifecycle_state,
                   config_hash, birth_date, backtest_sharpe, backtest_mdd,
                   live_sharpe, live_mdd, live_n_trades, failure_conditions
            FROM edge_registry {where}
            ORDER BY setup_id, version_number DESC
        """).fetchdf()
    except Exception as e:
        logger.error(f"[Registry] Fetch failed: {e}")
        return pd.DataFrame()
    finally:
        conn.close()


def get_transition_log(version_id: str | None = None, n: int = 50) -> pd.DataFrame:
    """Return recent state transitions for audit trail."""
    ensure_edge_registry()
    conn = get_connection()
    try:
        where = f"WHERE version_id = '{version_id}'" if version_id else ""
        return conn.execute(f"""
            SELECT transition_id, version_id, setup_id, from_state, to_state,
                   reason, triggered_by, timestamp_utc
            FROM edge_transitions {where}
            ORDER BY timestamp_utc DESC LIMIT {n}
        """).fetchdf()
    except Exception as e:
        logger.error(f"[Registry] Transition log fetch failed: {e}")
        return pd.DataFrame()
    finally:
        conn.close()


def update_live_metrics(
    version_id:  str,
    live_sharpe: float,
    live_mdd:    float,
    n_trades:    int,
) -> None:
    """Update live performance metrics in the registry."""
    conn = get_connection()
    try:
        conn.execute("""
            UPDATE edge_registry SET live_sharpe=?, live_mdd=?, live_n_trades=?, updated_at=?
            WHERE version_id = ?
        """, [live_sharpe, live_mdd, n_trades, now_utc(), version_id])
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.database.schema import initialise_db
    initialise_db()
    ensure_edge_registry()

    vid = register_version(
        setup_id="structural_rebound_v1",
        config={"entry_atr_mult": 1.5, "fvg_min_size_pips": 5, "ob_volume_z": 1.5},
        backtest_sharpe=1.2, backtest_mdd=-0.07, backtest_wr=0.58,
        ic_mean=0.04, ic_tstat=2.3,
        initial_state="research",
    )
    print(f"Registered: {vid}")
    transition_state(vid, "paper", "IC gate passed, Optuna trial 42 best params")
    transition_state(vid, "active", "Paper: 35 trades, Sharpe=1.1, no Sentinel block")

    log = get_transition_log(vid)
    print(f"\nTransition log:\n{log.to_string(index=False)}")

    active = get_active_versions()
    print(f"\nActive versions:\n{active.to_string(index=False)}")
