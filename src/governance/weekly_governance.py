"""
src/governance/weekly_governance.py
=======================================
Weekly Governance Output (Phase 6).

Produces the formal weekly governance document:
  1. Approved state transitions (research→paper→active→retired)
  2. Approved recalibrations (before/after IR evidence)
  3. LLM output quality review (meta-model Brier scores)
  4. Parameter freeze decisions
  5. Experiment registry audit (config hash drift detection)

Output formats:
  - JSON: /data/reports/governance/YYYY-WXX.json
  - Markdown summary: /data/reports/governance/YYYY-WXX.md

Governance rules (from IMPLEMENTATION_PLAN.md):
  - No strategy moves from research→active without IC gate + Optuna
  - No strategy retired without at least 20 live trades
  - All hot-swaps require before/after evidence logged
  - LLM advisory insights are NEVER directly executed — they go through
    the rule-engine translation layer before any order can result
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd

from config.settings import DATA_DIR
from src.database.schema import get_connection, now_utc
from src.governance.edge_registry import (
    get_active_versions, get_transition_log, ensure_edge_registry
)

logger = logging.getLogger(__name__)

GOV_DIR = DATA_DIR / "reports" / "governance"
GOV_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Experiment Registry (Functional Gap #4)
# ─────────────────────────────────────────────────────────────────────────────

_EXP_DDL = """
CREATE TABLE IF NOT EXISTS experiment_registry (
    experiment_id   VARCHAR PRIMARY KEY,
    setup_id        VARCHAR NOT NULL,
    config_hash     VARCHAR NOT NULL,
    config_snapshot JSON,
    run_type        VARCHAR,     -- "optuna" | "backtest" | "paper" | "live" | "ghost"
    -- Results
    sharpe          DOUBLE,
    mdd             DOUBLE,
    win_rate        DOUBLE,
    avg_r           DOUBLE,
    n_trades        INTEGER,
    ic_mean         DOUBLE,
    brier_score     DOUBLE,
    ir              DOUBLE,
    -- Metadata
    optuna_study    VARCHAR,
    optuna_trial    INTEGER,
    promoted        BOOLEAN DEFAULT FALSE,
    promotion_date  TIMESTAMPTZ,
    notes           VARCHAR,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);
"""

def ensure_experiment_registry() -> None:
    conn = get_connection()
    try:
        conn.execute(_EXP_DDL)
        conn.commit()
    finally:
        conn.close()


def log_experiment(
    setup_id:    str,
    config:      dict,
    run_type:    str,
    metrics:     dict,
    optuna_study: str | None = None,
    optuna_trial: int | None = None,
    notes:       str = "",
) -> str:
    """
    Log an experiment result to the registry.
    Returns experiment_id.
    """
    from src.governance.edge_registry import compute_config_hash
    ensure_experiment_registry()

    exp_id      = str(uuid.uuid4())[:8]
    config_hash = compute_config_hash(config)

    conn = get_connection()
    try:
        conn.execute("""
            INSERT OR REPLACE INTO experiment_registry
                (experiment_id, setup_id, config_hash, config_snapshot, run_type,
                 sharpe, mdd, win_rate, avg_r, n_trades, ic_mean, brier_score, ir,
                 optuna_study, optuna_trial, notes, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, [
            exp_id, setup_id, config_hash, json.dumps(config, default=str), run_type,
            metrics.get("sharpe"), metrics.get("mdd"), metrics.get("win_rate"),
            metrics.get("avg_r"), metrics.get("n_trades"), metrics.get("ic_mean"),
            metrics.get("brier_score"), metrics.get("ir"),
            optuna_study, optuna_trial, notes, now_utc(),
        ])
        conn.commit()
        logger.debug(f"[ExpReg] Logged: {exp_id} | {setup_id} | {run_type}")
        return exp_id
    finally:
        conn.close()


def get_experiment_history(setup_id: str, n: int = 50) -> pd.DataFrame:
    ensure_experiment_registry()
    conn = get_connection()
    try:
        return conn.execute("""
            SELECT experiment_id, setup_id, config_hash, run_type,
                   sharpe, mdd, win_rate, avg_r, ir, promoted, created_at
            FROM experiment_registry
            WHERE setup_id = ?
            ORDER BY created_at DESC LIMIT ?
        """, [setup_id, n]).fetchdf()
    except Exception as e:
        logger.error(f"[ExpReg] Fetch failed: {e}")
        return pd.DataFrame()
    finally:
        conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Weekly governance report generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_weekly_report(
    source:          str = "paper",
    week_offset:     int = 0,    # 0 = current week, -1 = last week
) -> dict:
    """
    Generate the weekly governance report for all setups.
    Returns a structured dict and saves JSON + Markdown files.
    """
    ensure_edge_registry()
    ensure_experiment_registry()
    from src.connectors.trade_logger import fetch_recent_trades

    now     = datetime.now(timezone.utc)
    week_n  = now.isocalendar()[1] + week_offset
    year    = now.year
    week_id = f"{year}-W{week_n:02d}"

    # ── 1. State transitions this week ────────────────────────────────────
    transitions = get_transition_log(n=100)
    if not transitions.empty and "timestamp_utc" in transitions.columns:
        transitions["timestamp_utc"] = pd.to_datetime(transitions["timestamp_utc"], utc=True)
        week_start = now - timedelta(days=7)
        transitions = transitions[transitions["timestamp_utc"] >= week_start]

    # ── 2. Active strategy health ──────────────────────────────────────────
    active = get_active_versions()
    strategy_health = []
    for _, row in active.iterrows():
        setup_id = row["setup_id"]
        trades   = fetch_recent_trades(setup_id, source=source, n=100)
        week_trades = pd.DataFrame()
        if not trades.empty and "entry_time_utc" in trades.columns:
            trades["entry_time_utc"] = pd.to_datetime(trades["entry_time_utc"], utc=True)
            week_trades = trades[trades["entry_time_utc"] >= now - timedelta(days=7)]

        win_rate = float((week_trades["pnl_r"] > 0).mean()) if not week_trades.empty and "pnl_r" in week_trades.columns else None
        avg_r    = float(week_trades["pnl_r"].mean()) if not week_trades.empty and "pnl_r" in week_trades.columns else None

        strategy_health.append({
            "version_id":      row["version_id"],
            "setup_id":        setup_id,
            "lifecycle_state": row["lifecycle_state"],
            "config_hash":     row.get("config_hash", ""),
            "backtest_sharpe": row.get("backtest_sharpe"),
            "live_sharpe":     row.get("live_sharpe"),
            "week_n_trades":   len(week_trades),
            "week_win_rate":   win_rate,
            "week_avg_r":      avg_r,
        })

    # ── 3. Recalibration log ───────────────────────────────────────────────
    recal_log = _fetch_recal_log(week_start=now - timedelta(days=7))

    # ── 4. Meta-model Brier review ─────────────────────────────────────────
    brier_review = _fetch_brier_review()

    # ── 5. Experiment registry audit ──────────────────────────────────────
    exp_audit = _audit_experiment_registry()

    # ── 6. Self-healing actions ────────────────────────────────────────────
    healing_log = _fetch_healing_log(week_start=now - timedelta(days=7))

    # ── Build report ──────────────────────────────────────────────────────
    report = {
        "week_id":          week_id,
        "generated_at":     now.isoformat(),
        "source":           source,
        "strategy_health":  strategy_health,
        "state_transitions": transitions.to_dict("records") if not transitions.empty else [],
        "recalibrations":   recal_log,
        "brier_review":     brier_review,
        "experiment_audit": exp_audit,
        "healing_actions":  healing_log,
        "governance_summary": _build_summary(strategy_health, transitions, healing_log),
    }

    # ── Save JSON ─────────────────────────────────────────────────────────
    json_path = GOV_DIR / f"{week_id}.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    # ── Save Markdown ─────────────────────────────────────────────────────
    md_path = GOV_DIR / f"{week_id}.md"
    _write_markdown_report(report, md_path, week_id)

    logger.info(f"[Governance] Weekly report: {md_path}")
    return report


def _build_summary(health, transitions, healing) -> dict:
    n_active    = sum(1 for h in health if h["lifecycle_state"] == "active")
    n_suspended = sum(1 for h in health if h["lifecycle_state"] == "suspended")
    n_promoted  = sum(1 for t in (transitions.to_dict("records") if hasattr(transitions, "to_dict") else transitions)
                      if t.get("to_state") == "active")
    n_retired   = sum(1 for t in (transitions.to_dict("records") if hasattr(transitions, "to_dict") else transitions)
                      if t.get("to_state") == "retired")
    return {
        "n_active":    n_active,
        "n_suspended": n_suspended,
        "n_promoted":  n_promoted,
        "n_retired":   n_retired,
        "n_healing":   len(healing),
    }


def _fetch_recal_log(week_start) -> list:
    conn = get_connection()
    try:
        rows = conn.execute("""
            SELECT * FROM recal_log WHERE created_at >= ? ORDER BY created_at DESC
        """, [week_start]).fetchdf()
        return rows.to_dict("records") if not rows.empty else []
    except Exception:
        return []
    finally:
        conn.close()


def _fetch_brier_review() -> list:
    conn = get_connection()
    try:
        rows = conn.execute("""
            SELECT setup_id, AVG(rolling_brier) as avg_brier, COUNT(*) as n
            FROM meta_label_log
            WHERE created_at >= NOW() - INTERVAL 7 DAY
            GROUP BY setup_id
        """).fetchdf()
        return rows.to_dict("records") if not rows.empty else []
    except Exception:
        return []
    finally:
        conn.close()


def _fetch_healing_log(week_start) -> list:
    conn = get_connection()
    try:
        rows = conn.execute("""
            SELECT * FROM self_healing_log WHERE created_at >= ?
            ORDER BY created_at DESC
        """, [week_start]).fetchdf()
        return rows.to_dict("records") if not rows.empty else []
    except Exception:
        return []
    finally:
        conn.close()


def _audit_experiment_registry() -> dict:
    conn = get_connection()
    try:
        total  = conn.execute("SELECT COUNT(*) FROM experiment_registry").fetchone()[0]
        promo  = conn.execute("SELECT COUNT(*) FROM experiment_registry WHERE promoted=TRUE").fetchone()[0]
        recent = conn.execute("""
            SELECT setup_id, COUNT(DISTINCT config_hash) as n_versions
            FROM experiment_registry GROUP BY setup_id
        """).fetchdf()
        return {
            "total_experiments":  total,
            "promoted":           promo,
            "config_versions_by_setup": recent.to_dict("records") if not recent.empty else [],
        }
    except Exception:
        return {}
    finally:
        conn.close()


def _write_markdown_report(report: dict, path: Path, week_id: str) -> None:
    lines = [
        f"# 📋 Antigravity Governance Report — {week_id}",
        f"",
        f"> Generated: {report['generated_at']} | Source: {report['source']}",
        f"",
        f"## Summary",
        f"",
        f"| Metric | Value |",
        f"|--------|-------|",
    ]
    s = report.get("governance_summary", {})
    for k, v in s.items():
        lines.append(f"| {k} | {v} |")

    lines += [
        f"",
        f"## Strategy Health",
        f"",
        f"| Version | Setup | State | Hash | BT Sharpe | Week Trades | Week WR |",
        f"|---------|-------|-------|------|-----------|-------------|---------|",
    ]
    for h in report.get("strategy_health", []):
        wr  = f"{h.get('week_win_rate', 0) or 0:.1%}" if h.get("week_win_rate") is not None else "—"
        bt  = f"{h.get('backtest_sharpe', 0) or 0:.2f}"
        lines.append(f"| {h['version_id']} | {h['setup_id']} | {h['lifecycle_state']} | "
                     f"`{h.get('config_hash','')[:8]}` | {bt} | {h.get('week_n_trades','—')} | {wr} |")

    lines += [
        f"",
        f"## State Transitions",
        f"",
    ]
    for t in report.get("state_transitions", []):
        lines.append(f"- `{t.get('version_id')}`: **{t.get('from_state')}** → **{t.get('to_state')}** — {t.get('reason','')[:80]}")

    lines += [
        f"",
        f"## Recalibrations",
        f"",
    ]
    for r in report.get("recalibrations", []):
        swap = "🔁 HOT-SWAP" if r.get("hot_swap_triggered") else ("🔒 FREEZE" if r.get("param_freeze") else "⬜ NO CHANGE")
        lines.append(f"- {r.get('setup_id')}: {swap} | Active IR={r.get('active_ir',0):.3f} → "
                     f"Candidate IR={r.get('candidate_ir',0):.3f}")

    lines += [
        f"",
        f"## Self-Healing Actions",
        f"",
    ]
    for h in report.get("healing_actions", []):
        lines.append(f"- [{h.get('tier','?')}] `{h.get('setup_id')}`: **{h.get('action_taken')}** — {h.get('trigger_reason','')[:80]}")

    lines += [
        f"",
        f"## Experiment Registry",
        f"",
        f"Total experiments: {report.get('experiment_audit',{}).get('total_experiments', 0)} | "
        f"Promoted: {report.get('experiment_audit',{}).get('promoted', 0)}",
        f"",
        f"---",
        f"*Governance rules: No LLM → execution path. All state transitions audited. "
        f"Live hot-swaps require human approval.*",
    ]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.database.schema import initialise_db
    initialise_db()
    ensure_edge_registry()
    ensure_experiment_registry()
    report = generate_weekly_report(source="paper")
    print(f"\nWeekly report generated:")
    print(f"  Setup health:  {len(report['strategy_health'])} strategies")
    print(f"  Transitions:   {len(report['state_transitions'])}")
    print(f"  Recalibrations: {len(report['recalibrations'])}")
    print(f"  Report path:   {GOV_DIR}")
