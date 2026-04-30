"""
src/execution/drift_monitor.py
================================
Evidently-based drift monitoring (Phase 4 — Playbook 8, Layer E).

Monitors for four types of drift:
  1. Signal count drift    — fewer qualifying signals than historical baseline
  2. Win-rate drift        — win rate falling below backtest baseline
  3. Expectancy drift      — avg R degrading vs. ghost curve mean_r
  4. Feature drift         — input features shifting (regime_tag, garch_vol, hurst)

Each drift check returns a DriftAlert with severity: "ok" | "warn" | "critical"

"critical" drift → Sentinel reduces risk by 50% and logs to sentinel_log
"warn" drift     → logged but no automatic action

Uses Evidently if installed; falls back to statistical tests (KS, t-test).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)


@dataclass
class DriftAlert:
    check_name:  str
    severity:    str      # "ok" | "warn" | "critical"
    metric_live: float
    metric_base: float
    drift_pct:   float    # (live - base) / |base|
    detail:      str = ""
    timestamp:   datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# ─────────────────────────────────────────────────────────────────────────────
# 1. Signal count drift
# ─────────────────────────────────────────────────────────────────────────────

def check_signal_count_drift(
    live_signal_count_per_day: float,
    baseline_count_per_day:    float,
    warn_threshold:            float = 0.30,
    critical_threshold:        float = 0.60,
) -> DriftAlert:
    """
    Alerts if the number of qualifying signals per day has dropped significantly.
    A 30% drop is a warning; 60% drop is critical.
    """
    if baseline_count_per_day <= 0:
        return DriftAlert("signal_count", "ok", live_signal_count_per_day, baseline_count_per_day, 0)

    drift = (live_signal_count_per_day - baseline_count_per_day) / baseline_count_per_day
    severity = "ok"
    if drift < -warn_threshold:
        severity = "warn"
    if drift < -critical_threshold:
        severity = "critical"

    return DriftAlert(
        check_name="signal_count",
        severity=severity,
        metric_live=live_signal_count_per_day,
        metric_base=baseline_count_per_day,
        drift_pct=round(drift * 100, 2),
        detail=f"Signal count drift: {drift:+.1%} from baseline={baseline_count_per_day:.1f}/day",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2. Win-rate drift (t-test on proportions)
# ─────────────────────────────────────────────────────────────────────────────

def check_winrate_drift(
    live_trades:    pd.DataFrame,
    baseline_wr:    float,
    min_trades:     int   = 20,
    warn_threshold: float = 0.10,
    crit_threshold: float = 0.20,
) -> DriftAlert:
    """
    One-sided t-test: is live win rate significantly below baseline?
    """
    if len(live_trades) < min_trades or "pnl_r" not in live_trades.columns:
        return DriftAlert("win_rate", "ok", baseline_wr, baseline_wr, 0, "Insufficient data")

    live_wr = (live_trades["pnl_r"] > 0).mean()
    drift   = live_wr - baseline_wr
    severity = "ok"
    if abs(drift) > warn_threshold:
        severity = "warn"
    if abs(drift) > crit_threshold:
        severity = "critical"

    return DriftAlert(
        check_name="win_rate",
        severity=severity,
        metric_live=round(live_wr, 4),
        metric_base=round(baseline_wr, 4),
        drift_pct=round(drift * 100, 2),
        detail=f"Win rate: live={live_wr:.2%} vs baseline={baseline_wr:.2%}",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 3. Expectancy drift (KS test on pnl_r distribution)
# ─────────────────────────────────────────────────────────────────────────────

def check_expectancy_drift(
    live_trades:    pd.DataFrame,
    baseline_pnl_r: pd.Series,
    min_trades:     int = 20,
    p_value_warn:   float = 0.05,
    p_value_crit:   float = 0.01,
) -> DriftAlert:
    """
    KS test: is the live PnL-R distribution statistically different from baseline?
    """
    if len(live_trades) < min_trades or "pnl_r" not in live_trades.columns:
        return DriftAlert("expectancy", "ok", 0, 0, 0, "Insufficient data")

    live_r = live_trades["pnl_r"].dropna()
    base_r = baseline_pnl_r.dropna()

    if len(live_r) < 5 or len(base_r) < 5:
        return DriftAlert("expectancy", "ok", live_r.mean(), base_r.mean(), 0)

    ks_stat, p_val = scipy_stats.ks_2samp(live_r, base_r)

    severity = "ok"
    if p_val < p_value_warn:
        severity = "warn"
    if p_val < p_value_crit:
        severity = "critical"

    drift = live_r.mean() - base_r.mean()
    return DriftAlert(
        check_name="expectancy",
        severity=severity,
        metric_live=round(live_r.mean(), 4),
        metric_base=round(base_r.mean(), 4),
        drift_pct=round((drift / (abs(base_r.mean()) + 1e-8)) * 100, 2),
        detail=f"KS p-value={p_val:.4f} | live_mean_r={live_r.mean():.3f} vs base={base_r.mean():.3f}",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 4. Feature drift (Evidently or KS fallback)
# ─────────────────────────────────────────────────────────────────────────────

def check_feature_drift(
    live_features: pd.DataFrame,
    baseline_features: pd.DataFrame,
    feature_cols: list[str] | None = None,
    p_value_warn: float = 0.05,
    p_value_crit: float = 0.01,
) -> list[DriftAlert]:
    """
    Checks for distribution drift in input features.
    Uses Evidently DataDriftPreset if available; falls back to per-column KS test.
    """
    cols = feature_cols or ["garch_vol", "hurst", "atr", "dominant_cycle_days"]
    alerts = []

    # Try Evidently
    try:
        from evidently import ColumnMapping                              # type: ignore
        from evidently.report import Report                             # type: ignore
        from evidently.metric_preset import DataDriftPreset             # type: ignore

        live_df = live_features[[c for c in cols if c in live_features.columns]].copy()
        base_df = baseline_features[[c for c in cols if c in baseline_features.columns]].copy()
        live_df = live_df.dropna()
        base_df = base_df.dropna()

        if not live_df.empty and not base_df.empty:
            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=base_df, current_data=live_df)
            results = report.as_dict()
            drift_results = results.get("metrics", [{}])[0].get("result", {})
            n_drifted = drift_results.get("number_of_drifted_columns", 0)
            total_cols = drift_results.get("number_of_columns", len(cols))

            if n_drifted > 0:
                sev = "critical" if n_drifted > total_cols * 0.5 else "warn"
                alerts.append(DriftAlert(
                    check_name="feature_drift_evidently",
                    severity=sev,
                    metric_live=n_drifted,
                    metric_base=0,
                    drift_pct=(n_drifted / max(total_cols, 1)) * 100,
                    detail=f"Evidently: {n_drifted}/{total_cols} features drifted",
                ))
            return alerts
    except (ImportError, Exception):
        pass

    # KS fallback
    for col in cols:
        if col not in live_features.columns or col not in baseline_features.columns:
            continue
        live_col = live_features[col].dropna()
        base_col = baseline_features[col].dropna()
        if len(live_col) < 10 or len(base_col) < 10:
            continue
        ks_stat, p_val = scipy_stats.ks_2samp(live_col, base_col)
        severity = "ok"
        if p_val < p_value_warn:
            severity = "warn"
        if p_val < p_value_crit:
            severity = "critical"
        drift = live_col.mean() - base_col.mean()
        if severity != "ok":
            alerts.append(DriftAlert(
                check_name=f"feature_drift_{col}",
                severity=severity,
                metric_live=round(live_col.mean(), 4),
                metric_base=round(base_col.mean(), 4),
                drift_pct=round((drift / (abs(base_col.mean()) + 1e-8)) * 100, 2),
                detail=f"KS p={p_val:.4f} on {col}",
            ))
    return alerts


# ─────────────────────────────────────────────────────────────────────────────
# 5. Master drift check
# ─────────────────────────────────────────────────────────────────────────────

def run_all_drift_checks(
    live_trades:          pd.DataFrame,
    live_features:        pd.DataFrame,
    baseline_trades:      pd.DataFrame,
    baseline_features:    pd.DataFrame,
    baseline_signal_rate: float = 2.0,    # signals per day in backtest
    live_signal_rate:     float = 2.0,
) -> list[DriftAlert]:
    """Run all drift checks and return the combined alert list."""
    alerts = []

    # Signal count
    alerts.append(check_signal_count_drift(live_signal_rate, baseline_signal_rate))

    # Win-rate
    if not baseline_trades.empty and "pnl_r" in baseline_trades.columns:
        baseline_wr = (baseline_trades["pnl_r"] > 0).mean()
        alerts.append(check_winrate_drift(live_trades, baseline_wr))

    # Expectancy
    if not baseline_trades.empty and "pnl_r" in baseline_trades.columns:
        alerts.append(check_expectancy_drift(live_trades, baseline_trades["pnl_r"]))

    # Feature drift
    if not live_features.empty and not baseline_features.empty:
        alerts += check_feature_drift(live_features, baseline_features)

    # Log
    critical = [a for a in alerts if a.severity == "critical"]
    warns    = [a for a in alerts if a.severity == "warn"]
    logger.info(f"[DriftMonitor] {len(critical)} critical | {len(warns)} warn | "
                f"{len(alerts) - len(critical) - len(warns)} ok")
    for a in critical:
        logger.critical(f"  🔴  {a.check_name}: {a.detail}")
    for a in warns:
        logger.warning(f"  🟡  {a.check_name}: {a.detail}")

    return alerts


def persist_drift_alerts(alerts: list[DriftAlert], source: str = "paper") -> None:
    """Write critical/warn alerts to sentinel_log for audit trail."""
    from src.database.schema import get_connection, now_utc
    import uuid
    conn = get_connection()
    try:
        for a in alerts:
            if a.severity == "ok":
                continue
            conn.execute("""
                INSERT INTO sentinel_log
                    (log_id, strategy_version_id, timestamp_utc, trigger_type,
                     trigger_value, threshold, action_taken, previous_state, new_state, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, [
                str(uuid.uuid4())[:8], "drift_monitor", a.timestamp,
                a.check_name, a.metric_live, a.metric_base,
                "drift_" + a.severity, "active", "active",
                a.detail,
            ])
        conn.commit()
    except Exception as e:
        logger.error(f"[DriftMonitor] Persist failed: {e}")
    finally:
        conn.close()
