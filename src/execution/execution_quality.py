"""
src/execution/execution_quality.py
====================================
Execution-quality metrics engine (Phase 4 — Layer D/E).

Tracks the gap between intended and actual execution:
  - Entry drift      : planned_entry vs actual_entry (slippage in pips)
  - SL drift         : planned_sl vs actual_sl at close (trail/modification drift)
  - Holding drift    : planned max_holding_bars vs actual holding_bars
  - Rule violations  : setup rule broken at entry (e.g. outside killzone)

Session-based attribution: London vs. NY vs. Asia slippage decomposition
Instrument attribution: per-symbol fill quality

Outputs:
  - DuckDB execution_kpi table (daily Parquet snapshot)
  - SlippageReport dataclass per setup / session / instrument
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import SYMBOL_MAP, FEAT_DIR
from src.database.schema import get_connection

logger = logging.getLogger(__name__)

KPI_DIR = FEAT_DIR / "execution_kpi"
KPI_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Ensure execution_kpi table exists
# ─────────────────────────────────────────────────────────────────────────────

_KPI_DDL = """
CREATE TABLE IF NOT EXISTS execution_kpi (
    kpi_id          VARCHAR PRIMARY KEY,
    snapshot_date   DATE NOT NULL,
    setup_id        VARCHAR,
    symbol          VARCHAR,
    session         VARCHAR,
    source          VARCHAR,           -- "paper" | "live"
    -- Volume
    n_trades        INTEGER,
    n_wins          INTEGER,
    n_losses        INTEGER,
    -- Slippage
    avg_entry_slip_pips  DOUBLE,
    p90_entry_slip_pips  DOUBLE,
    avg_sl_drift_pips    DOUBLE,
    -- Timing
    avg_holding_bars     DOUBLE,
    avg_planned_bars     DOUBLE,
    holding_drift_pct    DOUBLE,       -- (actual - planned) / planned
    -- MAE / MFE
    avg_mae         DOUBLE,
    p75_mae         DOUBLE,
    avg_mfe         DOUBLE,
    p75_mfe         DOUBLE,
    heat_index      DOUBLE,            -- avg_mae / avg_mfe
    -- PnL
    avg_pnl_r       DOUBLE,
    sharpe_daily    DOUBLE,
    win_rate        DOUBLE,
    expectancy_r    DOUBLE,
    -- Rule compliance
    rule_violation_pct DOUBLE,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);
"""


def _ensure_kpi_table() -> None:
    conn = get_connection()
    try:
        conn.execute(_KPI_DDL)
        conn.commit()
    finally:
        conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Report dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SlippageReport:
    setup_id:            str
    symbol:              str
    session:             str
    n_trades:            int
    avg_entry_slip_pips: float
    p90_entry_slip_pips: float
    avg_sl_drift_pips:   float
    avg_holding_bars:    float
    avg_mae:             float
    avg_mfe:             float
    heat_index:          float
    avg_pnl_r:           float
    win_rate:            float
    expectancy_r:        float


# ─────────────────────────────────────────────────────────────────────────────
# Core computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_slippage_pips(
    planned: pd.Series, actual: pd.Series, pip_size: float = 0.0001
) -> pd.Series:
    return (actual - planned).abs() / pip_size


def compute_execution_kpis(
    trades: pd.DataFrame,
    group_by: list[str] | None = None,
    pip_size: float = 0.0001,
) -> pd.DataFrame:
    """
    Compute execution KPIs from the trades DataFrame.
    group_by controls stratification: ["setup_id", "symbol", "session_tag"]

    Returns a DataFrame of KPI rows (one per group).
    """
    if trades.empty:
        return pd.DataFrame()

    df = trades.copy()

    # Slippage
    if "planned_entry" in df.columns and "actual_entry" in df.columns:
        df["entry_slip_pips"] = (df["actual_entry"] - df["planned_entry"]).abs() / pip_size
    else:
        df["entry_slip_pips"] = 0.0

    # Holding drift
    if "holding_bars" in df.columns:
        df["holding_drift"] = df.get("holding_bars", 0) - df.get("planned_bars", 48)
        df["holding_drift_pct"] = df["holding_drift"] / df.get("planned_bars", 48).clip(1)
    else:
        df["holding_drift"] = np.nan
        df["holding_drift_pct"] = np.nan

    # Heat index: mae / mfe
    if "mae" in df.columns and "mfe" in df.columns:
        df["heat_index"] = df["mae"].abs() / (df["mfe"].abs().replace(0, np.nan))
    else:
        df["heat_index"] = np.nan

    # Expectancy
    if "pnl_r" in df.columns:
        wins   = df[df["pnl_r"] > 0]["pnl_r"]
        losses = df[df["pnl_r"] <= 0]["pnl_r"]
        wr     = len(wins) / max(len(df), 1)
        avg_w  = wins.mean()  if len(wins) > 0 else 0
        avg_l  = losses.abs().mean() if len(losses) > 0 else 1e-8
        df["_expectancy"] = wr * avg_w - (1 - wr) * avg_l
    else:
        df["_expectancy"] = np.nan

    # Aggregate
    group_by = group_by or ["setup_id", "symbol"]
    valid_groups = [g for g in group_by if g in df.columns]

    def _agg(g: pd.DataFrame) -> dict:
        wins  = g[g.get("pnl_r", pd.Series(dtype=float)) > 0] if "pnl_r" in g else g
        return {
            "n_trades":            len(g),
            "n_wins":              int((g["pnl_r"] > 0).sum()) if "pnl_r" in g.columns else 0,
            "n_losses":            int((g["pnl_r"] <= 0).sum()) if "pnl_r" in g.columns else 0,
            "avg_entry_slip_pips": g["entry_slip_pips"].mean(),
            "p90_entry_slip_pips": g["entry_slip_pips"].quantile(0.90),
            "avg_sl_drift_pips":   0.0,     # placeholder — needs SL modification log
            "avg_holding_bars":    g["holding_bars"].mean() if "holding_bars" in g.columns else np.nan,
            "holding_drift_pct":   g["holding_drift_pct"].mean(),
            "avg_mae":             g["mae"].mean() if "mae" in g.columns else np.nan,
            "p75_mae":             g["mae"].quantile(0.75) if "mae" in g.columns else np.nan,
            "avg_mfe":             g["mfe"].mean() if "mfe" in g.columns else np.nan,
            "p75_mfe":             g["mfe"].quantile(0.75) if "mfe" in g.columns else np.nan,
            "heat_index":          g["heat_index"].mean(),
            "avg_pnl_r":           g["pnl_r"].mean() if "pnl_r" in g.columns else np.nan,
            "win_rate":            (g["pnl_r"] > 0).mean() if "pnl_r" in g.columns else np.nan,
            "expectancy_r":        g["_expectancy"].mean(),
            "rule_violation_pct":  0.0,
        }

    if valid_groups:
        rows = []
        for keys, grp in df.groupby(valid_groups):
            row = _agg(grp)
            if isinstance(keys, tuple):
                for k, v in zip(valid_groups, keys):
                    row[k] = v
            else:
                row[valid_groups[0]] = keys
            rows.append(row)
        result = pd.DataFrame(rows)
    else:
        result = pd.DataFrame([_agg(df)])

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Daily snapshot
# ─────────────────────────────────────────────────────────────────────────────

def build_daily_kpi_snapshot(
    source: str = "paper",
    snapshot_date: datetime | None = None,
) -> pd.DataFrame:
    """
    Build and persist the daily execution KPI snapshot.
    Reads from DuckDB trades table → computes KPIs → writes to:
      - DuckDB execution_kpi table
      - Parquet: /data/features/execution_kpi/YYYY-MM-DD.parquet
    """
    from src.connectors.trade_logger import fetch_recent_trades
    _ensure_kpi_table()

    snap_date = snapshot_date or datetime.now(timezone.utc)
    trades    = fetch_recent_trades(source=source, n=10000)

    if trades.empty:
        logger.warning("[KPI] No trades found — skipping daily snapshot")
        return pd.DataFrame()

    # Session attribution (derive from entry_time_utc hour)
    if "entry_time_utc" in trades.columns:
        trades["entry_time_utc"] = pd.to_datetime(trades["entry_time_utc"], utc=True)
        h = trades["entry_time_utc"].dt.hour
        trades["session_tag"] = "off"
        trades.loc[(h >= 7) & (h < 13),  "session_tag"] = "london"
        trades.loc[(h >= 13) & (h < 16), "session_tag"] = "overlap"
        trades.loc[(h >= 16) & (h < 22), "session_tag"] = "ny"

    kpi_df = compute_execution_kpis(
        trades,
        group_by=["setup_id", "symbol", "session_tag"],
    )

    if kpi_df.empty:
        return kpi_df

    kpi_df["snapshot_date"] = snap_date.date()
    kpi_df["source"]        = source
    kpi_df["kpi_id"]        = [f"{snap_date.date()}_{i}" for i in range(len(kpi_df))]

    # Persist Parquet
    parquet_path = KPI_DIR / f"{snap_date.strftime('%Y-%m-%d')}.parquet"
    kpi_df.to_parquet(parquet_path, index=False, engine="pyarrow")
    logger.info(f"[KPI] Snapshot saved: {parquet_path}")

    # Upsert DuckDB
    conn = get_connection()
    try:
        conn.register("_kpi_snap", kpi_df)
        conn.execute("""
            INSERT OR REPLACE INTO execution_kpi
            SELECT kpi_id, snapshot_date, setup_id, symbol, session_tag, source,
                   n_trades, n_wins, n_losses,
                   avg_entry_slip_pips, p90_entry_slip_pips, avg_sl_drift_pips,
                   avg_holding_bars, avg_planned_bars, holding_drift_pct,
                   avg_mae, p75_mae, avg_mfe, p75_mfe, heat_index,
                   avg_pnl_r, NULL, win_rate, expectancy_r,
                   rule_violation_pct, NOW()
            FROM _kpi_snap
        """)
        conn.commit()
        logger.info(f"[KPI] {len(kpi_df)} rows written to execution_kpi table")
    except Exception as e:
        logger.error(f"[KPI] DB write failed: {e}")
    finally:
        conn.close()

    return kpi_df


def print_kpi_report(kpi_df: pd.DataFrame) -> None:
    print(f"\n{'═'*70}")
    print(f"  Execution KPI Report ({len(kpi_df)} groups)")
    print(f"{'═'*70}")
    cols = ["setup_id", "symbol", "session_tag", "n_trades",
            "avg_entry_slip_pips", "win_rate", "avg_pnl_r", "heat_index"]
    avail = [c for c in cols if c in kpi_df.columns]
    print(kpi_df[avail].to_string(index=False))
    print(f"{'═'*70}\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.database.schema import initialise_db
    initialise_db()
    kpi = build_daily_kpi_snapshot(source="paper")
    if not kpi.empty:
        print_kpi_report(kpi)
