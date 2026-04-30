"""
src/execution/performance_report.py
======================================
QuantStats performance report generator (Phase 4 — Layer E).

Generates professional performance reports using QuantStats.
Falls back to a clean in-house report if QuantStats is not installed.

Reports generated per setup and per full portfolio:
  - Sharpe, Sortino, Calmar, Max Drawdown
  - Rolling 20-trade Sharpe
  - Monthly returns heatmap
  - Win/loss distribution
  - MAE/MFE scatter
  - Benchmark comparison (buy-and-hold S&P500 via yfinance)

All reports saved as HTML to /data/reports/ and PNG charts to /data/reports/charts/
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import DATA_DIR
from src.connectors.trade_logger import fetch_recent_trades, compute_equity_curve

logger = logging.getLogger(__name__)

REPORT_DIR = DATA_DIR / "reports"
CHART_DIR  = REPORT_DIR / "charts"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# In-house metrics (no QuantStats dependency)
# ─────────────────────────────────────────────────────────────────────────────

def _sharpe(returns: pd.Series, ann_factor: float = 252) -> float:
    if returns.std() < 1e-10:
        return 0.0
    return float(returns.mean() / returns.std() * np.sqrt(ann_factor))


def _sortino(returns: pd.Series, ann_factor: float = 252) -> float:
    downside = returns[returns < 0]
    if downside.std() < 1e-10:
        return 0.0
    return float(returns.mean() / downside.std() * np.sqrt(ann_factor))


def _max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd   = (equity - peak) / peak
    return float(dd.min())


def _calmar(equity: pd.Series, returns: pd.Series) -> float:
    mdd = abs(_max_drawdown(equity))
    if mdd < 1e-10:
        return 0.0
    ann_ret = returns.mean() * 252
    return float(ann_ret / mdd)


def _win_rate(pnl_r: pd.Series) -> float:
    return float((pnl_r > 0).mean())


def _expectancy(pnl_r: pd.Series) -> float:
    wr  = (pnl_r > 0).mean()
    avg_w = pnl_r[pnl_r > 0].mean() if (pnl_r > 0).any() else 0
    avg_l = pnl_r[pnl_r <= 0].abs().mean() if (pnl_r <= 0).any() else 1e-8
    return float(wr * avg_w - (1 - wr) * avg_l)


def _profit_factor(pnl_r: pd.Series) -> float:
    gross_profit = pnl_r[pnl_r > 0].sum()
    gross_loss   = pnl_r[pnl_r < 0].abs().sum()
    return float(gross_profit / (gross_loss + 1e-8))


def _rolling_sharpe(returns: pd.Series, window: int = 20) -> pd.Series:
    return returns.rolling(window, min_periods=5).apply(
        lambda x: _sharpe(pd.Series(x), ann_factor=252 / window), raw=True
    )


# ─────────────────────────────────────────────────────────────────────────────
# Core metrics summary
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(
    equity: pd.Series,
    trades: pd.DataFrame,
    setup_id: str,
) -> dict:
    """Compute all standard performance metrics."""
    if equity.empty:
        return {}

    returns = equity.pct_change().dropna()

    metrics = {
        "setup_id":      setup_id,
        "n_trades":      len(trades),
        "sharpe":        round(_sharpe(returns), 3),
        "sortino":       round(_sortino(returns), 3),
        "max_drawdown":  round(_max_drawdown(equity), 4),
        "calmar":        round(_calmar(equity, returns), 3),
        "total_return":  round((equity.iloc[-1] / equity.iloc[0] - 1), 4),
        "annualised_ret": round(returns.mean() * 252, 4),
        "volatility_ann": round(returns.std() * np.sqrt(252), 4),
    }

    if not trades.empty and "pnl_r" in trades.columns:
        pnl_r = trades["pnl_r"].dropna()
        metrics.update({
            "win_rate":     round(_win_rate(pnl_r), 4),
            "expectancy_r": round(_expectancy(pnl_r), 4),
            "profit_factor": round(_profit_factor(pnl_r), 3),
            "avg_pnl_r":    round(pnl_r.mean(), 4),
            "best_trade_r": round(pnl_r.max(), 3),
            "worst_trade_r": round(pnl_r.min(), 3),
        })

        if "holding_bars" in trades.columns:
            metrics["avg_holding_bars"] = round(trades["holding_bars"].mean(), 1)
        if "mae" in trades.columns:
            metrics["avg_mae"]  = round(trades["mae"].abs().mean(), 3)
            metrics["avg_mfe"]  = round(trades.get("mfe", pd.Series([0])).mean(), 3)
            metrics["heat_index"] = round(
                trades["mae"].abs().mean() / (trades.get("mfe", pd.Series([1])).mean() + 1e-8), 3
            )

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# QuantStats HTML report
# ─────────────────────────────────────────────────────────────────────────────

def generate_quantstats_report(
    equity:   pd.Series,
    setup_id: str,
    benchmark_ticker: str = "SPY",
) -> Path:
    """
    Generate a full QuantStats HTML tearsheet.
    Falls back to in-house CSV if QuantStats not installed.
    """
    report_path = REPORT_DIR / f"{setup_id}_{datetime.now().strftime('%Y%m%d')}.html"

    try:
        import quantstats as qs   # type: ignore
        returns = equity.pct_change().dropna()
        returns.index = pd.to_datetime(returns.index)

        qs.reports.html(
            returns,
            output=str(report_path),
            title=f"Antigravity | {setup_id}",
            download_filename=str(report_path),
        )
        logger.info(f"[Report] QuantStats HTML saved: {report_path}")
        return report_path

    except ImportError:
        logger.warning("[Report] QuantStats not installed — generating CSV summary")
        return _fallback_csv_report(equity, setup_id)
    except Exception as e:
        logger.warning(f"[Report] QuantStats failed ({e}) — generating CSV summary")
        return _fallback_csv_report(equity, setup_id)


def _fallback_csv_report(equity: pd.Series, setup_id: str) -> Path:
    """Generate a simple CSV metrics summary as fallback."""
    path    = REPORT_DIR / f"{setup_id}_{datetime.now().strftime('%Y%m%d')}_metrics.csv"
    returns = equity.pct_change().dropna()
    metrics = {
        "setup_id":      setup_id,
        "sharpe":        _sharpe(returns),
        "sortino":       _sortino(returns),
        "max_drawdown":  _max_drawdown(equity),
        "calmar":        _calmar(equity, returns),
        "total_return":  (equity.iloc[-1] / equity.iloc[0] - 1) if len(equity) > 1 else 0,
        "annualised_ret": returns.mean() * 252,
    }
    pd.DataFrame([metrics]).to_csv(path, index=False)
    logger.info(f"[Report] CSV metrics saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Monthly returns heatmap (no QuantStats)
# ─────────────────────────────────────────────────────────────────────────────

def build_monthly_returns_heatmap(equity: pd.Series) -> pd.DataFrame:
    """Build a month × year matrix of returns."""
    if equity.empty:
        return pd.DataFrame()
    returns = equity.pct_change().dropna()
    returns.index = pd.to_datetime(returns.index)
    monthly = returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    pivot   = monthly.groupby([monthly.index.year, monthly.index.month]).mean().unstack()
    pivot.columns = ["Jan","Feb","Mar","Apr","May","Jun",
                     "Jul","Aug","Sep","Oct","Nov","Dec"][:len(pivot.columns)]
    return pivot


# ─────────────────────────────────────────────────────────────────────────────
# Setup health snapshot (pass/fail checks)
# ─────────────────────────────────────────────────────────────────────────────

def setup_health_snapshot(
    setup_id:       str,
    source:         str = "paper",
    min_sharpe:     float = 0.8,
    min_win_rate:   float = 0.45,
    max_drawdown:   float = 0.15,
    min_trades:     int   = 20,
    min_expectancy: float = 0.05,
) -> dict:
    """
    Generate a pass/fail health snapshot for a setup.
    Used in the Phase 4 monitoring pipeline and Streamlit dashboard.
    """
    trades = fetch_recent_trades(setup_id, source=source, n=200)
    equity = compute_equity_curve(source=source)

    if equity.empty:
        equity = pd.Series([10000.0])

    metrics = compute_metrics(equity, trades, setup_id)
    if not metrics:
        return {"setup_id": setup_id, "status": "no_data", "checks": {}}

    checks = {
        "sharpe":      ("PASS" if metrics.get("sharpe",    0) >= min_sharpe  else "FAIL",
                        f"{metrics.get('sharpe', 0):.2f} vs {min_sharpe}"),
        "win_rate":    ("PASS" if metrics.get("win_rate",  0) >= min_win_rate else "FAIL",
                        f"{metrics.get('win_rate', 0):.1%} vs {min_win_rate:.1%}"),
        "drawdown":    ("PASS" if abs(metrics.get("max_drawdown", 1)) <= max_drawdown else "FAIL",
                        f"{metrics.get('max_drawdown', 0):.1%} vs {max_drawdown:.1%}"),
        "trade_count": ("PASS" if metrics.get("n_trades",  0) >= min_trades  else "FAIL",
                        f"{metrics.get('n_trades', 0)} vs {min_trades}"),
        "expectancy":  ("PASS" if metrics.get("expectancy_r", 0) >= min_expectancy else "FAIL",
                        f"{metrics.get('expectancy_r', 0):.3f} vs {min_expectancy}"),
    }

    all_pass = all(v[0] == "PASS" for v in checks.values())
    status   = "PASS" if all_pass else "FAIL"

    snap = {
        "setup_id":   setup_id,
        "status":     status,
        "checks":     checks,
        "metrics":    metrics,
        "timestamp":  datetime.now(timezone.utc).isoformat(),
    }

    # Save to reports dir
    import json
    path = REPORT_DIR / f"{setup_id}_health_{datetime.now().strftime('%Y%m%d')}.json"
    with open(path, "w") as f:
        json.dump(snap, f, indent=2, default=str)
    logger.info(f"[Report] Health snapshot: {path} | status={status}")

    return snap


# ─────────────────────────────────────────────────────────────────────────────
# Master report runner
# ─────────────────────────────────────────────────────────────────────────────

def run_full_report(
    setup_ids: list[str] | None = None,
    source:    str = "paper",
) -> dict:
    """Run all performance reports and health snapshots for all setups."""
    ALL = ["structural_rebound_v1", "regime_shift_v1", "session_liquidity_raid_v1"]
    setups  = setup_ids or ALL
    results = {}

    for sid in setups:
        logger.info(f"[Report] Generating report: {sid}")
        trades = fetch_recent_trades(sid, source=source)
        equity = compute_equity_curve(source=source)
        if equity.empty:
            equity = pd.Series([10000.0])

        metrics = compute_metrics(equity, trades, sid)
        report_path = generate_quantstats_report(equity, sid)
        health      = setup_health_snapshot(sid, source=source)
        monthly     = build_monthly_returns_heatmap(equity)

        results[sid] = {
            "metrics":    metrics,
            "report_path": str(report_path),
            "health":     health,
            "monthly_ret": monthly.to_dict() if not monthly.empty else {},
        }

        # Console summary
        status = "✅" if health.get("status") == "PASS" else "❌"
        logger.info(f"  {status} {sid}: Sharpe={metrics.get('sharpe', 0):.2f} | "
                    f"WR={metrics.get('win_rate', 0):.1%} | "
                    f"MDD={metrics.get('max_drawdown', 0):.1%}")

    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.database.schema import initialise_db
    initialise_db()
    results = run_full_report(source="paper")
    print(f"\nReports saved to: {REPORT_DIR}")
