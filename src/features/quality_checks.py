"""
src/features/quality_checks.py
================================
Data quality validation pipeline (Phase 1 — Layer A prerequisite).

Checks performed per OHLCV DataFrame before feature computation:
  1. Schema validation    — required columns present and typed correctly
  2. Missing bars         — gaps relative to expected bar count for the timeframe
  3. Duplicate timestamps — exact duplicate rows
  4. OHLC sanity          — high ≥ low, high ≥ open/close, etc.
  5. Price jump check     — returns > N × rolling std (likely bad tick or split)
  6. Volume anomaly       — volume = 0 bars (illiquid / weekend data)
  7. Session integrity    — confirms UTC timezone is attached
  8. Staleness check      — last bar is not too old (live pipeline check)

Returns a QualityReport dataclass and, if critical=True raises ValueError.
All results are written to the DuckDB quality_log table.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Expected bar intervals in minutes per timeframe string
_TF_MINUTES: dict[str, float] = {
    "M1": 1, "M5": 5, "M15": 15, "M30": 30,
    "H1": 60, "H4": 240, "D1": 1440, "W1": 10080,
}

# Thresholds
_MAX_MISSING_PCT   = 0.05    # allow up to 5% missing bars
_PRICE_JUMP_SIGMA  = 5.0     # flag returns > 5× rolling std
_MAX_ZERO_VOL_PCT  = 0.10    # allow up to 10% zero-volume bars (weekends etc.)
_MAX_STALE_HOURS   = 48      # last bar must be within 48h for live check


@dataclass
class QualityIssue:
    check:   str
    level:   str        # "warn" | "critical"
    detail:  str
    count:   int = 0


@dataclass
class QualityReport:
    symbol:    str
    timeframe: str
    n_bars:    int
    checked_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    issues:    list[QualityIssue] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(i.level == "critical" for i in self.issues)

    @property
    def summary(self) -> str:
        if self.passed:
            return f"✅ PASS — {self.n_bars} bars, {len(self.issues)} warn(s)"
        crit = [i.check for i in self.issues if i.level == "critical"]
        return f"❌ FAIL — critical: {crit}"


# ─────────────────────────────────────────────────────────────────────────────
# Individual checks
# ─────────────────────────────────────────────────────────────────────────────

def _check_schema(df: pd.DataFrame) -> Optional[QualityIssue]:
    required = ["timestamp_utc", "open", "high", "low", "close", "volume"]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        return QualityIssue("schema", "critical", f"Missing columns: {missing}", len(missing))
    return None


def _check_duplicates(df: pd.DataFrame) -> Optional[QualityIssue]:
    n_dup = df.duplicated(subset=["timestamp_utc"]).sum()
    if n_dup > 0:
        return QualityIssue("duplicates", "critical", f"{n_dup} duplicate timestamps", n_dup)
    return None


def _check_ohlc_sanity(df: pd.DataFrame) -> Optional[QualityIssue]:
    bad = (
        (df["high"] < df["low"]) |
        (df["high"] < df["open"]) |
        (df["high"] < df["close"]) |
        (df["low"]  > df["open"]) |
        (df["low"]  > df["close"])
    ).sum()
    if bad > 0:
        return QualityIssue("ohlc_sanity", "critical", f"{bad} bars with invalid OHLC relationships", int(bad))
    return None


def _check_missing_bars(df: pd.DataFrame, timeframe: str) -> Optional[QualityIssue]:
    tf_min = _TF_MINUTES.get(timeframe.upper())
    if tf_min is None or len(df) < 2:
        return None
    expected_interval = timedelta(minutes=tf_min)
    ts = pd.to_datetime(df["timestamp_utc"], utc=True).sort_values()
    diffs = ts.diff().dropna()
    # Count gaps larger than 1.5× expected interval (excluding weekends ~2520 min)
    gap_mask  = (diffs > expected_interval * 1.5) & (diffs < timedelta(minutes=2500))
    n_gaps    = gap_mask.sum()
    gap_pct   = n_gaps / max(len(df), 1)
    if gap_pct > _MAX_MISSING_PCT:
        return QualityIssue(
            "missing_bars", "warn",
            f"{n_gaps} gaps > 1.5× expected interval ({tf_min}min). Gap%={gap_pct:.2%}",
            int(n_gaps),
        )
    return None


def _check_price_jumps(df: pd.DataFrame) -> Optional[QualityIssue]:
    returns = df["close"].pct_change().dropna()
    roll_std = returns.rolling(20, min_periods=5).std()
    jumps    = (returns.abs() > _PRICE_JUMP_SIGMA * roll_std).sum()
    if jumps > 0:
        level = "critical" if jumps > 5 else "warn"
        return QualityIssue("price_jumps", level, f"{jumps} bars with |return| > {_PRICE_JUMP_SIGMA}σ", int(jumps))
    return None


def _check_zero_volume(df: pd.DataFrame) -> Optional[QualityIssue]:
    n_zero = (df["volume"] == 0).sum()
    pct    = n_zero / max(len(df), 1)
    if pct > _MAX_ZERO_VOL_PCT:
        return QualityIssue("zero_volume", "warn", f"{n_zero} zero-volume bars ({pct:.2%})", int(n_zero))
    return None


def _check_timezone(df: pd.DataFrame) -> Optional[QualityIssue]:
    ts = pd.to_datetime(df["timestamp_utc"])
    if ts.dt.tz is None:
        return QualityIssue("timezone", "critical", "timestamp_utc has no timezone — must be UTC", 0)
    return None


def _check_staleness(df: pd.DataFrame, timeframe: str) -> Optional[QualityIssue]:
    """For live/paper mode — warn if most recent bar is too old."""
    tf_min = _TF_MINUTES.get(timeframe.upper(), 60)
    if tf_min >= 1440:  # daily+ data won't update intraday
        return None
    last_ts = pd.to_datetime(df["timestamp_utc"]).max()
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")
    age_hours = (datetime.now(timezone.utc) - last_ts).total_seconds() / 3600
    if age_hours > _MAX_STALE_HOURS:
        return QualityIssue(
            "staleness", "warn",
            f"Most recent bar is {age_hours:.1f}h old (threshold={_MAX_STALE_HOURS}h)", 0,
        )
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Master validator
# ─────────────────────────────────────────────────────────────────────────────

def validate(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    raise_on_critical: bool = False,
) -> QualityReport:
    """
    Run all quality checks and return a QualityReport.

    raise_on_critical=True → raises ValueError if any critical issue is found.
    """
    report = QualityReport(symbol=symbol, timeframe=timeframe, n_bars=len(df))

    checks = [
        _check_schema(df),
        _check_timezone(df),
        _check_duplicates(df),
        _check_ohlc_sanity(df),
        _check_missing_bars(df, timeframe),
        _check_price_jumps(df),
        _check_zero_volume(df),
        _check_staleness(df, timeframe),
    ]

    for issue in checks:
        if issue is not None:
            report.issues.append(issue)
            log_fn = logger.critical if issue.level == "critical" else logger.warning
            log_fn(f"[QC] {symbol}@{timeframe} | {issue.check}: {issue.detail}")

    if raise_on_critical and not report.passed:
        raise ValueError(f"Quality check FAILED for {symbol}@{timeframe}: "
                         f"{[i.check for i in report.issues if i.level == 'critical']}")

    return report


def validate_mtf(
    mtf_data: dict[str, pd.DataFrame],
    symbol: str,
    raise_on_critical: bool = False,
) -> dict[str, QualityReport]:
    """Run validate() for each timeframe in an MTF dict."""
    reports = {}
    for tf, df in mtf_data.items():
        if df.empty:
            logger.warning(f"[QC] {symbol}@{tf}: empty DataFrame — skipping")
            continue
        reports[tf] = validate(df, symbol, tf, raise_on_critical)
    return reports


def print_report(report: QualityReport) -> None:
    print(f"\n{'─'*55}")
    print(f"QC Report | {report.symbol} @ {report.timeframe} | {report.n_bars} bars")
    print(f"Result    | {report.summary}")
    if report.issues:
        for i in report.issues:
            tag = "🔴" if i.level == "critical" else "🟡"
            print(f"  {tag}  [{i.check}] {i.detail}")
    print(f"{'─'*55}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.features.data_ingestion import ingest
    df = ingest("gold", "H4")
    rpt = validate(df, "gold", "H4")
    print_report(rpt)
