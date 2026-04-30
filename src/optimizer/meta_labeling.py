"""
src/optimizer/meta_labeling.py
================================
Playbook 6 — Meta-Labeling (Phase 4, Layer C2).

Meta-labeling sits ON TOP of the primary signal engine.
The primary model generates the direction (long/short).
The meta-model then asks: "Given this context, should we take this trade?"
It outputs a probability P(win) and we only trade if P(win) > threshold.

Architecture:
  1. Primary signal  → TradeIntent (direction decided by setup rules)
  2. Feature context → XGBoost meta-model → P(win) score
  3. If P(win) > threshold → confirm trade (size ∝ P(win) conviction)
  4. Track Brier score over rolling window → decay alert if score degrades

Features used by meta-model:
  - Regime context: regime_tag, garch_vol, hurst, vol_state
  - Cycle context:  dominant_cycle_days, cycle_strength
  - Session:        in_killzone, session_tag
  - Structural:     bos_up/down, fvg size, ob_volume_z
  - Trade context:  consecutive_losses, time_since_last_trade

Brier Score monitoring (Playbook 6 decay check):
  Brier = mean((P_predicted - actual_outcome)²)
  Brier < 0.25 = useful model (random = 0.25)
  Rolling Brier score tracked in DuckDB meta_label_log table
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import FEAT_DIR
from src.database.schema import get_connection, now_utc

logger = logging.getLogger(__name__)

MODEL_DIR = FEAT_DIR / "meta_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Default probability threshold (above this → take the trade)
DEFAULT_PROB_THRESHOLD = 0.55
# Brier score alert threshold (above this → meta-model degraded)
BRIER_ALERT_THRESHOLD  = 0.22


# ─────────────────────────────────────────────────────────────────────────────
# Ensure meta_label_log table
# ─────────────────────────────────────────────────────────────────────────────

_META_DDL = """
CREATE TABLE IF NOT EXISTS meta_label_log (
    log_id          VARCHAR PRIMARY KEY,
    setup_id        VARCHAR NOT NULL,
    trade_id        VARCHAR,
    timestamp_utc   TIMESTAMPTZ,
    p_win           DOUBLE,           -- meta-model predicted P(win)
    threshold       DOUBLE,
    actual_outcome  INTEGER,          -- 1=win, 0=loss (filled on close)
    brier_score     DOUBLE,           -- per-trade (p - y)^2
    rolling_brier   DOUBLE,           -- rolling 20-trade Brier score
    decision        VARCHAR,          -- "take" | "skip"
    features        JSON,             -- snapshot of features at signal time
    created_at      TIMESTAMPTZ DEFAULT NOW()
);
"""

def _ensure_meta_table() -> None:
    conn = get_connection()
    try:
        conn.execute(_META_DDL)
        conn.commit()
    finally:
        conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction for meta-model
# ─────────────────────────────────────────────────────────────────────────────

META_FEATURE_COLS = [
    "garch_vol", "hurst", "atr", "dominant_cycle_days", "cycle_strength",
    "ob_volume_z", "in_killzone", "bos_up", "bos_down",
    "fvg_bull", "fvg_bear",
]

REGIME_ENCODING = {
    "Low-Vol-Trend": 4, "High-Vol-Trend": 3, "Cycle-Dominant": 3,
    "Mean-Reversion": 2, "Random-Walk": 1, "Choppy": 0, "Undefined": 1,
}

SESSION_ENCODING = {
    "london": 3, "overlap": 4, "ny": 3, "asia": 1, "off": 0, "unknown": 1,
}


def extract_meta_features(
    bar: pd.Series,
    consecutive_losses: int = 0,
    bars_since_last_trade: int = 100,
) -> pd.Series:
    """
    Extract meta-model features from a single feature bar (pd.Series).
    Returns a numeric-only Series ready for model inference.
    """
    feats: dict = {}

    for col in META_FEATURE_COLS:
        val = bar.get(col, np.nan)
        feats[col] = float(val) if val is not None and not pd.isna(val) else 0.0

    # Categorical encodings
    feats["regime_enc"] = REGIME_ENCODING.get(str(bar.get("regime_tag", "Undefined")), 1)
    feats["session_enc"] = SESSION_ENCODING.get(str(bar.get("session_tag", "unknown")), 1)

    # Boolean → int
    feats["in_killzone"] = int(bool(bar.get("in_killzone", False)))
    feats["bos_up"]      = int(bool(bar.get("bos_up", False)))
    feats["bos_down"]    = int(bool(bar.get("bos_down", False)))
    feats["fvg_bull"]    = int(bool(bar.get("fvg_bull", False)))
    feats["fvg_bear"]    = int(bool(bar.get("fvg_bear", False)))

    # Trade context
    feats["consecutive_losses"]     = consecutive_losses
    feats["bars_since_last_trade"]  = min(bars_since_last_trade, 500)

    return pd.Series(feats)


# ─────────────────────────────────────────────────────────────────────────────
# Meta-model training
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MetaModel:
    setup_id:   str
    model:      object           # XGBoost / RF fitted model
    threshold:  float
    feature_cols: list[str]
    trained_at: datetime
    train_brier: float
    n_samples:   int


def train_meta_model(
    trades: pd.DataFrame,
    features_df: pd.DataFrame,
    setup_id: str,
    threshold: float = DEFAULT_PROB_THRESHOLD,
    use_xgboost: bool = True,
) -> Optional[MetaModel]:
    """
    Train a meta-model on historical trades.

    trades       — must have: trade_id, entry_time_utc, pnl_r
    features_df  — feature DataFrame (timestamp_utc indexed)

    Steps:
    1. Label each trade: 1 if pnl_r > 0, else 0
    2. Join features at entry_time_utc
    3. Train XGBoost (fallback: RandomForest)
    4. Compute in-sample Brier score
    5. Persist model to disk
    """
    if trades.empty or "pnl_r" not in trades.columns:
        logger.warning(f"[MetaLabel] No trades to train on for {setup_id}")
        return None

    labeled = trades.copy()
    labeled["label"] = (labeled["pnl_r"] > 0).astype(int)

    # Join features at entry time
    if "entry_time_utc" not in labeled.columns:
        logger.warning("[MetaLabel] No entry_time_utc in trades")
        return None

    labeled["entry_time_utc"] = pd.to_datetime(labeled["entry_time_utc"], utc=True)
    features_df = features_df.copy()
    features_df["timestamp_utc"] = pd.to_datetime(features_df["timestamp_utc"], utc=True)
    features_df = features_df.set_index("timestamp_utc").sort_index()

    # Merge: for each trade, get the nearest feature bar
    meta_rows = []
    for _, row in labeled.iterrows():
        t = row["entry_time_utc"]
        idx = features_df.index.searchsorted(t)
        if idx >= len(features_df):
            idx = len(features_df) - 1
        feat_bar = features_df.iloc[max(0, idx - 1)]
        feats = extract_meta_features(feat_bar, consecutive_losses=0)
        feats["label"] = row["label"]
        feats["trade_id"] = row.get("trade_id", "")
        meta_rows.append(feats)

    if not meta_rows:
        return None

    meta_df    = pd.DataFrame(meta_rows)
    feat_cols  = [c for c in meta_df.columns if c not in ("label", "trade_id")]
    X          = meta_df[feat_cols].fillna(0)
    y          = meta_df["label"]

    if len(X) < 10:
        logger.warning(f"[MetaLabel] Insufficient samples ({len(X)}) for {setup_id}")
        return None

    # Train XGBoost or RandomForest
    model = None
    if use_xgboost:
        try:
            from xgboost import XGBClassifier   # type: ignore
            model = XGBClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.1,
                use_label_encoder=False, eval_metric="logloss",
                random_state=42, verbosity=0,
            )
            model.fit(X, y)
        except ImportError:
            logger.warning("[MetaLabel] XGBoost not installed — falling back to RandomForest")

    if model is None:
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(
            n_estimators=200, max_depth=5, random_state=42, n_jobs=-1
        )
        model.fit(X, y)

    # In-sample Brier score
    probs       = model.predict_proba(X)[:, 1]
    brier       = float(np.mean((probs - y.values) ** 2))
    logger.info(f"[MetaLabel] Trained {setup_id}: n={len(X)}, IS Brier={brier:.4f}")

    # Persist model
    import pickle
    model_path = MODEL_DIR / f"{setup_id}_meta_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "feat_cols": feat_cols, "threshold": threshold}, f)
    logger.info(f"[MetaLabel] Model saved: {model_path}")

    return MetaModel(
        setup_id=setup_id, model=model, threshold=threshold,
        feature_cols=feat_cols, trained_at=now_utc(),
        train_brier=brier, n_samples=len(X),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

def load_meta_model(setup_id: str) -> Optional[dict]:
    """Load a previously saved meta-model from disk."""
    import pickle
    model_path = MODEL_DIR / f"{setup_id}_meta_model.pkl"
    if not model_path.exists():
        logger.warning(f"[MetaLabel] No model found for {setup_id}")
        return None
    with open(model_path, "rb") as f:
        return pickle.load(f)


def predict_p_win(
    setup_id:   str,
    feature_bar: pd.Series,
    consecutive_losses: int = 0,
    bars_since_last_trade: int = 50,
) -> tuple[float, str]:
    """
    Returns (p_win, decision) for a candidate signal.
    decision: "take" | "skip"

    Loads model from disk on first call.
    """
    model_data = load_meta_model(setup_id)
    if model_data is None:
        # No model trained yet → default to take (no meta-filter applied)
        return 0.60, "take"

    model     = model_data["model"]
    feat_cols = model_data["feat_cols"]
    threshold = model_data.get("threshold", DEFAULT_PROB_THRESHOLD)

    feats   = extract_meta_features(feature_bar, consecutive_losses, bars_since_last_trade)
    X       = pd.DataFrame([feats[feat_cols].fillna(0)])
    p_win   = float(model.predict_proba(X)[0][1])
    decision = "take" if p_win >= threshold else "skip"

    logger.info(f"[MetaLabel] {setup_id}: P(win)={p_win:.3f} threshold={threshold} → {decision}")
    return p_win, decision


# ─────────────────────────────────────────────────────────────────────────────
# Brier score tracking
# ─────────────────────────────────────────────────────────────────────────────

def log_meta_prediction(
    setup_id:    str,
    trade_id:    str,
    p_win:       float,
    threshold:   float,
    decision:    str,
    features:    dict,
) -> str:
    """Write a prediction to meta_label_log (outcome filled later on trade close)."""
    _ensure_meta_table()
    log_id = str(uuid.uuid4())[:8]
    conn   = get_connection()
    try:
        conn.execute("""
            INSERT OR REPLACE INTO meta_label_log
                (log_id, setup_id, trade_id, timestamp_utc, p_win, threshold,
                 decision, features, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, [log_id, setup_id, trade_id, now_utc(), p_win, threshold,
              decision, json.dumps(features, default=str), now_utc()])
        conn.commit()
    except Exception as e:
        logger.error(f"[MetaLabel] Log failed: {e}")
    finally:
        conn.close()
    return log_id


def update_meta_outcome(log_id: str, actual_outcome: int) -> None:
    """Update outcome and compute Brier score after trade closes."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT p_win FROM meta_label_log WHERE log_id = ?", [log_id]
        ).fetchone()
        if not row:
            return
        p_win        = row[0]
        brier_single = (p_win - actual_outcome) ** 2

        # Rolling 20-trade Brier
        recent = conn.execute("""
            SELECT p_win, actual_outcome FROM meta_label_log
            WHERE setup_id = (SELECT setup_id FROM meta_label_log WHERE log_id = ?)
              AND actual_outcome IS NOT NULL
            ORDER BY created_at DESC LIMIT 20
        """, [log_id]).fetchdf()
        rolling_brier = float(
            np.mean((recent["p_win"] - recent["actual_outcome"]) ** 2)
        ) if not recent.empty else brier_single

        conn.execute("""
            UPDATE meta_label_log SET
                actual_outcome = ?,
                brier_score    = ?,
                rolling_brier  = ?
            WHERE log_id = ?
        """, [actual_outcome, brier_single, rolling_brier, log_id])
        conn.commit()

        if rolling_brier > BRIER_ALERT_THRESHOLD:
            logger.warning(f"[MetaLabel] ⚠️  Brier score degraded: {rolling_brier:.4f} > {BRIER_ALERT_THRESHOLD}")
    except Exception as e:
        logger.error(f"[MetaLabel] Outcome update failed: {e}")
    finally:
        conn.close()


def get_rolling_brier(setup_id: str, n: int = 20) -> float:
    """Get the most recent rolling Brier score for a setup."""
    conn = get_connection()
    try:
        rows = conn.execute("""
            SELECT p_win, actual_outcome FROM meta_label_log
            WHERE setup_id = ? AND actual_outcome IS NOT NULL
            ORDER BY created_at DESC LIMIT ?
        """, [setup_id, n]).fetchdf()
        if rows.empty:
            return 0.25   # baseline (random model)
        return float(np.mean((rows["p_win"] - rows["actual_outcome"]) ** 2))
    except Exception as e:
        logger.error(f"[MetaLabel] Brier fetch failed: {e}")
        return 0.25
    finally:
        conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Threshold optimiser (Playbook 6 recalibration)
# ─────────────────────────────────────────────────────────────────────────────

def optimise_threshold(setup_id: str, n: int = 100) -> float:
    """
    Find the probability threshold that maximises expected value.
    Tested thresholds: 0.50 to 0.75 in steps of 0.05.
    Returns the threshold with highest mean pnl_r on trades above the threshold.
    """
    conn = get_connection()
    try:
        rows = conn.execute("""
            SELECT m.p_win, t.pnl_r
            FROM meta_label_log m
            JOIN trades t ON t.trade_id = m.trade_id
            WHERE m.setup_id = ?
              AND m.actual_outcome IS NOT NULL
              AND t.pnl_r IS NOT NULL
            ORDER BY m.created_at DESC LIMIT ?
        """, [setup_id, n]).fetchdf()
    except Exception as e:
        logger.error(f"[MetaLabel] Threshold optimisation DB error: {e}")
        return DEFAULT_PROB_THRESHOLD
    finally:
        conn.close()

    if rows.empty or len(rows) < 10:
        return DEFAULT_PROB_THRESHOLD

    thresholds = np.arange(0.50, 0.80, 0.05)
    best_thresh = DEFAULT_PROB_THRESHOLD
    best_ev     = rows["pnl_r"].mean()

    for t in thresholds:
        subset = rows[rows["p_win"] >= t]
        if len(subset) < 5:
            continue
        ev = subset["pnl_r"].mean()
        if ev > best_ev:
            best_ev     = ev
            best_thresh = round(float(t), 2)

    logger.info(f"[MetaLabel] Optimal threshold for {setup_id}: {best_thresh} (EV={best_ev:.3f})")
    return best_thresh


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.database.schema import initialise_db
    initialise_db()
    _ensure_meta_table()

    # Synthetic test
    np.random.seed(42)
    n = 80
    trades = pd.DataFrame({
        "trade_id":       [f"t{i}" for i in range(n)],
        "pnl_r":          np.random.normal(0.3, 1.1, n),
        "entry_time_utc": pd.date_range("2024-01-01", periods=n, freq="4H", tz="UTC"),
    })
    trades["label"] = (trades["pnl_r"] > 0).astype(int)

    # Synthetic features
    features = pd.DataFrame({
        "timestamp_utc": pd.date_range("2024-01-01", periods=n, freq="4H", tz="UTC"),
        "garch_vol":     np.random.uniform(0.001, 0.01, n),
        "hurst":         np.random.uniform(0.4, 0.7, n),
        "atr":           np.random.uniform(5, 20, n),
        "dominant_cycle_days": np.random.uniform(10, 30, n),
        "cycle_strength":      np.random.uniform(0, 0.3, n),
        "ob_volume_z":   np.random.uniform(0, 3, n),
        "in_killzone":   np.random.choice([0, 1], n),
        "bos_up":        np.random.choice([0, 1], n),
        "bos_down":      np.random.choice([0, 1], n),
        "fvg_bull":      np.random.choice([0, 1], n),
        "fvg_bear":      np.random.choice([0, 1], n),
        "regime_tag":    np.random.choice(["Low-Vol-Trend", "High-Vol-Trend"], n),
        "session_tag":   np.random.choice(["london", "ny", "asia"], n),
    })

    meta = train_meta_model(trades, features, "structural_rebound_v1")
    if meta:
        print(f"\nMeta-model trained: Brier IS = {meta.train_brier:.4f}")
        # Test inference
        bar = features.iloc[-1]
        p, dec = predict_p_win("structural_rebound_v1", bar)
        print(f"P(win) = {p:.3f} → {dec}")
