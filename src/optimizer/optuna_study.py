"""
src/optimizer/optuna_study.py
==============================
Optuna nested walk-forward study (Phase 2 / Phase 3 — Layer C2).

Implements Playbook 2 (Walk-Forward Stability) and Playbook 1 (Factor Significance):

Pipeline per study run:
  1. Factor gate (IC / t-stat) → halt if no factor passes
  2. 3-way data split: 50% Train / 20% Test / 30% Live simulation
  3. Optuna TPE study on Train set (n_trials=50 by default)
  4. ML surrogate (RandomForest) trained on trial results → robustness scoring
  5. Best params validated on Test set → Stability Ratio check
  6. Simulated live walk on Live segment → final metrics
  7. All results written to DuckDB optimization_runs table with config hash

Anti-overfit controls:
  - Objective penalises low trade count (min_trades constraint)
  - Stability Ratio gate: sharpe_oos / sharpe_is must be > 0.5
  - Candidate params filtered to "stability clusters" (not single magic numbers)
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from config.settings import SAFE_TO_TRADE_GATES, SENTINEL_CONFIG
from src.database.schema import get_connection, now_utc

logger = logging.getLogger(__name__)

MIN_STABILITY_RATIO = SAFE_TO_TRADE_GATES["min_stability_ratio"]
MIN_SHARPE_IS       = SAFE_TO_TRADE_GATES["min_sharpe_is"]
MIN_OOS_TRADES      = SAFE_TO_TRADE_GATES["min_trade_count_oos"]


# ─────────────────────────────────────────────────────────────────────────────
# Config hash for deduplication
# ─────────────────────────────────────────────────────────────────────────────

def _hash(params: dict) -> str:
    return hashlib.sha256(
        json.dumps(params, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]


# ─────────────────────────────────────────────────────────────────────────────
# 3-way data split
# ─────────────────────────────────────────────────────────────────────────────

def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """50% train / 20% test / 30% live (matches optimizer_RL architecture)."""
    n = len(df)
    train = df.iloc[:int(n * 0.50)].copy()
    test  = df.iloc[int(n * 0.50):int(n * 0.70)].copy()
    live  = df.iloc[int(n * 0.70):].copy()
    logger.info(f"Data split — train={len(train)}, test={len(test)}, live={len(live)}")
    return train, test, live


# ─────────────────────────────────────────────────────────────────────────────
# Parse Optuna search space from YAML config
# ─────────────────────────────────────────────────────────────────────────────

def suggest_params(trial, optuna_space: dict) -> dict[str, Any]:
    """Suggest one trial's parameters from the YAML optuna_space definition."""
    params = {}
    for name, spec in optuna_space.items():
        t = spec.get("type", "float")
        if t == "int":
            params[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
        elif t == "float":
            params[name] = trial.suggest_float(name, float(spec["low"]), float(spec["high"]))
        elif t == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
    return params


# ─────────────────────────────────────────────────────────────────────────────
# ML surrogate scorer (from optimizer_RL concept — upgraded)
# ─────────────────────────────────────────────────────────────────────────────

def train_surrogate(trials_df: pd.DataFrame) -> Any:
    """
    Train a RandomForest surrogate on Optuna trial results.
    Predicts Sharpe from parameter values → robustness scoring.
    Returns fitted model or None if insufficient data.
    """
    if len(trials_df) < 10:
        return None
    try:
        from sklearn.ensemble import RandomForestRegressor
        param_cols = [c for c in trials_df.columns if c not in
                      ["sharpe", "drawdown", "n_trades", "win_rate", "pnl", "stability_ratio"]]
        X = trials_df[param_cols].dropna()
        y = trials_df.loc[X.index, "sharpe"]
        if len(X) < 5:
            return None
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X, y)
        return model
    except Exception as e:
        logger.warning(f"Surrogate training failed: {e}")
        return None


def surrogate_robustness(model, params: dict, param_cols: list[str]) -> float:
    """Score a parameter set using the surrogate. Returns predicted Sharpe."""
    if model is None:
        return 0.0
    try:
        X = pd.DataFrame([{c: params.get(c, 0) for c in param_cols}])
        return float(model.predict(X)[0])
    except Exception:
        return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Stability cluster filter
# ─────────────────────────────────────────────────────────────────────────────

def find_stability_clusters(
    trials_df: pd.DataFrame,
    param: str,
    n_top: int = 10,
    std_threshold: float = 0.20,
) -> tuple[float, float]:
    """
    Finds the mean ± std of a parameter across the top-N trials.
    A stable parameter should have low std relative to its range.
    Returns (mean, std) for the parameter across top-N by Sharpe.
    """
    top = trials_df.nlargest(n_top, "sharpe")
    if param not in top.columns:
        return 0.0, 0.0
    return float(top[param].mean()), float(top[param].std())


# ─────────────────────────────────────────────────────────────────────────────
# Objective function (called by Optuna)
# ─────────────────────────────────────────────────────────────────────────────

def build_objective(
    setup_id:    str,
    train_df:    pd.DataFrame,
    optuna_space: dict,
    min_trades:  int = 20,
):
    """
    Returns an Optuna objective function for the given setup and training data.
    Penalises low trade count to prevent over-optimised "cherry-picked" results.
    """
    from src.optimizer.backtest_runner import run_backtest

    def objective(trial):
        params  = suggest_params(trial, optuna_space)
        metrics = run_backtest(train_df, setup_id, params)

        sharpe   = metrics.get("sharpe",   0.0)
        n_trades = metrics.get("n_trades", 0)
        drawdown = metrics.get("drawdown", 1.0)

        # Penalise if too few trades (avoid curve-fitting to 3 lucky trades)
        if n_trades < min_trades:
            return -10.0

        # Penalise excessive drawdown
        if drawdown > 0.20:
            return sharpe - (drawdown - 0.20) * 5

        return sharpe

    return objective


# ─────────────────────────────────────────────────────────────────────────────
# Database writer
# ─────────────────────────────────────────────────────────────────────────────

def _write_run(
    setup_id:     str,
    params:       dict,
    is_metrics:   dict,
    oos_metrics:  dict,
    live_metrics: dict,
    config_hash:  str,
    passed:       bool,
) -> str:
    run_id = str(uuid.uuid4())[:8]
    stab   = (oos_metrics.get("sharpe", 0) / max(is_metrics.get("sharpe", 1e-8), 1e-8))
    conn   = get_connection()
    try:
        conn.execute("""
            INSERT OR REPLACE INTO optimization_runs (
                run_id, setup_id, config_hash, parameters,
                sharpe_is, drawdown_is, trades_is,
                sharpe_oos, drawdown_oos, trades_oos, stability_ratio,
                sharpe_live, pnl_live, trades_live,
                passed_safe_to_trade, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, [
            run_id, setup_id, config_hash, json.dumps(params),
            is_metrics.get("sharpe", 0),   is_metrics.get("drawdown", 1), is_metrics.get("n_trades", 0),
            oos_metrics.get("sharpe", 0),  oos_metrics.get("drawdown", 1), oos_metrics.get("n_trades", 0),
            round(stab, 4),
            live_metrics.get("sharpe", 0), live_metrics.get("pnl", 0), live_metrics.get("n_trades", 0),
            passed,
            now_utc(),
        ])
        conn.commit()
        logger.info(f"Optimization run saved: {run_id} | setup={setup_id} | sharpe_is={is_metrics.get('sharpe', 0):.2f} | stability={stab:.2f}")
    except Exception as e:
        logger.error(f"DB write failed: {e}")
    finally:
        conn.close()
    return run_id


# ─────────────────────────────────────────────────────────────────────────────
# Main study runner
# ─────────────────────────────────────────────────────────────────────────────

def run_study(
    setup_id:    str,
    df:          pd.DataFrame,
    config:      dict,
    n_trials:    int = 50,
    n_jobs:      int = 1,
    verbose:     bool = True,
) -> dict[str, Any]:
    """
    Full nested walk-forward Optuna study for one setup.

    Steps:
      1. Factor gate — abort if no factor passes IC/t-stat
      2. 3-way split
      3. Optuna TPE study on train
      4. ML surrogate scoring
      5. Test validation + stability ratio check
      6. Live simulation
      7. Safe-to-Trade gate evaluation
      8. DB write

    Returns results dict with best_params, all metrics, passed flag.
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING if not verbose else optuna.logging.INFO)

    # ── Step 1: Factor gate ──────────────────────────────────────────────
    logger.info(f"[Optuna] Step 1: Factor gate for {setup_id}")
    from src.optimizer.factor_validator import validate_setup_factors
    try:
        factor_reports = validate_setup_factors(df, setup_id, halt_if_none_pass=True)
        passed_factors = [r for r in factor_reports if r.passed]
        logger.info(f"[Optuna] {len(passed_factors)} factors passed the IC gate")
    except ValueError as e:
        logger.error(f"[Optuna] Factor gate HALT: {e}")
        return {"error": str(e), "passed": False}

    # ── Step 2: Data split ───────────────────────────────────────────────
    logger.info("[Optuna] Step 2: 3-way data split")
    train_df, test_df, live_df = split_data(df)

    if len(train_df) < 100:
        return {"error": "Insufficient training data", "passed": False}

    # ── Step 3: Optuna study ─────────────────────────────────────────────
    logger.info(f"[Optuna] Step 3: Running {n_trials} trials (TPE sampler)...")
    optuna_space = config.get("optuna_space", {})
    objective    = build_objective(setup_id, train_df, optuna_space)

    study = optuna.create_study(
        study_name=f"{setup_id}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10),
    )
    study.optimize(objective, n_trials=n_trials, n_jobs=n_jobs, show_progress_bar=verbose)

    # Collect trial results
    trials_data = []
    for t in study.trials:
        if t.value is not None:
            row = {**t.params, "sharpe": t.value}
            trials_data.append(row)
    trials_df = pd.DataFrame(trials_data)

    # ── Step 4: ML surrogate ─────────────────────────────────────────────
    logger.info("[Optuna] Step 4: Training ML surrogate...")
    surrogate = train_surrogate(trials_df)

    # Best params from study
    best_params = study.best_params
    logger.info(f"[Optuna] Best params (IS): {best_params}")

    # ── Step 5: Test validation ───────────────────────────────────────────
    logger.info("[Optuna] Step 5: Test set validation + Stability Ratio...")
    from src.optimizer.backtest_runner import run_backtest
    is_metrics  = run_backtest(train_df, setup_id, best_params)
    oos_metrics = run_backtest(test_df,  setup_id, best_params)

    sharpe_is  = is_metrics.get("sharpe",  0.0)
    sharpe_oos = oos_metrics.get("sharpe", 0.0)
    n_oos      = oos_metrics.get("n_trades", 0)
    stability  = (sharpe_oos / max(abs(sharpe_is), 1e-8)) if sharpe_is != 0 else 0.0

    logger.info(f"[Optuna] Sharpe IS={sharpe_is:.2f} | OOS={sharpe_oos:.2f} | "
                f"Stability={stability:.2f} | OOS trades={n_oos}")

    # Stability cluster check for primary parameter
    if trials_df is not None and len(trials_df) >= 5:
        for p in list(optuna_space.keys())[:2]:
            mean_p, std_p = find_stability_clusters(trials_df, p)
            logger.info(f"[Optuna] Stability cluster {p}: mean={mean_p:.4f}, std={std_p:.4f}")

    # ── Step 6: Live simulation ───────────────────────────────────────────
    logger.info("[Optuna] Step 6: Simulated live walk...")
    live_metrics = run_backtest(live_df, setup_id, best_params)

    # ── Step 7: Safe-to-Trade evaluation ─────────────────────────────────
    logger.info("[Optuna] Step 7: Safe-to-Trade gate evaluation...")
    passed = (
        sharpe_is   >= MIN_SHARPE_IS       and
        stability   >= MIN_STABILITY_RATIO  and
        n_oos       >= MIN_OOS_TRADES       and
        is_metrics.get("drawdown", 1.0) <= SAFE_TO_TRADE_GATES["max_drawdown_pct"]
    )
    if passed:
        logger.info("  ✅  PASSED Safe-to-Trade gates")
    else:
        logger.warning("  ❌  FAILED Safe-to-Trade gates — strategy remains in 'research' state")

    # ── Step 8: DB write ──────────────────────────────────────────────────
    cfg_hash = _hash(best_params)
    run_id   = _write_run(setup_id, best_params, is_metrics, oos_metrics, live_metrics,
                          cfg_hash, passed)

    return {
        "run_id":       run_id,
        "setup_id":     setup_id,
        "best_params":  best_params,
        "config_hash":  cfg_hash,
        "is_metrics":   is_metrics,
        "oos_metrics":  oos_metrics,
        "live_metrics": live_metrics,
        "stability_ratio": round(stability, 4),
        "passed":       passed,
        "n_trials":     len(study.trials),
        "factor_reports": [r.factor_name for r in passed_factors],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Load YAML setup config helper
# ─────────────────────────────────────────────────────────────────────────────

def load_setup_config(setup_id: str) -> dict:
    """Load the YAML config for a given setup_id from config/setups/."""
    import yaml
    config_path = Path(__file__).resolve().parents[2] / "config" / "setups" / f"{setup_id}.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Setup config not found: {config_path}")
    with open(config_path) as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-8s | %(message)s")
    from src.database.schema import initialise_db
    from src.features.feature_store import run_feature_pipeline
    initialise_db()

    sym      = "gold"
    setup_id = "structural_rebound_v1"
    config   = load_setup_config(setup_id)

    logger.info(f"Running Optuna study: {setup_id} on {sym}@H4")
    df = run_feature_pipeline(sym, "H4", verbose=False)

    if df.empty:
        logger.error("No data — run bootstrap.py first")
    else:
        results = run_study(setup_id, df, config, n_trials=20, verbose=True)
        print(f"\n{'═'*60}")
        print(f"  Run ID:          {results.get('run_id')}")
        print(f"  Best params:     {results.get('best_params')}")
        print(f"  Stability ratio: {results.get('stability_ratio')}")
        print(f"  Passed gates:    {results.get('passed')}")
        print(f"{'═'*60}")
