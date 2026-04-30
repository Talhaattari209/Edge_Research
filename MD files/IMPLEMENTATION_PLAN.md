# Edge Research Implementation Plan (CFD Swing Trading)
> **Stack:** Local & Light — DuckDB + Parquet · LangGraph + SQLite · Gemini API · VectorBT · Streamlit · MT5/Alpaca direct connectors
> **Revised:** 2026-04-30

---

## Scope and Objective

Build a production-ready, **local-first** research-to-execution system for:
- Gold CFD · US index CFDs · EU index CFDs · Major Forex pairs · Top 5 crypto pairs

**Primary goals:**
1. Detect and validate edge from market structure, liquidity, volume/indicators, and session context.
2. Execute consistently with measurable quality (passive limit orders, slippage attribution).
3. Monitor edge drift and continuously improve trade management via the 10 Alpha Playbooks.

**Capability goals (from repo audit + playbook design):**
4. Factor-quality diagnostics before strategy launch (`alphalens` — IC, t-stat gates).
5. Systematic hyperparameter search with nested walk-forward anti-overfit controls (`optuna`).
6. ML/data drift monitoring for research and live pipelines (`evidently` — CUSUM, Brier Score).
7. Cycle and Elliott-wave modules with strict validation gates (`spectrum`, `elliot-waves-auto`).
8. LLM multi-agent research copilot — advisory only, no execution rights (`TradingAgents` + Gemini API).
9. **Standardize 10 Alpha Playbooks** covering the full alpha lifecycle (discovery → decay → replacement).

---

## Non-Negotiable Guardrails

- No strategy moves to live without passing **Safe-to-Trade** gates.
- Sentinel can **reduce** risk automatically; it can **never increase** risk automatically.
- No direct path from LLM narrative output to order placement — rule-engine confirmation required.
- All recalibrate/retire decisions must be logged with evidence and version IDs.
- Elliott and cycle modules are `experimental` tier until statistically validated OOS.

---

## The 10 Alpha Playbooks (Standardized Workflows)

Each playbook maps to a LangGraph worker agent. Every agent tracks the same state schema:

```python
State = {
    "Regime_ID":    str,   # e.g. "High-Vol-Trend", "Low-Vol-MeanRev"
    "Alpha_Score":  float, # IC / Sharpe proxy of current signal
    "Decay_Alert":  bool,  # CUSUM / Brier / Drift test failure
    "Action_Type":  str,   # "Adjust_Size" | "Recalibrate_Logic" | "Abort" | "Promote_Candidate"
}
```

### Playbook 1 — Factor Significance (Pre-Alpha Discovery)
| Stage | Tool / Method |
|---|---|
| Research | `alphalens` IC + Rank Correlation across 4 / 8 / 24-bar horizons |
| Gate | Halt if no factor has t-stat > 2.0 (prevent ghost-pattern research) |
| Optimization | `optuna` — find best factor transformation (Z-score vs. MA) to maximise IC |
| Decay Monitoring | IC drops below 0.02 → factor "exhausted" |
| Improvement | Recalculate factor on D1 instead of H4 for structural stability |
| **Repo** | `alphalens-master`, `optuna-master` |

### Playbook 2 — Walk-Forward Stability (Anti-Overfit)
| Stage | Tool / Method |
|---|---|
| Research | Anchored + rolling WFA in `vectorbt` |
| Gate | Accept only "stability clusters" (e.g., lookback 18–22 range) not single magic numbers |
| Optimization | RL selects params that maximise Stability Ratio = Sharpe_OOS / Sharpe_IS |
| Decay Monitoring | Live Sharpe < 50 % of backtest Sharpe over 30 trades → "overfitted" |
| Improvement | Regularisation — reduce signal filter count until OOS stabilises |
| **Repo** | `vectorbt-master`, `optuna-master` |

### Playbook 3 — Frequency Shift (Cycle Re-Alignment)
| Stage | Tool / Method |
|---|---|
| Research | Daily Lomb-Scargle periodograms on OHLCV via `spectrum` |
| Gate | Detect if 72w / 28d / 15m alignment has drifted |
| Optimization | Bayesian search for new "Resonant Frequency" entry trigger |
| Decay Monitoring | Phase offset consistently leads/lags reversal → cycle decaying |
| Improvement | Auto-shift lookback windows in `vectorbt` backtester to match new frequency |
| **Repo** | `spectrum-main`, `optuna-master`, `vectorbt-master` |

### Playbook 4 — Liquidity Vacuum (SMC Imbalance)
| Stage | Tool / Method |
|---|---|
| Research | Scan for HTF (D1/W) FVG and OB imbalances untouched for X cycles |
| Gate | 15m candle sweeps internal liquidity and targets HTF FVG |
| Optimization | RL agent optimises TP based on % of FVG filled (partial vs. full) |
| Decay Monitoring | "Fill Velocity" — price stops reaching the 50 % mark of FVGs |
| Improvement | Switch from mean-reversion (fill the gap) to trend-following (ride the expansion) |
| **Repo** | `smart-money-concepts-master`, `nautilus_trader-develop` |

### Playbook 5 — Volatility Regime (ATR-Based Sizing)
| Stage | Tool / Method |
|---|---|
| Research | Categorise market into High / Medium / Low regimes with GARCH models |
| Gate | Strategy only activates inside "Goldilocks" volatility zone of the backtest |
| Optimization | RL optimises SL — "Major Lows" vs. "Volatility-Adjusted Wicks" |
| Decay Monitoring | PnL SD > 2× backtest volatility → regime has shifted |
| Improvement | Dynamic de-leveraging — reduce size as ATR rises, keep dollar-risk constant |
| **Repo** | `vectorbt-master`, `quantstats-main` |

### Playbook 6 — Meta-Labeling (ML Filter Layer)
| Stage | Tool / Method |
|---|---|
| Research | Label past trades 1/0; train Random Forest / XGBoost on context features (VIX, DXY, ToD) |
| Gate | Only take trades with ML confidence > 60–65 % |
| Optimization | `optuna` — maximise filter Precision, not Accuracy |
| Decay Monitoring | `evidently` data-drift on VIX distribution; track Brier Score |
| Improvement | Re-train filter on last 3 months; add macro features (bond yields) if Brier degrades |
| **Repo** | `evidently-main`, `optuna-master`, `mlfinlab-master` (conceptual) |

### Playbook 7 — Correlation Cluster (Portfolio Risk)
| Stage | Tool / Method |
|---|---|
| Research | Hierarchical clustering on alpha-playbook returns via `quantstats` |
| Gate | Portfolio mask — no entry if new trade > 0.7 correlation with open position |
| Optimization | HRP (`PyPortfolioOpt`) allocates capital to most uncorrelated playbooks |
| Decay Monitoring | Portfolio Diversification Ratio → 1.0 signals systemic liquidity event |
| Improvement | Force diversification pivot — de-allocate from Forex, allocate to Indices/Crypto |
| **Repo** | `PyPortfolioOpt-main`, `Riskfolio-Lib-master`, `quantstats-main` |

### Playbook 8 — Bayesian Alpha Decay / Sentinel (Dead Man's Switch)
| Stage | Tool / Method |
|---|---|
| Research | CUSUM of strategy residual returns; compare live curve vs. 95th-pct backtest curve |
| Gate | Hazard line breach → strategy auto-demoted to paper-trading mode |
| Optimization | Optimise CUSUM sensitivity to avoid over-reaction to normal drawdowns |
| Decay Monitoring | CUSUM breach → automatic 50 % capital reduction per 24 h step (bounded floor) |
| Improvement | Deep root-cause analysis (drift / volatility / slippage) before reactivation |
| **Repo** | `evidently-main`, `quantstats-main` |

### Playbook 9 — Sequence Strength (Candle Analytics)
| Stage | Tool / Method |
|---|---|
| Research | `vectorbt` sweeps millions of candle permutations; 1D-CNN on OHLCV shapes near SMC sweeps |
| Gate | Exact "Wick-to-Body" ratio required for a valid sweep confirmation |
| Optimization | LSTM predicts expansion length after sequence; `spectrum` validates volume threshold |
| Decay Monitoring | "Rejection Failure Rate" — price closing beyond sweep zones more than expected |
| Improvement | Add Volume Spike and VWAP / Delta-Volume confluence requirement |
| **Repo** | `smart-money-concepts-master`, `vectorbt-master`, `spectrum-main` |

### Playbook 10 — Recalibration Loop (Self-Healing / Recursive Improvement)
| Stage | Tool / Method |
|---|---|
| Research | Every Sunday: automated "Ghost Backtest" on last 4 weeks of data |
| Gate | Recalibrated version must outperform active version by > X % in nested WFA |
| Optimization | Nested walk-forward to ensure candidate params are stable |
| Decay Monitoring | Information Ratio of candidate vs. active params |
| Improvement | IR significantly higher → hot-swap config in live engine; log as "Version Update" |
| **Repo** | `vectorbt-master`, `optuna-master`, `evidently-main` |

---

## Architecture Map

```
Layer A  — Data + Features
          custom ingestion → smart-money-concepts → spectrum cycle features
          Storage: /data/ohlcv, /data/features, /data/trades (Parquet)
          Query:   DuckDB (local file: antigravity.db)

Layer B  — Signal Engine
          setup rules, scoring, trade-intent generation, experimental Elliott tags

Layer B2 — Research Copilot (Advisory Only)
          TradingAgents + Gemini API
          output stored as annotations in DuckDB; ZERO order permissions

Layer B3 — Sentinel + Diagnostic
          CUSUM / Evidently decay checks, daily health scoring
          state transitions: improve / recalibrate / retire
          automatic risk-downsize under strict policy bounds

Layer C  — Backtest Engines
          vectorised: vectorbt (research scale, parameter sweeps)
          event-driven: nautilus_trader (execution realism, fill simulation)

Layer C2 — Validation + Optimization
          alphalens (factor IC tear sheets) + optuna (nested walk-forward studies)

Layer D  — Execution + Journal
          MT5 / Alpaca direct connectors (threaded)
          passive limit orders + chase algorithm
          DuckDB active_trades table (3-row split: 60 % / 20 % / 20 %)

Layer E  — Analytics + Monitoring
          quantstats (standalone HTML reports)
          evidently (drift dashboards, pass/fail suites)
          Streamlit (localhost operator console)

Layer F  — Portfolio Overlay
          PyPortfolioOpt (HRP baseline) → Riskfolio-Lib (advanced constraints)
```

**LangGraph checkpointing:**
```python
from langgraph.checkpoint.sqlite import SqliteSaver
memory = SqliteSaver.from_conn_string("checkpoints.db")
app = workflow.compile(checkpointer=memory)
```

---

## Phase 0 — Foundation and Decisions (Week 1)

### Deliverables
- Final instrument list, broker routing map, timeframe grid.
- Canonical data schema and UTC/session conventions.
- Repo role matrix finalised.
- LangGraph State schema defined (`Regime_ID`, `Alpha_Score`, `Decay_Alert`, `Action_Type`).
- Alpha Playbook Registry: initial definitions for all 10 workflows.

### Tasks
- Define strategy timeframes: D1 / H4 for bias; H1 / M15 for trigger.
- Define session model: Asia / London / NY windows; pre-market and overnight range rules by instrument class.
- Define trade-log schema: `setup_id, signal_tags, planned_entry, actual_entry, stop, target, risk_unit, exit_reason, slippage, MAE, MFE`.
- Create `/data/ohlcv`, `/data/features`, `/data/trades` folder structure; enforce Parquet schema.
- Confirm execution stack: VectorBT (research) → NautilusTrader (production simulation).
- Define lifecycle states: `research → validated → paper_live → active → decaying → retired`.
- Define Safe-to-Trade minimum gates: robustness threshold, max drawdown, execution-quality threshold, drift baseline established.

### Exit Criteria
- Written architecture spec and data contracts complete.
- All symbols mapped with sessions and rollover rules.

---

## Phase 1 — Data Layer and Market Context Engine (Weeks 2–3)

### Deliverables
- Unified OHLCV pipeline with session-aware resampling into Parquet.
- DuckDB feature store (views: 15m joined with 28d cycle state).
- Sentinel-ready baseline datasets for drift/decay comparisons.

### Tasks
- Build ingestion adapters per broker/market-data API; normalise to `timestamp_utc, open, high, low, close, volume, symbol, timeframe`.
- Add derived contextual features: prev day/week H-L, session H-L, overnight range, ADR/ATR regime, GARCH vol state.
- Integrate `smart-money-concepts` outputs: BOS/CHoCH, OB, FVG, liquidity sweeps, retracement.
- Add classic confluence indicators (minimal set): trend filter, momentum, volume anomaly.
- Add cycle features via `spectrum`: dominant frequency, cycle strength/stability scores, regime tags (trend-dominant vs. cycle-dominant).
- Implement Playbook 1 feature validation: Lomb-Scargle periodograms; GARCH vol categorisation; session-relative profit heatmaps.
- Add data-quality checks: missingness profile, range sanity, jump detection, schema validation for live ingestion.
- Build "ghost curve" baseline artifacts: expected return band per setup/regime; expected MAE/MFE distribution per setup.

### Repo Usage
`smart-money-concepts-master` · `spectrum-main` · `evidently-main` (quality checks) · `vectorbt-master`

### Exit Criteria
- Reproducible feature generation for all target symbols and timeframes.
- Data quality checks pass: no missing bars, duplicates, or session integrity issues.

---

## Phase 2 — Strategy Logic and Edge Definitions (Weeks 4–6)

### Deliverables
- Versioned setup library with explicit entry/exit/risk rules (YAML/JSON).
- Rule-based signal engine with setup confidence scoring.
- Diagnostic decision policy (`improve / recalibrate / retire`) encoded as code rules.

### Tasks
- Define setup taxonomy: structure-break + FVG revisit + session sweep; trend-continuation pullback with liquidity context; range-break from overnight range with confirmation.
- Encode entry constraints: market-structure state, liquidity event state, session eligibility, indicator/volume confluence thresholds.
- Encode management rules: initial stop logic, partial TP policy (60 / 20 / 20 split), trailing/invalidation rules, no-trade filters (news windows, spread limits).
- Implement Playbook-specific logic:
  - **Playbook 4 (Liquidity Vacuum):** FVG/OB fill detection, HTF imbalance scanner.
  - **Playbook 9 (Sequence Strength):** Wick-to-Body ratio validator; volume-spike confirmation gate.
  - **Playbook 5 (Volatility Regime):** Killzone-restricted entry (London/NY Silver Bullet windows).
  - **Playbook 8 (Event-Driven Safety):** Safety Mode — widen SL, halve size during red-folder news; Bayesian search for cool-down period.
- Add factor-quality gates: run `alphalens` IC/turnover/grouped reports for each predictive factor; discard unstable factors before portfolio-stage evaluation.
- Add LLM research-copilot integration: `TradingAgents` generates structured thesis summaries (bull/base/bear, risk notes); output persisted as DuckDB annotations only — never an order trigger.
- Map qualitative insights to explicit testable hypotheses for the backtest queue.

### Repo Usage
`smart-money-concepts-master` · custom strategy modules · `alphalens-master` · `elliot-waves-auto-main` (experimental tier) · `TradingAgents-main`

### Exit Criteria
- At least 3 setup templates fully rule-defined and machine-executable.
- Strategy configs versioned and reproducible.

---

## Phase 3 — Research Backtesting and Robustness (Weeks 7–9)

### Deliverables
- Large-scale parameter and regime robustness report.
- OOS and walk-forward validation scorecard.
- "Ghost Curve" benchmarks and control limits per setup.

### Tasks
- `vectorbt` broad sweeps: setup parameters, timeframe combinations, stop/target schemas, session filters.
- Run walk-forward validation (Playbook 2) and stability scoring (Stability Ratio).
- Segment performance by: instrument, session, volatility regime, setup tag.
- Add `optuna` nested walk-forward study: optimise setup thresholds and risk parameters; constrain on turnover, trade count, drawdown.
- Run `alphalens` IC/turnover diagnostics for each signal family; discard unstable factors (IC < 0.02).
- Add diagnostic triggers: input-feature drift trigger; logic-failure trigger (edge no longer predictive); alpha half-life expiration.
- Implement Playbook 6 (Meta-Labeling): train XGBoost / Random Forest on context features; optimise probability threshold; track Brier Score.
- Implement Playbook 3 (Frequency Shift): Bayesian search to recalibrate lookback windows when `spectrum` detects cycle drift.

### Repo Usage
`vectorbt-master` · `quantstats-main` · `optuna-master` · `alphalens-master` · `mlfinlab-master` (conceptual)

### Exit Criteria
- Robustness scorecard complete.
- At least one setup survives OOS + walk-forward with acceptable drawdown profile.

---

## Phase 4 — Execution Simulation Realism and Trade Management QA (Weeks 10–12)

### Deliverables
- Event-driven simulation with realistic order/fill behaviour.
- Execution-quality metrics dashboard and feedback loop.
- Sentinel v1 in production-like mode (daily health score + risk-downsize actions).

### Tasks
- Port shortlisted setups to `nautilus_trader` for realistic order semantics.
- Model execution assumptions: spread/fees/slippage; partial fills; rejected orders; latency buckets.
- Track planned-vs-actual execution: entry drift, stop/target placement drift, holding-time drift, rule violations.
- Implement Playbook 3 (Microstructure Execution): switch from market to passive limit orders with chase algorithm; Bayesian optimisation of limit offset; session-based slippage attribution (London vs. NY).
- Build trade management diagnostics: MAE/MFE by setup and session; expectancy by management variant; slippage decomposition by instrument/time.
- Build monitoring-ready artifacts: daily execution KPI Parquet dataset; setup health snapshots; pass/fail checks.
- Implement Sentinel v1 (Playbook 8): CUSUM monitoring; if health score breaches threshold → reduce allocation 50 % per 24 h step (bounded floor); block new entries at critical decay; keep exits/risk-reduction active.
- Implement Playbook 5 (MAE/MFE Health): Bayesian "bail-out" point; time-based exits for stalled swings.
- Enforce AI-governance checks: no direct LLM → order path; rule-engine confirmation required for every executable decision.

### Repo Usage
`nautilus_trader-develop` · `quantstats-main` · `evidently-main` · `Algo.Py-main` (dashboard prototyping)

### Exit Criteria
- Deterministic simulation runs for shortlisted setups.
- Execution-quality KPIs available by setup / instrument / session.

---

## Phase 5 — Portfolio and Risk Overlay (Weeks 13–14)

### Deliverables
- Cross-strategy allocation and risk-budget policy.
- Portfolio-level constraints and exposure guardrails.

### Tasks
- Treat each validated setup/instrument sleeve as an alpha stream.
- Implement Playbook 7 (Correlation Cluster): portfolio mask (> 0.7 correlation blocks entry); dynamic de-leveraging when correlations approach 1.0.
- Build allocation layer: HRP baseline with `PyPortfolioOpt`; advanced constraints with `Riskfolio-Lib`.
- Apply portfolio constraints: max correlated exposure; per-asset-class caps; drawdown-triggered de-risking; turnover/cost awareness.
- Implement regime-aware position scaling: reduce sleeve risk during degraded regimes; cap exposure when drift metrics deteriorate.
- Enforce anti-correlation policy: HRP / risk-budget overlay to limit concentrated theme risk.

### Repo Usage
`PyPortfolioOpt-main` · `Riskfolio-Lib-master` · `OptimalPortfolios-master`

### Exit Criteria
- Portfolio overlay improves risk-adjusted metrics vs. equal-risk baseline.

---

## Phase 6 — Deployment, Monitoring, and Continuous Improvement (Week 15+)

### Deliverables
- Live/paper deployment pipeline.
- Weekly edge review and model governance workflow.
- Continuous Recalibration Loop (Playbook 10) operational.

### Tasks
- Deploy paper trading first; then controlled live rollout via MT5/Alpaca direct connectors.
- Daily monitoring via `evidently` and `quantstats`: signal count drift, win-rate/expectancy drift, slippage drift, regime mismatch alerts.
- Weekly review cadence: setup decommission / promotion decisions; parameter freeze policy; changelog and experiment tracking; LLM output quality review.
- Implement Playbook 10 (Recalibration Loop): every Sunday ghost backtest on last 4 weeks; nested WFA on candidate params; hot-swap if IR candidate > IR active; log as Version Update.
- Maintain "edge registry" in DuckDB: each edge version with birth date, validation evidence, failure conditions.
- Implement full Self-Healing (Playbook 8 escalation): Sentinel vs. 95th-pct backtest curve comparison; auto-promote candidate strategies when active strategy is terminal.
- Add lifecycle governance output each week: approved state transitions; approved recalibrations with before/after validation evidence.
- Roadmap to Professional Grade (post-stability):
  - Move Parquet to S3/Cloud Storage.
  - Move from `threading` to Prefect task queues.
  - Move local DuckDB to MotherDuck for shared state.
  - Move Streamlit localhost to hosted Grafana dashboard.

### Exit Criteria
- Stable operations with documented incident and rollback procedures.
- Continuous improvement loop and drift monitoring operational.

---

## Functional Gaps to Build In-House

1. **Broker abstraction layer** — unified CFD and crypto venue interface (beyond MT5/Alpaca).
2. **Execution-quality database** — setup-level attribution with first-class MAE/MFE and slippage fields in DuckDB.
3. **Trade-ops console** — Streamlit dashboard combining execution, risk, and setup-health in one view.
4. **Experiment registry** — config hashes tied to backtest/live outcomes; version IDs for all parameter changes.
5. **LLM → rule translation layer** — deterministic, auditable conversion of copilot insights into risk-constrained signals.
6. **CFD-adapted `alphalens` labels** — custom forward-return labeling for swing setups (not equity factor heritage).
7. **Validated Elliott/time-cycle module** — custom OOS validation pipeline before `elliot-waves-auto` enters `validated` tier.

---

## Immediate Next Actions (This Week)

1. Freeze symbol universe; confirm broker/data APIs and their rate limits.
2. Create `/data/ohlcv`, `/data/features`, `/data/trades` folder structure; enforce Parquet schema (Open, High, Low, Close, Volume, Session, Cycle_Phase).
3. Stand up DuckDB (`antigravity.db`) and LangGraph SQLite checkpointer (`checkpoints.db`).
4. Implement baseline feature pipeline: `smart-money-concepts` + session/range features + initial `spectrum` Lomb-Scargle outputs.
5. Run `alphalens` IC tear sheets for core predictive features; discard any with t-stat < 2.0.
6. Define 3 initial setup templates (YAML) and codify them in the signal engine.
7. Run first `vectorbt` sweep and produce baseline metrics report.
8. Start `optuna` walk-forward study template with drawdown / trade-count constraints.
9. Implement Sentinel v0: CUSUM health score + MAE/expectancy drift alerts in `evidently` — **before** adding new setup complexity.
