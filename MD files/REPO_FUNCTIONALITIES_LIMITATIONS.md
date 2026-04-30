# Edge Research Repo Audit: Functionalities and Limitations

This document summarizes how each repository in `repos/` can contribute to the target system:
- Instruments: CFD Gold, US indices, EU indices, major Forex pairs, top 5 crypto pairs
- Style: Swing trading
- Objectives: edge detection + edge monitoring + execution improvement

## 1) `smart-money-concepts-master`

### Core functionalities
- Detects SMC structures: `BOS`, `CHoCH`, order blocks, fair value gaps, liquidity, retracements.
- Computes previous highs/lows and session-level features.
- Fast feature extraction from OHLC(V) pandas data.
- Directly aligned with market-structure and liquidity objectives.

### Limitations
- Indicator library only; not a complete strategy/execution framework.
- No robust fill/slippage/order-book simulation.
- No experiment tracking or production workflow.

## 2) `chatgpt-trading-strategy-assistant-main`

### Core functionalities
- FastAPI orchestration pattern: analyze -> decide -> place order -> journal.
- Structured `/analyze` payload and strategy contract design.
- Broker connectivity pattern (cTrader), with order and journaling endpoints.

### Limitations
- Strategy logic in repo is SMC-specific and needs refactor for your full playbook.
- Broker implementation is cTrader-centric.
- Limited advanced execution-quality analytics out of the box.

## 3) `pysystemtrade-develop`

### Core functionalities
- Mature systematic research and production framework.
- Strong process for robust backtesting and risk controls.
- Live trading support pattern via Interactive Brokers stack.

### Limitations
- Heavier framework and steeper learning curve.
- Futures/systematic orientation; CFD adaptation effort required.
- Not focused on discretionary price-action features by default.

## 4) `quantstats-main`

### Core functionalities
- Returns analytics, tear sheets, drawdown/risk metrics, rolling stats.
- Useful for edge-monitoring and strategy health tracking.

### Limitations
- Return-series based, not trade-execution microstructure native.
- No execution engine or broker interface.
- Trade-level MAE/MFE and fill-quality diagnostics need custom additions.

## 5) `PyPortfolioOpt-main`

### Core functionalities
- Practical portfolio optimization (MVO, BL, HRP, semivariance/CVaR options).
- Good baseline allocator across validated strategy sleeves.

### Limitations
- Not a signal-detection or execution framework.
- Needs rolling/rebalance wrapper for production realism.

## 6) `Riskfolio-Lib-master`

### Core functionalities
- Very broad risk-measure and constrained optimization toolkit.
- Strong for advanced portfolio overlays and risk budgeting.

### Limitations
- Complexity is high for early-phase edge discovery.
- Not meant for event-driven execution simulation.

## 7) `OptimalPortfolios-master`

### Core functionalities
- Production-style rolling optimization/backtesting pipeline.
- Useful for turnover, tracking-error, and multi-sleeve allocation workflows.

### Limitations
- Upstream alpha/signal layer is required.
- Not a feature-extraction or signal-discovery engine.

## 8) `mlfinlab-master`

### Core functionalities
- Methodology reference for financial ML workflow:
  - labeling, sampling, feature engineering, CV, bet sizing, overfitting controls.
- Useful conceptual framework for meta-labeling and model governance.

### Limitations
- Public repo is issue-facing; full library functionality is licensed.
- Not directly usable as a complete open-source implementation in this folder.

## 9) `vectorbt-master`

### Core functionalities
- Extremely fast vectorized backtesting and parameter sweeps.
- Strong analytics and visualization for research iteration.
- Supports broad robustness checks and large search spaces.

### Limitations
- Vectorized execution can abstract away fill realism.
- Live trading is not the primary focus.
- License includes Commons Clause restrictions.

## 10) `nautilus_trader-develop`

### Core functionalities
- Production-grade event-driven engine with research-to-live parity.
- Deterministic simulation and robust order semantics.
- Strong candidate for execution-quality improvement workflows.

### Limitations
- Significant engineering complexity and setup overhead.
- Develop branch can introduce breaking changes.

## 11) `Algo.Py-main`

### Core functionalities
- Python-first algo trading framework with backtest + live deployment workflow.
- Multi-broker/multi-market support claims, OMS/RMS concepts, dashboard tooling.
- Useful for quickly prototyping operator-facing workflow and UI ideas.

### Limitations
- License is personal/research-focused; commercial use is restricted.
- Claims are broad; production robustness must be independently validated.
- May overlap with but not replace deterministic execution engines.

## 12) `alphalens-master`

### Core functionalities
- Factor performance diagnostics:
  - returns analysis, information coefficient, turnover, grouped analysis.
- Tear-sheet workflow for validating predictive factor quality.

### Limitations
- Alpha-factor analysis tool, not an execution/backtesting engine.
- More equity-factor heritage; needs adaptation for your CFD/swing signal labels.
- Repo ecosystem is older (Quantopian-era tooling).

## 13) `elliot-waves-auto-main`

### Core functionalities
- Elliott wave pattern detection with Fibonacci projections.
- Adds ATR/RSI-assisted trade setup suggestions and web app visualization.
- Can be used as an experimental wave-tag generator.

### Limitations
- Educational tool warning in repo; not validated for direct live trading.
- Elliott detection reliability is model/heuristic sensitive.
- Needs strict out-of-sample validation before production use.

## 14) `evidently-main`

### Core functionalities
- Monitoring and evaluation framework for ML/LLM systems.
- Data drift, quality tests, pass/fail suites, monitoring UI.
- Excellent for edge-drift and pipeline-health monitoring infrastructure.

### Limitations
- Not trading-domain specific by default.
- Requires custom metric definitions for strategy/execution KPIs.
- Not a signal engine or order execution platform.

## 15) `optuna-master`

### Core functionalities
- Powerful hyperparameter optimization (single/multi-objective, pruning, parallel studies).
- Good for tuning strategy thresholds, stop/target parameters, and feature settings.
- Supports study tracking and dashboard.

### Limitations
- Optimizer only; requires robust objective function and anti-overfit workflow.
- Can overfit quickly if CV/walk-forward design is weak.

## 16) `spectrum-main`

### Core functionalities
- Spectral analysis toolkit (Fourier/parametric/eigenanalysis/multitaper PSD).
- Useful for cycle detection experiments and frequency-domain regime features.

### Limitations
- Domain-agnostic signal processing library, not finance-specific.
- Requires custom mapping from spectral outputs to tradeable rules.

## 17) `TradingAgents-main`

### Core functionalities
- Multi-agent LLM trading research framework (analyst, researcher, trader, risk, portfolio-manager roles).
- Structured decision workflow with debate-style agent interaction.
- CLI + Python package interface for running date/ticker analyses.
- Built-in decision memory and checkpoint resume to persist reasoning across runs.
- Useful for discretionary research copilot workflows and scenario synthesis.

### Limitations
- Research-focused framework; outputs are model-dependent and non-deterministic.
- Not a substitute for validated quantitative backtesting/execution engines.
- Requires multiple external APIs/keys and robust prompt governance.
- Needs strict guardrails before any role in live order routing.

---

## Missing capabilities across the full set (important)

- No single turnkey stack that unifies: SMC + wave/cycle + realistic execution + monitoring + portfolio allocation.
- No ready-made CFD-broker abstraction layer for all target venues.
- No built-in execution-quality warehouse with first-class setup-level attribution.
- No validated, production-grade Elliott/time-cycle module; requires custom validation pipeline.
- No complete experiment registry/governance package tailored to trading research lifecycle.
- No deterministic, auditable translation layer from LLM agent opinions to hard risk-constrained executable orders.

You will need to combine these repos into one layered architecture with strict validation gates.
