# RL-Driven Optimizer Module (`optimizer_RL`)

This module implements the **BO -> ML -> RL** optimization pipeline described in `optimizer_change.md`.

## Architecture Overview

1.  **Bayesian Optimization (`bo_optimizer.py`)**: Efficiently searches for static hyperparameters (e.g., MACD fast/slow, RSI length).
2.  **ML Scorer (`ml_scorer.py`)**: Predicts robustness and scores candidate configurations to avoid overfitting.
3.  **RL Policy (`rl_agent.py`)**: Learns sequential decision-making for entries, exits, and position sizing.
4.  **Trading Environment (`environment.py`)**: A Gymnasium-compatible bridge that allows the RL agent to interact with market data.

## Usage

```python
from optimizer_RL import OptimizationOrchestrator, StrategyConfig, ParameterSpace

# 1. Define Strategy and Search Space
config = StrategyConfig(strategy_name="TrendFollower", symbols=["BTCUSD"], parameters={})
space = [
    ParameterSpace(name="fast_period", type="int", low=5, high=20),
    ParameterSpace(name="slow_period", type="int", low=21, high=50)
]

# 2. Run Orchestrator
orchestrator = OptimizationOrchestrator(config, space)
results = orchestrator.run_full_optimization(market_data=df)
```

## Required External Changes

To fully integrate this module into the current project, the following changes are required in the external codebase:

### 1. Backtester Hook (`backtester/engine.py`)
- The `BacktestEngine` needs a `step()` method to support incremental execution for RL training. 
- Currently, the backtester likely runs in a single batch. For RL, we need to be able to "pause" and "resume" execution at each candle.

### 2. Strategy Forge Integration (`strategy_forge/main.py`)
- The `strategy_forge` should invoke `OptimizationOrchestrator` when an "optimize" command is received.
- It should pass the current `market_data` (already available in the project) to the orchestrator.

### 3. Dependencies
Add the following to `pyproject.toml` or install manually:
- `optuna`: For Bayesian Optimization.
- `stable-baselines3`: For Reinforcement Learning.
- `gymnasium`: For the RL environment interface.
- `scikit-learn`: For the ML Scorer surrogate models.

### 4. Persistence
- Optimization results and RL model artifacts should be stored in the `database/` or a dedicated `models/` folder.
- Update the `Database` schema to include `robustness_score` and `rl_policy_path` fields for strategies.
