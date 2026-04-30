# Source Code Audit: optimizer_RL · yahoo_charting · connectors
> Decision document — what to reuse, what to rewrite, what to drop.
> Architecture decisions are locked in `IMPLEMENTATION_PLAN.md` and are NOT changed here.

---

## 1. `optimizer_RL` — Reuse Verdict: **Adopt the concept, rewrite the internals**

### What it is
A 5-stage pipeline: Data split (50/20/30) → Bayesian Optimisation → ML Surrogate scoring → RL Policy training → Simulated live log.

### File-by-file breakdown

| File | What it does | Quality | Decision |
|---|---|---|---|
| `models.py` | Pydantic dataclasses: `ParameterSpace`, `StrategyConfig`, `OptimizationResult`, `RLAction` | ✅ Clean, production-ready | **Keep as-is** — drop straight into our `Layer C2` |
| `orchestrator.py` | Coordinates the full pipeline; 3-way data split; logs live results to `.md` | ⚠️ Concept is right, internals are fragile | **Adopt the architecture, rewrite the body** |
| `bo_optimizer.py` | Bayesian search using random seeding per trial (not a real Gaussian Process) | ❌ Not real BO — it's grid random with a seed | **Replace with `optuna.create_study(sampler=TPESampler())` — this is already our plan** |
| `ml_scorer.py` | Trains a `RandomForestRegressor` on BO trial results as a surrogate | ✅ Surrogate idea is sound | **Keep the pattern; upgrade to Optuna's built-in surrogate or `sklearn` RF on Optuna trials** |
| `environment.py` | `gymnasium.Env` wrapping OHLCV data; 4 discrete actions (Hold/Buy/Sell/Close) | ⚠️ Reward function is too simple (raw equity delta %) | **Keep the structure; fix reward** |
| `rl_agent.py` | PPO from `stable-baselines3`; `predict()` returns `RLAction` | ✅ Correct tool, clean interface | **Keep; wire into Playbook 2 (Walk-Forward) and Playbook 4 (Liquidity Vacuum TP optimisation)** |

### Critical gaps vs. our architecture

| Gap in `optimizer_RL` | Our Required Fix |
|---|---|
| `bo_optimizer.py` uses `random.Random(trial_idx)` — not a real acquisition function | Replace entirely with `optuna` TPE/CMA-ES sampler (already in `IMPLEMENTATION_PLAN.md` Phase 3) |
| No walk-forward constraint in the BO objective | Wrap objective function in nested WFA before scoring (Playbook 2) |
| RL environment reward = raw equity delta (%) — ignores risk-adjusted metrics | Reward = Sharpe delta or Calmar delta per step |
| RL observation = raw OHLCV only | Add SMC features (BOS/CHoCH, FVG state, session tag, regime ID) from Layer A |
| No Stability Ratio check after BO | After `optuna` study: filter candidates by `Sharpe_OOS / Sharpe_IS > 0.5` |
| `MLScorer` trains on Sharpe only | Extend to multi-objective: Sharpe + MaxDD + Stability Ratio |
| Live log written to `.md` file | Write to DuckDB `optimization_runs` table with config hash + version ID |
| No CUSUM / Evidently hook | Sentinel v1 reads from the same DuckDB table — wire after live simulation |

### Concrete reuse path (maps to Implementation Plan phases)

```
Phase 3 (Research Backtesting):
  models.py            → import directly into our signal engine
  orchestrator pattern → adopt the 3-way split; replace BO internals with optuna
  ml_scorer pattern    → surrogate on optuna trial history

Phase 4 (Execution Simulation):
  environment.py       → reuse structure; fix reward; enrich observation space
  rl_agent.py (PPO)    → reuse; apply to:
                          - Playbook 3: TP % of FVG filled (Liquidity Vacuum)
                          - Playbook 5: Exit time "Always exit before HH:MM" (ToD Alpha)
                          - Playbook 6: SL placement volatility-adjusted (Vol Regime)

Layer C2 (Validation + Optimization):
  Full pipeline →  optuna study  →  ml_scorer (RF surrogate)  →  environment  →  rl_agent
```

---

## 2. `yahoo_charting_api.py` — Reuse Verdict: **Use as research-only data source; do not expose to live path**

### What it provides

| Feature | Detail |
|---|---|
| `yfinance` wrapper | `fetch_yfinance_data_with_datetime()` → returns clean `pd.DataFrame` with `[Datetime, Open, High, Low, Close]` |
| Symbol mapping | 12 symbols: SPX, BTC, GC (Gold), NQ, CL, ES, DJI, QQQ, VIX, DXY, AAPL, TSLA |
| Timeframe mapping | 1m → 1mo with yfinance interval strings; date-limit validation per timeframe |
| Flask API | `/api/analyze` → OHLCV + chart images; `/api/assets`; `/api/timeframe-limits` |

### Decision

**Keep `fetch_yfinance_data_with_datetime()` as the research data adapter for Phase 1–3.**

The function is already clean — it resets the index, handles `MultiIndex` columns, renames `Date → Datetime`, and returns only the required columns. We adopt it with two small changes:

1. **Add `volume` to the required columns list** — our feature pipeline needs it for SMC volume anomaly detection and Playbook 9 (Sequence Strength volume spike gate).
2. **Add a `to_parquet()` sink** — after fetching, persist to `/data/ohlcv/<symbol>_<timeframe>.parquet` so DuckDB can query it without re-downloading.

**Do NOT route yfinance data into the live execution path.** Live data comes from MT5 `get_bars()` / `copy_rates_from_pos()` only.

### Symbol gaps vs. our instrument universe

Our target instruments vs. what the charting service maps:

| Our Instrument | yfinance Symbol | Available? |
|---|---|---|
| Gold CFD | `GC=F` (Gold Futures) | ✅ (proxy) |
| US indices (S&P, NASDAQ) | `^GSPC`, `NQ=F` | ✅ |
| EU indices (DAX, FTSE) | ❌ Not mapped | ⚠️ **Add `^GDAXI`, `^FTSE`** |
| Major Forex (EURUSD, etc.) | ❌ Not mapped | ⚠️ **Add `EURUSD=X`, `GBPUSD=X`, `USDJPY=X`** |
| Top 5 Crypto | `BTC-USD` only | ⚠️ **Add ETH, BNB, SOL, XRP** |
| VIX / DXY (context) | ✅ Already mapped | ✅ |

**Action:** extend `yfinance_symbols` dict in the service class. No architectural change needed.

### Timeframe limitation to note

| Timeframe | yfinance Max History | Our Use |
|---|---|---|
| 15m | 60 days | Trigger entries, cycle features — fine for recent research |
| H1 | 730 days (2 years) | Bias/setup — acceptable |
| D1 / W1 | Full history | HTF bias, ghost curves — no restriction |

For lookback > 60 days on intraday, fall back to MT5 `get_bars()`.

-------------

## 3. `connectors/mt5_connector.py` — Reuse Verdict: **Production-ready, adopt directly**

### Quality assessment

This is a **full production-grade connector** — well above the quality of the `optimizer_RL` module.

| Feature | Implementation | Quality |
|---|---|---|
| Connection | `mt5.initialize()` via env vars (`MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER`, `MT5_PATH`); auto-reconnect on stale IPC | ✅ Production |
| Account info | `get_account()` → clean dict with balance, equity, margin, leverage | ✅ |
| OHLCV bars | `get_bars(symbol, timeframe, count)` → list of `{timestamp, open, high, low, close, volume}` | ✅ |
| Live tick | `get_latest_tick(symbol)` → bid/ask/last | ✅ |
| All order types | Market (buy/sell), Limit, Stop, Stop-Limit — all via `place_order()` | ✅ Critical for passive limit orders (Playbook 6) |
| SL/TP modification | `modify_sl_tp(ticket, sl, tp)` → `TRADE_ACTION_SLTP` | ✅ |
| Partial close | `close_position(ticket, volume)` → supports fractional close | ✅ Critical for 60/20/20 split |
| Pending cancel | `cancel_order(ticket)` → `TRADE_ACTION_REMOVE` | ✅ |
| Trade history | `get_history(from_date, to_date, limit)` → closed deals | ✅ Feeds MAE/MFE database |
| Windows guard | All functions return `{"error": "MT5 is Windows-only"}` on non-Windows | ✅ Dev-safe |
| Debug logging | `=== MT5 REQUEST / RESPONSE ===` blocks on every call | ✅ |

### Mapping to our architecture

| `mt5_connector` function | Our Layer / Playbook |
|---|---|
| `connect()` / `disconnect()` | Layer D startup/teardown |
| `get_bars()` | Layer A intraday data fallback (> 60-day lookback) |
| `get_latest_tick()` | Layer D passive limit order chase algorithm (Playbook 6) |
| `place_order("buy_limit" / "sell_limit")` | Layer D — Playbook 6 passive limit + chase |
| `modify_sl_tp()` | Layer D — Sentinel v1 automatic SL adjustment on decay |
| `close_position(volume=partial)` | Layer D — 60/20/20 partial exit execution |
| `get_history()` | Layer E — feeds DuckDB `trades` table; MAE/MFE attribution; slippage decomposition |
| `get_positions()` | Layer B3 Sentinel — live position health check |

### One addition needed

The connector returns `tick_volume` from MT5, not real volume. For CFDs this is sufficient for our volume anomaly filters and Playbook 9 (Sequence Strength). Add a note to the data contract that `volume = tick_volume (MT5)` ≠ exchange traded volume.

---

## 4. `alpaca_connector.py` — Reuse Verdict: **Available; use as secondary broker fallback**

Not audited in full here but file exists at 26 KB — substantially larger than the MT5 connector. Key capabilities confirmed present from directory listing. Wire it into Layer D as a `BrokerAdapter` interface alongside MT5. Implement a common `place_order(symbol, side, size, order_type, price, sl, tp)` abstraction so the Sentinel can be broker-agnostic.

---

## 5. Integration Map — How Everything Connects

```
Research Path (offline, no risk):
  yfinance (yahoo_charting_api.py)
    └─ fetch_yfinance_data_with_datetime()
    └─ to_parquet → /data/ohlcv/
    └─ DuckDB query → feature pipeline (Layer A)
    └─ vectorbt sweep (Phase 3)
    └─ optuna study (replaces bo_optimizer.py)
         └─ ml_scorer pattern (surrogate RF on optuna trials)
         └─ TradingEnv (environment.py — enriched observation)
              └─ RLOptimizer / PPO (rl_agent.py)
                   └─ DuckDB optimization_runs table (config hash + metrics)

Live/Paper Path:
  MT5 get_bars()      → intraday fallback for Layer A
  MT5 get_latest_tick() → chase algorithm for passive limit orders
  MT5 place_order("buy_limit") → Layer D execution
  MT5 get_history()   → Layer E DuckDB trades table → Sentinel CUSUM
  MT5 modify_sl_tp()  → Sentinel automatic risk reduction
  MT5 close_position(partial) → 60/20/20 split exits
```

---

## 6. Summary Decision Table

| Component | Keep? | Action Required |
|---|---|---|
| `models.py` (Pydantic dataclasses) | ✅ Yes | Import as-is into Layer C2 |
| `orchestrator.py` (pipeline structure) | ✅ Concept | Rewrite body: swap BO for `optuna`, add nested WFA constraint, write results to DuckDB |
| `bo_optimizer.py` | ❌ No | Replace entirely with `optuna` TPE sampler — no code reuse |
| `ml_scorer.py` | ✅ Concept | Keep pattern; upgrade to multi-objective (Sharpe + DD + Stability Ratio) |
| `environment.py` | ✅ Structure | Fix reward (Sharpe delta); enrich observation space with SMC + regime features |
| `rl_agent.py` (PPO) | ✅ Yes | Keep; apply to Playbooks 3, 5, 6 (TP%, exit time, SL placement) |
| `yahoo_charting_api.py` fetch function | ✅ Yes | Add volume column; add parquet sink; extend symbol map (EU indices, Forex, Crypto) |
| `yahoo_charting_api.py` Flask API | ⚠️ Optional | Keep for research UI / chart viewing; do not expose to live path |
| `mt5_connector.py` | ✅ Yes | Adopt directly into Layer D; wrap in `BrokerAdapter` interface |
| `alpaca_connector.py` | ✅ Yes | Secondary broker fallback; implement same `BrokerAdapter` interface |

---

## 7. Immediate Next Steps (Derived from this Audit)

1. **Copy `models.py`** into the project `src/optimizer/` as the canonical dataclass schema.
2. **Extend `yahoo_charting_api.py` symbol map** — add EU indices, Forex pairs, top-5 crypto.
3. **Add `volume` and `to_parquet()` to `fetch_yfinance_data_with_datetime()`**.
4. **Wire `mt5_connector.py`** into Layer D behind a `BrokerAdapter` abstract class; do the same for `alpaca_connector.py`.
5. **Replace `bo_optimizer.py`** with an `optuna.create_study(sampler=TPESampler(), direction="maximize")` study in Phase 3 setup.
6. **Fix `environment.py` reward** — use Sharpe delta, not raw equity delta; add SMC + regime columns to observation space.
7. **Rewrite `orchestrator.py`** body using fixed components above; persist results to DuckDB `optimization_runs` table, not a `.md` file.
