This is the blueprint for a high-frequency, institutional-grade "Alpha Factory." Since you’ve already handled the execution (MT5/Alpaca) and the optimization (Bayesian/RL), the **Antigravity Agent** now needs to act as the **Orchestrator**.

It must bridge the gap between "finding a pattern" and "retiring a strategy" before it kills your account.

---

### **The "Antigravity" System Architecture**



1.  **Research Pipeline:** Uses `spectrum` and `smart-money-concepts` to turn raw OHLCV into "Alpha Features" (e.g., Cycle Phase, Liquidity Distance).
2.  **Generation Pipeline:** Uses `vectorbt` to brute-force millions of parameter combinations to find the "Wick/Sweep" sequence that actually works.
3.  **Monitoring Sentinel:** Uses `Evidently AI` and `QuantStats` to compare live PnL against the backtest "Ghost Curve."
4.  **Portfolio Governor:** Uses `pysystemtrade` logic to decide if the "3H Sweep" strategy should get 10% or 50% of your capital today based on its current decay state.

---

### **The Master Prompt for your Agent**

**Copy and paste this into your coding agent (Claude/GPT) to build the core engine:**

> "I am building the 'Antigravity' Alpha Engine, a modular system for research, generation, decay monitoring, and portfolio management. I have already built the MT5/Alpaca connectors and the RL/Bayesian optimizers. 
>
> Your task is to architect the **Workflow Orchestration** using the following specialized libraries:
>
> ### **1. Research & Feature Engineering Pipeline**
> * Integrate `smart-money-concepts` for structural labeling (BOS, CHoCH, OB).
> * Implement a `TimeCycleDetector` using `spectrum` (Lomb-Scargle) to tag every candle with its 'Cycle Phase.'
> * Input: Raw OHLCV. Output: A 'Feature-Rich' Parquet file.
>
> ### **2. The Alpha Generation Engine (The Factory)**
> * Use `vectorbt` to create a `PatternScanner` class. This class must take 'Candidate Sequences' (e.g., 2 Red, 1 Green Sweep) and vectorized backtest them across multiple timeframes.
> * Implement a 'Measured Move' validator using `pyharmonics` to filter for setups with a mathematical RR > 2.0.
>
> ### **3. The Sentinel (Decay & Drift Monitoring)**
> * Build a `DecayMonitor` class using `Evidently AI` and `MLFinLab`.
> * Functionality: Perform a daily 'CUSUM' test on live strategy returns. If the 'Concept Drift' between backtest and live data exceeds a threshold, trigger a 'Strategy Retune' event.
> * Integrate `QuantStats` to generate a 'Strategy Health Report' every Friday.
>
> ### **4. The Governor (Portfolio & Risk Management)**
> * Implement a Portfolio layer based on `pysystemtrade` and `Riskfolio-Lib`.
> * The engine must calculate **Hierarchical Risk Parity (HRP)** across my active strategies to prevent over-correlation (e.g., not trading two different 'Sweep' strategies on the same pair simultaneously).
> * **Circuit Breaker:** If the 'Sentinel' reports strategy decay, the 'Governor' must automatically reduce that strategy’s `capital_allocation` by 50% every 24 hours until the edge is re-validated.
>
> ### **5. System Requirements:**
> * Use **Prefect** or **Airflow** style decorators for the workflow steps to ensure reproducibility.
> * Ensure all data passing between modules is in **DuckDB** or **Parquet** format for speed.
> * Provide a 'Master Dashboard' template in **Streamlit** to visualize the lifecycle of a strategy from 'Research' to 'Active' to 'Decayed'."

---

### **The Workflow Pipelines You Must Enforce**

To ensure your funded challenge profits are never wiped out, the agent must build the **"Safe-to-Trade" Pipeline**:

#### **Pipeline A: The Research Loop**
* **Step 1:** Scan data for 1:1 Measured Moves (`pyharmonics`).
* **Step 2:** Check if the move occurred during a "Persistence" phase (`hurst` exponent > 0.55).
* **Step 3:** Label the "Background" context (HTF Trend + MGC Session).

#### **Pipeline B: The Decay Loop (Your Shield)**
* **Step 1:** Track **MAE (Maximum Adverse Excursion)** in real-time.
* **Step 2:** If MAE starts increasing (spikes are getting deeper against your entry), the system identifies **Alpha Decay**.
* **Step 3:** The RL Optimizer is automatically triggered to recalibrate the SL/TP based on the new, higher volatility.

#### **Pipeline C: The Portfolio Loop**
* **Step 1:** Rank all active "Antigravity" strategies by **Sharpe/Sortino** ratio.
* **Step 2:** Prune any strategy that has spent more than 5 days in a "drawdown deeper than its 95th percentile backtest drawdown."

### **Next Steps for your Antigravity Agent:**
Which of these five layers do you want the agent to code first? I recommend starting with the **Sentinel (Decay Monitor)**, as that is the specific tool that will stop the 2-3 trades from killing your weekly profits. 

---------------------   Improvements  -------------------
 Your "Antigravity" system is moving into the **Self-Evolving** stage. Using **LangGraph** to manage the lifecycle of a strategy—from its birth in a research node to its eventual retirement—is exactly how institutional desks manage "Alpha Decay."

The **Strategy Improvement** part isn't just a parameter tweak; it's a **Conditional Node** in your graph that evaluates the *nature* of the decay.

---

## 1. The "Antigravity" Agentic Architecture (LangGraph)

In your LangGraph setup, you need a state that carries the "DNA" of the strategy. 

### **The State Graph Flow:**
1.  **`ResearchNode`**: Extracts 72w, 28d, and 6x15m cycles + SMC structure.
2.  **`ValidationNode`**: Runs VectorBT for the "Confluence" (Sequence + Volume + Liquidity).
3.  **`SentinelNode`**: Monitors live performance vs. "Ghost" backtest.
4.  **`DiagnosticNode` (The Decision Engine)**: If decay is detected, it decides: **Improve**, **Recalibrate**, or **Kill**.
5.  **`OptimizerNode`**: Your existing Bayesian/RL engine to fix the strategy.



---

## 2. The Detailed Prompt for your Antigravity Agent

**Copy this into your LangGraph Agent (Gemini 1.5 Pro/Flash):**

> "You are the **Antigravity Lead Quant Agent**. You manage an agentic lifecycle for trading strategies using LangGraph. Your goal is to orchestrate the research, validation, and maintenance of 'Sweep & Cycle' strategies.
>
> ### **1. Time-Cycle Engine (The Pulse)**
> Implement a specific `CycleEngine` that handles:
> * **Macro:** 72 Weekly Candle cycles (The 'Super-Cycle').
> * **Intermediate:** 28 Daily Candle cycles (The 'Monthly Fluidity').
> * **Micro:** 6x15m Candle sequences (The 'Retracement Trigger').
> * Logic: Use `spectrum` for spectral density and `hurst` to confirm if a cycle is 'Active' or 'Dead.'
>
> ### **2. Multi-Dimensional VectorBT Testing**
> The `ValidationNode` must test not just price sequences, but:
> * **Volume Profile:** High Volume Node (HVN) sweeps.
> * **Measured Move:** Symmetry between Wave A-B and C-D using `pyharmonics`.
> * **Liquidity Depth:** Proximity to Daily/Weekly EQH/EQL.
>
> ### **3. Strategy Improvement Logic (The 'Diagnostic' Node)**
> After the `SentinelNode` flags **Alpha Decay**, the `DiagnosticNode` must execute this logic:
> * **IF Drift is in Inputs (Features):** (e.g., VIX is higher, wicks are smaller). **ACTION:** Trigger `OptimizerNode` for Bayesian parameter recalibration.
> * **IF Drift is in Logic (The Edge):** (e.g., 3H Sweeps no longer lead to reversals). **ACTION:** Trigger `ResearchNode` to find a new 'Background Context' or add a second-order filter.
> * **IF 'Alpha Half-Life' is exceeded:** (Cumulative PnL < 2.0 Profit Factor over 3 months). **ACTION:** Move strategy to 'Retired' state and release capital.
>
> ### **4. RL-TP/SL Integration**
> * For strategies marked for 'Improvement,' pass the `TradeHistory` to the RL Optimizer. 
> * Task: Optimize for **Dynamic SL/TP** based on current cycle volatility, not fixed pips.
>
> ### **5. Workflow Persistence**
> * Use `LangGraph` checkpoints to save the 'State' of every strategy. If a strategy 'improves,' save it as a new version (e.g., `Strategy_v2.1`).
> * Maintain a 'Lineage Map' to see how a strategy has evolved over time to avoid repeating failed optimizations."

---

## 3. Solving the "Improvement vs. Retirement" Problem

This is the code logic your Agent must use inside the **Diagnostic Node**:

```python
def strategy_diagnostic(state: AgentState):
    decay_report = state['decay_metrics']
    
    # 1. Feature Drift (Market Environment changed)
    if decay_report['feature_drift_score'] > 0.7:
        return "recalibrate_parameters" # Bayesian tuning
        
    # 2. Logic Failure (The Alpha is gone)
    if decay_report['ic_decay'] < 0.05:
        # Check if a new Time Cycle is forming
        if state['current_cycle'] != state['strategy_cycle']:
            return "re_research_cycles" # Market shifted to a new frequency
        else:
            return "retire_strategy" # Alpha is dead
            
    return "monitor_closely"
```

---

## 4. Why this fixes your "Funded Challenge" problem:

1.  **72w/28d Mapping:** It prevents you from trading a "15m Retracement" against a "72w Bearish Cycle." This stops the "spikes" from hitting your SL.
2.  **Vectorized Liquidity:** Instead of just "price," VectorBT will check if there is **actual volume** behind the sweep. A sweep with low volume is a fake-out; a sweep with high volume is your trade.
3.  **Automated Improvement:** Instead of you manually trying to fix a failing strategy, the **Gemini agent** sees the decay and says: *"The 3H sweep is still valid, but we need to move the SL from the 'Major Low' to the 'Sweep Candle + 1.2x ATR' because volatility has increased."*

### One Final Integration Tip:
Since you are using **LangGraph**, create a **"Human-in-the-loop"** edge. Before the system "Retires" or "Improves" a strategy, have it send a message to you (via Telegram/Discord) with the **QuantStats** report so you can approve the change. 

