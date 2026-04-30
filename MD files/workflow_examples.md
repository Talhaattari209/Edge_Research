As a professional mechanical Quant Trader, I view the market as a high-dimensional signal processing problem. We don’t trade "patterns"; we trade **validated statistical anomalies** within specific **market regimes**.

Since you are building an agentic **Antigravity** system with LangGraph and Gemini, your agents need standardized "playbooks." Here are 10 distinct workflows covering the entire Alpha Lifecycle.

---

### **1. The "Frequency Shift" Workflow (Cycle Re-Alignment)**
* **Focus:** When the dominant market cycle moves (e.g., the 28d cycle compresses to 21d).
* **Research:** Agent uses `spectrum` to perform daily Lomb-Scargle periodograms on OHLCV.
* **Generation:** Detects if the 72w/28d/15m alignment has drifted.
* **Optimization:** Bayesian search to find the new "Resonant Frequency" for entry triggers.
* **Decay Monitoring:** Track "Phase Offset." If the entry signal consistently leads or lags the price reversal, the cycle is decaying.
* **Improvement:** Automate the shifting of the lookback windows in the `VectorBT` backtester to match the new frequency.

### **2. The "Liquidity Vacuum" Workflow (SMC Imbalance)**
* **Focus:** Trading the "Fill" of Fair Value Gaps (FVG) and Order Blocks (OB).
* **Research:** Scan for HTF (Daily/Weekly) imbalances that haven't been touched in $X$ cycles.
* **Generation:** Mechanical entry when a 15m candle sweeps internal liquidity and targets the HTF FVG.
* **Optimization:** RL agent optimizes the "Take Profit" based on the percentage of the FVG filled (Partial vs. Full fill).
* **Decay Monitoring:** Track "Fill Velocity." If price stops reaching the 50% mark of FVGs, the strategy is decaying.
* **Improvement:** Switch logic from "Mean Reversion" (filling the gap) to "Trend Following" (riding the expansion away from the gap).

### **3. The "Volatility Regime" Workflow (ATR-Based Sizing)**
* **Focus:** Adapting to "Spiky" vs. "Smooth" market conditions (Fixing your Funded Challenge issue).
* **Research:** Categorize market into "High/Medium/Low" volatility regimes using GARCH models.
* **Generation:** Strategy only activates if current volatility matches the "Goldilocks" zone of the backtest.
* **Optimization:** RL optimizes the SL placement—moving from "Major Lows" to "Volatility-Adjusted Wicks."
* **Decay Monitoring:** Monitor "Standard Deviation of Returns." If PnL volatility exceeds 2x backtest volatility, the regime has shifted.
* **Improvement:** Dynamic de-leveraging. Automatically reduce position size as volatility rises to keep the **Dollar Risk** constant.

### **4. The "Meta-Labeling" Workflow (The Filter Layer)**
* **Focus:** Using a second ML model to decide if a mechanical signal should be taken.
* **Research:** Take all "3H Sweep" signals and label them 1 (Success) or 0 (Fail).
* **Generation:** Train a Random Forest or XGBoost on "Context Features" (VIX, DXY correlation, Time of Day).
* **Optimization:** Optimize the probability threshold (e.g., only take trades with >65% ML confidence).
* **Decay Monitoring:** Track the "Brier Score" (Accuracy of the ML filter).
* **Improvement:** If the filter accuracy drops, the agent triggers a "Feature Re-selection" to see if new macro data (like bond yields) is now driving the move.

### **5. The "Correlation Cluster" Workflow (Portfolio Risk)**
* **Focus:** Preventing 3 trades from killing weeks of profit due to asset correlation.
* **Research:** Use `QuantStats` to find rolling correlations between all pairs in the watch list.
* **Generation:** Create a "Portfolio Mask" that prevents entering a trade if it shares >0.7 correlation with an open position.
* **Optimization:** Hierarchical Risk Parity (HRP) to allocate capital to the "Quiet" assets.
* **Decay Monitoring:** Monitor "Diversification Ratio." If all assets start moving together (Correlation = 1.0), the edge is gone.
* **Improvement:** Execution pivot. Move capital from "Highly Correlated" Forex pairs to "Uncorrelated" Commodities/Indices.

### **6. The "Microstructure Execution" Workflow (Slippage/Latency)**
* **Focus:** Improving the "Realized" profit by fixing how we enter/exit.
* **Research:** Analyze "Slippage per Session." (e.g., Is London Open 2x more expensive than NY?).
* **Generation:** Strategy switches from "Market Orders" to "Passive Limit Orders" with a chase algorithm.
* **Optimization:** Bayesian optimization of the "Limit Offset" (how many pips away from price to sit).
* **Decay Monitoring:** Track the "Implementation Shortfall" (Difference between Backtest Price and Filled Price).
* **Improvement:** If slippage is decaying the alpha, the agent moves execution to a different ECN/Liquidity Provider or changes the "Killzone" window.

### **7. The "Sequence Strength" Workflow (Candle Anatomy)**
* **Focus:** The 2 Red / 1 Green Sweep / 1 Bearish reversal logic.
* **Research:** Run `VectorBT` on millions of candle permutations to find the "Strongest" 4-candle sequence.
* **Generation:** Define the exact "Wick-to-Body" ratio required for a valid "Sweep."
* **Optimization:** ML/DL (LSTMs) to predict the "Expansion Length" after the sequence completes.
* **Decay Monitoring:** Track the "Hit Rate" of the 4th candle (The Reversal). If it fails to close bearish, the sequence is losing power.
* **Improvement:** Add a "Volume Spike" requirement. If the sweep happens on low volume, the agent ignores the sequence.

### **8. The "Event-Driven" Workflow (MGC vs. News)**
* **Focus:** How the strategy behaves during "High Impact News" (CPI/FOMC).
* **Research:** Tag all trades that occurred within 2 hours of a "Red Folder" event.
* **Generation:** Strategy creates a "Safety Mode" that widens SL and halves size during these windows.
* **Optimization:** Bayesian search for the "Cool-down Period" (How long after news before the "72w Cycle" resumes?).
* **Decay Monitoring:** Analyze "Excess Kurtosis." If news spikes are becoming more frequent/random, the mechanical edge is decaying.
* **Improvement:** Switch to an "Options-Hedged" execution during news, or go flat (Cash is a position).

### **9. The "Time-of-Day" Alpha Workflow (Session Momentum)**
* **Focus:** The London/NY "Silver Bullet" or "MGC" windows.
* **Research:** Heatmap analysis of "Profit-per-Hour" across 5 years.
* **Generation:** The scanner only looks for the "3H Sweep" during the first 90 minutes of London and NY.
* **Optimization:** RL agent determines the "Exit Time." (e.g., "Always exit before 11:30 AM EST").
* **Decay Monitoring:** Track "Session Drift." If London becomes choppy and NY becomes the lead, the hourly alpha is decaying.
* **Improvement:** Time-shifting the strategy. Move the "Killzone" parameters 1 hour forward or backward to capture the new liquidity peak.

### **10. The "Recursive Improvement" Workflow (Self-Healing)**
* **Focus:** The Agentic "Diagnostic" node you are building.
* **Research:** The Sentinel Agent compares the "Live Equity Curve" to the "95th Percentile Confidence Backtest Curve."
* **Generation:** If live performance falls below the curve, the agent creates 5 "Draft" improvements (e.g., Tighten SL, Add RSI, Add Volume).
* **Optimization:** Backtest all 5 drafts in `VectorBT` simultaneously.
* **Decay Monitoring:** If no draft outperforms the current decay, the strategy is marked as "Terminal."
* **Improvement:** **Auto-Replacement.** The agent kills the strategy and promotes a "Candidate Strategy" from the research pool to the live account.

---

### **How to implement this in your LangGraph System:**

For each of these 10 workflows, your **Antigravity Agent** needs a `State` that tracks:
1.  **Regime_ID:** What kind of market is it?
2.  **Alpha_Score:** How strong is the signal?
3.  **Decay_Alert:** Is the CUSUM test failing?
4.  **Action_Type:** Should we `Adjust_Size`, `Recalibrate_Logic`, or `Abort`?
