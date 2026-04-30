As a professional mechanical Quant, I prioritize **capital preservation over trade frequency**. In a production environment, we do not guess; we use **Risk Units (R)** and **Sigma (Volatility) distance**. 

Here are the non-negotiable "Hard Stop" parameters for your Sentinel Agent to govern your LangGraph execution.

---

### **1. Sentinel: Max Drawdown (MDD) & Size Reduction**
We don’t wait for a "gut feeling" to turn off a strategy. We use the **1.5x Multiplier Rule** or absolute thresholds.

*   **Soft-Cut Trigger (The 50% Reduction):**
    *   **Threshold:** If the strategy hits **1.5x the Maximum Historical Drawdown** found in your backtest OR **-6% Total Equity Drawdown** (whichever comes first).
    *   **Action:** Immediately reduce position sizing by 50% for all new entries.
*   **Hard-Cut Trigger (Strategy Suspension):**
    *   **Threshold:** **-10% Total Equity Drawdown** OR a **CUSUM failure** (if the cumulative sum of returns stays below the 95% confidence interval for more than 20 trades).
    *   **Action:** Total stop. The strategy is moved from `Active` to `Research`. It must undergo "Recursive Improvement" (Phase 6) before being re-promoted.

---

### **2. Execution: Default Risk % Per Trade**
Professional quants rarely risk 1% or 2% on swing CFDs because correlation spikes can lead to 10% wipeouts in minutes (e.g., a sudden USD move affecting Gold, EURUSD, and Indices simultaneously).

*   **Standard Risk:** **0.50% (50 Basis Points)** per trade.
*   **Aggressive Mode (Only for Sharpe > 2.0):** 0.75%.
*   **Safety Mode (Initial Paper/Live Rollout):** 0.25%.
*   **Scaling Rule:** If a strategy has 3 consecutive wins, the risk stays at 0.50%. If it has 3 consecutive losses, the Sentinel automatically scales risk down to 0.25% (protecting the "drawdown slope").

---

### **3. Portfolio: Max Correlation Threshold (The "Portfolio Mask")**
This is the "anti-suicide" layer of your system. It prevents the system from being 100% "Short USD" across five different assets.

*   **Hard Threshold:** **0.70**.
*   **How the Mask Works (The Logic):**
    1.  The Execution Agent identifies a signal for **Long Gold (XAU/USD)**.
    2.  The Sentinel checks open positions. It sees a **Short USD/JPY** is already open.
    3.  Sentinel calculates the **rolling 30-day Correlation Matrix**. If the correlation between these two setups is **> 0.70**, the Gold signal is **Rejected** (Logged as "Correlation Cap Reached").
*   **Sector Capping:** Total exposure to a single "Theme" (e.g., Yen pairs, Index Longs) is capped at **2.0% total risk**. Even if you have 10 signals, the Sentinel only allows the best 4 (highest Alpha_Score) to enter.

---

### **Summary of Sentinel Configuration (JSON Format for LangGraph)**

You can use this JSON as a "Guardrail State" within your LangGraph logic:

```json
{
  "sentinel_config": {
    "global_equity_mdd_hard_stop": 0.10,
    "strategy_level": {
      "soft_stop_reduction_factor": 0.50,
      "drawdown_to_backtest_mdd_ratio": 1.5,
      "max_flat_equity_drawdown": 0.06
    },
    "order_level": {
      "default_risk_bps": 50,
      "max_risk_bps": 75,
      "slippage_threshold_pips": 2.5
    },
    "portfolio_level": {
      "max_pair_correlation": 0.70,
      "max_thematic_exposure_risk": 0.02,
      "max_concurrent_trades": 8
    }
  }
}
```

---

### **4. Why these numbers for CFDs and Crypto?**

1.  **Gold (XAUUSD):** Has "Tail Risk." A 0.5% risk with a tight stop can be wiped by a 10-pip slippage during news. Sentinel must check the "News Feed" (Phase 2/8) and reduce risk to 0.25% during "Red Folder" events.
2.  **Crypto (Top 5):** Volatility is $5x-10x$ that of Forex. If you risk 0.5% on Bitcoin using a volatility-adjusted SL, your position size will be naturally smaller. **Do not use a fixed "X pips" SL; always use ATR (e.g., 2.0 ATR) for stop placement.**
3.  **Indices (US30/NAS100):** These are highly correlated. The Correlation Mask (0.70) is vital here because when the Nasdaq drops, the Dow and S&P500 almost always follow.

**Professional Verdict:** By setting risk at **0.5%** and using a **0.70 Correlation Mask**, you ensure that even a catastrophic market "Black Swan" likely hits you for only 2.5% - 4.0% total equity, allowing you to stay in the game and trade the next day. This is how you win a Funded Challenge or manage 7-figure capital.