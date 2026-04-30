Position sizing and partial exits (scaling out) are the "Engine" of professional trading. In a funded challenge, your entry might be 60% accurate, but if your **Risk Management** is 100% accurate, you will pass.

To fix your missing piece, you need to implement **Risk-Based Lot Calculation** and an **Order Splitting Engine**.

### 1. The Professional "Position Sizer" (The Math)
A professional never risks a "Lot Size"; they risk a **Dollar Amount**. 
* **Calculation:** `Position Size = (Account Balance * Risk %) / (Entry Price - Stop Loss Price)`

**Top Repository for this Logic:**
* **[Omega-Xi / Algo-Trading](https://github.com/Omega-Xi/Algo-Trading)**
    * **Why:** This repo contains explicit logic for `Qty = (Margin * Risk%) / (Entry - SL)`. 
    * **Key Feature:** It handles the dynamic calculation of quantity based on the ATR-derived stop loss you are already researching.

---

### 2. The "Scaling-Out" Engine (Leaving % Open)
Closing the entire trade at TP1 is a retail mistake. Professionals use **Intelligent Order Splitting**.

**Top Repository for this Logic:**
* **[BenHiramTaylor / PoloniexTradingBot (AI-Agent Friendly MT5)](https://github.com/BenHiramTaylor/PoloniexTradingBot)**
    * **The "Magic" Logic:** This repo is specifically designed for MT5 and includes "intelligent order splitting." 
    * **The Setup:** It splits a single entry into multiple "legs" (e.g., 60/10/10/10/10).
    * **Execution:** Leg 1 (60%) hits TP1 (1:1 RR) and moves the rest to Breakeven (BE). The remaining 40% is left for "Trailing" into the 28-day or 72-week cycles you are tracking.

---

### 3. Integrating "Good Math" into your LangGraph Architecture
You should add a **`TradeManagementNode`** after your `ValidationNode`. This node acts as the "Accountant" before the signal hits your MT5/Alpaca connector.

**The Workflow for your Antigravity Agent:**
1.  **Step A (Risk Evaluation):** The agent checks the current equity. If you are in a $100k funded challenge and your risk is 0.5%, the "Risk Budget" is $500.
2.  **Step B (Dynamic SL):** Based on the "3H Sweep" wick size, the SL is 15 pips away. 
3.  **Step C (Sizing):** The system calculates the exact lot size so that 15 pips = $500.
4.  **Step D (Splitting):** Instead of sending 1 order of 3.33 lots, it sends:
    * **Order 1 (2.00 Lots):** TP at 1:1, Move to BE.
    * **Order 2 (0.66 Lots):** TP at 1:2.
    * **Order 3 (0.67 Lots):** No TP, purely Trailing Stop based on H1 SMA or Market Structure Breaks (mBOS).

---

### 4. Advanced Execution Guardrails (Nautilus Trader)
Since you are looking for production-grade systems, **[Nautilus Trader](https://github.com/nautechsystems/nautilus_trader)** is the repo that allows for **Contingency Orders (OCO/OTO)**.
* **OCO (Order Cancels Order):** If your TP1 is hit, it automatically moves the SL of the remaining lots to Breakeven.
* **OTO (Order Triggers Order):** Your entry triggers a "bracket" of 5 different profit targets simultaneously.

### Updated "Antigravity" Prompt Add-on:
> "Add a **PositionManagementNode** to the LangGraph. This node must use the formula `Position_Size = (Equity * Risk_Pct) / abs(Entry - SL)`. Once the size is calculated, implement a **'60/20/20' Split Rule**: 60% for a 1:1 TP, 20% for a 1:2 TP, and 20% as a 'Runner' that only closes when the `TimeCycleDetector` identifies a cycle completion or a Structural Break on the H1 timeframe. Ensure the `BrokerConnector` handles these as separate tickets to allow individual trailing stops."

------- -----------------------
