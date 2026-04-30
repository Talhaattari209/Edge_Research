As a professional mechanical Quant trader, I will now convert your conceptual setups into **high-precision, non-discretionary execution algorithms**. 

For a machine to trade SMC (Smart Money Concepts) or Liquidity, we must replace subjective terms like "looks like a sweep" with **Boolean logic and float-point thresholds**.

Here are the 3 formalized Setup Templates for your LangGraph Agents.

---

### Setup 1: The "Structural Rebound" (H4/M15 Imbalance Fill)
**Edge:** Capturing high-probability trend continuation when price re-balances a high-timeframe (HTF) inefficiency.

*   **Logical Gate 1: H4 Market Structure**
    *   Define **BOS**: Candle close > High of previous fractal peak (lookback 50 bars).
    *   Directional Bias: `Long` if last BOS is Up; `Short` if Down.
*   **Logical Gate 2: H4 FVG Detection**
    *   Define **FVG (Imbalance)**: `Candle[n-2].High < Candle[n].Low` (for Bullish FVG).
    *   *Validation:* The FVG must be at least **1.5x the Average ATR** to be considered "Institutional."
*   **Logical Gate 3: The Trigger (M15 Refinement)**
    *   Price must touch the **50% (Equilibrium) level** of the H4 FVG.
    *   **The Catalyst:** M15 "Internal Sweep": Price must take out the local M15 Low, then a candle must close back above that low within 2 bars.
*   **Quant Execution:**
    *   **Entry:** Limit order at the close of the Trigger Candle.
    *   **Stop Loss (SL):** Lowest wick of the M15 Sweep or the bottom of the H4 FVG (whichever is closer to 1.5 ATR).
    *   **Take Profit (TP):** TP1 at H4 Structural High (Run to Liquidity); TP2 at 2.5:1 R/R.

---

### Setup 2: The "Regime Shift" (D1 Bias + M5 Fractal CHoCH)
**Edge:** Capturing the precise moment a Daily retracement ends and the major trend resumes.

*   **Logical Gate 1: D1 Institutional Bias**
    *   `Price > EMA 50` AND `Hurst Exponent (20) > 0.55` (Indicates strong trending regime).
*   **Logical Gate 2: H1 Order Block (OB) Validation**
    *   Identify the **"Sponsor Candle"**: The last up-close candle before a significant down-move that broke structure.
    *   **Quant Check:** The OB must have a **Volume Spike > 2 Standard Deviations** above the 20-period volume average (Validation of institutional participation).
*   **Logical Gate 3: M5 Change of Character (CHoCH)**
    *   Once price enters the H1 OB, wait for M5 to break its local "Counter-Trend Structure."
    *   **Mechanical CHoCH:** Price must close above the last M5 lower-high with a **"Displacement Candle"** (A candle whose body is $> 70\%$ of its total range).
*   **Quant Execution:**
    *   **Entry:** Market order upon M5 CHoCH displacement candle close.
    *   **SL:** 2 pips below the H1 OB Zone.
    *   **TP:** Trailing Stop based on H1 Fractal Lows; Final target at D1 High.

---

### Setup 3: The "Session Liquidity Raid" (London/NY Open Fade)
**Edge:** Exploiting the "Power of 3" (Accumulation, Manipulation, Distribution) by fading the session open trap.

*   **Logical Gate 1: Liquidity Mapping (Pre-Market)**
    *   Define **Session Range**: Max/Min price between 00:00 - 07:00 UTC (Asia Session).
    *   Define **Previous Day High/Low (PDH/PDL)**.
*   **Logical Gate 2: The Killzone (Time Window)**
    *   **Logic:** Setup is ONLY valid between 07:30 – 09:30 UTC (London Open) or 13:30 – 15:30 UTC (NY Open).
*   **Logical Gate 3: The Sweep (The Trap)**
    *   Price must pierce the Asia High or PDH by **$> 5$ pips but $< 20$ pips** (Filter to ensure it’s a sweep, not a breakout).
    *   **Delta Volume Check:** On M1/M5, look for **negative Delta** (more selling than buying) while price is making a new high (S-R Divergence).
*   **Quant Execution:**
    *   **Entry:** "The Silver Bullet" – Enter on the first M5 FVG that forms in the *opposite* direction of the sweep.
    *   **SL:** Above the "Raid High."
    *   **TP:** Opposite Session side (e.g., if we swept the High, target the Asia Low).

---

### How to standardize this for your `TradingAgents` (LangGraph)

For these to be **Machine-Readable**, your Agent State must evaluate these Boolean variables before an "Execute_Order" node can be triggered:

| Parameter | Setup 1 (Structural) | Setup 2 (Fractal) | Setup 3 (Session) |
| :--- | :--- | :--- | :--- |
| **HTF_Trend** | H4 BOS Status | D1 Hurst + EMA | N/A (Session Bias) |
| **Zone_Type** | FVG Equilibrium | Institutional OB | Session H/L or PDH/L |
| **Volatility_Gate** | FVG > 1.5 ATR | OB Volume Z-Score > 2 | ADR % Filled < 70% |
| **Trigger_Event** | M15 Rejection Sweep | M5 Displacement Close | M5 Reverse FVG Entry |
| **News_Filter** | > 30m from "Red Folder" | > 60m from "Red Folder" | Post-News Wick only |

### Immediate Agent Logic Suggestion:
When you prompt Gemini for "Edge Discovery" using your chart tool, instruct the agent to **output JSON format** including these specific fields: `structural_confidence`, `volume_at_rejection`, and `time_alignment`. 

If `time_alignment == False`, the Agent **must** abort even if the "Pattern" looks perfect. This is what separates a professional Quant system from a retail pattern-matching bot.