For a "Local & Light" start that maintains a professional path toward your **Antigravity** goals, you should avoid heavy infrastructure like Docker, NATS, or dedicated database servers. 

The strategy is to use **In-Process** tools. These are libraries that run inside your Python script but provide the power of professional servers.

### **The "Local & Light" Professional Tech Stack**

| Layer | Component | "Light" Implementation |
| :--- | :--- | :--- |
| **Data Lake** | **DuckDB + Parquet** | Keep data in `.parquet` files. Use `duckdb.connect('antigravity.db')` as a local file. No server setup required. |
| **Agent Logic** | **LangGraph + SQLite** | Use the `SqliteSaver` checkpointer for LangGraph. It saves your agent's state to a single local `.db` file. |
| **Intelligence** | **Gemini API** | Stick with the API keys. Trying to run a local LLM of Gemini's caliber will break the "light" requirement. |
| **Backtesting** | **VectorBT** | Purely a Python library. Keep your backtests in Jupyter Notebooks or simple `.py` scripts. |
| **Monitoring** | **QuantStats** | Generates standalone `.html` reports locally. No dashboard server needed yet. |
| **UI / Console** | **Streamlit** | A single `pip install streamlit` gives you a professional dashboard that runs on `localhost`. |
| **Execution** | **Direct MT5/Alpaca** | Keep using your existing connectors. Run them in a separate thread or process within your main script. |

---

### **1. The "Light" Data Pipeline (DuckDB)**
You don't need a database admin. DuckDB allows you to use SQL directly on your Parquet files.
* **Storage:** Create a folder structure: `/data/ohlcv`, `/data/features`, `/data/trades`.
* **Professional Tip:** Use **Schema Enforcement**. Even though it’s local, ensure every Parquet file has the same columns (Open, High, Low, Close, Volume, Session, Cycle_Phase).

### **2. The "Light" LangGraph State (Local Memory)**
Since you are using LangGraph, you need to ensure that if your computer restarts, your "Alpha Sentinel" doesn't forget which strategies were decaying.
```python
from langgraph.checkpoint.sqlite import SqliteSaver

# This creates a local file 'checkpoints.db' to store agent memory
memory = SqliteSaver.from_conn_string("checkpoints.db")

# When building the graph:
app = workflow.compile(checkpointer=memory)
```

### **3. The "Light" Analysis Pipeline (MTF & Regimes)**
To tackle the Multi-Timeframe (MTF) alignment without a heavy system:
1. **The Feature Store:** Use DuckDB to create "Views." Create a view that joins the 15m data with the 28d cycle state.
2. **The Logic:**
   * **72w / 28d / 15m:** Calculate these once an hour (for 15m) or once a day (for 28d) and cache them in a small JSON file or a dedicated DuckDB table.
   * **Regime Filter:** Use a simple `Enum` class in Python to represent regimes (e.g., `Regime.HIGH_VOL_TREND`).



---

### **4. Addressing Position Sizing & Partial Exits (The "Math")**
Since you want to implement "leaving percentage open," you don't need a complex engine yet. You just need **Virtual Trade Tracking**.
* **Local Logic:** When your system "buys," it creates a record in a DuckDB table `active_trades`. 
* **The Split:** Store the trade as three rows (Order_A 60%, Order_B 20%, Order_C 20%).
* **The Manager:** A simple local loop checks the price every minute:
  * If Price > TP1: Update Order_A to `Status: CLOSED`, update Order_B & C to `SL: Entry_Price`.
  * If Price > TP2: Update Order_B to `Status: CLOSED`.
  * Order_C stays open until the `CycleDetector` node sends a `CLOSE` signal.

---

### **5. Roadmap to "Professional Grade" (Transitioning to NFRs)**
Once your functional requirements (the 10 Playbooks, the Decay Monitor) are working locally:

1. **Scalability:** Move Parquet files from local folders to **S3/Cloud Storage**.
2. **Concurrency:** Move from `threading` to **Prefect/Task Queues**.
3. **Database:** Move from local DuckDB to **MotherDuck** (Cloud DuckDB) for shared state.
4. **Visibility:** Move from local Streamlit to a hosted **Grafana** dashboard.

### **Immediate Next Step for your Agent:**
Ask your agent to:
> "Write a **DuckDB-based Feature Engineering script** that reads local Parquet files for 15m and Daily data, identifies the **28-day cycle phase**, and outputs a merged 'Regime-Ready' dataset for the **Sentinel** to monitor."

This keeps everything on your hard drive but uses the exact logic that professional hedge funds use in the cloud. How does this "Local & Light" approach feel for your current hardware setup?