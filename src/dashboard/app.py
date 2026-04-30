"""
src/dashboard/app.py
======================
Streamlit Trade-Ops Console (Phase 4 — Functional Gap #3).

Combines execution, risk, and setup-health in a single view.
Runs locally at: http://localhost:8501

Panels:
  1. 📊 Portfolio Overview    — equity curve, total PnL, account stats
  2. 🛡️  Sentinel Status      — health scores, CUSUM, risk levels per setup
  3. 📈 Setup Performance     — Sharpe, win rate, expectancy, MDD per setup
  4. 🔬 Execution Quality     — slippage attribution, MAE/MFE, session heatmap
  5. 🔍 Meta-Model Monitor    — Brier score, P(win) distribution, threshold
  6. 📋 Trade Journal         — recent trades table with filtering
  7. 🔔 Drift Alerts          — feature/expectancy/win-rate drift indicators

Usage:
  streamlit run src/dashboard/app.py

Requirements:
  pip install streamlit plotly
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import streamlit as st
    import plotly.express as px
    import plotly.graph_objects as go
    _STREAMLIT = True
except ImportError:
    _STREAMLIT = False

import numpy as np
import pandas as pd

from config.settings import FEAT_DIR, DATA_DIR
from src.database.schema import get_connection, initialise_db
from src.connectors.trade_logger import fetch_recent_trades, compute_equity_curve

REPORT_DIR  = DATA_DIR / "reports"
SNAP_DIR    = FEAT_DIR / "sentinel_snapshots"
KPI_DIR     = FEAT_DIR / "execution_kpi"

# ─── Page config ─────────────────────────────────────────────────────────────
if _STREAMLIT:
    st.set_page_config(
        page_title="Antigravity Trade-Ops Console",
        page_icon="🌌",
        layout="wide",
        initial_sidebar_state="expanded",
    )

# ─── Color palette ────────────────────────────────────────────────────────────
COLORS = {
    "bg":       "#0f1117",
    "card":     "#1a1d27",
    "accent":   "#7c3aed",
    "green":    "#22c55e",
    "red":      "#ef4444",
    "yellow":   "#f59e0b",
    "blue":     "#3b82f6",
    "muted":    "#64748b",
}

CSS = f"""
<style>
    .main {{ background-color: {COLORS['bg']}; }}
    .metric-card {{
        background-color: {COLORS['card']};
        border-radius: 12px;
        padding: 16px 20px;
        border: 1px solid #2d2f3e;
        margin-bottom: 12px;
    }}
    .status-badge {{
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
    }}
    .status-pass {{ background-color: #14532d; color: {COLORS['green']}; }}
    .status-fail {{ background-color: #450a0a; color: {COLORS['red']}; }}
    .status-warn {{ background-color: #451a03; color: {COLORS['yellow']}; }}
    h1, h2, h3 {{ color: #f1f5f9; }}
    .stMetric {{ background-color: {COLORS['card']}; border-radius: 8px; padding: 8px; }}
</style>
"""


# ─── Data loaders ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=60) if _STREAMLIT else lambda f: f
def load_equity(source="paper"):
    eq = compute_equity_curve(source=source)
    if eq.empty:
        eq = pd.Series([10000.0], index=pd.to_datetime(["2024-01-01"]))
    return eq


@st.cache_data(ttl=60) if _STREAMLIT else lambda f: f
def load_trades(setup_id=None, source="paper"):
    return fetch_recent_trades(setup_id, source=source, n=500)


@st.cache_data(ttl=300) if _STREAMLIT else lambda f: f
def load_sentinel_snapshots():
    snaps = []
    for f in sorted(SNAP_DIR.glob("*.json"), reverse=True)[:20]:
        try:
            with open(f) as fp:
                snaps.append(json.load(fp))
        except Exception:
            pass
    return snaps


@st.cache_data(ttl=300) if _STREAMLIT else lambda f: f
def load_kpi_latest():
    files = sorted(KPI_DIR.glob("*.parquet"), reverse=True)
    if not files:
        return pd.DataFrame()
    return pd.read_parquet(files[0])


@st.cache_data(ttl=60) if _STREAMLIT else lambda f: f
def load_meta_brier():
    conn = get_connection()
    try:
        return conn.execute("""
            SELECT setup_id,
                   AVG(rolling_brier) as avg_brier,
                   AVG(p_win) as avg_p_win,
                   COUNT(*) as n_predictions,
                   SUM(CASE WHEN decision = 'take' THEN 1 ELSE 0 END) as n_taken
            FROM meta_label_log
            GROUP BY setup_id
        """).fetchdf()
    except Exception:
        return pd.DataFrame()
    finally:
        conn.close()


# ─── Page builders ────────────────────────────────────────────────────────────

def render_portfolio_overview(source: str):
    st.markdown("## 📊 Portfolio Overview")
    equity = load_equity(source)

    if equity.empty:
        st.warning("No equity data available — run paper loop first.")
        return

    total_pnl  = equity.iloc[-1] - equity.iloc[0]
    total_ret  = (equity.iloc[-1] / equity.iloc[0] - 1) * 100
    peak       = equity.max()
    dd_current = (equity.iloc[-1] / peak - 1) * 100

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Final Equity",    f"${equity.iloc[-1]:,.2f}", f"${total_pnl:+,.2f}")
    col2.metric("Total Return",    f"{total_ret:+.2f}%")
    col3.metric("Peak Equity",     f"${peak:,.2f}")
    col4.metric("Current Drawdown", f"{dd_current:.2f}%",
                delta_color="inverse")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=equity.index, y=equity.values,
        mode="lines", name="Equity",
        line=dict(color=COLORS["accent"], width=2),
        fill="tozeroy", fillcolor="rgba(124,58,237,0.1)",
    ))
    fig.update_layout(
        template="plotly_dark", height=300,
        paper_bgcolor=COLORS["bg"], plot_bgcolor=COLORS["bg"],
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="", yaxis_title="Equity ($)",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_sentinel_status():
    st.markdown("## 🛡️ Sentinel Status")
    snaps = load_sentinel_snapshots()

    if not snaps:
        st.info("No Sentinel snapshots found — run run_phase4.py first.")
        return

    for snap in snaps[:6]:
        health  = snap.get("health_score", 0)
        blocked = snap.get("block_entries", False)
        reduced = snap.get("reduce_risk", False)
        status  = "🔴 BLOCKED" if blocked else ("🟡 REDUCED" if reduced else "✅ ACTIVE")
        col1, col2, col3, col4, col5 = st.columns([3, 1, 1, 1, 1])
        col1.write(f"**{snap.get('setup_id', '')}**")
        col2.metric("Health", f"{health:.2f}")
        col3.metric("Risk bps", snap.get("new_risk_bps", 50))
        col4.metric("CUSUM", f"{snap.get('cusum_value', 0):.3f}")
        col5.write(status)
        st.progress(min(1.0, max(0.0, health)))
        st.divider()


def render_setup_performance(source: str):
    st.markdown("## 📈 Setup Performance")
    setups = ["structural_rebound_v1", "regime_shift_v1", "session_liquidity_raid_v1"]

    rows = []
    for sid in setups:
        trades = load_trades(sid, source)
        if trades.empty:
            rows.append({"Setup": sid, "N": 0, "Win%": "—", "AvgR": "—",
                         "Sharpe": "—", "Status": "⚠️ No data"})
            continue
        pnl_r  = trades["pnl_r"].dropna() if "pnl_r" in trades.columns else pd.Series([0])
        wr     = (pnl_r > 0).mean() * 100
        avg_r  = pnl_r.mean()
        equity = compute_equity_curve(source)
        ret    = equity.pct_change().dropna() if not equity.empty else pd.Series([0])
        std_r  = ret.std()
        sharpe = (ret.mean() / std_r * np.sqrt(252)) if std_r > 1e-10 else 0
        rows.append({
            "Setup":  sid, "N": len(trades),
            "Win%":   f"{wr:.1f}%",
            "Avg R":  f"{avg_r:.3f}",
            "Sharpe": f"{sharpe:.2f}",
            "Status": "✅ OK" if sharpe > 0.5 and wr > 45 else "⚠️ Review",
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_execution_quality():
    st.markdown("## 🔬 Execution Quality")
    kpi = load_kpi_latest()
    if kpi.empty:
        st.info("No KPI data — run run_phase4.py first.")
        return

    num_cols = [c for c in ["avg_entry_slip_pips", "win_rate", "heat_index",
                             "avg_pnl_r", "avg_mae", "avg_mfe"] if c in kpi.columns]
    group_cols = [c for c in ["setup_id", "symbol", "session_tag"] if c in kpi.columns]
    st.dataframe(kpi[group_cols + num_cols].round(4), use_container_width=True, hide_index=True)

    if "avg_entry_slip_pips" in kpi.columns and "session_tag" in kpi.columns:
        fig = px.bar(kpi, x="session_tag", y="avg_entry_slip_pips",
                     color="setup_id", barmode="group",
                     title="Avg Slippage by Session",
                     template="plotly_dark",
                     color_discrete_sequence=[COLORS["accent"], COLORS["blue"], COLORS["green"]])
        fig.update_layout(paper_bgcolor=COLORS["bg"], plot_bgcolor=COLORS["bg"])
        st.plotly_chart(fig, use_container_width=True)


def render_meta_model():
    st.markdown("## 🔍 Meta-Model Monitor")
    brier_df = load_meta_brier()
    if brier_df.empty:
        st.info("No meta-label data — train meta-model first (run_phase4.py --meta).")
        return

    for _, row in brier_df.iterrows():
        b = row.get("avg_brier", 0.25)
        col1, col2, col3, col4 = st.columns(4)
        col1.write(f"**{row['setup_id']}**")
        col2.metric("Avg Brier", f"{b:.4f}",
                    delta=f"{'✅' if b < 0.22 else '⚠️'} {'GOOD' if b < 0.22 else 'DEGRADED'}")
        col3.metric("Avg P(win)", f"{row.get('avg_p_win', 0):.3f}")
        col4.metric("Predictions", int(row.get("n_predictions", 0)))


def render_trade_journal(source: str):
    st.markdown("## 📋 Trade Journal")
    setup_filter = st.selectbox(
        "Filter by setup",
        ["ALL", "structural_rebound_v1", "regime_shift_v1", "session_liquidity_raid_v1"],
    )
    setup_id = None if setup_filter == "ALL" else setup_filter
    trades   = load_trades(setup_id, source)

    if trades.empty:
        st.info("No trades found.")
        return

    display_cols = [c for c in [
        "trade_id", "setup_id", "symbol", "direction",
        "actual_entry", "stop_loss", "take_profit_1", "pnl_r",
        "exit_reason", "entry_time_utc", "holding_bars"
    ] if c in trades.columns]

    st.dataframe(
        trades[display_cols].sort_values("entry_time_utc", ascending=False).head(50),
        use_container_width=True, hide_index=True
    )

    if "pnl_r" in trades.columns:
        pnl_r = trades["pnl_r"].dropna()
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(
                pnl_r, nbins=20, title="PnL R Distribution",
                template="plotly_dark", color_discrete_sequence=[COLORS["accent"]],
            )
            fig.update_layout(paper_bgcolor=COLORS["bg"], plot_bgcolor=COLORS["bg"])
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            if "mae" in trades.columns and "mfe" in trades.columns:
                fig = px.scatter(
                    trades, x="mae", y="mfe", color="exit_reason" if "exit_reason" in trades.columns else None,
                    title="MAE vs MFE", template="plotly_dark",
                )
                fig.update_layout(paper_bgcolor=COLORS["bg"], plot_bgcolor=COLORS["bg"])
                st.plotly_chart(fig, use_container_width=True)


# ─── Main app ─────────────────────────────────────────────────────────────────

def main():
    if not _STREAMLIT:
        print("Streamlit not installed. Run: pip install streamlit plotly")
        print("Then: streamlit run src/dashboard/app.py")
        return

    initialise_db()

    st.markdown(CSS, unsafe_allow_html=True)

    # Sidebar
    st.sidebar.image("https://img.icons8.com/fluency/48/satellite.png", width=48)
    st.sidebar.title("Antigravity")
    st.sidebar.caption("Trade-Ops Console v1.0")

    source = st.sidebar.selectbox("Data source", ["paper", "live"], index=0)
    page   = st.sidebar.radio("Navigate", [
        "📊 Portfolio Overview",
        "🛡️ Sentinel Status",
        "📈 Setup Performance",
        "🔬 Execution Quality",
        "🔍 Meta-Model",
        "📋 Trade Journal",
    ])

    st.sidebar.divider()
    if st.sidebar.button("🔄 Refresh Data"):
        st.cache_data.clear()

    st.sidebar.caption(f"Last refresh: {datetime.now(timezone.utc).strftime('%H:%M UTC')}")

    # Render panels
    if page == "📊 Portfolio Overview":
        render_portfolio_overview(source)
    elif page == "🛡️ Sentinel Status":
        render_sentinel_status()
    elif page == "📈 Setup Performance":
        render_setup_performance(source)
    elif page == "🔬 Execution Quality":
        render_execution_quality()
    elif page == "🔍 Meta-Model":
        render_meta_model()
    elif page == "📋 Trade Journal":
        render_trade_journal(source)


if __name__ == "__main__":
    main()
