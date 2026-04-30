"""
src/dashboard/app.py
=====================
Streamlit chat interface for the Trader-Suit Autonomous Agent.

Features:
  - Full-page chat UI with dark terminal aesthetic
  - Chat / Agent mode toggle (Agent mode enables real actions)
  - Live Alpaca account info in the sidebar (auto-refreshes every 30 s)
  - Quick-action buttons for common trading queries
  - Direct integration with agent_core.process_message() — no HTTP round-trip
  - Proper handling of the async agent loop via ThreadPoolExecutor

Running:
  uv run streamlit run src/dashboard/app.py

The FastAPI backend (src/api/main.py) must also be running for tool calls
that proxy through it (get_strategies, get_workflow_state, etc.).
Start it with:  uv run uvicorn src.api.main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import sys
import time
import traceback
from pathlib import Path

# ── Ensure project root is in sys.path before any src.* imports ───────────
_PROJECT_ROOT = Path(__file__).parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(override=False)

import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Page config — must be the FIRST Streamlit call
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Trader-Suit AI Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "**Trader-Suit Autonomous AI Agent**\nPowered by Gemini 1.5 Flash + Alpaca Markets",
    },
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — GitHub-dark trading terminal aesthetic
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* ── Global ── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: #0d1117;
    color: #e6edf3;
}
[data-testid="stSidebar"] {
    background-color: #161b22;
    border-right: 1px solid #30363d;
}

/* ── Header bar ── */
[data-testid="stHeader"] {
    background-color: #0d1117;
    border-bottom: 1px solid #21262d;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background-color: #161b22;
    border: 1px solid #21262d;
    border-radius: 10px;
    margin-bottom: 6px;
}

/* ── User message accent ── */
[data-testid="stChatMessage"][data-testid*="user"] {
    border-left: 3px solid #58a6ff;
}

/* ── Chat input ── */
[data-testid="stChatInput"] textarea {
    background-color: #21262d !important;
    color: #e6edf3 !important;
    border: 1px solid #30363d !important;
    border-radius: 8px !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #58a6ff !important;
}

/* ── Sidebar buttons ── */
[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    background-color: #21262d;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    font-size: 0.8rem;
    text-align: left;
    padding: 6px 10px;
    margin-bottom: 4px;
    transition: border-color 0.15s, background-color 0.15s;
}
[data-testid="stSidebar"] .stButton > button:hover {
    border-color: #58a6ff;
    background-color: #1c2128;
    color: #58a6ff;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
    background-color: #161b22;
    border: 1px solid #21262d;
    border-radius: 8px;
    padding: 10px !important;
}
[data-testid="stMetricLabel"] { color: #8b949e !important; font-size: 0.75rem !important; }
[data-testid="stMetricValue"] { color: #e6edf3 !important; font-size: 1rem !important; }
[data-testid="stMetricDelta"] { font-size: 0.75rem !important; }

/* ── Mode warning banner ── */
.agent-mode-banner {
    background: rgba(240, 136, 62, 0.12);
    border: 1px solid rgba(240, 136, 62, 0.4);
    border-radius: 8px;
    padding: 8px 12px;
    color: #f0883e;
    font-size: 0.82rem;
    margin-bottom: 10px;
}

/* ── Divider ── */
hr { border-color: #21262d !important; }

/* ── Code blocks in responses ── */
code {
    background-color: #161b22 !important;
    color: #58a6ff !important;
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 0.85rem;
}
</style>
""",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def run_async(coro) -> str:
    """
    Run an async coroutine from synchronous Streamlit code.

    Spawns a dedicated daemon thread with its own event loop so we never
    conflict with Streamlit's internal threading model.
    """
    def _run_in_thread():
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_run_in_thread)
        return future.result(timeout=120)


@st.cache_resource(show_spinner=False)
def _get_process_message():
    """Import process_message once and cache the function reference."""
    from src.autonomous_agent.agent_core import process_message
    return process_message


@st.cache_data(ttl=30, show_spinner=False)
def _fetch_account_data() -> dict:
    """Fetch live account data from Alpaca and MT5 (cached for 30 s)."""
    try:
        from src.connectors.alpaca_connector import get_account, get_positions
        from src.connectors.mt5_connector import get_account as mt5_acc
        acc1 = get_account(1)
        acc2 = get_account(2)
        pos1 = get_positions(1)
        mt5  = mt5_acc()
        return {"acc1": acc1, "acc2": acc2, "pos1": pos1, "mt5": mt5, "ok": True}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _check_api_status() -> bool:
    """Ping the FastAPI backend and return True if reachable."""
    try:
        import httpx
        api_url = os.environ.get("API_BASE_URL", "http://localhost:8000")
        r = httpx.get(f"{api_url}/health", timeout=2.0)
        return r.status_code == 200
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Session state bootstrap
# ─────────────────────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages: list[dict] = []
if "mode" not in st.session_state:
    st.session_state.mode: str = "chat"
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt: str | None = None
if "api_ok" not in st.session_state:
    st.session_state.api_ok: bool | None = None  # None = not checked yet
if "macd_running" not in st.session_state:
    st.session_state.macd_running: bool = False
if "macd_thread" not in st.session_state:
    st.session_state.macd_thread: Any = None


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    # ── Logo + title ──────────────────────────────────────────────────────────
    st.markdown(
        """
        <div style="padding:12px 0 8px; display:flex; align-items:center; gap:10px;">
          <span style="font-size:2rem;">🤖</span>
          <div>
            <div style="font-weight:700; font-size:1rem; color:#e6edf3; letter-spacing:0.04em;">
              TRADER-SUIT AI
            </div>
            <div style="font-size:0.72rem; color:#8b949e; letter-spacing:0.06em; text-transform:uppercase;">
              Autonomous Agent v1.0
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    # ── Mode toggle ───────────────────────────────────────────────────────────
    st.markdown(
        "<div style='font-size:0.75rem; color:#8b949e; text-transform:uppercase; "
        "letter-spacing:0.08em; margin-bottom:6px;'>Mode</div>",
        unsafe_allow_html=True,
    )
    mode_col1, mode_col2 = st.columns(2)
    with mode_col1:
        chat_active = st.session_state.mode == "chat"
        if st.button(
            "💬 Chat" if chat_active else "Chat",
            key="btn_chat_mode",
            type="primary" if chat_active else "secondary",
            use_container_width=True,
        ):
            st.session_state.mode = "chat"
            st.rerun()
    with mode_col2:
        agent_active = st.session_state.mode == "agent"
        if st.button(
            "⚡ Agent" if agent_active else "Agent",
            key="btn_agent_mode",
            type="primary" if agent_active else "secondary",
            use_container_width=True,
        ):
            st.session_state.mode = "agent"
            st.rerun()

    if st.session_state.mode == "agent":
        st.markdown(
            '<div class="agent-mode-banner">⚠ Agent mode active — '
            "confirm each action before proceeding.</div>",
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Live account data ──────────────────────────────────────────────────────
    st.markdown(
        "<div style='font-size:0.75rem; color:#8b949e; text-transform:uppercase; "
        "letter-spacing:0.08em; margin-bottom:8px;'>📊 Account Snapshot</div>",
        unsafe_allow_html=True,
    )

    acc_data = _fetch_account_data()
    if acc_data.get("ok"):
        acc1 = acc_data["acc1"]
        acc2 = acc_data["acc2"]
        pos1 = acc_data.get("pos1", [])

        if "error" not in acc1:
            equity1  = acc1.get("equity", 0) or 0
            cash1    = acc1.get("cash", 0) or 0
            upl1     = acc1.get("unrealized_pl", 0) or 0
            col_a, col_b = st.columns(2)
            col_a.metric("Acct 1 Equity",  f"${equity1:,.2f}")
            col_b.metric("Cash",            f"${cash1:,.2f}")
            if upl1 != 0:
                sign = "+" if upl1 >= 0 else ""
                st.metric("Unrealised P&L", f"{sign}${upl1:,.2f}", delta=f"{sign}${upl1:,.2f}")
            if pos1 and "error" not in (pos1[0] if pos1 else {}):
                st.markdown(
                    f"<div style='font-size:0.72rem; color:#8b949e; margin-top:4px;'>"
                    f"Open positions: {len(pos1)}</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.warning(f"Acct 1: {acc1.get('error', 'unavailable')[:60]}")

        if "error" not in acc2:
            equity2 = acc2.get("equity", 0) or 0
            cash2   = acc2.get("cash", 0) or 0
            col_c, col_d = st.columns(2)
            col_c.metric("Acct 2 Equity", f"${equity2:,.2f}")
            col_d.metric("Cash",           f"${cash2:,.2f}")

        mt5 = acc_data.get("mt5", {})
        if "error" not in mt5 and mt5:
            st.markdown(
                "<div style='font-size:0.75rem; color:#8b949e; text-transform:uppercase; "
                "letter-spacing:0.08em; margin:12px 0 8px 0;'>📊 MT5 Snapshot</div>",
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns(2)
            c1.metric("MT5 Balance", f"{mt5.get('balance', 0):,.2f}")
            c2.metric("MT5 Profit",  f"{mt5.get('profit', 0):+,.2f}")
    else:
        st.caption(f"⚠ Account data unavailable\n{acc_data.get('error', '')[:80]}")

    # Refresh account data button
    if st.button("🔄 Refresh Accounts", key="btn_refresh", use_container_width=True):
        _fetch_account_data.clear()
        st.rerun()

    st.divider()

    # ── Quick actions ──────────────────────────────────────────────────────────
    st.markdown(
        "<div style='font-size:0.75rem; color:#8b949e; text-transform:uppercase; "
        "letter-spacing:0.08em; margin-bottom:6px;'>⚡ Quick Actions</div>",
        unsafe_allow_html=True,
    )

    QUICK_ACTIONS = [
        ("📈 Open positions (Acct 1)",   "Show me all open positions on account 1"),
        ("📉 Open positions (Acct 2)",   "Show me all open positions on account 2"),
        ("💼 Account balances",           "Give me a summary of both account balances"),
        ("📋 Recent orders",              "Show me the last 10 orders on account 1"),
        ("🔄 Workflow state",             "What is the current workflow pipeline state?"),
        ("📊 Production strategies",      "List all production strategies"),
        ("📁 Vault files",                "What files are in the vault?"),
        ("🎯 US30 price levels",          "What key price levels are detected on US30?"),
        ("📉 Portfolio history (30d)",    "Show me portfolio performance over the last 30 days"),
    ]

    for label, prompt in QUICK_ACTIONS:
        if st.button(label, key=f"qa_{label}", use_container_width=True):
            st.session_state.pending_prompt = prompt
            st.rerun()

    st.divider()

    # ── Strategy Control ────────────────────────────────────────────────────────
    st.markdown(
        "<div style='font-size:0.75rem; color:#8b949e; text-transform:uppercase; "
        "letter-spacing:0.08em; margin-bottom:8px;'>🤖 Strategy Control</div>",
        unsafe_allow_html=True,
    )
    
    from src.strategies.macd_live_stream import MACDLiveStrategy
    import threading

    def start_macd():
        if "strategy" not in st.session_state or st.session_state.strategy is None:
            st.session_state.strategy = MACDLiveStrategy()
        st.session_state.macd_thread = threading.Thread(target=st.session_state.strategy.start, daemon=True)
        st.session_state.macd_thread.start()
        st.session_state.macd_running = True

    def stop_macd():
        if "strategy" in st.session_state and st.session_state.strategy:
            st.session_state.strategy.stop()
        st.session_state.macd_running = False

    if st.session_state.macd_running:
        if st.button("🔴 Stop MACD Strategy", key="btn_stop_macd", type="primary", use_container_width=True):
            stop_macd()
            st.rerun()
        st.success("MACD Strategy is running in background.")
    else:
        if st.button("🟢 Start MACD Strategy", key="btn_start_macd", use_container_width=True):
            start_macd()
            st.rerun()
        st.caption("Auto-executes on MT5 & Alpaca (BTCUSD 1M)")

    st.divider()

    # ── Pattern Trading Status ─────────────────────────────────────────────────
    st.markdown(
        "<div style='font-size:0.75rem; color:#8b949e; text-transform:uppercase; "
        "letter-spacing:0.08em; margin-bottom:8px;'>🎯 Pattern Trading</div>",
        unsafe_allow_html=True,
    )

    try:
        import httpx
        api_base = os.environ.get("API_BASE_URL", "http://localhost:8000")
        r = httpx.get(f"{api_base}/pattern-breaker/status", timeout=2.0)
        if r.status_code == 200:
            setups = r.json()
            if not setups:
                st.caption("No active patterns configured.")
            else:
                for sid, s in setups.items():
                    status = s.get("status", "Unknown")
                    symbol = s.get("symbol", "")
                    color = "#58a6ff" # blue for scanning
                    if status == "RANGE_ACTIVE": color = "#d29922" # yellow
                    if status == "IN_TRADE": color = "#3fb950" # green
                    
                    st.markdown(
                        f"<div style='padding:8px; border:1px solid #30363d; border-radius:6px; margin-bottom:5px;'>"
                        f"<div style='font-weight:600; font-size:0.85rem; color:{color};'>{sid}</div>"
                        f"<div style='font-size:0.75rem; color:#8b949e;'>{symbol} | {status}</div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
        else:
            st.warning("Could not fetch pattern status.")
    except Exception:
        pass

    st.divider()

    # ── API status + clear chat ───────────────────────────────────────────────
    api_url = os.environ.get("API_BASE_URL", "http://localhost:8000")
    api_ok  = _check_api_status()
    status_color = "#3fb950" if api_ok else "#f85149"
    status_text  = "Backend online" if api_ok else "Backend offline"
    st.markdown(
        f"<div style='font-size:0.72rem; color:{status_color}; display:flex; "
        f"align-items:center; gap:5px; margin-bottom:10px;'>"
        f"<span style='width:7px;height:7px;border-radius:50%;background:{status_color};"
        f"display:inline-block;'></span>{status_text} — {api_url}</div>",
        unsafe_allow_html=True,
    )

    if st.button("🗑 Clear chat history", key="btn_clear", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    # Gemini key status
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    key_status = "✅ GEMINI_API_KEY set" if gemini_key else "❌ GEMINI_API_KEY missing"
    st.caption(key_status)


# ─────────────────────────────────────────────────────────────────────────────
# Main chat area
# ─────────────────────────────────────────────────────────────────────────────

# ── Page header ──────────────────────────────────────────────────────────────
mode_label = "⚡ AGENT MODE" if st.session_state.mode == "agent" else "💬 CHAT MODE"
mode_color = "#f0883e"      if st.session_state.mode == "agent" else "#58a6ff"
st.markdown(
    f"<h1 style='font-size:1.4rem; font-weight:700; color:#e6edf3; margin:0; "
    f"display:flex; align-items:center; gap:12px;'>"
    f"🤖 Trader-Suit AI Agent "
    f"<span style='font-size:0.7rem; background:{mode_color}22; color:{mode_color}; "
    f"border:1px solid {mode_color}55; border-radius:20px; padding:3px 10px; "
    f"letter-spacing:0.06em;'>{mode_label}</span></h1>",
    unsafe_allow_html=True,
)

# ── Welcome state (no messages yet) ──────────────────────────────────────────
if not st.session_state.messages:
    st.markdown(
        """
        <div style="margin: 40px auto; max-width: 600px; text-align: center; color: #8b949e;">
          <div style="font-size: 3.5rem; margin-bottom: 12px;">🤖</div>
          <div style="font-size: 1.1rem; font-weight: 600; color: #e6edf3; margin-bottom: 8px;">
            Trader-Suit AI Assistant
          </div>
          <div style="font-size: 0.875rem; line-height: 1.6;">
            Ask about your positions (Alpaca/MT5), strategies, price levels, vault contents,<br>
            workflow state, or Monte Carlo results.<br>
            Use <strong style="color:#58a6ff;">Agent Mode</strong> to execute real paper-trading actions.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── Display existing messages ─────────────────────────────────────────────────
for msg in st.session_state.messages:
    avatar = "🤖" if msg["role"] == "assistant" else "👤"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# ─────────────────────────────────────────────────────────────────────────────
# Process pending prompt (from quick-action buttons) or chat input
# ─────────────────────────────────────────────────────────────────────────────

def handle_prompt(user_text: str) -> None:
    """Add user message, call the agent, add assistant message."""
    # Append + display user message immediately
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_text)

    # Build history (exclude the message we just appended — agent_core adds it)
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
    ]

    # Call the agent
    process_message = _get_process_message()
    api_base_url    = os.environ.get("API_BASE_URL", "http://localhost:8000")
    mode            = st.session_state.mode

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking…"):
            try:
                response = run_async(
                    process_message(
                        message=user_text,
                        history=history,
                        mode=mode,
                        api_base_url=api_base_url,
                    )
                )
            except Exception as exc:
                tb = traceback.format_exc()
                response = (
                    f"⚠ **Agent error:**\n```\n{exc}\n```\n\n"
                    "Check that GEMINI_API_KEY is set and the backend is running.\n\n"
                    f"<details><summary>Full traceback</summary>\n\n```\n{tb}\n```\n</details>"
                )
        st.markdown(response)

    # Persist the reply
    st.session_state.messages.append({"role": "assistant", "content": response})


# ── Consume a pending quick-action prompt ────────────────────────────────────
if st.session_state.pending_prompt:
    pending = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
    handle_prompt(pending)

# ── Chat input (always rendered at the bottom) ───────────────────────────────
placeholder = (
    "⚡ Agent mode — describe what action to take…"
    if st.session_state.mode == "agent"
    else "Ask about positions, strategies, price levels, workflow…"
)

if user_input := st.chat_input(placeholder):
    handle_prompt(user_input)
