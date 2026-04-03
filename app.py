"""
app.py — Options Trading Simulator (Market Replay)
Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import sys
import os

# ── Path setup ───────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from utils.data_loader import load_data, get_available_tickers
from utils.indicators import enrich
from utils.options_engine import Portfolio
from utils.charts import build_main_chart, build_pnl_chart, build_greeks_chart


# ════════════════════════════════════════════════════════════════════════════
# Page config & CSS
# ════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Options Replay Simulator",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Syne:wght@700;800&display=swap');

  html, body, [class*="css"] { font-family: 'JetBrains Mono', monospace; }

  /* Dark terminal theme */
  .stApp { background: #0d1117; color: #e6edf3; }
  section[data-testid="stSidebar"] { background: #161b22; border-right: 1px solid #30363d; }
  .stButton > button {
    background: #21262d; border: 1px solid #30363d; color: #e6edf3;
    font-family: 'JetBrains Mono', monospace; font-weight: 600;
    border-radius: 6px; padding: 0.4rem 1rem;
    transition: all 0.15s;
  }
  .stButton > button:hover { background: #30363d; border-color: #58a6ff; color: #58a6ff; }

  /* Metric cards */
  .metric-card {
    background: #161b22; border: 1px solid #30363d;
    border-radius: 8px; padding: 14px 18px; margin-bottom: 8px;
  }
  .metric-label { font-size: 11px; color: #8b949e; letter-spacing: 1px; text-transform: uppercase; }
  .metric-value { font-size: 22px; font-weight: 700; margin-top: 4px; }
  .metric-green { color: #3fb950; }
  .metric-red   { color: #f85149; }
  .metric-gold  { color: #e3b341; }
  .metric-blue  { color: #58a6ff; }
  .metric-white { color: #e6edf3; }

  /* Status bar */
  .status-bar {
    background: #161b22; border: 1px solid #30363d; border-radius: 6px;
    padding: 8px 14px; font-size: 12px; color: #8b949e; margin-bottom: 12px;
  }
  .status-active { color: #3fb950; font-weight: 700; }
  .status-paused { color: #e3b341; font-weight: 700; }

  /* Alert banners */
  .alert-green { background: #0d1f0e; border-left: 3px solid #3fb950; padding: 8px 12px; border-radius: 4px; margin: 4px 0; font-size: 12px; }
  .alert-red   { background: #1f0d0d; border-left: 3px solid #f85149; padding: 8px 12px; border-radius: 4px; margin: 4px 0; font-size: 12px; }

  /* Section headers */
  .section-header {
    font-family: 'Syne', sans-serif; font-size: 13px; font-weight: 800;
    letter-spacing: 2px; text-transform: uppercase; color: #58a6ff;
    border-bottom: 1px solid #21262d; padding-bottom: 6px; margin: 16px 0 10px;
  }

  /* Position row */
  .pos-row {
    background: #161b22; border: 1px solid #30363d; border-radius: 6px;
    padding: 10px 14px; margin-bottom: 6px; font-size: 12px;
  }

  /* Control buttons row */
  .ctrl-btn > button { width: 100%; font-size: 13px; }
  div[data-testid="stHorizontalBlock"] .ctrl-btn { width: 100%; }

  /* Hide streamlit branding */
  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding-top: 1rem; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# Session state initialisation
# ════════════════════════════════════════════════════════════════════════════

def init_state():
    defaults = {
        "bar_index":       0,
        "is_playing":      False,
        "full_df":         None,
        "portfolio":       Portfolio(starting_balance=25_000.0),
        "pnl_history":     [],
        "trade_markers":   [],
        "alert_msgs":      [],
        "loaded":          False,
        "ticker":          "QQQ",
        "trade_date":      "2024-03-15",
        "interval":        "1m",
        "play_speed":      1.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()
S = st.session_state


# ════════════════════════════════════════════════════════════════════════════
# Helper functions
# ════════════════════════════════════════════════════════════════════════════

def current_df() -> pd.DataFrame | None:
    """Visible slice of data up to current bar."""
    if S.full_df is None or S.bar_index < 1:
        return None
    return S.full_df.iloc[: S.bar_index].copy()


def current_price() -> float:
    df = current_df()
    if df is None or df.empty:
        return 0.0
    return float(df["close"].iloc[-1])


def current_time() -> datetime:
    df = current_df()
    if df is None or df.empty:
        return datetime.now()
    return df["datetime"].iloc[-1]


def record_pnl():
    S.pnl_history.append({
        "time": current_time(),
        "nav":  S.portfolio.nav(current_price(), current_time()),
        "unrealised": S.portfolio.total_unrealised_pnl(current_price(), current_time()),
    })


def advance_one():
    if S.full_df is None:
        return
    total = len(S.full_df)
    if S.bar_index < total:
        S.bar_index += 1
        price = current_price()
        ct = current_time()
        # Check stop-loss / take-profit
        msgs = S.portfolio.check_stops(price, ct)
        S.alert_msgs.extend(msgs)
        record_pnl()


def load_day():
    with st.spinner(f"Loading {S.ticker} data for {S.trade_date}..."):
        try:
            raw = load_data(S.ticker, S.trade_date, S.interval)
            S.full_df   = enrich(raw)
            S.bar_index = 1
            S.portfolio = Portfolio(starting_balance=25_000.0)
            S.pnl_history   = []
            S.trade_markers = []
            S.alert_msgs    = []
            S.is_playing    = False
            S.loaded        = True
            record_pnl()
            st.success(f"✅ Loaded {len(S.full_df)} bars for {S.ticker} on {S.trade_date}")
        except Exception as e:
            st.error(f"Error loading data: {e}")


# ════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Settings & Order Entry
# ════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown('<div class="section-header">⚙️ Session Setup</div>', unsafe_allow_html=True)

    ticker   = st.selectbox("Ticker", get_available_tickers(), index=0)
    interval = st.selectbox("Interval", ["1m", "5m"], index=0)
    trade_date = st.date_input(
        "Trading Date",
        value=datetime(2024, 3, 15),
        min_value=datetime(2020, 1, 1),
        max_value=datetime(2025, 12, 31),
    )

    S.ticker     = ticker
    S.interval   = interval
    S.trade_date = str(trade_date)

    col_load, col_reset = st.columns(2)
    with col_load:
        if st.button("📥 Load Day", use_container_width=True):
            load_day()
    with col_reset:
        if st.button("🔄 Reset", use_container_width=True):
            if S.full_df is not None:
                S.bar_index     = 1
                S.portfolio     = Portfolio(starting_balance=25_000.0)
                S.pnl_history   = []
                S.trade_markers = []
                S.alert_msgs    = []
                S.is_playing    = False
                record_pnl()

    # ── Display settings ──────────────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Chart Layers</div>', unsafe_allow_html=True)
    show_ema   = st.toggle("EMA 9 / 21", value=True)
    show_bands = st.toggle("VWAP Bands ±1σ", value=True)

    # ── Play speed ────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">⏱ Replay Speed</div>', unsafe_allow_html=True)
    play_speed = st.slider("Bars/sec (Play mode)", 0.5, 10.0, 2.0, 0.5)
    S.play_speed = play_speed

    st.divider()

    # ── Order entry panel ─────────────────────────────────────────────────
    st.markdown('<div class="section-header">🎯 Order Entry</div>', unsafe_allow_html=True)

    if S.loaded and S.full_df is not None:
        spot = current_price()
        st.caption(f"Current price: **${spot:.2f}**")

        otype     = st.radio("Type", ["call", "put"], horizontal=True)
        strike = st.number_input("Strike", value=float(round(spot / 5) * 5), step=1.0, format="%.0f")
        expiry    = st.selectbox("Expiry (days)", [1, 3, 7, 14, 21, 30, 45], index=2)
        contracts = st.number_input("Contracts", min_value=1, max_value=50, value=1)
        sl_amt    = st.number_input("Stop Loss ($)", min_value=0.0, value=100.0, step=10.0,
                                     help="0 = disabled")
        tp_amt    = st.number_input("Take Profit ($)", min_value=0.0, value=200.0, step=10.0,
                                     help="0 = disabled")

        col_call, col_put = st.columns(2)
        with col_call:
            if st.button("🟢 BUY CALL", use_container_width=True):
                ok, msg = S.portfolio.open_position(
                    ticker=S.ticker, option_type="call",
                    strike=strike, expiry_days=expiry,
                    contracts=contracts, S=spot,
                    current_time=current_time(),
                    stop_loss=sl_amt, take_profit=tp_amt,
                )
                if ok:
                    S.trade_markers.append({"time": current_time(), "price": spot,
                                             "side": "buy", "label": f"BUY CALL {strike}C"})
                st.toast(msg, icon="✅" if ok else "❌")
        with col_put:
            if st.button("🔴 BUY PUT", use_container_width=True):
                ok, msg = S.portfolio.open_position(
                    ticker=S.ticker, option_type="put",
                    strike=strike, expiry_days=expiry,
                    contracts=contracts, S=spot,
                    current_time=current_time(),
                    stop_loss=sl_amt, take_profit=tp_amt,
                )
                if ok:
                    S.trade_markers.append({"time": current_time(), "price": spot,
                                             "side": "sell", "label": f"BUY PUT {strike}P"})
                st.toast(msg, icon="✅" if ok else "❌")

        # Close all button
        if S.portfolio.positions:
            if st.button("⬛ CLOSE ALL POSITIONS", use_container_width=True, type="primary"):
                S.portfolio.close_all(spot, current_time())
                S.trade_markers.append({"time": current_time(), "price": spot,
                                         "side": "sell", "label": "CLOSE ALL"})
                st.toast("All positions closed", icon="✅")
    else:
        st.info("Load a trading day to enable order entry.")


# ════════════════════════════════════════════════════════════════════════════
# MAIN LAYOUT
# ════════════════════════════════════════════════════════════════════════════

# ── App header ────────────────────────────────────────────────────────────
st.markdown("""
<div style="display:flex; align-items:center; gap:12px; margin-bottom:16px;">
  <span style="font-family:'Syne',sans-serif; font-size:26px; font-weight:800; color:#58a6ff; letter-spacing:-0.5px;">
    ▸ Options Replay Simulator
  </span>
  <span style="background:#21262d; border:1px solid #30363d; border-radius:4px; padding:2px 8px; font-size:11px; color:#8b949e;">
    PAPER TRADING
  </span>
</div>
""", unsafe_allow_html=True)

# ── Playback controls ─────────────────────────────────────────────────────
ctrl_cols = st.columns([1, 1, 1, 1, 3])
with ctrl_cols[0]:
    if st.button("▶ Play", use_container_width=True, disabled=not S.loaded):
        S.is_playing = True
with ctrl_cols[1]:
    if st.button("⏸ Pause", use_container_width=True, disabled=not S.loaded):
        S.is_playing = False
with ctrl_cols[2]:
    if st.button("⏭ +1 Bar", use_container_width=True, disabled=not S.loaded):
        advance_one()
        st.rerun()
with ctrl_cols[3]:
    if st.button("+10 Bars", use_container_width=True, disabled=not S.loaded):
        for _ in range(10):
            advance_one()
        st.rerun()

# ── Status bar ────────────────────────────────────────────────────────────
if S.loaded and S.full_df is not None:
    total_bars  = len(S.full_df)
    pct_through = S.bar_index / total_bars * 100
    ct          = current_time()
    status_cls  = "status-active" if S.is_playing else "status-paused"
    status_txt  = "PLAYING" if S.is_playing else "PAUSED"
    st.markdown(f"""
    <div class="status-bar">
      <span class="{status_cls}">● {status_txt}</span>
      &nbsp;|&nbsp; {S.ticker} &nbsp;|&nbsp; {S.trade_date}
      &nbsp;|&nbsp; Bar {S.bar_index}/{total_bars} ({pct_through:.1f}%)
      &nbsp;|&nbsp; {ct.strftime('%H:%M:%S') if isinstance(ct, datetime) else ct}
      &nbsp;|&nbsp; Price: <b style="color:#e6edf3">${current_price():.2f}</b>
    </div>
    """, unsafe_allow_html=True)

# ── Alert messages ────────────────────────────────────────────────────────
for msg in S.alert_msgs[-3:]:
    is_tp = "TAKE PROFIT" in msg
    cls   = "alert-green" if is_tp else "alert-red"
    st.markdown(f'<div class="{cls}">{msg}</div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# Dashboard metrics row
# ════════════════════════════════════════════════════════════════════════════

if S.loaded and S.full_df is not None:
    spot = current_price()
    ct   = current_time()
    nav  = S.portfolio.nav(spot, ct)
    unrl = S.portfolio.total_unrealised_pnl(spot, ct)
    rl   = S.portfolio.total_realised_pnl()
    total_pnl = unrl + rl
    pnl_vs_start = nav - S.portfolio.starting_balance
    win_rate = S.portfolio.win_rate()
    max_risk = S.portfolio.max_risk()
    n_open   = len(S.portfolio.positions)
    n_closed = len(S.portfolio.closed_positions)

    m1, m2, m3, m4, m5, m6 = st.columns(6)

    def metric_card(label, value, color="white"):
        return f"""<div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value metric-{color}">{value}</div>
        </div>"""

    bal_color = "green" if pnl_vs_start >= 0 else "red"
    unrl_color = "green" if unrl >= 0 else "red"
    rl_color   = "green" if rl >= 0 else "red"

    with m1:
        st.markdown(metric_card("Account NAV", f"${nav:,.2f}", "blue"), unsafe_allow_html=True)
    with m2:
        st.markdown(metric_card("vs Start", f"{'+' if pnl_vs_start>=0 else ''}${pnl_vs_start:,.2f}", bal_color), unsafe_allow_html=True)
    with m3:
        st.markdown(metric_card("Unrealised P&L", f"{'+' if unrl>=0 else ''}${unrl:,.2f}", unrl_color), unsafe_allow_html=True)
    with m4:
        st.markdown(metric_card("Realised P&L", f"{'+' if rl>=0 else ''}${rl:,.2f}", rl_color), unsafe_allow_html=True)
    with m5:
        wr_color = "green" if win_rate >= 0.5 else "red"
        st.markdown(metric_card(f"Win Rate ({n_closed} trades)", f"{win_rate:.0%}", wr_color), unsafe_allow_html=True)
    with m6:
        st.markdown(metric_card(f"Open Positions ({n_open})", f"${max_risk:,.2f} at risk", "gold"), unsafe_allow_html=True)

    # ── R:R display ──────────────────────────────────────────────────────
    if S.portfolio.positions:
        total_sl = sum(p.stop_loss for p in S.portfolio.positions if p.stop_loss > 0)
        total_tp = sum(p.take_profit for p in S.portfolio.positions if p.take_profit > 0)
        if total_sl > 0 and total_tp > 0:
            rr = total_tp / total_sl
            rr_color = "#3fb950" if rr >= 2.0 else ("#e3b341" if rr >= 1.0 else "#f85149")
            st.markdown(f"""
            <div style="background:#161b22;border:1px solid #30363d;border-radius:6px;
                        padding:8px 16px;margin-bottom:8px;font-size:12px;">
              📐 <b>Risk-to-Reward:</b>
              &nbsp;Risk ${total_sl:,.0f} → Reward ${total_tp:,.0f}
              &nbsp;|&nbsp; <span style="color:{rr_color};font-weight:700;">R:R = 1:{rr:.1f}</span>
              {"&nbsp;✅ Good" if rr >= 2.0 else ("&nbsp;⚠️ OK" if rr >= 1.0 else "&nbsp;❌ Poor")}
            </div>
            """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# Main chart
# ════════════════════════════════════════════════════════════════════════════

vis_df = current_df()

if vis_df is not None:
    chart_fig = build_main_chart(
        vis_df,
        ticker=S.ticker,
        show_ema=show_ema,
        show_vwap_bands=show_bands,
        entries=S.trade_markers,
    )
    st.plotly_chart(chart_fig, use_container_width=True, config={"displayModeBar": False})
else:
    st.markdown("""
    <div style="height:400px;display:flex;align-items:center;justify-content:center;
                background:#161b22;border:1px solid #30363d;border-radius:8px;
                color:#8b949e;font-size:14px;letter-spacing:1px;">
      ← Load a trading day from the sidebar to begin your session
    </div>
    """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# Lower panels: P&L | Positions | Greeks | Trade Log
# ════════════════════════════════════════════════════════════════════════════

if S.loaded and S.full_df is not None:
    left_col, right_col = st.columns([3, 2])

    with left_col:
        # ── P&L history chart ─────────────────────────────────────────────
        st.markdown('<div class="section-header">📈 NAV History</div>', unsafe_allow_html=True)
        pnl_fig = build_pnl_chart(S.pnl_history)
        st.plotly_chart(pnl_fig, use_container_width=True, config={"displayModeBar": False})

        # ── Trade log ─────────────────────────────────────────────────────
        if S.portfolio.trade_log:
            st.markdown('<div class="section-header">📋 Trade Log</div>', unsafe_allow_html=True)
            log_df = pd.DataFrame(S.portfolio.trade_log)
            log_df["time"] = log_df["time"].apply(
                lambda x: x.strftime("%H:%M:%S") if isinstance(x, datetime) else str(x)
            )
            st.dataframe(
                log_df,
                use_container_width=True,
                hide_index=True,
                height=180,
            )

    with right_col:
        # ── Open positions ────────────────────────────────────────────────
        st.markdown('<div class="section-header">📂 Open Positions</div>', unsafe_allow_html=True)

        if S.portfolio.positions:
            spot = current_price()
            ct   = current_time()

            for pos in S.portfolio.positions:
                pnl   = pos.unrealised_pnl(spot, ct)
                prem  = pos.current_premium(spot, ct)
                g     = pos.greeks(spot, ct)
                pnl_c = "green" if pnl >= 0 else "red"
                itm   = ((pos.option_type == "call" and spot > pos.strike) or
                         (pos.option_type == "put"  and spot < pos.strike))
                moneyness = "ITM ✅" if itm else "OTM"

                st.markdown(f"""
                <div class="pos-row">
                  <b>{pos.option_type.upper()} {pos.strike:.0f} | {pos.expiry_days}d exp</b>
                  &nbsp;{moneyness}<br>
                  Entry: ${pos.entry_price:.3f} → Now: ${prem:.3f} | {pos.contracts}x contracts<br>
                  <span style="color:{'#3fb950' if pnl>=0 else '#f85149'}; font-weight:700;">
                    P&L: {'+' if pnl>=0 else ''}${pnl:.2f}
                  </span>
                  &nbsp;|&nbsp; IV: {pos.iv_at_entry:.1%}<br>
                  Δ {g['delta']:.3f} &nbsp; Γ {g['gamma']:.5f} &nbsp;
                  Θ ${g['theta_dollars']:.2f}/day
                </div>
                """, unsafe_allow_html=True)

                if st.button(f"Close {pos.id}", key=f"close_{pos.id}", use_container_width=True):
                    ok, msg = S.portfolio.close_position(pos.id, spot, ct)
                    st.toast(msg, icon="✅" if ok else "❌")
                    st.rerun()

            # ── Greeks chart for first open position ──────────────────────
            if S.portfolio.positions:
                pos0 = S.portfolio.positions[0]
                g0   = pos0.greeks(spot, ct)
                st.markdown('<div class="section-header">🔢 Greeks (First Position)</div>', unsafe_allow_html=True)
                greeks_fig = build_greeks_chart(g0)
                st.plotly_chart(greeks_fig, use_container_width=True, config={"displayModeBar": False})

        else:
            st.markdown("""
            <div style="background:#161b22;border:1px dashed #30363d;border-radius:6px;
                        padding:24px;text-align:center;color:#8b949e;font-size:12px;">
              No open positions.<br>Use the order panel in the sidebar.
            </div>
            """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# Auto-play loop  (runs AFTER full render to avoid blank-frame flash)
# ════════════════════════════════════════════════════════════════════════════

if S.is_playing and S.loaded and S.full_df is not None:
    if S.bar_index < len(S.full_df):
        advance_one()
        sleep_time = max(0.05, 1.0 / S.play_speed)
        time.sleep(sleep_time)
        st.rerun()
    else:
        S.is_playing = False
        st.toast("▮▮ End of session reached", icon="🏁")
