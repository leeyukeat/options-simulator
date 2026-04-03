"""
charts.py — Plotly chart builders for the replay UI.
"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np


# ── Theme constants ──────────────────────────────────────────────────────────
DARK_BG    = "#0d1117"
PANEL_BG   = "#161b22"
GRID_COLOR = "#21262d"
TEXT_COLOR = "#e6edf3"
GREEN      = "#3fb950"
RED        = "#f85149"
GOLD       = "#e3b341"
BLUE       = "#58a6ff"
PURPLE     = "#bc8cff"
ORANGE     = "#ffa657"


def _base_layout(title: str = "") -> dict:
    return dict(
        title=dict(text=title, font=dict(color=TEXT_COLOR, size=14)),
        paper_bgcolor=DARK_BG,
        plot_bgcolor=PANEL_BG,
        font=dict(color=TEXT_COLOR, family="JetBrains Mono, monospace"),
        margin=dict(l=60, r=20, t=40, b=40),
        xaxis=dict(gridcolor=GRID_COLOR, showgrid=True, zeroline=False),
        yaxis=dict(gridcolor=GRID_COLOR, showgrid=True, zeroline=False),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        hovermode="x unified",
    )


# ────────────────────────────────────────────────────────────────────────────
# Main candlestick + VWAP chart
# ────────────────────────────────────────────────────────────────────────────

def build_main_chart(
    df: pd.DataFrame,
    ticker: str,
    show_ema: bool = True,
    show_vwap_bands: bool = True,
    entries: list[dict] | None = None,
) -> go.Figure:
    """
    Multi-panel chart:
      Row 1 (60%): Candlestick + VWAP + EMA
      Row 2 (20%): Volume Delta bar chart
      Row 3 (20%): RSI
    """
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        row_heights=[0.60, 0.20, 0.20],
        vertical_spacing=0.03,
        subplot_titles=("", "Volume Delta", "RSI"),
    )

    # ── Candlesticks ──────────────────────────────────────────────────────
    fig.add_trace(go.Candlestick(
        x=df["datetime"],
        open=df["open"], high=df["high"],
        low=df["low"],   close=df["close"],
        increasing=dict(line=dict(color=GREEN, width=1), fillcolor=GREEN),
        decreasing=dict(line=dict(color=RED,   width=1), fillcolor=RED),
        name=ticker,
        showlegend=True,
    ), row=1, col=1)

    # ── VWAP ─────────────────────────────────────────────────────────────
    if "vwap" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["datetime"], y=df["vwap"],
            line=dict(color=GOLD, width=1.8, dash="solid"),
            name="VWAP", hovertemplate="%{y:.2f}",
        ), row=1, col=1)

    if show_vwap_bands and "vwap_upper" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["datetime"], y=df["vwap_upper"],
            line=dict(color=GOLD, width=0.7, dash="dot"),
            name="VWAP +1σ", opacity=0.6,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df["datetime"], y=df["vwap_lower"],
            line=dict(color=GOLD, width=0.7, dash="dot"),
            fill="tonexty", fillcolor="rgba(227,179,65,0.06)",
            name="VWAP −1σ", opacity=0.6,
        ), row=1, col=1)

    # ── EMA ──────────────────────────────────────────────────────────────
    if show_ema and "ema_9" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["datetime"], y=df["ema_9"],
            line=dict(color=BLUE, width=1.2),
            name="EMA 9",
        ), row=1, col=1)
    if show_ema and "ema_21" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["datetime"], y=df["ema_21"],
            line=dict(color=PURPLE, width=1.2),
            name="EMA 21",
        ), row=1, col=1)

    # ── Entry/Exit markers ────────────────────────────────────────────────
    if entries:
        for e in entries:
            color  = GREEN if e.get("side") == "buy"  else RED
            symbol = "triangle-up" if e.get("side") == "buy" else "triangle-down"
            fig.add_trace(go.Scatter(
                x=[e["time"]], y=[e["price"]],
                mode="markers",
                marker=dict(symbol=symbol, size=12, color=color),
                name=e.get("label", "Trade"),
                hovertext=e.get("label", ""),
                showlegend=False,
            ), row=1, col=1)

    # ── Volume Delta bars ─────────────────────────────────────────────────
    if "volume_delta" in df.columns:
        delta = df["volume_delta"]
        colors = [GREEN if v >= 0 else RED for v in delta]
        fig.add_trace(go.Bar(
            x=df["datetime"], y=delta,
            marker_color=colors,
            name="Vol Δ",
            hovertemplate="%{y:,.0f}",
        ), row=2, col=1)

        # Cumulative delta line
        if "cum_delta" in df.columns:
            fig.add_trace(go.Scatter(
                x=df["datetime"], y=df["cum_delta"],
                line=dict(color=ORANGE, width=1.2),
                name="Cum Δ",
                yaxis="y3",  # plotted on secondary y
            ), row=2, col=1)

    # ── RSI ───────────────────────────────────────────────────────────────
    if "rsi" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["datetime"], y=df["rsi"],
            line=dict(color=PURPLE, width=1.5),
            name="RSI(14)",
        ), row=3, col=1)
        fig.add_hline(y=70, line=dict(color=RED, width=0.8, dash="dash"), row=3, col=1)
        fig.add_hline(y=30, line=dict(color=GREEN, width=0.8, dash="dash"), row=3, col=1)

    # ── Layout ────────────────────────────────────────────────────────────
    layout = _base_layout(f"{ticker} — Market Replay")
    layout.update(
        height=640,
        xaxis_rangeslider_visible=False,
        xaxis3=dict(gridcolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, title="Price ($)"),
        yaxis2=dict(gridcolor=GRID_COLOR, title="Vol Δ"),
        yaxis3=dict(gridcolor=GRID_COLOR, title="RSI", range=[0, 100]),
    )
    fig.update_layout(**layout)
    return fig


# ────────────────────────────────────────────────────────────────────────────
# P&L curve
# ────────────────────────────────────────────────────────────────────────────

def build_pnl_chart(pnl_history: list[dict]) -> go.Figure:
    """Plot NAV and realised P&L over replay time."""
    if not pnl_history:
        fig = go.Figure()
        fig.update_layout(**_base_layout("P&L History"))
        return fig

    df = pd.DataFrame(pnl_history)
    fig = go.Figure()

    # NAV line
    fig.add_trace(go.Scatter(
        x=df["time"], y=df["nav"],
        line=dict(color=BLUE, width=2),
        fill="tozeroy", fillcolor="rgba(88,166,255,0.08)",
        name="NAV",
    ))

    # Zero line reference
    start_nav = pnl_history[0]["nav"] if pnl_history else 25000
    fig.add_hline(y=start_nav, line=dict(color=GRID_COLOR, width=1, dash="dash"))

    layout = _base_layout("Account NAV")
    layout.update(height=220, yaxis=dict(title="$", gridcolor=GRID_COLOR))
    fig.update_layout(**layout)
    return fig


# ────────────────────────────────────────────────────────────────────────────
# Greeks radar / bar
# ────────────────────────────────────────────────────────────────────────────

def build_greeks_chart(greeks: dict) -> go.Figure:
    """Small bar chart of position Greeks."""
    labels = ["Δ Delta", "Γ Gamma×100", "Θ Theta/day", "V Vega"]
    values = [
        greeks.get("delta", 0),
        greeks.get("gamma", 0) * 100,
        greeks.get("theta", 0),
        greeks.get("vega", 0),
    ]
    colors = [GREEN if v >= 0 else RED for v in values]

    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=colors,
        text=[f"{v:.4f}" for v in values],
        textposition="outside",
    ))
    layout = _base_layout("Position Greeks")
    layout.update(height=220, showlegend=False,
                  yaxis=dict(gridcolor=GRID_COLOR, zeroline=True,
                             zerolinecolor=TEXT_COLOR, zerolinewidth=1))
    fig.update_layout(**layout)
    return fig
