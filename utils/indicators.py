"""
indicators.py — Technical indicators for the replay engine.
VWAP, Volume Delta, Order Flow heatmap data.
"""

import pandas as pd
import numpy as np


# ────────────────────────────────────────────────────────────────────────────
# VWAP — anchored to session open
# ────────────────────────────────────────────────────────────────────────────

def calculate_vwap(df: pd.DataFrame) -> pd.Series:
    """
    Session-anchored VWAP. Resets each time the function receives a slice
    starting from bar 0.

    Expects columns: high, low, close, volume
    Returns a Series of VWAP values aligned to df's index.
    """
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    cum_tp_vol = (typical_price * df["volume"]).cumsum()
    cum_vol    = df["volume"].cumsum()
    vwap = cum_tp_vol / cum_vol.replace(0, np.nan)
    return vwap.rename("vwap")


def calculate_vwap_bands(df: pd.DataFrame, n_std: float = 1.0) -> tuple[pd.Series, pd.Series]:
    """
    VWAP ± n_std standard deviation bands.
    Returns (upper_band, lower_band).
    """
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    vwap = calculate_vwap(df)

    cum_vol = df["volume"].cumsum().replace(0, np.nan)
    variance = ((typical_price - vwap) ** 2 * df["volume"]).cumsum() / cum_vol
    std = np.sqrt(variance)

    return (vwap + n_std * std).rename("vwap_upper"), \
           (vwap - n_std * std).rename("vwap_lower")


# ────────────────────────────────────────────────────────────────────────────
# Volume Delta (Order Flow proxy)
# ────────────────────────────────────────────────────────────────────────────

def calculate_volume_delta(df: pd.DataFrame) -> pd.Series:
    """
    Estimate Buy vs Sell volume using the close-relative-to-range heuristic.
    buy_vol  ≈ volume * ((close - low)  / (high - low))
    sell_vol ≈ volume * ((high - close) / (high - low))
    delta    = buy_vol - sell_vol
    """
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    buy_pct  = (df["close"] - df["low"])  / rng
    sell_pct = (df["high"]  - df["close"]) / rng

    buy_vol  = (df["volume"] * buy_pct.fillna(0.5)).round()
    sell_vol = (df["volume"] * sell_pct.fillna(0.5)).round()

    delta = buy_vol - sell_vol
    return delta.rename("volume_delta")


def calculate_cumulative_delta(df: pd.DataFrame) -> pd.Series:
    """Running cumulative sum of volume delta."""
    return calculate_volume_delta(df).cumsum().rename("cum_delta")


# ────────────────────────────────────────────────────────────────────────────
# Momentum / RSI
# ────────────────────────────────────────────────────────────────────────────

def calculate_rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.rename("rsi")


# ────────────────────────────────────────────────────────────────────────────
# EMA
# ────────────────────────────────────────────────────────────────────────────

def calculate_ema(df: pd.DataFrame, period: int = 9) -> pd.Series:
    return df["close"].ewm(span=period, adjust=False).mean().rename(f"ema_{period}")


# ────────────────────────────────────────────────────────────────────────────
# Volume spike detector
# ────────────────────────────────────────────────────────────────────────────

def detect_volume_spikes(df: pd.DataFrame, multiplier: float = 2.0) -> pd.Series:
    """
    Returns boolean Series where volume > multiplier × rolling 20-bar average.
    """
    avg_vol = df["volume"].rolling(20, min_periods=1).mean()
    return (df["volume"] > avg_vol * multiplier).rename("vol_spike")


# ────────────────────────────────────────────────────────────────────────────
# Build enriched DataFrame for replay
# ────────────────────────────────────────────────────────────────────────────

def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds all indicator columns to df.
    Call once on the *full* day before replay starts; each bar's indicators
    are pre-computed so replay can slice without re-running.
    """
    df = df.copy()
    df["vwap"]        = calculate_vwap(df)
    df["vwap_upper"], df["vwap_lower"] = calculate_vwap_bands(df)
    df["volume_delta"]  = calculate_volume_delta(df)
    df["cum_delta"]     = calculate_cumulative_delta(df)
    df["rsi"]           = calculate_rsi(df)
    df["ema_9"]         = calculate_ema(df, 9)
    df["ema_21"]        = calculate_ema(df, 21)
    df["vol_spike"]     = detect_volume_spikes(df)
    return df
