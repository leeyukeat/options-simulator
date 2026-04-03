"""
data_loader.py — Historical data fetching and management
Supports CSV files or live yfinance downloads (1-minute chunks).
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import os

# ── yfinance is optional; gracefully degrade to synthetic data ──────────────
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False


# ────────────────────────────────────────────────────────────────────────────
# Public API
# ────────────────────────────────────────────────────────────────────────────

def load_data(ticker: str, date: str, interval: str = "1m") -> pd.DataFrame:
    """
    Load intraday OHLCV data for *one trading day*.

    Priority:
      1. Cached CSV  →  data/<ticker>_<date>_<interval>.csv
      2. yfinance download
      3. Synthetic realistic data (fallback)

    Returns a DataFrame with columns:
        datetime, open, high, low, close, volume
    Index is integer (reset).
    """
    cache_path = _cache_path(ticker, date, interval)

    if cache_path.exists():
        df = pd.read_csv(cache_path, parse_dates=["datetime"])
        return _clean(df)

    if YFINANCE_AVAILABLE:
        df = _fetch_yfinance(ticker, date, interval)
        if df is not None and len(df) > 10:
            df.to_csv(cache_path, index=False)
            return df

    # Fallback — generate synthetic realistic-looking data
    df = _synthetic_day(ticker, date, interval)
    df.to_csv(cache_path, index=False)
    return df


def list_cached_dates(ticker: str, interval: str = "1m") -> list[str]:
    """Return sorted list of dates that have cached data."""
    data_dir = Path("data")
    if not data_dir.exists():
        return []
    pattern = f"{ticker}_*_{interval}.csv"
    files = sorted(data_dir.glob(pattern))
    dates = [f.stem.split("_")[1] for f in files]
    return dates


def get_available_tickers() -> list[str]:
    return ["QQQ", "SPY", "IWM", "NVDA", "AAPL", "TSLA"]


# ────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ────────────────────────────────────────────────────────────────────────────

def _cache_path(ticker: str, date: str, interval: str) -> Path:
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    return data_dir / f"{ticker}_{date}_{interval}.csv"


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names and drop bad rows."""
    df.columns = [c.lower().strip() for c in df.columns]
    rename = {"date": "datetime", "timestamp": "datetime", "time": "datetime"}
    df = df.rename(columns=rename)
    required = {"datetime", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")
    df = df.dropna(subset=["open", "close"])
    df = df.sort_values("datetime").reset_index(drop=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _fetch_yfinance(ticker: str, date: str, interval: str) -> pd.DataFrame | None:
    """Download one day of intraday data from Yahoo Finance."""
    try:
        start = datetime.strptime(date, "%Y-%m-%d")
        end = start + timedelta(days=1)
        raw = yf.download(
            ticker,
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            interval=interval,
            progress=False,
            auto_adjust=True,
        )
        if raw.empty:
            return None
        raw = raw.reset_index()
        # yfinance returns 'Datetime' for intraday
        dt_col = "Datetime" if "Datetime" in raw.columns else "Date"
        raw = raw.rename(columns={
            dt_col: "datetime",
            "Open": "open", "High": "high",
            "Low": "low", "Close": "close", "Volume": "volume",
        })
        # Filter to regular session 09:30–16:00 ET
        raw["datetime"] = pd.to_datetime(raw["datetime"])
        raw = raw[(raw["datetime"].dt.hour >= 9) &
                  ~((raw["datetime"].dt.hour == 9) & (raw["datetime"].dt.minute < 30)) &
                  (raw["datetime"].dt.hour < 16)]
        return _clean(raw[["datetime", "open", "high", "low", "close", "volume"]])
    except Exception as e:
        print(f"yfinance error: {e}")
        return None


def _synthetic_day(ticker: str, date: str, interval: str) -> pd.DataFrame:
    """
    Generate a realistic synthetic trading day using geometric Brownian motion
    with intraday seasonality (U-shaped volatility).
    """
    np.random.seed(hash(ticker + date) % (2**31))

    # Base prices by ticker
    base_prices = {
        "QQQ": 480.0, "SPY": 560.0, "IWM": 210.0,
        "NVDA": 130.0, "AAPL": 215.0, "TSLA": 250.0,
    }
    S0 = base_prices.get(ticker, 400.0) * (1 + np.random.uniform(-0.05, 0.05))
    daily_drift = np.random.uniform(-0.015, 0.018)

    minutes_per_bar = int(interval.replace("m", ""))
    session_minutes = 390  # 09:30–16:00
    n_bars = session_minutes // minutes_per_bar

    start_dt = datetime.strptime(f"{date} 09:30:00", "%Y-%m-%d %H:%M:%S")
    timestamps = [start_dt + timedelta(minutes=i * minutes_per_bar) for i in range(n_bars)]

    # Intraday volatility smile — high at open/close, low midday
    bar_idx = np.arange(n_bars)
    vol_pattern = 0.0004 + 0.0003 * np.exp(-((bar_idx - 5) ** 2) / 30) \
                          + 0.0002 * np.exp(-((bar_idx - n_bars + 5) ** 2) / 30)

    prices = [S0]
    for i in range(1, n_bars):
        mu = daily_drift / n_bars
        sigma = vol_pattern[i]
        ret = mu + sigma * np.random.randn()
        prices.append(prices[-1] * np.exp(ret))

    prices = np.array(prices)

    # Build OHLCV
    rows = []
    base_vol = int(S0 * 10000)
    for i, (ts, close) in enumerate(zip(timestamps, prices)):
        intra_range = close * np.random.uniform(0.0008, 0.003)
        high = close + intra_range * np.random.uniform(0.3, 1.0)
        low  = close - intra_range * np.random.uniform(0.3, 1.0)
        open_ = prices[i - 1] if i > 0 else close * (1 + np.random.uniform(-0.001, 0.001))
        vol_mult = vol_pattern[i] / vol_pattern.mean()
        volume = int(base_vol * vol_mult * np.random.uniform(0.6, 1.8))
        rows.append({
            "datetime": ts,
            "open": round(open_, 2),
            "high": round(max(open_, high, close), 2),
            "low":  round(min(open_, low,  close), 2),
            "close": round(close, 2),
            "volume": volume,
        })

    return pd.DataFrame(rows)
