"""
options_engine.py — Synthetic Options Pricing & Greeks
Uses the Black-Scholes model with configurable implied volatility.
"""

import numpy as np
from scipy.stats import norm
from dataclasses import dataclass, field
from datetime import datetime
import uuid


# ────────────────────────────────────────────────────────────────────────────
# Black-Scholes core
# ────────────────────────────────────────────────────────────────────────────

def _d1_d2(S: float, K: float, T: float, r: float, sigma: float):
    """Compute d1 and d2 for Black-Scholes."""
    if T <= 0 or sigma <= 0 or S <= 0:
        return np.nan, np.nan
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def bs_price(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
    """
    Black-Scholes option price.

    S     — current underlying price
    K     — strike price
    T     — time to expiration in years
    r     — risk-free rate (annualised)
    sigma — implied volatility (annualised)
    option_type — 'call' or 'put'
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    if np.isnan(d1):
        return max(0.0, (S - K) if option_type == "call" else (K - S))

    if option_type == "call":
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return max(0.0, round(price, 4))


def bs_greeks(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> dict:
    """
    Return a dict of Black-Scholes Greeks:
        delta, gamma, theta (per day), vega (per 1% IV), rho
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    if np.isnan(d1) or T <= 0:
        return {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "rho": 0.0}

    pdf_d1 = norm.pdf(d1)
    sqrt_T  = np.sqrt(T)

    gamma = pdf_d1 / (S * sigma * sqrt_T)
    vega  = S * pdf_d1 * sqrt_T / 100          # per 1% change in IV

    if option_type == "call":
        delta = norm.cdf(d1)
        theta = (-(S * pdf_d1 * sigma) / (2 * sqrt_T)
                 - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
        rho   = K * T * np.exp(-r * T) * norm.cdf(d2) / 100
    else:
        delta = norm.cdf(d1) - 1
        theta = (-(S * pdf_d1 * sigma) / (2 * sqrt_T)
                 + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
        rho   = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100

    return {
        "delta": round(delta, 4),
        "gamma": round(gamma, 6),
        "theta": round(theta, 4),   # $ per day
        "vega":  round(vega,  4),
        "rho":   round(rho,   4),
    }


# ────────────────────────────────────────────────────────────────────────────
# Implied Volatility helpers
# ────────────────────────────────────────────────────────────────────────────

def estimate_iv(ticker: str, option_type: str, moneyness: float) -> float:
    """
    Estimate a realistic implied volatility based on ticker and moneyness.
    moneyness = S / K  (>1 = ITM call, <1 = OTM call)
    """
    # Base IV by ticker
    base_iv = {"QQQ": 0.20, "SPY": 0.16, "IWM": 0.22}.get(ticker, 0.25)

    # Volatility smile: OTM options have higher IV
    smile_adj = 0.04 * (1 - moneyness) ** 2 if option_type == "call" else \
                0.04 * (moneyness - 1) ** 2
    return max(0.05, base_iv + smile_adj + np.random.uniform(-0.01, 0.01))


# ────────────────────────────────────────────────────────────────────────────
# Position model
# ────────────────────────────────────────────────────────────────────────────

@dataclass
class OptionsPosition:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    ticker: str = "SPY"
    option_type: str = "call"        # 'call' | 'put'
    strike: float = 0.0
    expiry_days: int = 7             # calendar days to expiration at entry
    contracts: int = 1               # 1 contract = 100 shares
    entry_price: float = 0.0        # premium paid per share
    entry_underlying: float = 0.0
    entry_time: datetime = field(default_factory=datetime.now)
    iv_at_entry: float = 0.20
    risk_free_rate: float = 0.05
    stop_loss: float = 0.0          # 0 = disabled
    take_profit: float = 0.0        # 0 = disabled
    is_open: bool = True
    exit_price: float = 0.0
    exit_time: datetime = None

    # ── derived ──────────────────────────────────────────────────────────────

    @property
    def multiplier(self) -> int:
        return self.contracts * 100

    def time_to_expiry(self, current_time: datetime) -> float:
        """Returns T in years; decrements as replay advances."""
        elapsed_days = (current_time - self.entry_time).total_seconds() / 86_400
        remaining = max(0.0, self.expiry_days - elapsed_days)
        return remaining / 365.0

    def current_premium(self, S: float, current_time: datetime) -> float:
        T = self.time_to_expiry(current_time)
        return bs_price(S, self.strike, T, self.risk_free_rate, self.iv_at_entry, self.option_type)

    def unrealised_pnl(self, S: float, current_time: datetime) -> float:
        premium_now = self.current_premium(S, current_time)
        return (premium_now - self.entry_price) * self.multiplier

    def greeks(self, S: float, current_time: datetime) -> dict:
        T = self.time_to_expiry(current_time)
        g = bs_greeks(S, self.strike, T, self.risk_free_rate, self.iv_at_entry, self.option_type)
        # Scale to position size
        g["delta_dollars"] = round(g["delta"] * S * self.multiplier, 2)
        g["theta_dollars"] = round(g["theta"] * self.multiplier, 2)
        return g

    def close(self, S: float, current_time: datetime):
        self.exit_price = self.current_premium(S, current_time)
        self.exit_time  = current_time
        self.is_open    = False

    def realised_pnl(self) -> float:
        return (self.exit_price - self.entry_price) * self.multiplier


# ────────────────────────────────────────────────────────────────────────────
# Portfolio
# ────────────────────────────────────────────────────────────────────────────

@dataclass
class Portfolio:
    starting_balance: float = 25_000.0
    cash: float = field(init=False)
    positions: list = field(default_factory=list)
    closed_positions: list = field(default_factory=list)
    trade_log: list = field(default_factory=list)

    def __post_init__(self):
        self.cash = self.starting_balance

    # ── open ─────────────────────────────────────────────────────────────────

    def open_position(
        self,
        ticker: str,
        option_type: str,
        strike: float,
        expiry_days: int,
        contracts: int,
        S: float,
        current_time: datetime,
        stop_loss: float = 0.0,
        take_profit: float = 0.0,
    ) -> tuple[bool, str]:
        """Create and fund a new position. Returns (success, message)."""
        moneyness = S / strike if strike > 0 else 1.0
        iv = estimate_iv(ticker, option_type, moneyness)
        T  = expiry_days / 365.0
        premium = bs_price(S, strike, T, 0.05, iv, option_type)

        cost = premium * contracts * 100
        if cost > self.cash:
            return False, f"Insufficient funds. Need ${cost:,.2f}, have ${self.cash:,.2f}"

        pos = OptionsPosition(
            ticker=ticker,
            option_type=option_type,
            strike=strike,
            expiry_days=expiry_days,
            contracts=contracts,
            entry_price=premium,
            entry_underlying=S,
            entry_time=current_time,
            iv_at_entry=iv,
            stop_loss=stop_loss,
            take_profit=take_profit,
        )
        self.cash -= cost
        self.positions.append(pos)
        self.trade_log.append({
            "time": current_time, "action": "OPEN",
            "type": option_type.upper(), "strike": strike,
            "premium": premium, "cost": cost, "iv": iv,
        })
        return True, f"Opened {contracts}x {ticker} {strike} {option_type.upper()} @ ${premium:.2f} (IV {iv:.1%})"

    # ── close ────────────────────────────────────────────────────────────────

    def close_position(self, pos_id: str, S: float, current_time: datetime) -> tuple[bool, str]:
        pos = next((p for p in self.positions if p.id == pos_id), None)
        if pos is None:
            return False, "Position not found"
        pos.close(S, current_time)
        pnl = pos.realised_pnl()
        self.cash += pos.exit_price * pos.multiplier
        self.positions.remove(pos)
        self.closed_positions.append(pos)
        self.trade_log.append({
            "time": current_time, "action": "CLOSE",
            "type": pos.option_type.upper(), "strike": pos.strike,
            "premium": pos.exit_price, "pnl": pnl,
        })
        return True, f"Closed position. P&L: ${pnl:+,.2f}"

    def close_all(self, S: float, current_time: datetime):
        for pos in list(self.positions):
            self.close_position(pos.id, S, current_time)

    # ── check SL/TP ──────────────────────────────────────────────────────────

    def check_stops(self, S: float, current_time: datetime) -> list[str]:
        msgs = []
        for pos in list(self.positions):
            pnl = pos.unrealised_pnl(S, current_time)
            if pos.stop_loss > 0 and pnl <= -pos.stop_loss:
                ok, msg = self.close_position(pos.id, S, current_time)
                msgs.append(f"🛑 STOP LOSS HIT — {msg}")
            elif pos.take_profit > 0 and pnl >= pos.take_profit:
                ok, msg = self.close_position(pos.id, S, current_time)
                msgs.append(f"🎯 TAKE PROFIT HIT — {msg}")
        return msgs

    # ── aggregates ───────────────────────────────────────────────────────────

    def total_unrealised_pnl(self, S: float, current_time: datetime) -> float:
        return sum(p.unrealised_pnl(S, current_time) for p in self.positions)

    def total_realised_pnl(self) -> float:
        return sum(p.realised_pnl() for p in self.closed_positions)

    def nav(self, S: float, current_time: datetime) -> float:
        """Net Asset Value = cash + market value of open positions."""
        open_value = sum(
            p.current_premium(S, current_time) * p.multiplier
            for p in self.positions
        )
        return self.cash + open_value

    def win_rate(self) -> float:
        if not self.closed_positions:
            return 0.0
        wins = sum(1 for p in self.closed_positions if p.realised_pnl() > 0)
        return wins / len(self.closed_positions)

    def max_risk(self) -> float:
        """Maximum possible loss on open positions (premium at risk)."""
        return sum(p.entry_price * p.multiplier for p in self.positions)
