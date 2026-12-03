"""Pure helpers behind the Drift, Risk, Compare and Fees pages (no Streamlit, fully unit-tested).

All numbers are computed here in Python. Weights are fractions that sum to 1 unless noted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import MarketData, Portfolio
from src.optimizer import current_weights, rebalance
from src.schemas import RebalanceConstraints, RebalanceResult

REF_VALUE = 2_000_000.0  # reference book so any budget rounds cleanly (same idea as app.py)
PROFILES: dict[str, float] = {"calm": 5.0, "balanced": 1.0, "growth": 0.2}  # risk-aversion dial per profile


# ------------------------------------------------------------------------------ basics
def normalize(values: np.ndarray) -> np.ndarray | None:
    """Scale non-negative numbers so they sum to 1, or None when they are all zero."""
    v = np.clip(np.nan_to_num(np.asarray(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    s = float(v.sum())
    return None if s <= 0 else v / s


def align_targets(tickers: list[str], holdings: pd.DataFrame | None) -> np.ndarray | None:
    """Target weights from the Portfolio page's 'Target %' column, or None if unavailable/mismatched."""
    if holdings is None or "Ticker" not in holdings or "Target %" not in holdings:
        return None
    if set(holdings["Ticker"]) != set(tickers) or len(holdings) != len(tickers):
        return None
    pct = holdings.set_index("Ticker")["Target %"].reindex(tickers)
    return normalize(pct.to_numpy(dtype=float))


# ------------------------------------------------------------------------------- drift
def drifted_weights(w_target: np.ndarray, log_returns: pd.DataFrame, days: int) -> np.ndarray:
    """How a buy-and-hold mix drifts: start at w_target, let the last ``days`` of real log returns play out."""
    days = int(max(1, min(days, len(log_returns))))
    growth = np.exp(log_returns.tail(days).sum().to_numpy(dtype=float))
    g = np.asarray(w_target, dtype=float) * growth
    return g / g.sum()


def drift_table(tickers: list[str], names: list[str], w_cur: np.ndarray, w_tgt: np.ndarray,
                threshold_pp: float, total_usd: float) -> pd.DataFrame:
    """One row per holding. ``trade_usd`` > 0 means buy, < 0 means sell, to get back to target."""
    drift_pp = np.round((w_cur - w_tgt) * 100.0, 9)  # rounding stops float noise from tipping a drift of exactly the limit
    status = np.where(drift_pp > threshold_pp, "over", np.where(drift_pp < -threshold_pp, "under", "ok"))
    df = pd.DataFrame({"ticker": tickers, "name": names, "target": w_tgt, "current": w_cur, "drift_pp": drift_pp,
                       "status": status, "trade_usd": (w_tgt - w_cur) * total_usd})
    return df.reindex(df["drift_pp"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def group_drift(labels: list[str], w_cur: np.ndarray, w_tgt: np.ndarray) -> pd.DataFrame:
    g = pd.DataFrame({"label": labels, "current": w_cur, "target": w_tgt}).groupby("label", sort=True).sum()
    g["drift_pp"] = (g["current"] - g["target"]) * 100.0
    return g.reset_index()


def restore_turnover(w_cur: np.ndarray, w_tgt: np.ndarray) -> float:
    """One-way turnover (share of the portfolio that must be sold) to return to target."""
    return float(0.5 * np.abs(w_cur - w_tgt).sum())


# --------------------------------------------------------------------------------- risk
# Illustrative what-if rules of thumb, NOT forecasts. A sector rule beats an asset-class rule.
_TECH_LIKE = {"Technology": 1, "US Tech & Growth": 1}
SCENARIOS: dict[str, dict[str, dict[str, float]]] = {
    "equity_crash": {"sector": {**{s: -0.32 for s in _TECH_LIKE}, "Emerging Markets": -0.30},
                     "class": {"Equity": -0.25, "Fixed Income": 0.03, "Alternatives": 0.05}},
    "tech_selloff": {"sector": {**{s: -0.30 for s in _TECH_LIKE}, "Communication Services": -0.18, "Consumer Discretionary": -0.18},
                     "class": {"Equity": -0.08, "Fixed Income": 0.01, "Alternatives": 0.02}},
    "rates_up": {"sector": {**{s: -0.09 for s in _TECH_LIKE}},
                 "class": {"Equity": -0.05, "Fixed Income": -0.06, "Alternatives": -0.03}},
    "inflation": {"sector": {"Energy": 0.20, "Gold & Commodities": 0.10},
                  "class": {"Equity": -0.10, "Fixed Income": -0.05, "Alternatives": 0.05}},
}


def scenario_shocks(key: str, asset_classes: list[str], sectors: list[str],
                    custom: dict[str, float] | None = None) -> np.ndarray:
    """Per-holding return shock for a scenario. ``custom`` maps sector -> shock (fraction) and is used for key 'custom'."""
    if key == "custom":
        c = custom or {}
        return np.array([float(c.get(s, 0.0)) for s in sectors])
    rules = SCENARIOS[key]
    return np.array([rules["sector"].get(s, rules["class"].get(a, 0.0)) for a, s in zip(asset_classes, sectors)])


def portfolio_impact(w: np.ndarray, shocks: np.ndarray) -> tuple[float, np.ndarray]:
    """(total portfolio change, per-holding contribution), both as fractions of portfolio value."""
    contrib = np.asarray(w, dtype=float) * np.asarray(shocks, dtype=float)
    return float(contrib.sum()), contrib


def worst_windows(log_returns: pd.DataFrame, w: np.ndarray, windows: tuple[int, ...] = (1, 5, 21)) -> dict[int, tuple[float, pd.Timestamp]]:
    """Worst rolling-window loss of a constant-mix portfolio over the real return history: {days: (return, end date)}."""
    simple = np.expm1(log_returns.to_numpy(dtype=float)) @ np.asarray(w, dtype=float)
    cum = np.concatenate([[1.0], np.cumprod(1.0 + simple)])
    out: dict[int, tuple[float, pd.Timestamp]] = {}
    for k in windows:
        if len(simple) < k:
            continue
        rolling = cum[k:] / cum[:-k] - 1.0
        i = int(np.argmin(rolling))
        out[k] = (float(rolling[i]), log_returns.index[i + k - 1])
    return out


# ------------------------------------------------------------------------------ compare
def reference_portfolio(positions: pd.DataFrame, md: MarketData, w: np.ndarray, benchmark: str) -> Portfolio:
    """Whole-share book worth about REF_VALUE with the user's weights (to ~0.01%)."""
    prices = md.prices.loc[positions.index].to_numpy(float)
    pos = positions.copy()
    pos["shares"] = np.round(np.asarray(w, dtype=float) * REF_VALUE / prices)
    if pos["shares"].sum() <= 0:
        raise ValueError("Holdings are too small to build a plan.")
    return Portfolio(pos, benchmark)


def compare_profiles(portfolio: Portfolio, md: MarketData, w: np.ndarray, sector: str | None, sector_cap: float,
                     max_turnover: float, max_position: float, tc_bps: float) -> tuple[np.ndarray, dict[str, RebalanceResult]]:
    """Solve the same rules with three risk dials. Returns (current weights, {profile: result})."""
    ref = reference_portfolio(portfolio.positions.loc[md.tickers], md, w, portfolio.benchmark)
    w0, _ = current_weights(ref, md)
    out: dict[str, RebalanceResult] = {}
    for key, lam in PROFILES.items():
        c = RebalanceConstraints(max_single_position_weight=max_position, sector_caps={sector: sector_cap} if sector else {},
                                 max_turnover=max_turnover, risk_aversion=lam, transaction_cost_bps=tc_bps)
        out[key] = rebalance(ref, md, c)
    return w0, out


# ---------------------------------------------------------------------------------- fees
def sale_costs(sell_usd: np.ndarray, gain_pct: np.ndarray, tax_rate_pct: float, fee_bps: float,
               reinvest: bool = True) -> dict:
    """Rough cost of acting. Gain % is the gain over cost basis (50 = worth 1.5x what you paid).

    Share of sale proceeds that is gain = g / (1 + g). Tax = max(net gain, 0) x rate (losses offset gains).
    Fees are charged on every sell and, if ``reinvest``, on the matching buys (cost = bps/10,000 x gross traded).
    """
    sell = np.clip(np.nan_to_num(np.asarray(sell_usd, dtype=float)), 0.0, None)
    g = np.clip(np.nan_to_num(np.asarray(gain_pct, dtype=float)) / 100.0, -0.99, None)
    gain = sell * g / (1.0 + g)
    rate = max(float(tax_rate_pct), 0.0) / 100.0
    legs = 2.0 if reinvest else 1.0
    fee_each = fee_bps / 10_000.0 * sell * legs
    tax_alone = np.clip(gain, 0.0, None) * rate
    total_sold = float(sell.sum())
    fees = float(fee_each.sum())
    tax = max(float(gain.sum()), 0.0) * rate
    per_100 = np.divide((fee_each + tax_alone) * 100.0, sell, out=np.zeros_like(sell), where=sell > 0)
    return {"total_sold": total_sold, "gross_traded": total_sold * legs, "fees": fees, "net_gain": float(gain.sum()),
            "tax": tax, "total_cost": fees + tax, "cost_per_100": per_100, "gain_usd": gain}
