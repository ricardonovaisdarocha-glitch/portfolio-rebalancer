"""Convex rebalancing engine (cvxpy) and deterministic risk analytics.

Optimisation problem
--------------------
    max_w   mu'w  -  lambda * w' Sigma w  -  c * ||w - w0||_1
    s.t.    sum(w) = 1,  w >= 0,  w_i <= w_max,  w_i = 0 (excluded),
            sum_{i in S} w_i <= cap_S,   lb_A <= sum_{i in A} w_i <= ub_A,
            0.5 * ||w - w0||_1 <= max_turnover

Transaction-cost convention (one definition used everywhere)
-------------------------------------------------------------
``transaction_cost_bps`` is charged on the notional of every buy AND every sell.
    gross traded notional  G = sum_i |shares_i x price_i|         (USD, two-sided)
    one-way turnover       T = 0.5 x G / V                        (V = portfolio value)
    estimated cost (USD)   = bps / 10,000 x G = 2 x T x V x bps / 10,000
The objective's term c*||w - w0||_1 equals cost / V (cost as a fraction of portfolio
value, c = bps / 10,000), so it is exactly the same quantity as ``estimated_tc_usd``
before whole-share rounding. It is subtracted from an ANNUAL expected return, i.e. the
one-off cost is treated as a one-year drag (conservative for longer horizons).

The quadratic term is written as ||F'w||^2 with Sigma = F F' (eigen-decomposition,
negative eigenvalues clipped), which is numerically robust and keeps the problem a
convex QP/SOCP. All numbers in the output come from this module; no LLM is involved.
"""
from __future__ import annotations

import numpy as np
import cvxpy as cp
import pandas as pd

from .data import TRADING_DAYS, MarketData, Portfolio
from .schemas import PortfolioMetrics, RebalanceConstraints, RebalanceResult, TradeOrder

RISK_FREE_RATE = 0.0   # Sharpe = (return - rf) / vol. Kept at 0 and documented.
MIN_TRADE_USD = 100.0  # trades below this notional are dropped (unless liquidating)
CONFIDENCE = 0.95
VAR_HORIZON_DAYS = 1   # VaR/CVaR are 1-day historical figures, never annualised
ZERO_TOL = 1e-9
BREACH_TOL = 1e-9


# ----------------------------------------------------------------------------- analytics
def tc_rate(bps: float) -> float:
    """bps -> fractional rate applied to each side's notional (10 bps -> 0.001)."""
    return bps / 10_000.0


def transaction_cost_usd(gross_traded_usd: float, bps: float) -> float:
    """Cost in USD of trading ``gross_traded_usd`` (buys + sells), per the module convention."""
    return tc_rate(bps) * gross_traded_usd


def current_weights(portfolio: Portfolio, md: MarketData) -> tuple[np.ndarray, float]:
    """Pre-trade weights w0 and total portfolio value (USD) at latest prices."""
    shares = portfolio.positions.loc[md.tickers, "shares"].to_numpy(dtype=float)
    values = shares * md.prices.loc[md.tickers].to_numpy(dtype=float)
    total = float(values.sum())
    return values / total, total


def _group_sum(w: np.ndarray, labels: pd.Series) -> dict[str, float]:
    return {str(k): float(w[(labels == k).to_numpy()].sum()) for k in sorted(labels.unique())}


def compute_metrics(
    w: np.ndarray, md: MarketData, portfolio: Portfolio, risk_free: float = RISK_FREE_RATE
) -> PortfolioMetrics:
    """Identical analytics for any weight vector (pre- or post-trade).

    * return: mu'w (the same shrunk expected returns the optimiser uses)
    * volatility: sqrt(w' Sigma w), annualised
    * VaR/CVaR 95: historical **1-day** loss quantile / tail mean of the in-sample
      portfolio log-return series (positive loss fractions, not annualised; the horizon is
      recorded in ``var_horizon_days``)
    * tracking error: ex-ante annualised, sqrt(w'Sw - 2 w'c_b + s_b^2) from the joint
      Ledoit-Wolf covariance of assets and benchmark (c_b = Cov(asset_i, benchmark))
    """
    w = np.asarray(w, dtype=float)
    if w.shape != (len(md.tickers),):
        raise ValueError(f"weights must have length {len(md.tickers)}, got shape {w.shape}")
    # MarketData.__post_init__ guarantees mu/cov/cov_bench/returns are in md.tickers order.
    mu = md.mu.to_numpy()
    cov = md.cov.to_numpy()
    ret = float(mu @ w)
    vol = float(np.sqrt(max(w @ cov @ w, 0.0)))
    port = md.returns.to_numpy() @ w
    losses = -port
    var = float(np.quantile(losses, CONFIDENCE))
    tail = losses[losses >= var]
    cvar = float(tail.mean()) if tail.size else var
    te2 = w @ cov @ w - 2.0 * float(w @ md.cov_bench.to_numpy()) + md.var_bench
    pos = portfolio.positions.loc[md.tickers]
    return PortfolioMetrics(
        annualized_return=ret,
        annualized_volatility=vol,
        sharpe_ratio=(ret - risk_free) / vol if vol > 0 else 0.0,
        var_95=var,
        cvar_95=cvar,
        tracking_error=float(np.sqrt(max(te2, 0.0))),
        top_5_concentration=float(np.sort(w)[::-1][:5].sum()),
        sector_exposures=_group_sum(w, pos["sector"]),
        asset_class_exposures=_group_sum(w, pos["asset_class"]),
        var_horizon_days=VAR_HORIZON_DAYS,
        var_confidence=CONFIDENCE,
    )


# --------------------------------------------------------------------------- constraints
def validate_constraints(c: RebalanceConstraints, portfolio: Portfolio) -> None:
    """Reject unknown names loudly (a silently ignored cap would be a compliance bug)."""
    pos = portfolio.positions
    bad_t = [t for t in c.exclude_tickers if t not in pos.index]
    bad_s = [s for s in c.sector_caps if s not in set(pos["sector"])]
    bad_a = [a for a in c.asset_class_bounds if a not in set(pos["asset_class"])]
    msgs = []
    if bad_t:
        msgs.append(f"unknown tickers {bad_t}")
    if bad_s:
        msgs.append(f"unknown sectors {bad_s}")
    if bad_a:
        msgs.append(f"unknown asset classes {bad_a}")
    if msgs:
        raise ValueError("Invalid constraints: " + "; ".join(msgs))


def _groups(
    w: cp.Variable, c: RebalanceConstraints, portfolio: Portfolio, tickers: list[str], w0: np.ndarray
) -> dict[str, list]:
    pos = portfolio.positions.loc[tickers]
    where = lambda mask: np.where(mask.to_numpy())[0]  # noqa: E731
    return {
        "full_investment_long_only": [cp.sum(w) == 1, w >= 0],
        "single_position_cap": [w <= c.max_single_position_weight],
        "excluded_tickers": [w[tickers.index(t)] == 0 for t in c.exclude_tickers],
        "sector_caps": [cp.sum(w[where(pos["sector"] == s)]) <= cap for s, cap in c.sector_caps.items()],
        "asset_class_lower_bounds": [
            cp.sum(w[where(pos["asset_class"] == a)]) >= lo for a, (lo, _) in c.asset_class_bounds.items()
        ],
        "asset_class_upper_bounds": [
            cp.sum(w[where(pos["asset_class"] == a)]) <= hi for a, (_, hi) in c.asset_class_bounds.items()
        ],
        "turnover_cap": [0.5 * cp.norm1(w - w0) <= c.max_turnover],
    }


def _solve(problem: cp.Problem) -> str:
    for solver in (cp.CLARABEL, cp.ECOS, cp.SCS):
        if solver not in cp.installed_solvers():
            continue
        try:
            problem.solve(solver=solver)
        except cp.error.SolverError:
            continue
        if problem.status is not None:
            return problem.status
    return "solver_error"


def _risk_factor(cov: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh((cov + cov.T) / 2.0)
    return vecs * np.sqrt(np.clip(vals, 0.0, None))


def describe_constraints(c: RebalanceConstraints) -> str:
    parts = [f"max single position {c.max_single_position_weight:.1%}", f"one-way turnover <= {c.max_turnover:.1%}"]
    parts += [f"{s} <= {v:.1%}" for s, v in c.sector_caps.items()]
    parts += [f"{a} in [{lo:.1%}, {hi:.1%}]" for a, (lo, hi) in c.asset_class_bounds.items()]
    if c.exclude_tickers:
        parts.append("exclude " + ", ".join(c.exclude_tickers))
    parts.append("long-only, fully invested")
    return "; ".join(parts)


def _min_turnover(groups: dict[str, list], drop: set[str], w: cp.Variable, w0: np.ndarray) -> float | None:
    cons = [x for name, lst in groups.items() if name != "turnover_cap" and name not in drop for x in lst]
    prob = cp.Problem(cp.Minimize(0.5 * cp.norm1(w - w0)), cons)
    status = _solve(prob)
    return float(prob.value) if status in ("optimal", "optimal_inaccurate") else None


def _diagnose(
    c: RebalanceConstraints, portfolio: Portfolio, tickers: list[str], w0: np.ndarray
) -> tuple[str, dict[str, float | None]]:
    w = cp.Variable(len(tickers))
    groups = _groups(w, c, portfolio, tickers, w0)
    n_eligible = max(len(tickers) - len(set(c.exclude_tickers)), 1)
    diag: dict[str, float | None] = {
        "all_but_turnover": _min_turnover(groups, set(), w, w0),
        # Fully invested + long-only over n_eligible names needs a cap of at least 1/n_eligible.
        "min_single_position_cap": 1.0 / n_eligible,
    }
    for g in ("single_position_cap", "excluded_tickers", "sector_caps",
              "asset_class_lower_bounds", "asset_class_upper_bounds"):
        if groups[g]:
            diag[f"without_{g}"] = _min_turnover(groups, {g}, w, w0)
    base = f"Active constraints: {describe_constraints(c)}. "
    need = diag["all_but_turnover"]
    if need is None:
        culprits = [k.removeprefix("without_") for k, v in diag.items() if k.startswith("without_") and v is not None]
        why = "The constraints are mutually inconsistent even with unlimited turnover."
        if culprits:
            why += " Relaxing any of these would restore feasibility: " + ", ".join(culprits) + "."
    else:
        why = (f"Satisfying every non-turnover constraint requires at least {need:.2%} one-way turnover, "
               f"but the cap is {c.max_turnover:.2%}.")
    return base + why, diag


# ------------------------------------------------------------------------------ rounding
def _violation(w: np.ndarray, w0: np.ndarray, c: RebalanceConstraints, portfolio: Portfolio, tickers: list[str]) -> float:
    pos = portfolio.positions.loc[tickers]
    v = [float(np.max(w - c.max_single_position_weight)), 0.5 * float(np.abs(w - w0).sum()) - c.max_turnover]
    v += [float(w[tickers.index(t)]) for t in c.exclude_tickers]
    v += [float(w[(pos["sector"] == s).to_numpy()].sum()) - cap for s, cap in c.sector_caps.items()]
    for a, (lo, hi) in c.asset_class_bounds.items():
        s = float(w[(pos["asset_class"] == a).to_numpy()].sum())
        v += [lo - s, s - hi]
    return max(0.0, *v)


def _breaches(
    w: np.ndarray, c: RebalanceConstraints, portfolio: Portfolio, tickers: list[str]
) -> list[tuple[float, str, np.ndarray]]:
    """Hard (non-turnover) constraint breaches as (amount, 'ub'|'lb', member indices)."""
    pos = portfolio.positions.loc[tickers]
    out: list[tuple[float, str, np.ndarray]] = []
    for i in range(len(tickers)):
        if w[i] > c.max_single_position_weight + BREACH_TOL:
            out.append((w[i] - c.max_single_position_weight, "ub", np.array([i])))
    for t in c.exclude_tickers:
        i = tickers.index(t)
        if w[i] > BREACH_TOL:
            out.append((w[i], "ub", np.array([i])))
    for sec, cap in c.sector_caps.items():
        idx = np.where((pos["sector"] == sec).to_numpy())[0]
        if w[idx].sum() > cap + BREACH_TOL:
            out.append((w[idx].sum() - cap, "ub", idx))
    for a, (lo, hi) in c.asset_class_bounds.items():
        idx = np.where((pos["asset_class"] == a).to_numpy())[0]
        tot = w[idx].sum()
        if tot > hi + BREACH_TOL:
            out.append((tot - hi, "ub", idx))
        if tot < lo - BREACH_TOL:
            out.append((lo - tot, "lb", idx))
    return out


def round_to_shares(
    w_target: np.ndarray, w0: np.ndarray, prices: np.ndarray, shares0: np.ndarray, total: float,
    c: RebalanceConstraints, tickers: list[str], portfolio: Portfolio,
) -> np.ndarray:
    """Continuous target weights -> integer share deltas.

    1. Round trades toward zero (never overshoot), drop tiny trades, force full
       liquidation of excluded / zero-target names.
    2. ``trim`` guarantees the two portfolio-level hard rules: net cash >= 0 and
       one-way turnover <= max_turnover.
    3. Repair: whole-share rounding can leave a cap a few bp over. One share at a time,
       sell from (or buy into) the worst breached group, but a move is accepted only if it
       lowers the total breach AND, after trimming buys elsewhere if needed, keeps
       turnover within the cap and cash non-negative. Turnover is never traded for compliance.
    4. Top-up: spend leftover cash on the most under-weight names (never above target,
       never creating a breach, never beyond the turnover cap).
    """
    cap = c.max_turnover
    tol = 1e-12

    def turnover(x: np.ndarray) -> float:
        return 0.5 * float(np.abs(x * prices).sum()) / total

    def weights(x: np.ndarray) -> np.ndarray:
        return (shares0 + x) * prices / total

    def cash_of(x: np.ndarray) -> float:
        return float(-(x * prices).sum())  # book starts fully invested: cash = net sale proceeds

    def total_breach(x: np.ndarray) -> float:
        return sum(b[0] for b in _breaches(weights(x), c, portfolio, tickers))

    raw = (w_target - w0) * total / prices
    n = np.where(raw >= 0, np.floor(raw + 1e-9), -np.floor(-raw + 1e-9))
    liquidate = np.array(
        [(t in c.exclude_tickers) or w_target[i] < ZERO_TOL for i, t in enumerate(tickers)]
    ) & (shares0 > 0)
    n = np.where(liquidate, -shares0, n)
    n = np.maximum(n, -shares0)
    n = np.where((np.abs(n * prices) < MIN_TRADE_USD) & ~liquidate, 0.0, n)

    def trim(x: np.ndarray, protect: int | None = None) -> np.ndarray | None:
        """Shrink trades by whole shares until cash >= 0 and turnover <= cap; None if impossible."""
        x = x.copy()
        keep = np.zeros(len(x), dtype=bool)
        if protect is not None:
            keep[protect] = True
        for _ in range(100_000):
            cash, over = cash_of(x), turnover(x) > cap + tol
            if cash >= -1e-6 and not over:
                return x
            if cash < -1e-6:  # buys exceed sells: trim the largest buy
                pool = np.where((x > 0) & ~keep, x * prices, -1.0)
            else:             # too much turnover: trim the largest non-forced trade
                pool = np.where((x != 0) & ~liquidate & ~keep, np.abs(x * prices), -1.0)
            if pool.max() <= 0:
                return None
            i = int(pool.argmax())
            x[i] -= np.sign(x[i])
        return None

    trimmed = trim(n)
    n = n if trimmed is None else trimmed

    for _ in range(500):  # repair
        breaches = _breaches(weights(n), c, portfolio, tickers)
        if not breaches:
            break
        base = sum(b[0] for b in breaches)
        w_now = weights(n)
        fixed = False
        for _, kind, idx in sorted(breaches, key=lambda b: -b[0]):
            if kind == "ub":
                order = [int(i) for i in idx[np.argsort(-w_now[idx])] if (shares0 + n)[i] > 0]
                step = -1.0
            else:
                order = [int(i) for i in idx[np.argsort(-(w_target - w_now)[idx])] if tickers[i] not in c.exclude_tickers]
                step = 1.0
            for i in order:
                trial = n.copy()
                trial[i] += step
                trial = trim(trial, protect=i)
                if trial is not None and total_breach(trial) < base - 1e-12:
                    n, fixed = trial, True
                    break
            if fixed:
                break
        if not fixed:
            break

    while True:  # top-up
        shortfall = (w_target - weights(n)) * total / prices  # in shares
        cash = cash_of(n)
        elig = (shortfall >= 1.0) & (prices <= cash + 1e-9)
        elig &= np.array([t not in c.exclude_tickers for t in tickers])
        base, placed = total_breach(n), False
        for i in np.argsort(-np.where(elig, shortfall, -np.inf)):
            if not elig[i]:
                break
            trial = n.copy()
            trial[i] += 1
            if turnover(trial) <= cap + tol and total_breach(trial) <= base + 1e-12:
                n, placed = trial, True
                break
        if not placed:
            break
    return n


# ------------------------------------------------------------------------------- driver
def rebalance(portfolio: Portfolio, md: MarketData, constraints: RebalanceConstraints) -> RebalanceResult:
    """Solve for the optimal trade list. Infeasible problems return a diagnostic, not an exception."""
    validate_constraints(constraints, portfolio)
    tickers = md.tickers
    w0, total = current_weights(portfolio, md)
    pre = compute_metrics(w0, md, portfolio)
    base = dict(constraints_applied=constraints, portfolio_value_usd=total)

    w = cp.Variable(len(tickers))
    c_rate = tc_rate(constraints.transaction_cost_bps)
    factor = _risk_factor(md.cov.to_numpy())
    objective = cp.Maximize(
        md.mu.to_numpy() @ w
        - constraints.risk_aversion * cp.sum_squares(factor.T @ w)
        - c_rate * cp.norm1(w - w0)
    )
    groups = _groups(w, constraints, portfolio, tickers, w0)
    problem = cp.Problem(objective, [x for lst in groups.values() for x in lst])
    status = _solve(problem)

    if status in ("infeasible", "infeasible_inaccurate"):
        reason, diag = _diagnose(constraints, portfolio, tickers, w0)
        return RebalanceResult(
            status="INFEASIBLE", pre_metrics=pre, infeasibility_reason=reason, diagnostics=diag, **base
        )
    if status not in ("optimal", "optimal_inaccurate") or w.value is None:
        raise RuntimeError(f"Solver failed with status '{status}'.")

    w_t = np.clip(np.asarray(w.value, dtype=float), 0.0, None)
    w_t[w_t < ZERO_TOL] = 0.0
    w_t /= w_t.sum()

    prices = md.prices.loc[tickers].to_numpy(dtype=float)
    shares0 = portfolio.positions.loc[tickers, "shares"].to_numpy(dtype=float)
    n = round_to_shares(w_t, w0, prices, shares0, total, constraints, tickers, portfolio)

    post_shares = shares0 + n
    w_post = post_shares * prices / total
    notional = n * prices
    trades = [
        TradeOrder(
            ticker=t, action="BUY" if n[i] > 0 else "SELL", shares=int(abs(n[i])), price=float(prices[i]),
            notional_usd=float(abs(notional[i])), weight_before=float(w0[i]), weight_after=float(w_post[i]),
            weight_delta=float(w_post[i] - w0[i]),
        )
        for i, t in enumerate(tickers) if n[i] != 0
    ]
    trades.sort(key=lambda x: (x.action != "SELL", -x.notional_usd))
    traded = float(np.abs(notional).sum())  # gross, two-sided
    turnover = 0.5 * traded / total
    if 0.0 < turnover - constraints.max_turnover < 1e-12:  # float dust only
        turnover = constraints.max_turnover
    return RebalanceResult(
        status="OPTIMAL",
        pre_metrics=pre,
        post_metrics=compute_metrics(w_post, md, portfolio),
        trades=trades,
        one_way_turnover=turnover,
        gross_traded_usd=traded,
        estimated_tc_usd=transaction_cost_usd(traded, constraints.transaction_cost_bps),
        target_weights={t: float(w_t[i]) for i, t in enumerate(tickers)},
        max_constraint_violation=_violation(w_post, w0, constraints, portfolio, tickers),
        cash_residual_usd=float(total - (post_shares * prices).sum()),
        **base,
    )
