"""Optimizer tests. Use reproducible synthetic data, so no network is needed."""
import numpy as np
import pytest

from src.data import load_portfolio, synthetic_market_data
from src.optimizer import compute_metrics, current_weights, rebalance
from src.schemas import RebalanceConstraints

ROUNDING_TOL = 1e-3  # whole-share rounding on a ~$490k book


@pytest.fixture(scope="module")
def portfolio():
    return load_portfolio()


@pytest.fixture(scope="module")
def md(portfolio):
    return synthetic_market_data(portfolio)


def tw(res, tickers):
    return np.array([res.target_weights[t] for t in tickers])


def test_weights_sum_to_one_and_nonnegative(portfolio, md):
    res = rebalance(portfolio, md, RebalanceConstraints())
    assert res.status == "OPTIMAL"
    w = tw(res, md.tickers)
    assert abs(w.sum() - 1.0) < 1e-5
    assert (w >= 0).all()
    assert w.max() <= 0.15 + 1e-6


def test_sector_cap_and_exclusion_respected(portfolio, md):
    c = RebalanceConstraints(sector_caps={"Technology": 0.15}, exclude_tickers=["xom"], max_turnover=0.40)
    res = rebalance(portfolio, md, c)
    assert res.status == "OPTIMAL"
    w = dict(res.target_weights)
    tech = [t for t in md.tickers if portfolio.positions.loc[t, "sector"] == "Technology"]
    assert sum(w[t] for t in tech) <= 0.15 + 1e-6
    assert w["XOM"] == 0.0
    # realised (integer-share) portfolio
    assert res.post_metrics.sector_exposures["Technology"] <= 0.15 + ROUNDING_TOL
    assert res.post_metrics.sector_exposures["Energy"] <= 1e-9 + 0  # XOM fully sold; only exposure was XOM
    assert any(t.ticker == "XOM" and t.action == "SELL" for t in res.trades)
    assert res.max_constraint_violation <= ROUNDING_TOL


def test_turnover_respected(portfolio, md):
    for cap in (0.05, 0.15, 0.25):
        res = rebalance(portfolio, md, RebalanceConstraints(max_turnover=cap))
        assert res.status == "OPTIMAL"
        w0, _ = current_weights(portfolio, md)
        assert 0.5 * np.abs(tw(res, md.tickers) - w0).sum() <= cap + 1e-6
        assert res.one_way_turnover <= cap + 1e-9  # realised trades never exceed the cap


def test_asset_class_bounds(portfolio, md):
    c = RebalanceConstraints(asset_class_bounds={"Fixed Income": (0.35, 0.50)}, max_turnover=0.30)
    res = rebalance(portfolio, md, c)
    assert res.status == "OPTIMAL"
    fi = res.target_weights
    s = sum(fi[t] for t in md.tickers if portfolio.positions.loc[t, "asset_class"] == "Fixed Income")
    assert 0.35 - 1e-6 <= s <= 0.50 + 1e-6
    assert res.max_constraint_violation <= ROUNDING_TOL


def test_infeasible_returns_status_without_raising(portfolio, md):
    # 20 names x 5% = 100% forces an equal-weight book: far more than 5% turnover.
    c = RebalanceConstraints(max_single_position_weight=0.05, max_turnover=0.05)
    res = rebalance(portfolio, md, c)
    assert res.status == "INFEASIBLE"
    assert res.post_metrics is None and res.trades == []
    assert "Active constraints" in res.infeasibility_reason
    assert res.diagnostics["all_but_turnover"] > 0.05  # deterministic minimum turnover needed


def test_structurally_infeasible_even_with_unlimited_turnover(portfolio, md):
    c = RebalanceConstraints(max_single_position_weight=0.04, max_turnover=1.0)  # 20 x 4% < 100%
    res = rebalance(portfolio, md, c)
    assert res.status == "INFEASIBLE"
    assert res.diagnostics["all_but_turnover"] is None
    assert "single_position_cap" in res.infeasibility_reason


def test_unknown_names_rejected(portfolio, md):
    with pytest.raises(ValueError, match="unknown sectors"):
        rebalance(portfolio, md, RebalanceConstraints(sector_caps={"Crypto": 0.1}))
    with pytest.raises(ValueError, match="unknown tickers"):
        rebalance(portfolio, md, RebalanceConstraints(exclude_tickers=["ZZZZ"]))


def test_trades_are_consistent_with_weights(portfolio, md):
    res = rebalance(portfolio, md, RebalanceConstraints(sector_caps={"Technology": 0.15}))
    w0, total = current_weights(portfolio, md)
    assert res.cash_residual_usd >= -1e-6  # no leverage
    for t in res.trades:
        assert t.notional_usd >= 100.0 or t.weight_after == 0.0
        i = md.tickers.index(t.ticker)
        sign = 1 if t.action == "BUY" else -1
        assert t.weight_after == pytest.approx(w0[i] + sign * t.shares * t.price / total)
    assert res.estimated_tc_usd == pytest.approx(
        0.001 * sum(t.notional_usd for t in res.trades))  # 10 bps default


def test_metrics_sanity(portfolio, md):
    w0, _ = current_weights(portfolio, md)
    m = compute_metrics(w0, md, portfolio)
    assert m.annualized_volatility > 0 and m.var_95 > 0 and m.cvar_95 >= m.var_95
    assert m.tracking_error > 0
    assert sum(m.sector_exposures.values()) == pytest.approx(1.0)
    assert sum(m.asset_class_exposures.values()) == pytest.approx(1.0)
    # tracking error of the benchmark vs itself is ~0 by construction of the formula
    assert m.top_5_concentration == pytest.approx(np.sort(w0)[::-1][:5].sum())


def test_higher_risk_aversion_lowers_volatility(portfolio, md):
    lo = rebalance(portfolio, md, RebalanceConstraints(risk_aversion=0.5, max_turnover=0.5))
    hi = rebalance(portfolio, md, RebalanceConstraints(risk_aversion=20.0, max_turnover=0.5))
    assert hi.post_metrics.annualized_volatility < lo.post_metrics.annualized_volatility
