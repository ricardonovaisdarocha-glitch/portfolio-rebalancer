"""Regression tests for the audit fixes (cost convention, bounds diagnostics, turnover-safe
rounding, grounding tolerance, model call shape, VaR labelling, benchmark alignment)."""
import itertools
import re
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from src import llm
from src.data import MarketData, Portfolio, build_market_data, load_portfolio, synthetic_market_data, synthetic_prices
from src.optimizer import compute_metrics, current_weights, rebalance, tc_rate, transaction_cost_usd
from src.schemas import RebalanceConstraints


@pytest.fixture(scope="module")
def portfolio():
    return load_portfolio()


@pytest.fixture(scope="module")
def md(portfolio):
    return synthetic_market_data(portfolio)


# ------------------------------------------------------------------ (1) transaction costs
def test_tc_helpers():
    assert tc_rate(10) == pytest.approx(0.001)
    assert transaction_cost_usd(50_000, 10) == pytest.approx(50.0)  # bps on gross, two-sided notional


@pytest.mark.parametrize("bps", [0.0, 10.0, 75.0])
def test_tc_identities(portfolio, md, bps):
    r = rebalance(portfolio, md, RebalanceConstraints(sector_caps={"Technology": 0.15}, transaction_cost_bps=bps))
    gross = sum(t.notional_usd for t in r.trades)
    assert r.gross_traded_usd == pytest.approx(gross)
    assert r.estimated_tc_usd == pytest.approx(bps / 10_000 * gross)
    # one-way turnover = half the gross traded (buys + sells) over portfolio value
    assert r.one_way_turnover == pytest.approx(0.5 * gross / r.portfolio_value_usd)
    assert r.estimated_tc_usd == pytest.approx(2 * r.one_way_turnover * r.portfolio_value_usd * bps / 10_000)
    buys = sum(t.notional_usd for t in r.trades if t.action == "BUY")
    sells = sum(t.notional_usd for t in r.trades if t.action == "SELL")
    assert gross == pytest.approx(buys + sells)  # cost is charged on both sides


def test_objective_uses_same_cost_scale(portfolio, md):
    """A prohibitive cost rate (50% per side) must stop all voluntary trading."""
    r = rebalance(portfolio, md, RebalanceConstraints(transaction_cost_bps=5000, max_turnover=0.5))
    assert r.trades == [] and r.estimated_tc_usd == 0.0
    free = rebalance(portfolio, md, RebalanceConstraints(transaction_cost_bps=0, max_turnover=0.5, risk_aversion=10))
    costly = rebalance(portfolio, md, RebalanceConstraints(transaction_cost_bps=300, max_turnover=0.5, risk_aversion=10))
    assert free.one_way_turnover >= costly.one_way_turnover


# --------------------------------------------------- (2) lower/upper bound diagnostics
def test_lower_bounds_are_the_culprit(portfolio, md):
    c = RebalanceConstraints(asset_class_bounds={"Fixed Income": (0.7, 1.0), "Equity": (0.5, 1.0)}, max_turnover=1.0)
    r = rebalance(portfolio, md, c)  # lower bounds sum to 1.2
    assert r.status == "INFEASIBLE"
    assert r.diagnostics["without_asset_class_lower_bounds"] is not None
    assert r.diagnostics["without_asset_class_upper_bounds"] is None
    assert "asset_class_lower_bounds" in r.infeasibility_reason
    assert "asset_class_upper_bounds" not in r.infeasibility_reason
    assert "asset class lower bounds" in " ".join(llm.build_memo_facts(r)["candidate_relaxations"])


def test_upper_bounds_are_the_culprit(portfolio, md):
    b = {"Equity": (0.0, 0.3), "Fixed Income": (0.0, 0.3), "Alternatives": (0.0, 0.3)}  # caps sum to 0.9
    r = rebalance(portfolio, md, RebalanceConstraints(asset_class_bounds=b, max_turnover=1.0))
    assert r.status == "INFEASIBLE"
    assert r.diagnostics["without_asset_class_upper_bounds"] is not None
    assert r.diagnostics["without_asset_class_lower_bounds"] is None


def test_bound_group_names_are_split(portfolio, md):
    r = rebalance(portfolio, md, RebalanceConstraints(
        asset_class_bounds={"Fixed Income": (0.5, 0.6)}, max_turnover=0.01))
    assert r.status == "INFEASIBLE"
    assert "without_asset_class_bounds" not in r.diagnostics
    assert {"without_asset_class_lower_bounds", "without_asset_class_upper_bounds"} <= set(r.diagnostics)


# ------------------------------------------------- (3) repair respects max_turnover
def test_regression_case_that_used_to_exceed_turnover(portfolio):
    md1 = synthetic_market_data(portfolio, seed=1)
    c = RebalanceConstraints(sector_caps={"Technology": 0.12}, asset_class_bounds={"Fixed Income": (0.35, 1.0)},
                             max_turnover=0.30, exclude_tickers=["XOM"])
    r = rebalance(portfolio, md1, c)
    assert r.status == "OPTIMAL"
    assert r.one_way_turnover <= 0.30  # previously 0.3002


def test_turnover_never_exceeds_cap_across_grid(portfolio):
    for seed in (1, 11):
        mdx = synthetic_market_data(portfolio, seed=seed)
        w0, total = current_weights(portfolio, mdx)
        for tech, fi, to in itertools.product((0.12, 0.15, 0.20), (0.30, 0.40), (0.15, 0.30)):
            c = RebalanceConstraints(sector_caps={"Technology": tech}, asset_class_bounds={"Fixed Income": (fi, 1.0)},
                                     max_turnover=to, exclude_tickers=["XOM"])
            r = rebalance(portfolio, mdx, c)
            if r.status != "OPTIMAL":
                continue
            assert r.one_way_turnover <= to
            assert r.cash_residual_usd >= -1e-6
            assert r.max_constraint_violation <= 1e-3
            # reported turnover is reproducible from the trade list alone
            gross = sum(t.notional_usd for t in r.trades)
            assert 0.5 * gross / total <= to + 1e-12


# ------------------------------------------------------------ (4) grounding + model
FACTS = {"post": {"vol": "12.3%", "cash": "$1,234.56"}, "n": 7, "reason": "needs 12.29% turnover"}


@pytest.mark.parametrize("memo", [
    "Volatility is 12.3%.",           # exact
    "Volatility is about 12%.",       # rounded to fewer decimals
    "Volatility is 12.30%.",          # trailing zero, same value
    "Cash is $1,235 after rounding.",  # rounded half up
    "Cash is $1,234.56.",
    "Seven trades (7).",
    "Turnover of 12.3% is required.",  # 12.29 -> 12.3
    "The 95% 1-day CVaR improved.",    # fixed label numbers
])
def test_grounded_memos_accepted(memo):
    assert llm.memo_is_grounded(memo, FACTS, "")


@pytest.mark.parametrize("memo", [
    "Volatility is 13%.",              # wrong rounding
    "Volatility is 12.4%.",
    "Volatility is 12.31%.",           # claims precision the source lacks (12.3 -> 12.31)
    "Cash is $1,236.",
    "Volatility fell 37.42%.",         # invented
    "Return will be 18.9%.",
    "We made 8 trades.",
])
def test_ungrounded_memos_rejected(memo):
    assert not llm.memo_is_grounded(memo, FACTS, "")


def test_grounding_ignores_fact_keys_and_allows_prompt_numbers():
    facts = {"top_5_concentration": "40.1%"}
    assert not llm.memo_is_grounded("Top 5 names hold 5.5%.", facts, "")  # 5.5 is not a value
    assert llm.memo_is_grounded("You asked for a 15% cap.", facts, "cap tech at 15%")
    assert not llm.memo_is_grounded("You asked for a 15.5% cap.", facts, "cap tech at 15%")


def test_default_model_is_valid_exact_id(monkeypatch):
    assert llm.DEFAULT_MODEL == "claude-sonnet-5-5"
    assert re.fullmatch(r"claude-[a-z]+-\d+(-\d+)?", llm.DEFAULT_MODEL)  # no date suffix
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    assert llm._model() == llm.DEFAULT_MODEL
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-opus-5-5")
    assert llm._model() == "claude-opus-5-5"


def test_parse_call_has_no_forced_tool_choice(monkeypatch):
    seen = {}

    def create(**kw):
        seen.update(kw)
        return NS(stop_reason="tool_use", content=[NS(type="tool_use", input={"max_turnover": 0.1})])

    monkeypatch.setattr(llm, "_client", lambda: NS(messages=NS(create=create)))
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    c = llm.parse_constraints("x", ["Technology"], ["AAPL"])
    assert c.max_turnover == 0.1
    assert seen.get("tool_choice", {"type": "auto"}) == {"type": "auto"}  # forced choice 400s on Sonnet 5.5
    assert seen["output_config"] == {"effort": "low"} and seen["max_tokens"] >= 2048


def test_effort_only_for_supporting_models():
    assert llm._effort_kwargs("claude-sonnet-5-5", "low") == {"output_config": {"effort": "low"}}
    assert llm._effort_kwargs("claude-haiku-4-5", "low") == {}


def test_refusals_handled(monkeypatch, portfolio, md):
    monkeypatch.setattr(llm, "_client", lambda: NS(messages=NS(create=lambda **k: NS(stop_reason="refusal", content=[]))))
    with pytest.raises(llm.ConstraintParseError, match="declined"):
        llm.parse_constraints("x", ["Technology"], ["AAPL"])
    r = rebalance(portfolio, md, RebalanceConstraints(sector_caps={"Technology": 0.15}))
    assert llm.generate_client_memo(r, "x") == llm.template_memo(r)


# ------------------------------------------------ (5) VaR labels + benchmark alignment
def test_var_cvar_are_labelled_one_day(portfolio, md):
    w0, _ = current_weights(portfolio, md)
    m = compute_metrics(w0, md, portfolio)
    assert m.var_horizon_days == 1 and m.var_confidence == 0.95
    assert "1-day" in type(m).model_fields["var_95"].description
    assert "1-day" in type(m).model_fields["cvar_95"].description
    r = rebalance(portfolio, md, RebalanceConstraints(sector_caps={"Technology": 0.15}))
    f = llm.build_memo_facts(r)
    assert "cvar_95_1day" in f["pre_trade"] and "1-day" in f["risk_horizon_note"]
    assert "1-day" in llm.template_memo(r)


def test_benchmark_that_is_also_a_holding(portfolio):
    prices = synthetic_prices(portfolio)
    pf = Portfolio(portfolio.positions, benchmark="VTI")
    mdb = build_market_data(prices.assign(VTI=prices["VTI"]), "VTI", pf.tickers)
    assert mdb.cov_bench.index.tolist() == mdb.tickers
    assert mdb.var_bench == pytest.approx(mdb.cov.loc["VTI", "VTI"])
    assert np.allclose(mdb.cov_bench.to_numpy(), mdb.cov.loc["VTI"].to_numpy())
    w = np.zeros(len(mdb.tickers))
    w[mdb.tickers.index("VTI")] = 1.0
    assert compute_metrics(w, mdb, pf).tracking_error < 1e-9  # holding the benchmark tracks it exactly


def test_metrics_invariant_to_ticker_order(portfolio):
    prices = synthetic_prices(portfolio)
    t = portfolio.tickers
    a, b = build_market_data(prices, "VT", t), build_market_data(prices, "VT", t[::-1])
    w = np.random.default_rng(0).dirichlet(np.ones(len(t)))
    ma, mb = compute_metrics(w, a, portfolio), compute_metrics(w[::-1], b, portfolio)
    for f in ("annualized_return", "annualized_volatility", "var_95", "cvar_95", "tracking_error", "top_5_concentration"):
        assert getattr(ma, f) == pytest.approx(getattr(mb, f), rel=1e-9), f


def test_tracking_error_matches_direct_joint_formula(portfolio, md):
    w = np.random.default_rng(1).dirichlet(np.ones(len(md.tickers)))
    te2 = w @ md.cov.to_numpy() @ w - 2 * w @ md.cov_bench.to_numpy() + md.var_bench
    assert compute_metrics(w, md, portfolio).tracking_error == pytest.approx(np.sqrt(te2))


def test_misaligned_market_data_is_rejected(md):
    fields = {k: getattr(md, k) for k in ("tickers", "prices", "returns", "bench_returns", "mu", "cov",
                                          "cov_bench", "var_bench", "benchmark")}
    with pytest.raises(ValueError, match="mu"):
        MarketData(**{**fields, "mu": md.mu.iloc[::-1]})
    with pytest.raises(ValueError, match="cov_bench"):
        MarketData(**{**fields, "cov_bench": md.cov_bench.iloc[::-1]})
    with pytest.raises(ValueError, match="same dates"):
        MarketData(**{**fields, "bench_returns": md.bench_returns.iloc[1:]})


def test_compute_metrics_rejects_wrong_length(portfolio, md):
    with pytest.raises(ValueError, match="length"):
        compute_metrics(np.ones(3) / 3, md, portfolio)
