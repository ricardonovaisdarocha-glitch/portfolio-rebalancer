"""Headless UI tests (streamlit AppTest) in offline demo mode with manual constraints: no network, no API key."""
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import llm
from src.data import load_portfolio, synthetic_market_data
from src.optimizer import rebalance
from src.schemas import RebalanceConstraints

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def _no_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(llm, "load_dotenv", lambda: None)


def _run(constraints: dict) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.checkbox(key="offline").check().run()
    at.checkbox(key="manual").check().run()
    at.text_area(key="manual_json").set_value(json.dumps(constraints)).run()
    next(b for b in at.button if b.label == "Rebalance").click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_input_examples_and_sidebar():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.checkbox(key="offline").check().run()
    labels = [b.label for b in at.button]
    for ex in ("Cap Technology at 15% and keep turnover under 20%",
               "Exclude XOM and increase Fixed Income to at least 35%",
               "Cut volatility with max 5% per position and 5% turnover"):
        assert ex in labels
    assert at.text_area(key="prompt") is not None
    assert "Reset to default portfolio" in labels
    assert at.sidebar.slider and at.sidebar.number_input
    assert [m.label for m in at.sidebar.metric] == ["Current portfolio value"]  # shown exactly once
    next(b for b in at.button if b.label.startswith("Exclude XOM")).click().run()
    assert at.text_area(key="prompt").value.startswith("Exclude XOM")


def test_optimal_view_has_memo_comparison_charts_and_trades():
    at = _run({"sector_caps": {"Technology": 0.15}, "max_turnover": 0.2})
    heads = [s.value for s in at.subheader]
    assert {"Fiduciary rationale", "Pre- vs. post-trade", "Proposed trade list"} <= set(heads)
    metrics = next(d for d in at.dataframe if "Pre-trade" in d.value.columns).value
    assert {"Annualized volatility", "Sharpe ratio", "95% CVaR (1-day)", "Tracking error",
            "Top-5 concentration", "One-way turnover", "Est. transaction cost"} <= set(metrics["Metric"])
    assert len(at.get("plotly_chart")) == 2  # sector + asset class
    assert at.get("download_button")


def test_infeasible_view_shows_diagnostics_suggestions_memo():
    at = _run({"max_single_position_weight": 0.05, "max_turnover": 0.05})
    heads = [s.value for s in at.subheader]
    assert {"Fiduciary rationale", "Diagnostics", "Suggested relaxations", "Current portfolio (unchanged)"} <= set(heads)
    assert any("No feasible rebalance" in e.value for e in at.error)
    diag = next(d for d in at.dataframe if "Minimum turnover needed" in d.value.columns).value
    assert "If the single position cap were relaxed" in set(diag["Scenario"])
    md = " ".join(m.value for m in at.markdown)
    assert "turnover cap to at least" in md  # suggestion bullet
    assert len(at.get("plotly_chart")) == 2   # current exposures still shown
    assert not at.get("download_button")      # no trade list


# --------------------------------------------------------------- suggestions (pure)
@pytest.fixture(scope="module")
def pf():
    p = load_portfolio()
    return p, synthetic_market_data(p)


def test_suggestions_turnover_and_alternative(pf):
    p, md = pf
    r = rebalance(p, md, RebalanceConstraints(max_single_position_weight=0.05, max_turnover=0.05))
    tips = llm.relaxation_suggestions(r)
    assert any(t.startswith("raise the one-way turnover cap to at least 12.5%") for t in tips)
    assert any("single position cap" in t for t in tips)


def test_suggestions_min_position_cap(pf):
    p, md = pf
    r = rebalance(p, md, RebalanceConstraints(max_single_position_weight=0.04, max_turnover=1.0))
    tips = llm.relaxation_suggestions(r)
    assert tips[0] == "raise the single position cap to at least 5.0%"
    assert sum("single position cap" in t for t in tips) == 1  # not duplicated


def test_suggestions_empty_when_optimal(pf):
    p, md = pf
    assert llm.relaxation_suggestions(rebalance(p, md, RebalanceConstraints())) == []
