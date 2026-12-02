"""LLM-layer tests with a fake client (no network, no API key)."""
from types import SimpleNamespace as NS

import pytest

from src import llm
from src.data import load_portfolio, synthetic_market_data
from src.optimizer import rebalance
from src.schemas import RebalanceConstraints

SECTORS = ["Technology", "Energy"]
TICKERS = ["AAPL", "XOM"]


def fake_client(content):
    return NS(messages=NS(create=lambda **kw: NS(content=content)))


def tool_block(**inp):
    return NS(type="tool_use", input=inp)


def test_parse_maps_names_and_fields(monkeypatch):
    blk = tool_block(sector_caps=[{"sector": "technology", "max_weight": 0.15}], max_turnover=0.2,
                     exclude_tickers=["xom"], asset_class_bounds=[{"asset_class": "fixed income", "min_weight": 0.35, "max_weight": 1.0}])
    monkeypatch.setattr(llm, "_client", lambda: fake_client([blk]))
    c = llm.parse_constraints("x", SECTORS, TICKERS)
    assert c.sector_caps == {"Technology": 0.15} and c.exclude_tickers == ["XOM"]
    assert c.asset_class_bounds == {"Fixed Income": (0.35, 1.0)} and c.max_turnover == 0.2
    assert "risk_aversion" not in c.model_fields_set  # untouched fields stay unset


def test_parse_rejects_unknown_names(monkeypatch):
    blk = tool_block(sector_caps=[{"sector": "Crypto", "max_weight": 0.1}])
    monkeypatch.setattr(llm, "_client", lambda: fake_client([blk]))
    with pytest.raises(llm.ConstraintParseError, match="unknown sector"):
        llm.parse_constraints("x", SECTORS, TICKERS)


def test_parse_requires_tool_use(monkeypatch):
    monkeypatch.setattr(llm, "_client", lambda: fake_client([NS(type="text", text="hi")]))
    with pytest.raises(llm.ConstraintParseError):
        llm.parse_constraints("x", SECTORS, TICKERS)


@pytest.fixture(scope="module")
def result():
    p = load_portfolio()
    return rebalance(p, synthetic_market_data(p), RebalanceConstraints(sector_caps={"Technology": 0.15}))


def test_grounded_memo_passes_and_hallucination_falls_back(monkeypatch, result):
    facts = llm.build_memo_facts(result)
    good = f"Volatility moved from {facts['pre_trade']['volatility']} to {facts['post_trade']['volatility']}."
    monkeypatch.setattr(llm, "_client", lambda: fake_client([NS(type="text", text=good)]))
    assert llm.generate_client_memo(result, "cap tech") == good
    bad = "Volatility fell by 37.42% and the portfolio will return 18.9%."
    monkeypatch.setattr(llm, "_client", lambda: fake_client([NS(type="text", text=bad)]))
    assert llm.generate_client_memo(result, "cap tech") == llm.template_memo(result)


def test_memo_without_api_key_uses_template(monkeypatch, result):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(llm, "load_dotenv", lambda: None)
    assert llm.generate_client_memo(result, "x") == llm.template_memo(result)


def test_infeasible_facts_have_relaxation():
    p = load_portfolio()
    r = rebalance(p, synthetic_market_data(p), RebalanceConstraints(max_single_position_weight=0.05, max_turnover=0.05))
    f = llm.build_memo_facts(r)
    assert f["status"] == "INFEASIBLE" and f["candidate_relaxations"]
    assert "turnover" in llm.template_memo(r)
