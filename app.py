"""Conversational Portfolio Rebalancer (Streamlit). Run: streamlit run app.py"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data import MarketData, Portfolio, load_market_data, load_portfolio, synthetic_market_data
from src.llm import ConstraintParseError, generate_client_memo, parse_constraints, relaxation_suggestions
from src.optimizer import current_weights, rebalance
from src.schemas import RebalanceConstraints, RebalanceResult

st.set_page_config(page_title="Portfolio Rebalancer", page_icon="📊", layout="wide")

EXAMPLES = [
    "Cap Technology at 15% and keep turnover under 20%",
    "Exclude XOM and increase Fixed Income to at least 35%",
    "Cut volatility with max 5% per position and 5% turnover",
]
NAVY, TEAL = "#1f3a5f", "#2a9d8f"
DEFAULT_PORTFOLIO = Path(__file__).parent / "data" / "default_portfolio.json"


# ------------------------------------------------------------------------------ data
@st.cache_data(ttl=3600, show_spinner="Loading 2 years of market data...")
def _live(portfolio_json: str) -> MarketData:
    return load_market_data(_portfolio_from_json(portfolio_json))


@st.cache_data(show_spinner=False)
def _synthetic(portfolio_json: str) -> MarketData:
    return synthetic_market_data(_portfolio_from_json(portfolio_json))


def _portfolio_from_json(raw: str) -> Portfolio:
    d = json.loads(raw)
    return Portfolio(pd.DataFrame(d["positions"]).set_index("ticker"), d.get("benchmark", "VT"))


def _portfolio_json() -> str:
    if "custom_portfolio" in st.session_state:
        return st.session_state["custom_portfolio"]
    return json.dumps(json.loads(DEFAULT_PORTFOLIO.read_text()))


# ---------------------------------------------------------------------------- sidebar
def sidebar() -> tuple[float, float, bool, "st.delta_generator.DeltaGenerator"]:
    with st.sidebar:
        st.header("Portfolio")
        value_slot = st.empty()  # filled with the portfolio value once market data is loaded
        risk = st.slider("Risk aversion (λ)", 0.1, 20.0, 1.0, 0.1, key="risk",
                         help="Higher = stronger penalty on variance.")
        tc = st.number_input("Transaction cost (bps per trade)", 0.0, 200.0, 10.0, 1.0, key="tc")
        offline = st.checkbox("Offline demo mode (synthetic data)", key="offline",
                              help="Uses simulated returns. For demos only, not real market data.")
        up = st.file_uploader("Upload portfolio JSON", type="json")
        if up is not None:
            try:
                raw = up.getvalue().decode()
                _portfolio_from_json(raw)
                st.session_state["custom_portfolio"] = raw
            except Exception as e:
                st.error(f"Invalid portfolio file: {e}")
        if st.button("Reset to default portfolio"):
            for k in ("custom_portfolio", "result", "memo", "parsed"):
                st.session_state.pop(k, None)
            st.rerun()
    return risk, tc, offline, value_slot


# ------------------------------------------------------------------------------ views
def _fmt(v: float, kind: str) -> str:
    return {"pct": f"{v:.2%}", "num": f"{v:.2f}", "usd": f"${v:,.0f}"}[kind]


def metrics_table(r: RebalanceResult) -> pd.DataFrame:
    a, b = r.pre_metrics, r.post_metrics
    rows = [
        ("Annualized volatility", a.annualized_volatility, b.annualized_volatility, "pct", True),
        ("Sharpe ratio", a.sharpe_ratio, b.sharpe_ratio, "num", False),
        ("95% VaR (1-day)", a.var_95, b.var_95, "pct", True),
        ("95% CVaR (1-day)", a.cvar_95, b.cvar_95, "pct", True),
        ("Tracking error", a.tracking_error, b.tracking_error, "pct", True),
        ("Top-5 concentration", a.top_5_concentration, b.top_5_concentration, "pct", True),
    ]
    out = []
    for name, x, y, kind, lower_better in rows:
        d = y - x
        arrow = "▲" if d > 1e-12 else "▼" if d < -1e-12 else "•"
        out.append({"Metric": name, "Pre-trade": _fmt(x, kind), "Post-trade": _fmt(y, kind),
                    "Change": f"{arrow} {d:+.2%}" if kind == "pct" else f"{arrow} {d:+.2f}"})
    out.append({"Metric": "One-way turnover", "Pre-trade": "-", "Post-trade": _fmt(r.one_way_turnover, "pct"), "Change": ""})
    out.append({"Metric": "Est. transaction cost", "Pre-trade": "-", "Post-trade": _fmt(r.estimated_tc_usd, "usd"), "Change": ""})
    return pd.DataFrame(out)


def grouped_bar(title: str, pre: dict[str, float], post: dict[str, float] | None = None) -> go.Figure:
    """Pre-trade bars, plus post-trade bars when ``post`` is given."""
    keys = sorted(set(pre) | set(post or {}))
    bars = [go.Bar(name="Pre-trade" if post else "Current", x=keys, y=[pre.get(k, 0) for k in keys], marker_color=NAVY)]
    if post:
        bars.append(go.Bar(name="Post-trade", x=keys, y=[post.get(k, 0) for k in keys], marker_color=TEAL))
    fig = go.Figure(bars)
    fig.update_layout(title=title, barmode="group", yaxis_tickformat=".0%", height=380,
                      margin=dict(t=50, b=10, l=10, r=10), legend=dict(orientation="h", y=-0.25))
    return fig


def trades_df(r: RebalanceResult) -> pd.DataFrame:
    return pd.DataFrame([{
        "Ticker": t.ticker, "Action": t.action, "Shares": t.shares, "Price": t.price, "Notional (USD)": t.notional_usd,
        "Weight before": t.weight_before, "Weight after": t.weight_after, "Δ weight": t.weight_delta,
    } for t in r.trades])


_GROUP_LABELS = {
    "single_position_cap": "single position cap",
    "excluded_tickers": "excluded tickers",
    "sector_caps": "sector caps",
    "asset_class_lower_bounds": "asset class lower bounds",
    "asset_class_upper_bounds": "asset class upper bounds",
}


def diagnostics_df(r: RebalanceResult) -> pd.DataFrame:
    """Infeasibility table: minimum turnover needed, overall and if each constraint group is relaxed."""
    cap = r.constraints_applied.max_turnover if r.constraints_applied else float("nan")
    d = r.diagnostics
    need = d.get("all_but_turnover")
    rows = [{"Scenario": "Requested turnover cap", "Minimum turnover needed": f"{cap:.2%}", "Feasible?": ""},
            {"Scenario": "All requested constraints", "Minimum turnover needed":
             "impossible at any turnover" if need is None else f"{need:.2%}",
             "Feasible?": "yes" if need is not None and need <= cap else "no"}]
    for key, label in _GROUP_LABELS.items():
        if f"without_{key}" in d:
            v = d[f"without_{key}"]
            rows.append({"Scenario": f"If the {label} were relaxed",
                         "Minimum turnover needed": "still impossible" if v is None else f"{v:.2%}",
                         "Feasible?": "yes" if v is not None and v <= cap else "no"})
    return pd.DataFrame(rows)


def show_infeasible(r: RebalanceResult) -> None:
    st.error("**No feasible rebalance under these constraints.** No trades are proposed.")
    st.write(r.infeasibility_reason)
    st.subheader("Diagnostics")
    st.dataframe(diagnostics_df(r), hide_index=True, width="stretch")
    st.subheader("Suggested relaxations")
    tips = relaxation_suggestions(r)
    if tips:
        st.markdown("\n".join(f"- {t[0].upper() + t[1:]}" for t in tips))
    else:
        st.write("No single relaxation shown here restores feasibility; revisit the request as a whole.")
    st.subheader("Current portfolio (unchanged)")
    m = r.pre_metrics
    st.dataframe(pd.DataFrame([
        {"Metric": "Annualized volatility", "Value": f"{m.annualized_volatility:.2%}"},
        {"Metric": "Sharpe ratio", "Value": f"{m.sharpe_ratio:.2f}"},
        {"Metric": "95% CVaR (1-day)", "Value": f"{m.cvar_95:.2%}"},
        {"Metric": "Tracking error", "Value": f"{m.tracking_error:.2%}"},
        {"Metric": "Top-5 concentration", "Value": f"{m.top_5_concentration:.2%}"},
    ]), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.plotly_chart(grouped_bar("Current sector exposure", m.sector_exposures), width="stretch")
    c2.plotly_chart(grouped_bar("Current asset class allocation", m.asset_class_exposures), width="stretch")


def show_result(r: RebalanceResult, memo: str) -> None:
    with st.container(border=True):
        st.subheader("Fiduciary rationale")
        st.write(memo)
    if r.status == "INFEASIBLE":
        show_infeasible(r)
        return
    if r.max_constraint_violation > 1e-4:
        st.info(f"Whole-share rounding leaves the tightest constraint within {r.max_constraint_violation * 1e4:.1f} bp.")
    st.subheader("Pre- vs. post-trade")
    st.dataframe(metrics_table(r), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    a, b = r.pre_metrics, r.post_metrics
    c1.plotly_chart(grouped_bar("Sector exposure", a.sector_exposures, b.sector_exposures), width="stretch")
    c2.plotly_chart(grouped_bar("Asset class allocation", a.asset_class_exposures, b.asset_class_exposures), width="stretch")
    st.subheader("Proposed trade list")
    if not r.trades:
        st.write("No trades required.")
        return
    df = trades_df(r)
    show = df.copy()
    show["Price"] = show["Price"].map("${:,.2f}".format)
    show["Notional (USD)"] = show["Notional (USD)"].map("${:,.0f}".format)
    for col in ("Weight before", "Weight after", "Δ weight"):
        show[col] = show[col].map("{:.2%}".format)
    st.dataframe(show, hide_index=True, width="stretch")
    st.download_button("Download Trade List (CSV)", df.to_csv(index=False), "trade_list.csv", "text/csv")
    st.caption(f"Residual cash after whole-share rounding: ${r.cash_residual_usd:,.0f}. "
               "Figures are model estimates from historical data, not guarantees.")


# -------------------------------------------------------------------------------- main
def main() -> None:
    st.title("Conversational Portfolio Rebalancer")
    st.caption("Describe your constraints in plain English. Language is handled by the LLM, "
               "all numbers are computed by a deterministic optimiser.")

    pj = _portfolio_json()
    portfolio = _portfolio_from_json(pj)
    risk, tc, offline, value_slot = sidebar()
    try:
        md = _synthetic(pj) if offline else _live(pj)
    except Exception as e:
        st.error(f"Could not load live market data: {e}")
        st.info("Tick **Offline demo mode** in the sidebar to try the app with simulated data.")
        return
    if md.source == "synthetic":
        st.warning("**DEMO DATA.** Returns are simulated, not real market data. Do not act on these results.")
    _, total = current_weights(portfolio, md)
    value_slot.metric("Current portfolio value", f"${total:,.0f}")

    st.write("**Try an example**")
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        if col.button(ex, width="stretch"):
            st.session_state["prompt"] = ex
    prompt = st.text_area("Your request", key="prompt", height=90,
                          placeholder="e.g. Cap Technology at 15% and keep turnover under 20%")
    manual = st.checkbox("Skip AI parsing: enter constraints as JSON", key="manual")
    manual_json = ""
    if manual:
        manual_json = st.text_area("Constraints JSON", height=140, key="manual_json",
                                   value=RebalanceConstraints().model_dump_json(indent=2))

    if st.button("Rebalance", type="primary", disabled=not (prompt.strip() or manual)):
        try:
            sectors = sorted(portfolio.positions["sector"].unique())
            if manual:
                parsed = RebalanceConstraints.model_validate_json(manual_json)
            else:
                with st.spinner("Interpreting request..."):
                    parsed = parse_constraints(prompt, sectors, portfolio.tickers)
            merged = parsed.model_dump()
            if "risk_aversion" not in parsed.model_fields_set:
                merged["risk_aversion"] = risk
            if "transaction_cost_bps" not in parsed.model_fields_set:
                merged["transaction_cost_bps"] = tc
            constraints = RebalanceConstraints(**merged)
            with st.spinner("Optimising..."):
                result = rebalance(portfolio, md, constraints)
            with st.spinner("Writing rationale..."):
                memo = generate_client_memo(result, prompt or "(constraints entered manually)")
            st.session_state.update(result=result, memo=memo, parsed=constraints)
        except (ConstraintParseError, ValueError) as e:
            st.session_state.pop("result", None)
            st.error(str(e))
        except RuntimeError as e:
            st.session_state.pop("result", None)
            st.error(str(e))
            st.info("No API key? Tick **Skip AI parsing** above to enter constraints as JSON.")

    if "result" in st.session_state:
        with st.expander("Constraints applied", expanded=False):
            st.json(json.loads(st.session_state["parsed"].model_dump_json()))
        show_result(st.session_state["result"], st.session_state["memo"])


main()
