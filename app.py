"""Conversational Portfolio Rebalancer (Streamlit). Run: streamlit run app.py"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data import MarketData, Portfolio, load_market_data, synthetic_market_data
from src.llm import ConstraintParseError, generate_client_memo, parse_constraints, relaxation_suggestions
from src.optimizer import compute_metrics, current_weights, rebalance
from src.schemas import RebalanceConstraints, RebalanceResult

st.set_page_config(page_title="Portfolio Rebalancer", page_icon="❖", layout="wide")

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500&family=Inter:wght@400;500;600&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
  h1, h2, h3 {
    font-family: 'Newsreader', Georgia, serif !important;
    font-weight: 500 !important;
    letter-spacing: -0.02em;
    color: #111111;
  }
  .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1240px; }

  /* Subtle hairline cards */
  div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E5E2DC;
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 1px 2px rgba(17, 17, 17, 0.03);
  }
  div[data-testid="stMetricLabel"] {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #6E6A63;
  }
  div[data-testid="stMetricValue"] {
    font-size: 1.5rem;
    font-weight: 500;
    color: #111111;
  }

  /* Refined pill/rounded buttons */
  .stButton > button {
    border-radius: 10px;
    border: 1px solid #DCD8D0;
    background-color: #FFFFFF;
    color: #111111;
    font-weight: 500;
    padding: 0.55rem 1rem;
    transition: all 0.15s ease;
  }
  .stButton > button:hover {
    border-color: #1B4332;
    color: #1B4332;
    background-color: #F7F6F2;
  }
  .stButton > button[kind="primary"] {
    background-color: #1B4332;
    color: #FAF9F6;
    border: 1px solid #1B4332;
  }
  .stButton > button[kind="primary"]:hover {
    background-color: #143326;
    color: #FFFFFF;
  }

  /* Clean text area & containers */
  textarea {
    border-radius: 10px !important;
    border: 1px solid #DCD8D0 !important;
    background-color: #FFFFFF !important;
  }
  section[data-testid="stSidebar"] {
    border-right: 1px solid #E5E2DC;
  }
</style>
""", unsafe_allow_html=True)

EXAMPLES = [
    ("Tech Cap ≤ 15%", "Cap Technology at 15% and keep turnover under 20%"),
    ("Exclude XOM · Bonds ≥ 35%", "Exclude XOM and increase Fixed Income to at least 35%"),
    ("5% Position & Turnover Stress", "Cut volatility with max 5% per position and 5% turnover"),
]
OBSIDIAN, FOREST = "#1D1D1F", "#1B4332"
DEFAULT_PORTFOLIO = Path(__file__).parent / "data" / "default_portfolio.json"


@st.cache_data(ttl=3600, show_spinner="Fetching live market data...")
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


def sidebar() -> tuple[float, float, bool, "st.delta_generator.DeltaGenerator"]:
    with st.sidebar:
        st.markdown("### Mandate Settings")
        value_slot = st.empty()
        st.markdown("")
        risk = st.slider("Risk aversion (λ)", 0.1, 20.0, 1.0, 0.1, key="risk",
                         help="Higher values penalize portfolio variance more strongly.")
        tc = st.number_input("Transaction cost (bps)", 0.0, 200.0, 10.0, 1.0, key="tc")
        st.divider()
        offline = st.checkbox("Demo mode (synthetic data)", key="offline",
                              help="Uses simulated returns instead of live market data.")
        up = st.file_uploader("Custom portfolio (.json)", type="json")
        if up is not None:
            try:
                raw = up.getvalue().decode()
                _portfolio_from_json(raw)
                st.session_state["custom_portfolio"] = raw
            except Exception as e:
                st.error(f"Invalid portfolio file: {e}")
        if st.button("Reset to Default", use_container_width=True):
            for k in ("custom_portfolio", "result", "memo", "parsed"):
                st.session_state.pop(k, None)
            st.rerun()
    return risk, tc, offline, value_slot


def _fmt(v: float, kind: str) -> str:
    return {"pct": f"{v:.2%}", "num": f"{v:.2f}", "usd": f"${v:,.0f}"}[kind]


def metrics_table(r: RebalanceResult) -> pd.DataFrame:
    a, b = r.pre_metrics, r.post_metrics
    rows = [
        ("Annualized volatility", a.annualized_volatility, b.annualized_volatility, "pct"),
        ("Sharpe ratio", a.sharpe_ratio, b.sharpe_ratio, "num"),
        ("95% VaR (1-day)", a.var_95, b.var_95, "pct"),
        ("95% CVaR (1-day)", a.cvar_95, b.cvar_95, "pct"),
        ("Tracking error", a.tracking_error, b.tracking_error, "pct"),
        ("Top-5 concentration", a.top_5_concentration, b.top_5_concentration, "pct"),
    ]
    out = []
    for name, x, y, kind in rows:
        d = y - x
        arrow = "▲" if d > 1e-12 else "▼" if d < -1e-12 else "•"
        out.append({"Metric": name, "Pre-trade": _fmt(x, kind), "Post-trade": _fmt(y, kind),
                    "Change": f"{arrow} {d:+.2%}" if kind == "pct" else f"{arrow} {d:+.2f}"})
    out.append({"Metric": "One-way turnover", "Pre-trade": "—", "Post-trade": _fmt(r.one_way_turnover, "pct"), "Change": ""})
    out.append({"Metric": "Est. transaction cost", "Pre-trade": "—", "Post-trade": _fmt(r.estimated_tc_usd, "usd"), "Change": ""})
    return pd.DataFrame(out)


def grouped_bar(title: str, pre: dict[str, float], post: dict[str, float] | None = None) -> go.Figure:
    keys = sorted(set(pre) | set(post or {}))
    bars = [go.Bar(name="Current" if not post else "Pre-trade", x=keys, y=[pre.get(k, 0) for k in keys],
                   marker_color=OBSIDIAN, marker_line_width=0)]
    if post:
        bars.append(go.Bar(name="Post-trade", x=keys, y=[post.get(k, 0) for k in keys],
                           marker_color=FOREST, marker_line_width=0))
    fig = go.Figure(bars)
    fig.update_layout(
        title=dict(text=title, font=dict(family="Newsreader, Georgia, serif", size=18, color="#111111")),
        barmode="group",
        bargap=0.28,
        yaxis_tickformat=".0%",
        height=340,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color="#4A4741", size=12),
        xaxis=dict(showgrid=False, linecolor="#E5E2DC"),
        yaxis=dict(gridcolor="#F0EDE6", zerolinecolor="#E5E2DC"),
        margin=dict(t=48, b=16, l=16, r=16),
        legend=dict(orientation="h", y=-0.22, x=0),
    )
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
    cap = r.constraints_applied.max_turnover if r.constraints_applied else float("nan")
    d = r.diagnostics
    need = d.get("all_but_turnover")
    rows = [{"Scenario": "Requested turnover cap", "Minimum turnover needed": f"{cap:.2%}", "Feasible": "—"},
            {"Scenario": "All requested constraints", "Minimum turnover needed":
             "Impossible at any turnover" if need is None else f"{need:.2%}",
             "Feasible": "Yes" if need is not None and need <= cap else "No"}]
    for key, label in _GROUP_LABELS.items():
        if f"without_{key}" in d:
            v = d[f"without_{key}"]
            rows.append({"Scenario": f"Relax {label}",
                         "Minimum turnover needed": "Still impossible" if v is None else f"{v:.2%}",
                         "Feasible": "Yes" if v is not None and v <= cap else "No"})
    return pd.DataFrame(rows)


def show_infeasible(r: RebalanceResult) -> None:
    st.error("**No feasible rebalance under these constraints.** No trades are proposed.")
    st.write(r.infeasibility_reason)
    c_left, c_right = st.columns([1.3, 1], gap="large")
    with c_left:
        st.subheader("Constraint Diagnostics")
        st.dataframe(diagnostics_df(r), hide_index=True, use_container_width=True)
    with c_right:
        st.subheader("Recommended Relaxations")
        tips = relaxation_suggestions(r)
        if tips:
            st.markdown("\n".join(f"- {t[0].upper() + t[1:]}" for t in tips))
        else:
            st.write("No single relaxation restores feasibility; revisit the mandate as a whole.")


def show_result(r: RebalanceResult, memo: str) -> None:
    with st.container(border=True):
        st.subheader("Fiduciary Rationale")
        st.write(memo)
    if r.status == "INFEASIBLE":
        show_infeasible(r)
        return
    if r.max_constraint_violation > 1e-4:
        st.info(f"Whole-share rounding leaves the tightest constraint within {r.max_constraint_violation * 1e4:.1f} bp.")

    st.subheader("Risk & Exposure Comparison")
    st.dataframe(metrics_table(r), hide_index=True, use_container_width=True)
    c1, c2 = st.columns(2, gap="large")
    a, b = r.pre_metrics, r.post_metrics
    with c1:
        with st.container(border=True):
            st.plotly_chart(grouped_bar("Sector Exposure", a.sector_exposures, b.sector_exposures), use_container_width=True)
    with c2:
        with st.container(border=True):
            st.plotly_chart(grouped_bar("Asset Class Allocation", a.asset_class_exposures, b.asset_class_exposures), use_container_width=True)

    st.subheader("Execution Schedule")
    if not r.trades:
        st.write("No trades required.")
        return
    df = trades_df(r)
    show = df.copy()
    show["Price"] = show["Price"].map("${:,.2f}".format)
    show["Notional (USD)"] = show["Notional (USD)"].map("${:,.0f}".format)
    for col in ("Weight before", "Weight after", "Δ weight"):
        show[col] = show[col].map("{:.2%}".format)
    st.dataframe(show, hide_index=True, use_container_width=True)
    st.download_button("Export Execution CSV", df.to_csv(index=False), "trade_list.csv", "text/csv")
    st.caption(f"Residual cash after whole-share rounding: ${r.cash_residual_usd:,.0f}. "
               "Figures are model estimates from historical data, not guarantees.")


def show_baseline_overview(portfolio: Portfolio, md: MarketData, w0, total: float) -> None:
    m = compute_metrics(w0, md, portfolio)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Assets", f"${total:,.0f}")
    k2.metric("Volatility (Ann.)", f"{m.annualized_volatility:.2%}")
    k3.metric("Sharpe Ratio", f"{m.sharpe_ratio:.2f}")
    k4.metric("95% 1-Day CVaR", f"{m.cvar_95:.2%}")
    k5.metric(f"Tracking Error ({portfolio.benchmark})", f"{m.tracking_error:.2%}")

    st.markdown("")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.plotly_chart(grouped_bar("Current Sector Exposure", m.sector_exposures), use_container_width=True)
    with c2:
        with st.container(border=True):
            st.plotly_chart(grouped_bar("Current Asset Class Allocation", m.asset_class_exposures), use_container_width=True)

    with st.expander(f"Holdings Ledger ({len(portfolio.tickers)} positions)", expanded=False):
        pos = portfolio.positions.loc[md.tickers].copy()
        prices = md.prices.loc[md.tickers]
        pos["Price"] = prices.map("${:,.2f}".format)
        pos["Market Value"] = (pos["shares"] * prices).map("${:,.0f}".format)
        pos["Weight"] = [f"{w:.2%}" for w in w0]
        st.dataframe(
            pos.reset_index()[["ticker", "name", "asset_class", "sector", "shares", "Price", "Market Value", "Weight"]],
            hide_index=True,
            use_container_width=True,
        )


def main() -> None:
    st.title("Portfolio Rebalancer")
    st.caption("Natural-language mandate parsing · Ledoit-Wolf shrinkage & convex optimization · Number-grounded fiduciary rationale")

    pj = _portfolio_json()
    portfolio = _portfolio_from_json(pj)
    risk, tc, offline, value_slot = sidebar()
    try:
        md = _synthetic(pj) if offline else _live(pj)
    except Exception as e:
        st.error(f"Could not load live market data: {e}")
        st.info("Enable **Demo mode** in the sidebar to run with simulated market data.")
        return
    if md.source == "synthetic":
        st.warning("**DEMO DATA.** Returns are simulated, not real market data. Do not act on these results.")
    w0, total = current_weights(portfolio, md)
    value_slot.metric("Portfolio Value", f"${total:,.0f}")

    with st.container(border=True):
        st.caption("PRESET MANDATES")
        cols = st.columns(len(EXAMPLES))
        for col, (label, full_prompt) in zip(cols, EXAMPLES):
            if col.button(label, use_container_width=True):
                st.session_state["prompt"] = full_prompt
        prompt = st.text_area("Client Mandate", key="prompt", height=84,
                              placeholder="e.g. Cap Technology at 15% and keep turnover under 20%")
        c_left, c_right = st.columns([3.2, 1])
        with c_left:
            manual = st.checkbox("Skip AI parsing: enter constraints as JSON", key="manual")
        manual_json = ""
        if manual:
            manual_json = st.text_area("Constraints JSON", height=140, key="manual_json",
                                       value=RebalanceConstraints().model_dump_json(indent=2))
        with c_right:
            run_clicked = st.button("Run Rebalance", type="primary", use_container_width=True,
                                    disabled=not (prompt.strip() or manual))

    if run_clicked:
        try:
            sectors = sorted(portfolio.positions["sector"].unique())
            if manual:
                parsed = RebalanceConstraints.model_validate_json(manual_json)
            else:
                with st.spinner("Interpreting mandate..."):
                    parsed = parse_constraints(prompt, sectors, portfolio.tickers)
            merged = parsed.model_dump()
            if "risk_aversion" not in parsed.model_fields_set:
                merged["risk_aversion"] = risk
            if "transaction_cost_bps" not in parsed.model_fields_set:
                merged["transaction_cost_bps"] = tc
            constraints = RebalanceConstraints(**merged)
            with st.spinner("Solving convex optimization..."):
                result = rebalance(portfolio, md, constraints)
            with st.spinner("Drafting fiduciary rationale..."):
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
        with st.expander("Validated Constraint Schema", expanded=False):
            st.json(json.loads(st.session_state["parsed"].model_dump_json()))
        show_result(st.session_state["result"], st.session_state["memo"])
    else:
        st.markdown("")
        show_baseline_overview(portfolio, md, w0, total)


main()
