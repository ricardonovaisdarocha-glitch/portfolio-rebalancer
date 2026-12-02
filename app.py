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
  .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1180px; }

  div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E5E2DC;
    border-radius: 14px;
    padding: 16px 20px;
    box-shadow: 0 1px 3px rgba(17, 17, 17, 0.03);
  }
  div[data-testid="stMetricLabel"] {
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #6E6A63;
  }
  div[data-testid="stMetricValue"] {
    font-size: 1.45rem;
    font-weight: 500;
    color: #111111;
  }

  .step-card {
    background: #FFFFFF;
    border: 1px solid #E5E2DC;
    border-radius: 12px;
    padding: 14px 18px;
    height: 100%;
  }
  .step-num {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #1B4332;
    margin-bottom: 4px;
  }
  .step-title { font-weight: 600; font-size: 0.95rem; color: #111111; margin-bottom: 3px; }
  .step-desc { font-size: 0.84rem; color: #5C5852; line-height: 1.4; }

  .stButton > button {
    border-radius: 10px;
    border: 1px solid #DCD8D0;
    background-color: #FFFFFF;
    color: #111111;
    font-weight: 500;
    padding: 0.6rem 1rem;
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
  textarea {
    border-radius: 12px !important;
    border: 1px solid #DCD8D0 !important;
    background-color: #FFFFFF !important;
  }
  section[data-testid="stSidebar"] { border-right: 1px solid #E5E2DC; }
</style>
""", unsafe_allow_html=True)

EXAMPLES = [
    ("Reduce Tech Exposure", "Cap Technology at 15% and keep turnover under 20%",
     "Limits tech stocks to 15% of the portfolio while keeping trading activity low."),
    ("More Bonds, No Exxon", "Exclude XOM and increase Fixed Income to at least 35%",
     "Sells all Exxon Mobil shares and shifts at least 35% into bonds."),
    ("Test an Impossible Goal", "Cut volatility with max 5% per position and 5% turnover",
     "Shows how the engine explains conflicting rules and suggests fixes."),
]
OBSIDIAN, FOREST = "#1D1D1F", "#1B4332"
DEFAULT_PORTFOLIO = Path(__file__).parent / "data" / "default_portfolio.json"


@st.cache_data(ttl=3600, show_spinner="Loading live market prices...")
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
        st.markdown("### Your Portfolio")
        value_slot = st.empty()
        st.caption("20 diversified ETFs & stocks benchmarked against global equities (VT).")
        st.divider()

        st.markdown("### Preferences")
        risk = st.slider(
            "Risk sensitivity (λ)", 0.1, 20.0, 1.0, 0.1, key="risk",
            help="Controls how aggressively the optimizer avoids price swings. 1.0 = balanced, 5.0+ = defensive.",
        )
        tc = st.number_input(
            "Trading fee (bps per trade)", 0.0, 200.0, 10.0, 1.0, key="tc",
            help="10 bps = 0.10% fee on each buy or sell trade.",
        )

        with st.expander("Advanced & Custom Data", expanded=False):
            offline = st.checkbox(
                "Offline demo mode (simulated prices)", key="offline",
                help="Use synthetic market data if live quotes are unavailable.",
            )
            up = st.file_uploader("Upload your own portfolio (.json)", type="json")
            if up is not None:
                try:
                    raw = up.getvalue().decode()
                    _portfolio_from_json(raw)
                    st.session_state["custom_portfolio"] = raw
                except Exception as e:
                    st.error(f"Invalid portfolio file: {e}")

        if st.button("Reset Everything", use_container_width=True):
            for k in ("custom_portfolio", "result", "memo", "parsed", "prompt"):
                st.session_state.pop(k, None)
            st.rerun()
    return risk, tc, offline, value_slot


def _fmt(v: float, kind: str) -> str:
    return {"pct": f"{v:.2%}", "num": f"{v:.2f}", "usd": f"${v:,.0f}"}[kind]


def metrics_table(r: RebalanceResult) -> pd.DataFrame:
    a, b = r.pre_metrics, r.post_metrics
    rows = [
        ("Annualized volatility", "Expected yearly price swing", a.annualized_volatility, b.annualized_volatility, "pct"),
        ("Sharpe ratio", "Return earned per unit of risk", a.sharpe_ratio, b.sharpe_ratio, "num"),
        ("95% VaR (1-day)", "Typical worst-day loss (95% confidence)", a.var_95, b.var_95, "pct"),
        ("95% CVaR (1-day)", "Average loss on the worst 5% of days", a.cvar_95, b.cvar_95, "pct"),
        ("Tracking error", "How closely it follows the benchmark", a.tracking_error, b.tracking_error, "pct"),
        ("Top-5 concentration", "Share held in the 5 largest positions", a.top_5_concentration, b.top_5_concentration, "pct"),
    ]
    out = []
    for name, desc, x, y, kind in rows:
        d = y - x
        arrow = "▲" if d > 1e-12 else "▼" if d < -1e-12 else "•"
        out.append({
            "Metric": name,
            "What it means": desc,
            "Before": _fmt(x, kind),
            "After": _fmt(y, kind),
            "Change": f"{arrow} {d:+.2%}" if kind == "pct" else f"{arrow} {d:+.2f}",
        })
    out.append({"Metric": "One-way turnover", "What it means": "Percentage of portfolio traded",
                "Before": "—", "After": _fmt(r.one_way_turnover, "pct"), "Change": ""})
    out.append({"Metric": "Est. transaction cost", "What it means": "Estimated brokerage/spread fees",
                "Before": "—", "After": _fmt(r.estimated_tc_usd, "usd"), "Change": ""})
    return pd.DataFrame(out)


def grouped_bar(title: str, pre: dict[str, float], post: dict[str, float] | None = None) -> go.Figure:
    keys = sorted(set(pre) | set(post or {}))
    bars = [go.Bar(name="Before" if post else "Current", x=keys, y=[pre.get(k, 0) for k in keys],
                   marker_color=OBSIDIAN, marker_line_width=0)]
    if post:
        bars.append(go.Bar(name="After Rebalance", x=keys, y=[post.get(k, 0) for k in keys],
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
        "Ticker": t.ticker,
        "Action": "Buy" if t.action == "BUY" else "Sell",
        "Shares": t.shares,
        "Price": t.price,
        "Trade Value": t.notional_usd,
        "Weight Before": t.weight_before,
        "Weight After": t.weight_after,
        "Change": t.weight_delta,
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
    rows = [{"Scenario": "Your requested trading limit", "Minimum trading needed": f"{cap:.2%}", "Works?": "—"},
            {"Scenario": "All requested rules combined", "Minimum trading needed":
             "Impossible at any trading level" if need is None else f"{need:.2%}",
             "Works?": "Yes" if need is not None and need <= cap else "No"}]
    for key, label in _GROUP_LABELS.items():
        if f"without_{key}" in d:
            v = d[f"without_{key}"]
            rows.append({"Scenario": f"If you relax the {label}",
                         "Minimum trading needed": "Still impossible" if v is None else f"{v:.2%}",
                         "Works?": "Yes" if v is not None and v <= cap else "No"})
    return pd.DataFrame(rows)


def show_infeasible(r: RebalanceResult) -> None:
    st.warning("**These rules conflict with each other**, so no trades were generated. Here is why and how to fix it:")
    st.write(r.infeasibility_reason)
    c_left, c_right = st.columns([1.3, 1], gap="large")
    with c_left:
        st.subheader("What Is Blocking the Rebalance?")
        st.dataframe(diagnostics_df(r), hide_index=True, use_container_width=True)
    with c_right:
        st.subheader("Easiest Ways to Make It Work")
        tips = relaxation_suggestions(r)
        if tips:
            st.markdown("\n".join(f"- {t[0].upper() + t[1:]}" for t in tips))
        else:
            st.write("No single adjustment resolves the conflict; try loosening two rules at once.")


def show_result(r: RebalanceResult, memo: str) -> None:
    with st.container(border=True):
        st.caption("ADVISOR SUMMARY")
        st.write(memo)

    if r.status == "INFEASIBLE":
        show_infeasible(r)
        return

    a, b = r.pre_metrics, r.post_metrics
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Trades Needed", f"{len(r.trades)} orders", f"{r.one_way_turnover:.1%} turnover")
    k2.metric("Annual Volatility", f"{b.annualized_volatility:.2%}", f"{b.annualized_volatility - a.annualized_volatility:+.2%}", delta_color="inverse")
    k3.metric("Sharpe Ratio", f"{b.sharpe_ratio:.2f}", f"{b.sharpe_ratio - a.sharpe_ratio:+.2f}")
    k4.metric("Est. Trading Fees", f"${r.estimated_tc_usd:,.0f}", f"${r.cash_residual_usd:,.0f} cash left")

    st.markdown("")
    tab_trades, tab_charts, tab_risk, tab_tech = st.tabs([
        f"1. Trade Plan ({len(r.trades)} orders)",
        "2. Before vs. After Charts",
        "3. Full Risk Breakdown",
        "4. Technical Rules Applied",
    ])

    with tab_trades:
        if not r.trades:
            st.info("Your portfolio already satisfies every rule—no trades are needed.")
        else:
            df = trades_df(r)
            show = df.copy()
            show["Price"] = show["Price"].map("${:,.2f}".format)
            show["Trade Value"] = show["Trade Value"].map("${:,.0f}".format)
            for col in ("Weight Before", "Weight After", "Change"):
                show[col] = show[col].map("{:.2%}".format)
            st.dataframe(show, hide_index=True, use_container_width=True)
            st.download_button("Download Trade Plan (CSV)", df.to_csv(index=False), "trade_list.csv", "text/csv")
        if r.max_constraint_violation > 1e-4:
            st.caption(f"Note: Whole-share rounding leaves the tightest rule within {r.max_constraint_violation * 1e4:.1f} bps.")

    with tab_charts:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            with st.container(border=True):
                st.plotly_chart(grouped_bar("Sector Mix (Before vs. After)", a.sector_exposures, b.sector_exposures), use_container_width=True)
        with c2:
            with st.container(border=True):
                st.plotly_chart(grouped_bar("Asset Classes (Before vs. After)", a.asset_class_exposures, b.asset_class_exposures), use_container_width=True)

    with tab_risk:
        st.dataframe(metrics_table(r), hide_index=True, use_container_width=True)
        st.caption("All risk figures are model estimates from 2 years of historical daily returns, not future guarantees.")

    with tab_tech:
        st.write("Exact mathematical constraints translated from your prompt:")
        st.json(json.loads(st.session_state["parsed"].model_dump_json()))


def show_baseline_overview(portfolio: Portfolio, md: MarketData, w0, total: float) -> None:
    st.subheader("Your Current Portfolio (Before Any Changes)")
    m = compute_metrics(w0, md, portfolio)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Value", f"${total:,.0f}")
    k2.metric("Annual Volatility", f"{m.annualized_volatility:.2%}")
    k3.metric("Sharpe Ratio", f"{m.sharpe_ratio:.2f}")
    k4.metric("Top-5 Holdings Share", f"{m.top_5_concentration:.1%}")

    st.markdown("")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.plotly_chart(grouped_bar("Where Your Money Is Invested (Sectors)", m.sector_exposures), use_container_width=True)
    with c2:
        with st.container(border=True):
            st.plotly_chart(grouped_bar("Stocks vs. Bonds vs. Alternatives", m.asset_class_exposures), use_container_width=True)

    with st.expander(f"See All {len(portfolio.tickers)} Current Holdings", expanded=False):
        pos = portfolio.positions.loc[md.tickers].copy()
        prices = md.prices.loc[md.tickers]
        pos["Price"] = prices.map("${:,.2f}".format)
        pos["Value"] = (pos["shares"] * prices).map("${:,.0f}".format)
        pos["Share"] = [f"{w:.2%}" for w in w0]
        st.dataframe(
            pos.reset_index()[["ticker", "name", "asset_class", "sector", "shares", "Price", "Value", "Share"]],
            hide_index=True,
            use_container_width=True,
        )


def _execute_rebalance(portfolio: Portfolio, md: MarketData, prompt: str, manual: bool, manual_json: str, risk: float, tc: float) -> None:
    try:
        sectors = sorted(portfolio.positions["sector"].unique())
        if manual:
            parsed = RebalanceConstraints.model_validate_json(manual_json)
        else:
            with st.spinner("1/3 · Understanding your goal..."):
                parsed = parse_constraints(prompt, sectors, portfolio.tickers)
        merged = parsed.model_dump()
        if "risk_aversion" not in parsed.model_fields_set:
            merged["risk_aversion"] = risk
        if "transaction_cost_bps" not in parsed.model_fields_set:
            merged["transaction_cost_bps"] = tc
        constraints = RebalanceConstraints(**merged)
        with st.spinner("2/3 · Calculating optimal trades..."):
            result = rebalance(portfolio, md, constraints)
        with st.spinner("3/3 · Writing plain-English summary..."):
            memo = generate_client_memo(result, prompt or "(constraints entered manually)")
        st.session_state.update(result=result, memo=memo, parsed=constraints)
    except (ConstraintParseError, ValueError) as e:
        st.session_state.pop("result", None)
        st.error(str(e))
    except RuntimeError as e:
        st.session_state.pop("result", None)
        st.error(str(e))
        st.info("No API key? Open **Advanced JSON mode** below to test without AI.")


def main() -> None:
    st.title("Portfolio Rebalancer")
    st.caption("Describe how you want to adjust your portfolio in plain English. An optimizer calculates the exact trades; AI explains the result.")

    # 3-step visual guide for first-time visitors
    s1, s2, s3 = st.columns(3, gap="medium")
    with s1:
        st.markdown('<div class="step-card"><div class="step-num">Step 1</div><div class="step-title">Pick or type a goal</div><div class="step-desc">Click a one-click scenario below or write your own rule in plain English.</div></div>', unsafe_allow_html=True)
    with s2:
        st.markdown('<div class="step-card"><div class="step-num">Step 2</div><div class="step-title">Optimizer solves the math</div><div class="step-desc">Convex optimization finds exact whole-share trades respecting every limit.</div></div>', unsafe_allow_html=True)
    with s3:
        st.markdown('<div class="step-card"><div class="step-num">Step 3</div><div class="step-title">Review trades & risk</div><div class="step-desc">Compare before-and-after risk, sector shifts, and a plain-English rationale.</div></div>', unsafe_allow_html=True)

    st.markdown("")
    pj = _portfolio_json()
    portfolio = _portfolio_from_json(pj)
    risk, tc, offline, value_slot = sidebar()
    try:
        md = _synthetic(pj) if offline else _live(pj)
    except Exception as e:
        st.error(f"Could not load live market data: {e}")
        st.info("Open **Advanced & Custom Data** in the sidebar and tick **Offline demo mode**.")
        return
    if md.source == "synthetic":
        st.warning("**Demo Mode Active:** Using simulated prices rather than live market quotes.")
    w0, total = current_weights(portfolio, md)
    value_slot.metric("Total Portfolio Value", f"${total:,.0f}")

    auto_run_prompt: str | None = None
    with st.container(border=True):
        st.markdown("**Try a one-click scenario**")
        cols = st.columns(len(EXAMPLES), gap="medium")
        for col, (title, full_prompt, subtitle) in zip(cols, EXAMPLES):
            with col:
                if st.button(f"{title}", use_container_width=True, help=subtitle):
                    st.session_state["prompt"] = full_prompt
                    auto_run_prompt = full_prompt
                st.caption(subtitle)

        st.markdown("")
        prompt = st.text_area(
            "Or write your own instructions",
            key="prompt",
            height=80,
            placeholder="Example: Cap Technology at 15%, sell all XOM, and keep turnover under 20%",
        )
        c_left, c_right = st.columns([3.2, 1])
        with c_left:
            manual = st.checkbox("Advanced: enter rules as raw JSON instead of plain English", key="manual")
        manual_json = ""
        if manual:
            manual_json = st.text_area("Constraints JSON", height=130, key="manual_json",
                                       value=RebalanceConstraints().model_dump_json(indent=2))
        with c_right:
            run_clicked = st.button("Rebalance Now", type="primary", use_container_width=True,
                                    disabled=not (prompt.strip() or manual))

    if auto_run_prompt is not None:
        _execute_rebalance(portfolio, md, auto_run_prompt, False, "", risk, tc)
    elif run_clicked:
        _execute_rebalance(portfolio, md, prompt, manual, manual_json, risk, tc)

    if "result" in st.session_state:
        st.markdown("")
        show_result(st.session_state["result"], st.session_state["memo"])
    else:
        st.markdown("")
        show_baseline_overview(portfolio, md, w0, total)


main()
