"""Conversational Portfolio Rebalancer (Streamlit). Run: streamlit run app.py"""
from __future__ import annotations

import copy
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

EXAMPLES = [
    ("Reduce Tech Exposure", "Cap Technology at 15% and keep turnover under 20%",
     "Limits tech stocks to 15% of the portfolio while keeping trading activity low."),
    ("More Bonds, No Exxon", "Exclude XOM and increase Fixed Income to at least 35%",
     "Sells all Exxon Mobil shares and shifts at least 35% into bonds."),
    ("Test an Impossible Goal", "Cut volatility with max 5% per position and 5% turnover",
     "Shows how the engine explains conflicting rules and suggests fixes."),
]

FX_FROM_USD = {"USD": 1.0, "CHF": 0.88, "EUR": 0.92}
CURRENCY_PREFIX = {"USD": "$", "CHF": "CHF ", "EUR": "€"}

LIFE_STAGES = {
    "Starter / Teen (~$10k)": 10_000,
    "Everyday Saver (~$50k)": 50_000,
    "Retirement (~$250k)": 250_000,
    "Private Bank (~$572k)": 572_000,
}

OBSIDIAN, FOREST = "#1D1D1F", "#1B4332"
DEFAULT_PORTFOLIO = Path(__file__).parent / "data" / "default_portfolio.json"


def _inject_css(large_text: bool) -> None:
    base_size = "18px" if large_text else "15px"
    metric_val = "1.75rem" if large_text else "1.45rem"
    desc_size = "0.98rem" if large_text else "0.84rem"
    st.markdown(f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500&family=Inter:wght@400;500;600&display=swap');

      html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        font-size: {base_size};
      }}
      h1, h2, h3 {{
        font-family: 'Newsreader', Georgia, serif !important;
        font-weight: 500 !important;
        letter-spacing: -0.02em;
        color: #111111;
      }}
      .block-container {{ padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1180px; }}

      div[data-testid="stMetric"] {{
        background: #FFFFFF;
        border: 1px solid #E5E2DC;
        border-radius: 14px;
        padding: 16px 20px;
        box-shadow: 0 1px 3px rgba(17, 17, 17, 0.03);
      }}
      div[data-testid="stMetricLabel"] {{
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #6E6A63;
      }}
      div[data-testid="stMetricValue"] {{
        font-size: {metric_val};
        font-weight: 500;
        color: #111111;
      }}

      .trust-pill {{
        display: inline-block;
        background: #F3F1EC;
        border: 1px solid #E5E2DC;
        border-radius: 999px;
        padding: 6px 14px;
        font-size: 0.8rem;
        color: #4A4741;
        margin-bottom: 1rem;
      }}

      .step-card {{
        background: #FFFFFF;
        border: 1px solid #E5E2DC;
        border-radius: 12px;
        padding: 14px 18px;
        height: 100%;
      }}
      .step-num {{
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #1B4332;
        margin-bottom: 4px;
      }}
      .step-title {{ font-weight: 600; font-size: 1rem; color: #111111; margin-bottom: 3px; }}
      .step-desc {{ font-size: {desc_size}; color: #5C5852; line-height: 1.45; }}

      .stButton > button {{
        border-radius: 10px;
        border: 1px solid #DCD8D0;
        background-color: #FFFFFF;
        color: #111111;
        font-weight: 500;
        padding: 0.6rem 1rem;
        transition: all 0.15s ease;
      }}
      .stButton > button:hover {{
        border-color: #1B4332;
        color: #1B4332;
        background-color: #F7F6F2;
      }}
      .stButton > button[kind="primary"] {{
        background-color: #1B4332;
        color: #FAF9F6;
        border: 1px solid #1B4332;
      }}
      .stButton > button[kind="primary"]:hover {{
        background-color: #143326;
        color: #FFFFFF;
      }}
      textarea {{
        border-radius: 12px !important;
        border: 1px solid #DCD8D0 !important;
        background-color: #FFFFFF !important;
      }}
      section[data-testid="stSidebar"] {{ border-right: 1px solid #E5E2DC; }}
    </style>
    """, unsafe_allow_html=True)


def _scale_portfolio_json(base_raw: str, target_usd: float, profile_name: str) -> str:
    """Scale share counts to match a life-stage budget while keeping all tickers active."""
    data = copy.deepcopy(json.loads(base_raw))
    ratio = target_usd / 572_000.0

    # Mild allocation tilt for Retirement (more bonds/gold, less volatile tech)
    tilt = {}
    if "Retirement" in profile_name:
        tilt = {"NVDA": 0.45, "QQQ": 0.5, "AGG": 1.6, "TLT": 1.5, "LQD": 1.5, "SHY": 1.6, "GLD": 1.3}

    for pos in data.get("positions", []):
        factor = ratio * tilt.get(pos["ticker"], 1.0)
        pos["shares"] = max(1, int(round(pos["shares"] * factor)))
    return json.dumps(data)


@st.cache_data(ttl=3600, show_spinner="Loading latest market prices...")
def _live(portfolio_json: str) -> MarketData:
    return load_market_data(_portfolio_from_json(portfolio_json))


@st.cache_data(show_spinner=False)
def _synthetic(portfolio_json: str) -> MarketData:
    return synthetic_market_data(_portfolio_from_json(portfolio_json))


def _portfolio_from_json(raw: str) -> Portfolio:
    d = json.loads(raw)
    return Portfolio(pd.DataFrame(d["positions"]).set_index("ticker"), d.get("benchmark", "VT"))


def _base_portfolio_raw() -> str:
    return DEFAULT_PORTFOLIO.read_text()


def _portfolio_json(profile_name: str, target_usd: float) -> str:
    if "custom_portfolio" in st.session_state:
        return st.session_state["custom_portfolio"]
    return _scale_portfolio_json(_base_portfolio_raw(), target_usd, profile_name)


def _money(usd_amount: float, currency: str, decimals: int = 0) -> str:
    converted = usd_amount * FX_FROM_USD.get(currency, 1.0)
    prefix = CURRENCY_PREFIX.get(currency, "$")
    if decimals == 0:
        return f"{prefix}{converted:,.0f}"
    return f"{prefix}{converted:,.{decimals}f}"


def _latest_price_date(md: MarketData) -> str:
    try:
        if hasattr(md, "returns") and len(md.returns) > 0:
            return pd.Timestamp(md.returns.index[-1]).strftime("%b %d, %Y")
    except Exception:
        pass
    return "latest close"


def sidebar(quant_mode: bool) -> tuple[float, float, bool, str, str, float, "st.delta_generator.DeltaGenerator"]:
    with st.sidebar:
        st.markdown("### Your Starting Point")
        value_slot = st.empty()
        currency = st.selectbox("Currency", ["USD", "CHF", "EUR"], index=0, key="currency")

        profile = st.selectbox(
            "Life-stage profile",
            list(LIFE_STAGES.keys()),
            index=1,  # Default to Everyday Saver (~$50k) so it feels approachable
            key="life_stage",
            disabled="custom_portfolio" in st.session_state,
            help="Pick a starting size that matches your stage, or upload/edit your own holdings.",
        )
        default_target = LIFE_STAGES[profile]
        target_usd = st.number_input(
            "Custom starting budget (USD)",
            min_value=5_000,
            max_value=5_000_000,
            value=default_target,
            step=5_000,
            disabled="custom_portfolio" in st.session_state,
            help="Automatically scales share counts to approximate your budget (whole-share minimums apply).",
        )

        st.divider()
        st.markdown("### Preferences")
        risk_label = "Risk aversion (λ)" if quant_mode else "Safety dial (higher = calmer)"
        risk = st.slider(
            risk_label, 0.1, 20.0, 1.0, 0.1, key="risk",
            help="1.0 = balanced growth. 5.0+ = prioritizes smaller price swings.",
        )
        tc_label = "Transaction cost (bps)" if quant_mode else "Estimated broker fee (bps)"
        tc = st.number_input(
            tc_label, 0.0, 200.0, 10.0, 1.0, key="tc",
            help="10 bps = 0.10% fee per trade.",
        )

        with st.expander("Upload / Export Portfolio (.json)", expanded=False):
            up = st.file_uploader("Upload your portfolio (.json)", type="json")
            if up is not None:
                try:
                    raw = up.getvalue().decode()
                    _portfolio_from_json(raw)
                    st.session_state["custom_portfolio"] = raw
                    st.session_state.pop("result", None)
                except Exception as e:
                    st.error(f"Invalid portfolio file: {e}")

            st.download_button(
                "Download Current Portfolio (.json)",
                _portfolio_json(profile, float(target_usd)),
                file_name="portfolio.json",
                mime="application/json",
                use_container_width=True,
            )
            offline = st.checkbox("Offline demo mode (simulated prices)", key="offline")

        if st.button("Reset Everything", use_container_width=True):
            for k in ("custom_portfolio", "result", "memo", "parsed", "prompt"):
                st.session_state.pop(k, None)
            st.rerun()

    return risk, tc, offline, currency, profile, float(target_usd), value_slot


def _fmt(v: float, kind: str, currency: str) -> str:
    if kind == "pct":
        return f"{v:.2%}"
    if kind == "num":
        return f"{v:.2f}"
    return _money(v, currency, decimals=0)


def metrics_table(r: RebalanceResult, currency: str, quant_mode: bool) -> pd.DataFrame:
    a, b = r.pre_metrics, r.post_metrics
    rows = [
        ("Annualized volatility", "Expected yearly price swing", a.annualized_volatility, b.annualized_volatility, "pct"),
        ("Top-5 concentration", "Share held in the 5 largest positions", a.top_5_concentration, b.top_5_concentration, "pct"),
    ]
    if quant_mode:
        rows.extend([
            ("Sharpe ratio", "Return earned per unit of risk", a.sharpe_ratio, b.sharpe_ratio, "num"),
            ("95% VaR (1-day)", "Typical worst-day loss (95% confidence)", a.var_95, b.var_95, "pct"),
            ("95% CVaR (1-day)", "Average loss on the worst 5% of days", a.cvar_95, b.cvar_95, "pct"),
            ("Tracking error", "How closely it follows the benchmark", a.tracking_error, b.tracking_error, "pct"),
        ])
    out = []
    for name, desc, x, y, kind in rows:
        d = y - x
        arrow = "▲" if d > 1e-12 else "▼" if d < -1e-12 else "•"
        out.append({
            "Metric": name,
            "What it means": desc,
            "Before": _fmt(x, kind, currency),
            "After": _fmt(y, kind, currency),
            "Change": f"{arrow} {d:+.2%}" if kind == "pct" else f"{arrow} {d:+.2f}",
        })
    out.append({"Metric": "Portfolio traded", "What it means": "One-way turnover",
                "Before": "—", "After": _fmt(r.one_way_turnover, "pct", currency), "Change": ""})
    out.append({"Metric": "Est. trading fees", "What it means": "Estimated brokerage/spread costs",
                "Before": "—", "After": _fmt(r.estimated_tc_usd, "usd", currency), "Change": ""})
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


def trades_df(r: RebalanceResult, currency: str) -> pd.DataFrame:
    fx = FX_FROM_USD.get(currency, 1.0)
    return pd.DataFrame([{
        "Ticker": t.ticker,
        "Action": "Buy" if t.action == "BUY" else "Sell",
        "Shares": t.shares,
        f"Price ({currency})": t.price * fx,
        f"Trade Value ({currency})": t.notional_usd * fx,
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
    st.info("**These goals pull in opposite directions**, so no trades were generated. Here is the smallest tweak that makes them work:")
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
            st.write("Try loosening two rules slightly at the same time.")


def show_result(r: RebalanceResult, memo: str, currency: str, total: float, quant_mode: bool) -> None:
    with st.container(border=True):
        st.caption("PLAIN-ENGLISH SUMMARY")
        st.write(memo)

    if r.status == "INFEASIBLE":
        show_infeasible(r)
        return

    a, b = r.pre_metrics, r.post_metrics
    swing_before = total * a.annualized_volatility
    swing_after = total * b.annualized_volatility
    swing_diff = swing_after - swing_before

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Trades Needed", f"{len(r.trades)} orders", f"{r.one_way_turnover:.1%} of portfolio")
    if quant_mode:
        k2.metric("Annual Volatility", f"{b.annualized_volatility:.2%}", f"{b.annualized_volatility - a.annualized_volatility:+.2%}", delta_color="inverse")
        k3.metric("Sharpe Ratio", f"{b.sharpe_ratio:.2f}", f"{b.sharpe_ratio - a.sharpe_ratio:+.2f}")
    else:
        k2.metric("Typical Yearly Swing", f"±{_money(swing_after, currency)}", f"{_money(swing_diff, currency)}/yr", delta_color="inverse")
        k3.metric("Top-5 Concentration", f"{b.top_5_concentration:.1%}", f"{b.top_5_concentration - a.top_5_concentration:+.1%}", delta_color="inverse")
    k4.metric("Est. Trading Fees", _money(r.estimated_tc_usd, currency), f"{_money(r.cash_residual_usd, currency)} cash left")

    st.markdown("")
    tab_names = [f"1. Trade Plan ({len(r.trades)} orders)", "2. Before vs. After Charts", "3. Risk Breakdown"]
    if quant_mode:
        tab_names.append("4. Technical Schema")
    tabs = st.tabs(tab_names)

    with tabs[0]:
        if not r.trades:
            st.info("Your portfolio already satisfies every rule—no trades are needed.")
        else:
            df = trades_df(r, currency)
            show = df.copy()
            prefix = CURRENCY_PREFIX.get(currency, "$")
            show[f"Price ({currency})"] = show[f"Price ({currency})"].map(f"{prefix}{{:,.2f}}".format)
            show[f"Trade Value ({currency})"] = show[f"Trade Value ({currency})"].map(f"{prefix}{{:,.0f}}".format)
            for col in ("Weight Before", "Weight After", "Change"):
                show[col] = show[col].map("{:.2%}".format)
            st.dataframe(show, hide_index=True, use_container_width=True)
            st.download_button("Download Trade Plan (CSV)", df.to_csv(index=False), "trade_list.csv", "text/csv")

    with tabs[1]:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            with st.container(border=True):
                st.plotly_chart(grouped_bar("Sector Mix (Before vs. After)", a.sector_exposures, b.sector_exposures), use_container_width=True)
        with c2:
            with st.container(border=True):
                st.plotly_chart(grouped_bar("Stocks vs. Bonds (Before vs. After)", a.asset_class_exposures, b.asset_class_exposures), use_container_width=True)

    with tabs[2]:
        st.dataframe(metrics_table(r, currency, quant_mode), hide_index=True, use_container_width=True)
        st.caption("All figures are model estimates from 2 years of historical daily returns, not future guarantees.")

    if quant_mode:
        with tabs[3]:
            st.write("Exact mathematical constraints translated from your prompt:")
            st.json(json.loads(st.session_state["parsed"].model_dump_json()))


def show_baseline_overview(portfolio: Portfolio, md: MarketData, w0, total: float, currency: str, profile: str, raw_json: str, quant_mode: bool) -> None:
    source_label = "custom portfolio" if "custom_portfolio" in st.session_state else profile
    st.subheader(f"Your Current Portfolio · {source_label}")

    m = compute_metrics(w0, md, portfolio)
    yearly_swing = total * m.annualized_volatility

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Value", _money(total, currency))
    if quant_mode:
        k2.metric("Annual Volatility", f"{m.annualized_volatility:.2%}")
        k3.metric("Sharpe Ratio", f"{m.sharpe_ratio:.2f}")
        k4.metric("95% 1-Day CVaR", f"{m.cvar_95:.2%}")
    else:
        k2.metric("Typical Yearly Swing", f"±{_money(yearly_swing, currency)}", f"{m.annualized_volatility:.1%} volatility", delta_color="off")
        k3.metric("Top-5 Holdings Share", f"{m.top_5_concentration:.1%}")
        k4.metric("Total Positions", f"{len(portfolio.tickers)} holdings")

    st.markdown("")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.plotly_chart(grouped_bar("Where Your Money Is Invested (Sectors)", m.sector_exposures), use_container_width=True)
    with c2:
        with st.container(border=True):
            st.plotly_chart(grouped_bar("Stocks vs. Bonds vs. Alternatives", m.asset_class_exposures), use_container_width=True)

    with st.expander(f"Edit Share Counts Directly ({len(portfolio.tickers)} holdings)", expanded=False):
        st.caption("Change any share count below and click **Apply Share Changes**—no JSON needed.")
        fx = FX_FROM_USD.get(currency, 1.0)
        prefix = CURRENCY_PREFIX.get(currency, "$")
        pos = portfolio.positions.loc[md.tickers].copy()
        prices = md.prices.loc[md.tickers] * fx
        edit_df = pos.reset_index()[["ticker", "name", "asset_class", "sector", "shares"]].copy()
        edit_df["Price"] = prices.map(f"{prefix}{{:,.2f}}".format).values
        edit_df["Value"] = (pos["shares"] * prices).map(f"{prefix}{{:,.0f}}".format).values
        edit_df["Share"] = [f"{w:.2%}" for w in w0]

        edited = st.data_editor(
            edit_df,
            hide_index=True,
            use_container_width=True,
            disabled=["ticker", "name", "asset_class", "sector", "Price", "Value", "Share"],
            column_config={"shares": st.column_config.NumberColumn("Shares", min_value=0, step=1)},
            key="holdings_editor",
        )
        if st.button("Apply Share Changes", type="secondary"):
            parsed_json = json.loads(raw_json)
            new_shares = dict(zip(edited["ticker"], edited["shares"]))
            for item in parsed_json["positions"]:
                if item["ticker"] in new_shares:
                    item["shares"] = int(new_shares[item["ticker"]])
            st.session_state["custom_portfolio"] = json.dumps(parsed_json)
            st.session_state.pop("result", None)
            st.rerun()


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
        with st.spinner("2/3 · Calculating exact trades..."):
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
        st.info("No API key? Switch to **Quant Mode** and use **JSON mode** to test without AI.")


def main() -> None:
    # Top accessibility & mode bar
    h_left, h_right1, h_right2 = st.columns([3, 1.1, 1.1])
    with h_left:
        st.title("Portfolio Rebalancer")
    with h_right1:
        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        quant_mode = st.toggle("Quant Mode", value=False, help="Show institutional risk metrics & JSON schema.")
    with h_right2:
        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        large_text = st.toggle("Large Text", value=False, help="Increase font size for easier reading.")

    _inject_css(large_text)

    risk, tc, offline, currency, profile, target_usd, value_slot = sidebar(quant_mode)
    pj = _portfolio_json(profile, target_usd)
    portfolio = _portfolio_from_json(pj)
    try:
        md = _synthetic(pj) if offline else _live(pj)
    except Exception as e:
        st.error(f"Could not load live market data: {e}")
        st.info("Open **Upload / Export Portfolio** in the sidebar and tick **Offline demo mode**.")
        return

    w0, total = current_weights(portfolio, md)
    value_slot.metric("Total Portfolio Value", _money(total, currency))

    price_date = "Simulated demo data" if md.source == "synthetic" else f"Live prices as of {_latest_price_date(md)}"
    st.markdown(
        f'<div class="trust-pill">❖ {price_date}  ·  Every number is calculated by a mathematical solver  ·  AI only reads your goal & explains the result</div>',
        unsafe_allow_html=True,
    )

    s1, s2, s3 = st.columns(3, gap="medium")
    with s1:
        st.markdown('<div class="step-card"><div class="step-num">Step 1</div><div class="step-title">Choose your starting size</div><div class="step-desc">Pick a life-stage profile in the sidebar or edit share counts below.</div></div>', unsafe_allow_html=True)
    with s2:
        st.markdown('<div class="step-card"><div class="step-num">Step 2</div><div class="step-title">State your goal in plain English</div><div class="step-desc">Click a one-click scenario or type your own rule—no finance jargon needed.</div></div>', unsafe_allow_html=True)
    with s3:
        st.markdown('<div class="step-card"><div class="step-num">Step 3</div><div class="step-title">Review trades in real money</div><div class="step-desc">See exact share trades, yearly dollar swings, and a plain-English summary.</div></div>', unsafe_allow_html=True)

    st.markdown("")
    auto_run_prompt: str | None = None
    with st.container(border=True):
        st.markdown("**Try a one-click scenario**")
        cols = st.columns(len(EXAMPLES), gap="medium")
        for col, (title, full_prompt, subtitle) in zip(cols, EXAMPLES):
            with col:
                if st.button(title, use_container_width=True, help=subtitle):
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
        manual = False
        manual_json = ""
        with c_left:
            if quant_mode:
                manual = st.checkbox("Skip AI parsing: enter rules as raw JSON", key="manual")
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
        show_result(st.session_state["result"], st.session_state["memo"], currency, total, quant_mode)
    else:
        st.markdown("")
        show_baseline_overview(portfolio, md, w0, total, currency, profile, pj, quant_mode)


main()
