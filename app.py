"""Conversational Portfolio Rebalancer (Streamlit). Run: streamlit run app.py"""
from __future__ import annotations

import json
import math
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
    (
        "Steady Growth · Less Tech Risk",
        "Cap Technology at 15% and keep turnover under 20%",
        "Don't put too many eggs in tech stocks; keep changes small.",
    ),
    (
        "Safer Mix · No Oil Stocks",
        "Exclude XOM and increase Fixed Income to at least 35%",
        "Drop Exxon Mobil and add more bonds for a calmer ride.",
    ),
    (
        "Test Conflicting Rules",
        "Cut volatility with max 5% per position and 5% turnover",
        "See how the app catches impossible goals and suggests fixes.",
    ),
]

FX_FROM_USD = {"USD": 1.0, "CHF": 0.88, "EUR": 0.92}
CURRENCY_PREFIX = {"USD": "$", "CHF": "CHF ", "EUR": "€"}

BUDGET_PRESETS = {
    "First $10": 10.0,
    "Teen / Starter ($100)": 100.0,
    "Student ($1,000)": 1_000.0,
    "Everyday Saver ($25,000)": 25_000.0,
    "Retirement ($250,000)": 250_000.0,
}

OBSIDIAN, FOREST = "#1D1D1F", "#1B4332"
DEFAULT_PORTFOLIO = Path(__file__).parent / "data" / "default_portfolio.json"


def _inject_css(large_text: bool) -> None:
    base_size = "18px" if large_text else "15px"
    metric_val = "1.75rem" if large_text else "1.45rem"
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
      .block-container {{ padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1180px; }}

      .hero-banner {{
        background: linear-gradient(135deg, #132A1E 0%, #1B4332 60%, #24523E 100%);
        color: #FAF9F6;
        border-radius: 18px;
        padding: 28px 34px;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 30px rgba(20, 42, 30, 0.12);
        border: 1px solid rgba(200, 169, 110, 0.25);
      }}
      .hero-kicker {{
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.14em;
        color: #C8A96E;
        font-weight: 600;
        margin-bottom: 6px;
      }}
      .hero-title {{
        font-family: 'Newsreader', Georgia, serif;
        font-size: 2.35rem;
        font-weight: 500;
        line-height: 1.12;
        margin: 0 0 8px 0;
        color: #FAF9F6;
      }}
      .hero-sub {{
        font-size: 0.98rem;
        color: rgba(250, 249, 246, 0.86);
        max-width: 680px;
        line-height: 1.5;
        margin: 0;
      }}
      .hero-meta {{
        margin-top: 14px;
        font-size: 0.78rem;
        color: rgba(250, 249, 246, 0.72);
        letter-spacing: 0.02em;
      }}

      div[data-testid="stMetric"] {{
        background: #FFFFFF;
        border: 1px solid #E5E2DC;
        border-top: 3px solid #1B4332;
        border-radius: 14px;
        padding: 16px 20px;
        box-shadow: 0 2px 6px rgba(17, 17, 17, 0.03);
      }}
      div[data-testid="stMetricLabel"] {{
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #6E6A63;
      }}
      div[data-testid="stMetricValue"] {{
        font-size: {metric_val};
        font-weight: 500;
        color: #111111;
      }}

      .stButton > button {{
        border-radius: 10px;
        border: 1px solid #DCD8D0;
        background-color: #FFFFFF;
        color: #111111;
        font-weight: 500;
        padding: 0.65rem 1rem;
        transition: all 0.15s ease;
      }}
      .stButton > button:hover {{
        border-color: #1B4332;
        color: #1B4332;
        background-color: #F4F7F5;
      }}
      .stButton > button[kind="primary"] {{
        background-color: #1B4332;
        color: #FAF9F6;
        border: 1px solid #1B4332;
      }}
      .stButton > button[kind="primary"]:hover {{
        background-color: #132A1E;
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


def _portfolio_json() -> str:
    if "custom_portfolio" in st.session_state:
        return st.session_state["custom_portfolio"]
    return _base_portfolio_raw()


def _money(usd_amount: float, currency: str, force_cents: bool = False) -> str:
    converted = usd_amount * FX_FROM_USD.get(currency, 1.0)
    prefix = CURRENCY_PREFIX.get(currency, "$")
    sign = "-" if converted < 0 else ""
    val = abs(converted)
    if force_cents or val < 1_000:
        return f"{sign}{prefix}{val:,.2f}"
    return f"{sign}{prefix}{val:,.0f}"


def _prob_above(target_return: float, exp_return: float, vol: float) -> float:
    """Normal-distribution estimate of P(1-year return > target_return)."""
    if vol <= 1e-9:
        return 1.0 if exp_return > target_return else 0.0
    z = (target_return - exp_return) / (vol * math.sqrt(2.0))
    return 0.5 * (1.0 - math.erf(z))


def _latest_price_date(md: MarketData) -> str:
    try:
        if hasattr(md, "returns") and len(md.returns) > 0:
            return pd.Timestamp(md.returns.index[-1]).strftime("%b %d, %Y")
    except Exception:
        pass
    return "latest close"


def sidebar(quant_mode: bool) -> tuple[float, float, bool, str, float, float, "st.delta_generator.DeltaGenerator"]:
    with st.sidebar:
        st.markdown("### 1. Your Starting Budget")
        value_slot = st.empty()
        currency = st.selectbox("Currency", ["USD", "CHF", "EUR"], index=0, key="currency")

        preset = st.selectbox(
            "Quick preset",
            list(BUDGET_PRESETS.keys()),
            index=1,
            disabled="custom_portfolio" in st.session_state,
        )
        budget_usd = st.number_input(
            "Or enter any amount (USD)",
            min_value=10.0,
            max_value=5_000_000.0,
            value=BUDGET_PRESETS[preset],
            step=10.0,
            disabled="custom_portfolio" in st.session_state,
            help="Works from $10 up to $5M. Under $10,000 uses fractional dollar allocations.",
        )

        st.divider()
        st.markdown("### 2. Your Yearly Goal")
        target_yoy = st.slider(
            "Target yearly growth (%)", 2.0, 25.0, 15.0, 1.0,
            help="Used to calculate your realistic 1-year probability of hitting this return.",
        ) / 100.0

        risk_label = "Risk aversion (λ)" if quant_mode else "Calmness dial (higher = steadier)"
        risk = st.slider(
            risk_label, 0.1, 20.0, 1.0, 0.1, key="risk",
            help="1.0 = balanced growth. 5.0+ = avoids big ups and downs.",
        )
        tc_label = "Transaction cost (bps)" if quant_mode else "Broker fee (bps · 10 = 0.10%)"
        tc = st.number_input(tc_label, 0.0, 200.0, 10.0, 1.0, key="tc")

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
                "Download Sample JSON",
                _base_portfolio_raw(),
                file_name="portfolio.json",
                mime="application/json",
                use_container_width=True,
            )
            offline = st.checkbox("Offline demo mode (simulated prices)", key="offline")

        if st.button("Reset Everything", use_container_width=True):
            for k in ("custom_portfolio", "result", "memo", "parsed", "prompt"):
                st.session_state.pop(k, None)
            st.rerun()

    return risk, tc, offline, currency, float(budget_usd), target_yoy, value_slot


def _fmt(v: float, kind: str, currency: str) -> str:
    if kind == "pct":
        return f"{v:.2%}"
    if kind == "num":
        return f"{v:.2f}"
    return _money(v, currency)


def metrics_table(r: RebalanceResult, currency: str, scale: float, quant_mode: bool) -> pd.DataFrame:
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
                "Before": "—", "After": _money(r.estimated_tc_usd * scale, currency, force_cents=True), "Change": ""})
    return pd.DataFrame(out)


def grouped_bar(title: str, pre: dict[str, float], post: dict[str, float] | None = None) -> go.Figure:
    """Clean, overlap-free bar chart with legend at top-right and angled labels."""
    keys = sorted(set(pre) | set(post or {}))
    bars = [go.Bar(name="Before" if post else "Current", x=keys, y=[pre.get(k, 0) for k in keys],
                   marker_color=OBSIDIAN, marker_line_width=0)]
    if post:
        bars.append(go.Bar(name="After Rebalance", x=keys, y=[post.get(k, 0) for k in keys],
                           marker_color=FOREST, marker_line_width=0))
    fig = go.Figure(bars)
    fig.update_layout(
        title=dict(text=title, x=0.0, y=0.96, font=dict(family="Newsreader, Georgia, serif", size=18, color="#111111")),
        barmode="group",
        bargap=0.28,
        yaxis_tickformat=".0%",
        height=390,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color="#4A4741", size=12),
        xaxis=dict(showgrid=False, linecolor="#E5E2DC", tickangle=-35, automargin=True),
        yaxis=dict(gridcolor="#F0EDE6", zerolinecolor="#E5E2DC"),
        margin=dict(t=76, b=95, l=20, r=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def trades_df(r: RebalanceResult, md: MarketData, currency: str, scale: float, fractional: bool) -> pd.DataFrame:
    fx = FX_FROM_USD.get(currency, 1.0)
    mu_map = md.mu.to_dict() if hasattr(md, "mu") else {}
    rows = []
    for t in r.trades:
        hist_ret = mu_map.get(t.ticker, None)
        if t.action == "BUY":
            reason = "Adds return-to-risk balance & diversification"
        else:
            reason = "Trims concentration to stay within your limits"
        row = {
            "Ticker": t.ticker,
            "Action": "Buy" if t.action == "BUY" else "Sell",
        }
        if fractional:
            row[f"Amount ({currency})"] = t.notional_usd * scale * fx
        else:
            row["Shares"] = t.shares
            row[f"Price ({currency})"] = t.price * fx
            row[f"Trade Value ({currency})"] = t.notional_usd * scale * fx
        row["2-Yr Ann. Return"] = f"{hist_ret:.1%}" if hist_ret is not None else "—"
        row["Weight Before"] = t.weight_before
        row["Weight After"] = t.weight_after
        row["Why this move?"] = reason
        rows.append(row)
    return pd.DataFrame(rows)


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
        st.subheader("What Is Blocking the Plan?")
        st.dataframe(diagnostics_df(r), hide_index=True, use_container_width=True)
    with c_right:
        st.subheader("Easiest Ways to Fix It")
        tips = relaxation_suggestions(r)
        if tips:
            st.markdown("\n".join(f"- {t[0].upper() + t[1:]}" for t in tips))
        else:
            st.write("Try loosening two rules slightly at the same time.")


def show_result(
    r: RebalanceResult,
    md: MarketData,
    memo: str,
    currency: str,
    display_total: float,
    scale: float,
    fractional: bool,
    target_yoy: float,
    quant_mode: bool,
) -> None:
    if r.status == "INFEASIBLE":
        with st.container(border=True):
            st.caption("YOUR DECISION SUMMARY")
            st.write(memo)
        show_infeasible(r)
        return

    a, b = r.pre_metrics, r.post_metrics
    # Estimate expected annual return from post-trade Sharpe & volatility (rf ~ 4%)
    exp_ret_after = b.sharpe_ratio * b.annualized_volatility + 0.04
    prob_pos = _prob_above(0.0, exp_ret_after, b.annualized_volatility)
    prob_target = _prob_above(target_yoy, exp_ret_after, b.annualized_volatility)

    swing_before = display_total * a.annualized_volatility
    swing_after = display_total * b.annualized_volatility
    swing_diff = swing_after - swing_before

    with st.container(border=True):
        st.caption("YOUR DECISION SUMMARY & GOAL REALITY CHECK")
        if quant_mode or abs(scale - 1.0) < 0.01:
            st.write(memo)
        else:
            st.write(
                f"To match your goal on a **{_money(display_total, currency)}** portfolio, the optimizer recommends "
                f"**{len(r.trades)} long-only moves** (no shorting, so you can never lose more than you invest). "
                f"Your typical yearly price swing moves from **±{_money(swing_before, currency)}** to **±{_money(swing_after, currency)}**."
            )
        st.info(
            f"**1-Year Outlook (Model Estimate):** Expected annual growth is **~{exp_ret_after:.1%}** · "
            f"Estimated chance of finishing the year in profit (>0%): **{prob_pos:.0%}** · "
            f"Estimated chance of hitting your **{target_yoy:.0%} YoY** target in a single year: **{prob_target:.0%}**. "
            f"*(Based on 2 years of historical data; never a guarantee.)*"
        )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Moves Needed", f"{len(r.trades)} trades", f"{r.one_way_turnover:.1%} of portfolio", delta_color="off")
    if quant_mode:
        k2.metric("Annual Volatility", f"{b.annualized_volatility:.2%}", f"{b.annualized_volatility - a.annualized_volatility:+.2%}", delta_color="inverse")
        k3.metric("Sharpe Ratio", f"{b.sharpe_ratio:.2f}", f"{b.sharpe_ratio - a.sharpe_ratio:+.2f}")
    else:
        # Leading '-' ensures Streamlit shows a green down-arrow when risk drops
        k2.metric(
            "Typical Yearly Swing",
            f"±{_money(swing_after, currency)}",
            f"{_money(swing_diff, currency)}/yr",
            delta_color="inverse",
            help="Lower swing (green down arrow) means a calmer, less bumpy portfolio—NOT a loss of money.",
        )
        k3.metric("Chance of Profit (1 Yr)", f"{prob_pos:.0%}", f"{prob_target:.0%} chance of +{target_yoy:.0%}", delta_color="off")
    k4.metric("Est. Trading Fees", _money(r.estimated_tc_usd * scale, currency, force_cents=True))

    st.markdown("")
    tab_names = [f"1. Action Plan & Evidence ({len(r.trades)} moves)", "2. Before vs. After Charts", "3. Risk Breakdown"]
    if quant_mode:
        tab_names.append("4. Technical Schema")
    tabs = st.tabs(tab_names)

    with tabs[0]:
        if fractional:
            st.caption(f"Fractional-dollar mode active for {_money(display_total, currency)} budget. Long-only (no shorting).")
        if not r.trades:
            st.info("Your portfolio already satisfies every rule—no moves are needed.")
        else:
            df = trades_df(r, md, currency, scale, fractional)
            show = df.copy()
            prefix = CURRENCY_PREFIX.get(currency, "$")
            if fractional:
                show[f"Amount ({currency})"] = show[f"Amount ({currency})"].map(f"{prefix}{{:,.2f}}".format)
            else:
                show[f"Price ({currency})"] = show[f"Price ({currency})"].map(f"{prefix}{{:,.2f}}".format)
                show[f"Trade Value ({currency})"] = show[f"Trade Value ({currency})"].map(f"{prefix}{{:,.0f}}".format)
            for col in ("Weight Before", "Weight After"):
                show[col] = show[col].map("{:.1%}".format)
            st.dataframe(show, hide_index=True, use_container_width=True)
            st.download_button("Download Action Plan (CSV)", df.to_csv(index=False), "trade_list.csv", "text/csv")

    with tabs[1]:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            with st.container(border=True):
                st.plotly_chart(
                    grouped_bar("Sector Mix (Before vs. After)", a.sector_exposures, b.sector_exposures),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
        with c2:
            with st.container(border=True):
                st.plotly_chart(
                    grouped_bar("Stocks vs. Bonds (Before vs. After)", a.asset_class_exposures, b.asset_class_exposures),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

    with tabs[2]:
        st.dataframe(metrics_table(r, currency, scale, quant_mode), hide_index=True, use_container_width=True)
        st.caption("All figures are model estimates from 2 years of historical daily returns, not future guarantees.")

    if quant_mode:
        with tabs[3]:
            st.write("Exact mathematical constraints translated from your prompt:")
            st.json(json.loads(st.session_state["parsed"].model_dump_json()))


def show_baseline_overview(
    portfolio: Portfolio,
    md: MarketData,
    w0,
    display_total: float,
    currency: str,
    fractional: bool,
    target_yoy: float,
    quant_mode: bool,
) -> None:
    st.subheader(f"Your Starting Portfolio ({_money(display_total, currency)})")
    m = compute_metrics(w0, md, portfolio)
    exp_ret = m.sharpe_ratio * m.annualized_volatility + 0.04
    prob_pos = _prob_above(0.0, exp_ret, m.annualized_volatility)
    prob_target = _prob_above(target_yoy, exp_ret, m.annualized_volatility)
    yearly_swing = display_total * m.annualized_volatility

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Starting Budget", _money(display_total, currency))
    if quant_mode:
        k2.metric("Annual Volatility", f"{m.annualized_volatility:.2%}")
        k3.metric("Sharpe Ratio", f"{m.sharpe_ratio:.2f}")
        k4.metric("95% 1-Day CVaR", f"{m.cvar_95:.2%}")
    else:
        k2.metric("Typical Yearly Swing", f"±{_money(yearly_swing, currency)}", f"{m.annualized_volatility:.1%} volatility", delta_color="off")
        k3.metric("Chance of Profit (1 Yr)", f"{prob_pos:.0%}", f"{prob_target:.0%} chance of +{target_yoy:.0%}", delta_color="off")
        k4.metric("Diversification", f"{len(portfolio.tickers)} holdings")

    st.markdown("")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.plotly_chart(
                grouped_bar("Where Your Money Goes (Sectors)", m.sector_exposures),
                use_container_width=True,
                config={"displayModeBar": False},
            )
    with c2:
        with st.container(border=True):
            st.plotly_chart(
                grouped_bar("Stocks vs. Bonds vs. Alternatives", m.asset_class_exposures),
                use_container_width=True,
                config={"displayModeBar": False},
            )

    with st.expander(f"See Exact Breakdown ({len(portfolio.tickers)} holdings)", expanded=False):
        pos = portfolio.positions.loc[md.tickers].copy()
        pos["Allocation"] = [f"{w:.1%}" for w in w0]
        pos["Your Amount"] = [_money(display_total * w, currency, force_cents=fractional) for w in w0]
        st.dataframe(
            pos.reset_index()[["ticker", "name", "asset_class", "sector", "Your Amount", "Allocation"]],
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
        with st.spinner("2/3 · Calculating optimal allocation..."):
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
        st.info("No API key? Turn on **Quant Mode** below to test with JSON rules.")


def main() -> None:
    quant_mode = st.session_state.get("quant_mode_toggle", False)
    large_text = st.session_state.get("large_text_toggle", False)
    _inject_css(large_text)

    risk, tc, offline, currency, budget_usd, target_yoy, value_slot = sidebar(quant_mode)
    pj = _portfolio_json()
    portfolio = _portfolio_from_json(pj)
    try:
        md = _synthetic(pj) if offline else _live(pj)
    except Exception as e:
        st.error(f"Could not load live market data: {e}")
        st.info("Open **Upload / Export Portfolio** in the sidebar and tick **Offline demo mode**.")
        return

    w0, raw_total = current_weights(portfolio, md)
    display_total = raw_total if "custom_portfolio" in st.session_state else budget_usd
    scale = display_total / raw_total if raw_total > 0 else 1.0
    fractional = display_total < 10_000.0

    value_slot.metric("Your Portfolio", _money(display_total, currency))

    price_date = "Simulated demo data" if md.source == "synthetic" else f"Live prices as of {_latest_price_date(md)}"
    st.markdown(f"""
    <div class="hero-banner">
      <div class="hero-kicker">Calm, Math-Backed Investing · Starting From $10</div>
      <div class="hero-title">Portfolio Rebalancer</div>
      <p class="hero-sub">Tell us how you want to balance your money in plain English. A mathematical solver calculates the exact long-only plan—and shows your real odds without Wall Street jargon.</p>
      <div class="hero-meta">❖ {price_date}   ·   Deterministic convex solver   ·   Long-only (no risky shorting)</div>
    </div>
    """, unsafe_allow_html=True)

    t1, t2, _ = st.columns([1.2, 1.2, 4])
    with t1:
        st.toggle("Quant Mode", key="quant_mode_toggle", help="Show institutional risk metrics & JSON schema.")
    with t2:
        st.toggle("Large Text", key="large_text_toggle", help="Increase font size for effortless reading.")

    st.markdown("")
    auto_run_prompt: str | None = None
    with st.container(border=True):
        st.markdown("### What decision do you want to make?")
        st.caption("Pick a clear goal below (runs in one click) or type your own rule in plain English.")
        cols = st.columns(len(EXAMPLES), gap="medium")
        for col, (title, full_prompt, subtitle) in zip(cols, EXAMPLES):
            with col:
                if st.button(title, use_container_width=True, help=subtitle):
                    st.session_state["prompt"] = full_prompt
                    auto_run_prompt = full_prompt
                st.caption(subtitle)

        st.markdown("")
        prompt = st.text_area(
            "Or write your own goal",
            key="prompt",
            height=78,
            placeholder="Example: Keep Tech under 15%, drop Exxon (XOM), and keep changes small",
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
            run_clicked = st.button("Build My Plan", type="primary", use_container_width=True,
                                    disabled=not (prompt.strip() or manual))

    if auto_run_prompt is not None:
        _execute_rebalance(portfolio, md, auto_run_prompt, False, "", risk, tc)
    elif run_clicked:
        _execute_rebalance(portfolio, md, prompt, manual, manual_json, risk, tc)

    if "result" in st.session_state:
        st.markdown("")
        show_result(st.session_state["result"], md, st.session_state["memo"], currency, display_total, scale, fractional, target_yoy, quant_mode)
    else:
        st.markdown("")
        show_baseline_overview(portfolio, md, w0, display_total, currency, fractional, target_yoy, quant_mode)


main()
