"""Portfolio Rebalancing Calculator (Streamlit). Run: streamlit run app.py"""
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

# ── SEO-Optimized Page Config ────────────────────────────────────────────────
st.set_page_config(
    page_title="Portfolio Rebalancing Calculator | Free AI & Math Optimizer",
    page_icon="❖",
    layout="wide",
    initial_sidebar_state="expanded",
)

EXAMPLES = [
    (
        "Steady Growth · Cap Tech at 15%",
        "Cap Technology at 15% and keep turnover under 20%",
        "Limits tech concentration while keeping trading activity low.",
    ),
    (
        "Calmer Mix · Drop XOM & Bonds ≥ 35%",
        "Exclude XOM and increase Fixed Income to at least 35%",
        "Removes Exxon Mobil and shifts at least 35% into bonds.",
    ),
    (
        "Stress Test · Conflicting Rules",
        "Cut volatility with max 5% per position and 5% turnover",
        "Shows how the solver flags impossible rules and suggests fixes.",
    ),
]

FX_FROM_USD = {"USD": 1.0, "CHF": 0.88, "EUR": 0.92}
CURRENCY_PREFIX = {"USD": "$", "CHF": "CHF ", "EUR": "€"}
BUDGET_PRESETS = {
    "First $10": 10.0,
    "Starter ($100)": 100.0,
    "Student ($1,000)": 1_000.0,
    "Everyday Saver ($25,000)": 25_000.0,
    "Retirement ($250,000)": 250_000.0,
}

OBSIDIAN, FOREST = "#1D1D1F", "#1B4332"
DEFAULT_PORTFOLIO = Path(__file__).parent / "data" / "default_portfolio.json"


# ── Visual Polish & Mobile-Friendly CSS ──────────────────────────────────────
def _inject_css(large_text: bool) -> None:
    base_size = "18px" if large_text else "15px"
    metric_val = "1.7rem" if large_text else "1.4rem"
    st.markdown(
        f"""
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
          .block-container {{
            padding-top: 3.2rem;
            padding-bottom: 3rem;
            max-width: 1180px;
          }}
          .hero-banner {{
            background: linear-gradient(135deg, #132A1E 0%, #1B4332 60%, #24523E 100%);
            color: #FAF9F6;
            border-radius: 18px;
            padding: 26px 30px;
            margin-bottom: 1.2rem;
            border: 1px solid rgba(200, 169, 110, 0.25);
            box-shadow: 0 10px 28px rgba(20, 42, 30, 0.12);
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
            font-size: clamp(1.75rem, 3vw, 2.3rem);
            font-weight: 500;
            line-height: 1.15;
            margin: 0 0 10px 0;
            color: #FAF9F6;
          }}
          .hero-sub {{
            font-size: 0.96rem;
            color: rgba(250, 249, 246, 0.88);
            max-width: 720px;
            line-height: 1.5;
            margin: 0;
          }}
          .hero-meta {{
            margin-top: 12px;
            font-size: 0.78rem;
            color: rgba(250, 249, 246, 0.74);
          }}
          div[data-testid="stMetric"] {{
            background: #FFFFFF;
            border: 1px solid #E5E2DC;
            border-top: 3px solid #1B4332;
            border-radius: 14px;
            padding: 14px 18px;
            box-shadow: 0 2px 6px rgba(17, 17, 17, 0.03);
          }}
          div[data-testid="stMetricLabel"] {{
            font-size: 0.74rem;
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
            padding: 0.6rem 1rem;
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
          .disclaimer-box {{
            margin-top: 2rem;
            padding: 14px 18px;
            border-radius: 12px;
            background: #F3F1EC;
            border: 1px solid #E5E2DC;
            font-size: 0.8rem;
            color: #5C5852;
            line-height: 1.5;
          }}
          section[data-testid="stSidebar"] {{ border-right: 1px solid #E5E2DC; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ── Cached Data Loaders & Helpers ────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner="Loading latest market prices...")
def _live(portfolio_json: str) -> MarketData:
    return load_market_data(_portfolio_from_json(portfolio_json))


@st.cache_data(show_spinner=False)
def _synthetic(portfolio_json: str) -> MarketData:
    return synthetic_market_data(_portfolio_from_json(portfolio_json))


def _portfolio_from_json(raw: str) -> Portfolio:
    d = json.loads(raw)
    df = pd.DataFrame(d["positions"])
    if df.empty or "ticker" not in df.columns or "shares" not in df.columns:
        raise ValueError("Portfolio JSON must include 'positions' with 'ticker' and 'shares'.")
    # Edge-case guard: clamp negative shares to 0
    df["shares"] = pd.to_numeric(df["shares"], errors="coerce").fillna(0).clip(lower=0)
    if float(df["shares"].sum()) <= 0:
        raise ValueError("Portfolio must have at least one holding with a positive share count.")
    return Portfolio(df.set_index("ticker"), d.get("benchmark", "VT"))


@st.cache_data(show_spinner=False)
def _base_portfolio_raw() -> str:
    return DEFAULT_PORTFOLIO.read_text()


def _portfolio_json() -> str:
    return st.session_state.get("custom_portfolio", _base_portfolio_raw())


def _money(usd_amount: float, currency: str, force_cents: bool = False) -> str:
    converted = usd_amount * FX_FROM_USD.get(currency, 1.0)
    prefix = CURRENCY_PREFIX.get(currency, "$")
    sign = "-" if converted < 0 else ""
    val = abs(converted)
    if force_cents or val < 1_000:
        return f"{sign}{prefix}{val:,.2f}"
    return f"{sign}{prefix}{val:,.0f}"


def _prob_above(target_return: float, exp_return: float, vol: float) -> float:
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


# ── Sidebar Controls ─────────────────────────────────────────────────────────
def sidebar(quant_mode: bool) -> tuple[float, float, bool, str, float, float, "st.delta_generator.DeltaGenerator"]:
    with st.sidebar:
        st.markdown("### 1. Portfolio & Budget")
        value_slot = st.empty()
        currency = st.selectbox(
            "Display currency",
            ["USD", "CHF", "EUR"],
            index=0,
            key="currency",
            help="Market data is fetched in USD and converted for display.",
        )
        preset = st.selectbox(
            "Quick budget preset",
            list(BUDGET_PRESETS.keys()),
            index=1,
            disabled="custom_portfolio" in st.session_state,
            help="Pick a starting amount or upload/edit your own holdings.",
        )
        budget_usd = st.number_input(
            "Starting amount (USD)",
            min_value=10.0,
            max_value=5_000_000.0,
            value=BUDGET_PRESETS[preset],
            step=10.0,
            disabled="custom_portfolio" in st.session_state,
            help="Supports $10 to $5M. Budgets under $10,000 use fractional-dollar amounts.",
        )

        st.divider()
        st.markdown("### 2. Risk & Fee Controls")
        target_yoy = (
            st.slider(
                "Target yearly growth (%)",
                2.0,
                25.0,
                10.0,
                1.0,
                help="Used to estimate your 1-year probability of reaching this return.",
            )
            / 100.0
        )
        risk_label = "Risk aversion (λ)" if quant_mode else "Calmness dial (higher = steadier)"
        risk = st.slider(
            risk_label,
            0.1,
            20.0,
            1.0,
            0.1,
            key="risk",
            help="1.0 = balanced growth. 5.0+ = penalizes volatility more strongly.",
        )
        tc_label = "Transaction cost (bps)" if quant_mode else "Broker fee (bps · 10 = 0.10%)"
        tc = st.number_input(
            tc_label,
            0.0,
            200.0,
            10.0,
            1.0,
            key="tc",
            help="Estimated brokerage/spread fee per trade in basis points (100 bps = 1%).",
        )

        st.divider()
        if st.button("Load Demo Portfolio", use_container_width=True, help="Reset to the default 20-asset diversified portfolio."):
            for k in ("custom_portfolio", "result", "memo", "parsed", "prompt"):
                st.session_state.pop(k, None)
            st.rerun()

        with st.expander("Import / Export (.json) & Demo Mode", expanded=False):
            up = st.file_uploader(
                "Upload portfolio JSON",
                type="json",
                help="Upload a custom holdings JSON matching the sample template.",
            )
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
            offline = st.checkbox(
                "Offline demo mode (simulated prices)",
                key="offline",
                help="Use synthetic returns if live Yahoo Finance data is unavailable.",
            )

    return risk, tc, offline, currency, float(budget_usd), target_yoy, value_slot


# ── Charts & Tables ──────────────────────────────────────────────────────────
def grouped_bar(title: str, pre: dict[str, float], post: dict[str, float] | None = None) -> go.Figure:
    keys = sorted(set(pre) | set(post or {}))
    bars = [
        go.Bar(
            name="Current" if post else "Current Allocation",
            x=keys,
            y=[pre.get(k, 0.0) for k in keys],
            marker_color=OBSIDIAN,
            marker_line_width=0,
        )
    ]
    if post:
        bars.append(
            go.Bar(
                name="Target Allocation",
                x=keys,
                y=[post.get(k, 0.0) for k in keys],
                marker_color=FOREST,
                marker_line_width=0,
            )
        )
    fig = go.Figure(bars)
    fig.update_layout(
        title=dict(text=title, x=0.0, y=0.96, font=dict(family="Newsreader, Georgia, serif", size=17, color="#111111")),
        barmode="group",
        bargap=0.28,
        yaxis_tickformat=".0%",
        height=370,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color="#4A4741", size=12),
        xaxis=dict(showgrid=False, linecolor="#E5E2DC", tickangle=-35, automargin=True),
        yaxis=dict(gridcolor="#F0EDE6", zerolinecolor="#E5E2DC"),
        margin=dict(t=72, b=88, l=18, r=14),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def trades_df(r: RebalanceResult, md: MarketData, currency: str, scale: float, fractional: bool) -> pd.DataFrame:
    fx = FX_FROM_USD.get(currency, 1.0)
    mu_map = md.mu.to_dict() if hasattr(md, "mu") else {}
    rows = []
    for t in r.trades:
        hist_ret = mu_map.get(t.ticker)
        row = {
            "Ticker": t.ticker,
            "Action": "Buy" if t.action == "BUY" else "Sell",
        }
        if fractional:
            row[f"Amount ({currency})"] = round(t.notional_usd * scale * fx, 2)
        else:
            row["Shares"] = t.shares
            row[f"Price ({currency})"] = round(t.price * fx, 2)
            row[f"Trade Value ({currency})"] = round(t.notional_usd * scale * fx, 2)
        row["2-Yr Ann. Return"] = f"{hist_ret:.1%}" if hist_ret is not None else "—"
        row["Current %"] = t.weight_before
        row["Target %"] = t.weight_after
        row["Why?"] = "Improves diversification" if t.action == "BUY" else "Trims over-limit weight"
        rows.append(row)
    return pd.DataFrame(rows)


def metrics_table(r: RebalanceResult, currency: str, scale: float, quant_mode: bool) -> pd.DataFrame:
    a, b = r.pre_metrics, r.post_metrics
    rows = [
        ("Annualized volatility", "Expected yearly price swing", a.annualized_volatility, b.annualized_volatility, "pct"),
        ("Top-5 concentration", "Share held in top 5 positions", a.top_5_concentration, b.top_5_concentration, "pct"),
    ]
    if quant_mode:
        rows.extend([
            ("Sharpe ratio", "Return per unit of risk", a.sharpe_ratio, b.sharpe_ratio, "num"),
            ("95% VaR (1-day)", "Typical worst-day loss (95% conf.)", a.var_95, b.var_95, "pct"),
            ("95% CVaR (1-day)", "Average loss on worst 5% of days", a.cvar_95, b.cvar_95, "pct"),
            ("Tracking error", "Deviation vs. benchmark", a.tracking_error, b.tracking_error, "pct"),
        ])
    out = []
    for name, desc, x, y, kind in rows:
        d = y - x
        arrow = "▲" if d > 1e-12 else "▼" if d < -1e-12 else "•"
        out.append({
            "Metric": name,
            "Meaning": desc,
            "Current": f"{x:.2%}" if kind == "pct" else f"{x:.2f}",
            "Target": f"{y:.2%}" if kind == "pct" else f"{y:.2f}",
            "Change": f"{arrow} {d:+.2%}" if kind == "pct" else f"{arrow} {d:+.2f}",
        })
    out.append({"Metric": "One-way turnover", "Meaning": "Portion of portfolio traded", "Current": "—", "Target": f"{r.one_way_turnover:.2%}", "Change": ""})
    out.append({"Metric": "Est. trading fees", "Meaning": "Estimated brokerage/spread costs", "Current": "—", "Target": _money(r.estimated_tc_usd * scale, currency, force_cents=True), "Change": ""})
    return pd.DataFrame(out)


# ── Views ────────────────────────────────────────────────────────────────────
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
            st.warning("**Conflicting Rules Detected** — No trades were generated.")
            st.write(r.infeasibility_reason)
            tips = relaxation_suggestions(r)
            if tips:
                st.markdown("**Easiest fixes:**\n" + "\n".join(f"- {t[0].upper() + t[1:]}" for t in tips))
        return

    a, b = r.pre_metrics, r.post_metrics
    exp_ret = b.sharpe_ratio * b.annualized_volatility + 0.04
    prob_pos = _prob_above(0.0, exp_ret, b.annualized_volatility)
    prob_target = _prob_above(target_yoy, exp_ret, b.annualized_volatility)
    swing_before = display_total * a.annualized_volatility
    swing_after = display_total * b.annualized_volatility
    swing_diff = swing_after - swing_before

    with st.container(border=True):
        st.caption("DECISION SUMMARY & 1-YEAR OUTLOOK")
        if quant_mode or abs(scale - 1.0) < 0.01:
            st.write(memo)
        else:
            st.write(
                f"For a **{_money(display_total, currency)}** portfolio, the solver recommends **{len(r.trades)} long-only moves** "
                f"(no shorting). Typical yearly price swing shifts from **±{_money(swing_before, currency)}** to **±{_money(swing_after, currency)}**."
            )
        st.info(
            f"**Model Estimate:** Expected annual growth **~{exp_ret:.1%}** · "
            f"1-yr chance of profit (>0%): **{prob_pos:.0%}** · "
            f"1-yr chance of hitting **+{target_yoy:.0%}**: **{prob_target:.0%}**."
        )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Exact Moves", f"{len(r.trades)} trades", f"{r.one_way_turnover:.1%} turnover", delta_color="off")
    if quant_mode:
        k2.metric("Annual Volatility", f"{b.annualized_volatility:.2%}", f"{b.annualized_volatility - a.annualized_volatility:+.2%}", delta_color="inverse")
        k3.metric("Sharpe Ratio", f"{b.sharpe_ratio:.2f}", f"{b.sharpe_ratio - a.sharpe_ratio:+.2f}")
    else:
        k2.metric("Typical Yearly Swing", f"±{_money(swing_after, currency)}", f"{_money(swing_diff, currency)}/yr", delta_color="inverse",
                  help="A green down arrow means a calmer, less volatile portfolio—not a loss.")
        k3.metric("1-Yr Profit Odds", f"{prob_pos:.0%}", f"{prob_target:.0%} for +{target_yoy:.0%}", delta_color="off")
    k4.metric("Est. Fees", _money(r.estimated_tc_usd * scale, currency, force_cents=True),
              f"{_money(r.cash_residual_usd * scale, currency, force_cents=True)} cash left", delta_color="off")

    st.markdown("")
    tab_names = [f"1. Buy/Sell Action Plan ({len(r.trades)})", "2. Current vs. Target Charts", "3. Risk Breakdown"]
    if quant_mode:
        tab_names.append("4. Technical Schema")
    tabs = st.tabs(tab_names)

    with tabs[0]:
        if not r.trades:
            st.info("Your portfolio already satisfies every rule—no trades needed.")
        else:
            df = trades_df(r, md, currency, scale, fractional)
            show = df.copy()
            prefix = CURRENCY_PREFIX.get(currency, "$")
            if fractional:
                show[f"Amount ({currency})"] = show[f"Amount ({currency})"].map(f"{prefix}{{:,.2f}}".format)
            else:
                show[f"Price ({currency})"] = show[f"Price ({currency})"].map(f"{prefix}{{:,.2f}}".format)
                show[f"Trade Value ({currency})"] = show[f"Trade Value ({currency})"].map(f"{prefix}{{:,.2f}}".format)
            for col in ("Current %", "Target %"):
                show[col] = show[col].map("{:.1%}".format)
            st.dataframe(show, hide_index=True, use_container_width=True)
            st.download_button("Download Action Plan (CSV)", df.to_csv(index=False), "rebalance_plan.csv", "text/csv")

    with tabs[1]:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            with st.container(border=True):
                st.plotly_chart(
                    grouped_bar("Current vs. Target Allocation (Sectors)", a.sector_exposures, b.sector_exposures),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
        with c2:
            with st.container(border=True):
                st.plotly_chart(
                    grouped_bar("Current vs. Target Allocation (Asset Classes)", a.asset_class_exposures, b.asset_class_exposures),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

    with tabs[2]:
        st.dataframe(metrics_table(r, currency, scale, quant_mode), hide_index=True, use_container_width=True)

    if quant_mode:
        with tabs[3]:
            st.json(json.loads(st.session_state["parsed"].model_dump_json()))


def show_holdings_editor(portfolio: Portfolio, md: MarketData, w0, display_total: float, currency: str, fractional: bool, raw_json: str) -> None:
    """Interactive st.data_editor with negative-value & zero-balance edge-case guards."""
    with st.expander(f"Edit Holdings Directly ({len(portfolio.tickers)} positions)", expanded=False):
        st.caption("Adjust share counts below and click **Apply Changes**. Negative values are blocked automatically.")
        pos = portfolio.positions.loc[md.tickers].copy()
        edit_df = pos.reset_index()[["ticker", "name", "asset_class", "sector", "shares"]].copy()
        edit_df["Current %"] = [f"{w:.1%}" for w in w0]
        edit_df["Value"] = [_money(display_total * w, currency, force_cents=fractional) for w in w0]

        edited = st.data_editor(
            edit_df,
            hide_index=True,
            use_container_width=True,
            disabled=["ticker", "name", "asset_class", "sector", "Current %", "Value"],
            column_config={"shares": st.column_config.NumberColumn("Shares", min_value=0, step=1, format="%d")},
            key="holdings_editor",
        )
        if st.button("Apply Share Changes", type="secondary"):
            total_shares = int(edited["shares"].fillna(0).sum())
            if total_shares <= 0:
                st.error("Total shares cannot be zero. Keep at least 1 share in one holding.")
            else:
                parsed_json = json.loads(raw_json)
                new_shares = dict(zip(edited["ticker"], edited["shares"].fillna(0).astype(int)))
                for item in parsed_json["positions"]:
                    if item["ticker"] in new_shares:
                        item["shares"] = max(0, new_shares[item["ticker"]])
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
        with st.spinner("2/3 · Solving convex optimization..."):
            result = rebalance(portfolio, md, constraints)
        with st.spinner("3/3 · Drafting plain-English summary..."):
            memo = generate_client_memo(result, prompt or "(constraints entered manually)")
        st.session_state.update(result=result, memo=memo, parsed=constraints)
    except (ConstraintParseError, ValueError) as e:
        st.session_state.pop("result", None)
        st.error(str(e))
    except RuntimeError as e:
        st.session_state.pop("result", None)
        st.error(str(e))
        st.info("No API key? Enable **Quant Mode** to test with raw JSON constraints.")


# ── Main App ─────────────────────────────────────────────────────────────────
def main() -> None:
    quant_mode = st.session_state.get("quant_mode_toggle", False)
    large_text = st.session_state.get("large_text_toggle", False)
    _inject_css(large_text)

    risk, tc, offline, currency, budget_usd, target_yoy, value_slot = sidebar(quant_mode)
    pj = _portfolio_json()
    try:
        portfolio = _portfolio_from_json(pj)
    except Exception as e:
        st.error(f"Portfolio error: {e}")
        return

    try:
        md = _synthetic(pj) if offline else _live(pj)
    except Exception as e:
        st.error(f"Could not load live market data: {e}")
        st.info("Open **Import / Export (.json) & Demo Mode** in the sidebar and tick **Offline demo mode**.")
        return

    w0, raw_total = current_weights(portfolio, md)
    if raw_total <= 0:
        st.error("Total portfolio value is zero. Click **Load Demo Portfolio** in the sidebar to reset.")
        return

    display_total = raw_total if "custom_portfolio" in st.session_state else budget_usd
    scale = display_total / raw_total
    fractional = display_total < 10_000.0
    value_slot.metric("Portfolio Value", _money(display_total, currency))

    # Hero + Under-60-Word 3-Step Intro
    price_date = "Simulated demo data" if md.source == "synthetic" else f"Live prices as of {_latest_price_date(md)}"
    st.markdown(
        f"""
        <div class="hero-banner">
          <div class="hero-kicker">Free Portfolio Rebalancing Calculator · Starting From $10</div>
          <div class="hero-title">Portfolio Rebalancer</div>
          <p class="hero-sub">Built for everyday investors, students, and retirees who want institutional math without Wall Street jargon. <strong>1.</strong> Pick your budget or edit holdings. <strong>2.</strong> State your goal in plain English. <strong>3.</strong> Get exact Buy/Sell moves and risk-adjusted odds.</p>
          <div class="hero-meta">❖ {price_date}  ·  Deterministic convex solver  ·  Long-only (no shorting)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    t1, t2, _ = st.columns([1.2, 1.2, 4])
    with t1:
        st.toggle("Quant Mode", key="quant_mode_toggle", help="Show Sharpe ratio, VaR/CVaR, and validated JSON schema.")
    with t2:
        st.toggle("Large Text", key="large_text_toggle", help="Increase text size for effortless readability.")

    # Goal Input & One-Click Presets
    auto_run_prompt: str | None = None
    with st.container(border=True):
        st.markdown("### Choose or Describe Your Goal")
        cols = st.columns(len(EXAMPLES), gap="medium")
        for col, (title, full_prompt, subtitle) in zip(cols, EXAMPLES):
            with col:
                if st.button(title, use_container_width=True, help=subtitle):
                    st.session_state["prompt"] = full_prompt
                    auto_run_prompt = full_prompt
                st.caption(subtitle)

        prompt = st.text_area(
            "Or write your own rebalancing rule",
            key="prompt",
            height=76,
            placeholder="Example: Cap Technology at 15%, sell all XOM, and keep turnover under 20%",
            help="Write plain-English limits on sectors, tickers, asset classes, or maximum turnover.",
        )
        c_left, c_right = st.columns([3.2, 1])
        manual, manual_json = False, ""
        with c_left:
            if quant_mode:
                manual = st.checkbox("Skip AI parsing: enter constraints as raw JSON", key="manual")
        if manual:
            manual_json = st.text_area(
                "Constraints JSON",
                height=130,
                key="manual_json",
                value=RebalanceConstraints().model_dump_json(indent=2),
            )
        with c_right:
            run_clicked = st.button(
                "Calculate Trades",
                type="primary",
                use_container_width=True,
                disabled=not (prompt.strip() or manual),
            )

    if auto_run_prompt is not None:
        _execute_rebalance(portfolio, md, auto_run_prompt, False, "", risk, tc)
    elif run_clicked:
        _execute_rebalance(portfolio, md, prompt, manual, manual_json, risk, tc)

    # Results or Baseline Overview
    if "result" in st.session_state:
        st.markdown("")
        show_result(st.session_state["result"], md, st.session_state["memo"], currency, display_total, scale, fractional, target_yoy, quant_mode)
    else:
        m = compute_metrics(w0, md, portfolio)
        exp_ret = m.sharpe_ratio * m.annualized_volatility + 0.04
        prob_pos = _prob_above(0.0, exp_ret, m.annualized_volatility)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Starting Budget", _money(display_total, currency))
        k2.metric("Typical Yearly Swing", f"±{_money(display_total * m.annualized_volatility, currency)}", f"{m.annualized_volatility:.1%} volatility", delta_color="off")
        k3.metric("1-Yr Profit Odds", f"{prob_pos:.0%}", "Model estimate", delta_color="off")
        k4.metric("Holdings", f"{len(portfolio.tickers)} assets")

        st.markdown("")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            with st.container(border=True):
                st.plotly_chart(grouped_bar("Current Allocation (Sectors)", m.sector_exposures), use_container_width=True, config={"displayModeBar": False})
        with c2:
            with st.container(border=True):
                st.plotly_chart(grouped_bar("Current Allocation (Asset Classes)", m.asset_class_exposures), use_container_width=True, config={"displayModeBar": False})

    show_holdings_editor(portfolio, md, w0, display_total, currency, fractional, pj)

    # SEO-Rich FAQ & Onboarding Expander
    with st.expander("How it works & FAQ (Portfolio Rebalancing Calculator)", expanded=False):
        st.markdown(
            """
            **What is a portfolio rebalancing calculator?**  
            Over time, winning stocks grow faster than bonds, drifting your asset allocation away from your risk comfort zone. This portfolio rebalancing calculator computes the exact Buy and Sell trades needed to restore balance while respecting your limits on sectors, single stocks, and trading turnover.

            **How are the numbers calculated?**  
            AI only translates your plain-English goal into structured rules and writes the summary. Every trade weight, risk metric, and covariance estimate is solved deterministically using Ledoit-Wolf shrinkage and convex optimization (`cvxpy`).

            **Can I use this with $10 or $100?**  
            Yes. For budgets under $10,000, the calculator automatically displays fractional-dollar trade amounts so beginners using modern brokers can apply the exact same allocation math.
            """
        )

    # Non-Financial-Advice Disclaimer
    st.markdown(
        """
        <div class="disclaimer-box">
          <strong>Important Disclaimer:</strong> This portfolio rebalancing calculator is for educational and informational purposes only and does not constitute financial, investment, tax, or legal advice. Expected returns, volatility, and probability estimates are derived from historical market data and do not guarantee future performance. Always consult a qualified financial advisor before making investment decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )


main()
