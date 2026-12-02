"""Portfolio Rebalancing Calculator (Streamlit). Run: streamlit run app.py

Flow: 1) enter holdings in an editable table, 2) describe a goal in plain English (AI parses it,
a deterministic solver trades it) or type your own target %, 3) read the buy/sell plan.
All numbers come from Python; the LLM only parses text and writes the summary.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data import MarketData, Portfolio, load_market_data, synthetic_market_data
from src.llm import ConstraintParseError, generate_client_memo, parse_constraints, relaxation_suggestions
from src.optimizer import compute_metrics, current_weights, rebalance, transaction_cost_usd
from src.schemas import RebalanceConstraints, RebalanceResult, TradeOrder

PAGE_TITLE = "Portfolio Rebalancing Calculator: Get Your Buy/Sell Plan"  # 57 chars, fits a search snippet
INTRO = (
    "Built for self-directed investors who want a clear buy/sell list. "
    "1) Enter what you hold. "
    "2) Say what you want, like “cap tech at 15%”, or set target percentages. "
    "3) Get exact trades plus before/after risk. Educational tool, not financial advice."
)
DISCLAIMER = (
    "**Not financial advice.** This is an educational tool. Results are model estimates from 2 years of past "
    "prices and do not predict future returns. They ignore taxes, account rules and trading minimums. "
    "Past performance does not guarantee future results. Talk to a licensed adviser before trading."
)

EXAMPLES = [
    ("Steady Growth · Less Tech Risk", "Cap Technology at 15% and keep turnover under 20%",
     "Don't put too many eggs in tech stocks; keep changes small."),
    ("Safer Mix · No Oil Stocks", "Exclude XOM and increase Fixed Income to at least 35%",
     "Drop Exxon Mobil and add more bonds for a calmer ride."),
    ("Test Conflicting Rules", "Cut volatility with max 5% per position and 5% turnover",
     "See how the app catches impossible goals and suggests fixes."),
]
MODE_GOAL, MODE_TARGET = "Describe my goal", "Use my own target %"

# Illustrative fixed rates for display only; securities are priced in USD. Weights are unit-free.
FX_FROM_USD = {"USD": 1.0, "CHF": 0.88, "EUR": 0.92}
CURRENCY_PREFIX = {"USD": "$", "CHF": "CHF ", "EUR": "€"}
DEMO_AMOUNTS = [10.0, 100.0, 1_000.0, 25_000.0, 250_000.0]
DEMO_LABELS = {10.0: "First steps", 100.0: "Starter", 1_000.0: "Student", 25_000.0: "Everyday saver", 250_000.0: "Retirement"}

REF_VALUE = 2_000_000.0     # solver runs on a reference book so any budget (even 10) rounds cleanly
MAX_AMOUNT = 1_000_000_000.0
MIN_TOTAL = 10.0
DUST_WEIGHT = 1e-3          # ignore target-mode moves under 0.1% of the portfolio (rounding noise)
REQUIRED_COLUMNS = ["ticker", "name", "asset_class", "sector", "shares"]
BEFORE_C, AFTER_C = "#8C8577", "#1B4332"
DEFAULT_PORTFOLIO = Path(__file__).parent / "data" / "default_portfolio.json"


# ----------------------------------------------------------------------------- settings
@dataclass(frozen=True)
class Settings:
    currency: str
    risk: float
    tc: float
    target_yoy: float
    offline: bool
    quant: bool


# --------------------------------------------------------------------- pure helpers (tested)
def parse_portfolio_json(raw: str) -> tuple[pd.DataFrame, str]:
    """Validate a portfolio file. Raises ValueError with a plain-English message."""
    try:
        d = json.loads(raw)
        df = pd.DataFrame(d["positions"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
        raise ValueError("File must be JSON with a 'positions' list.") from e
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Required: {REQUIRED_COLUMNS}.")
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    if df["ticker"].duplicated().any():
        raise ValueError("Duplicate tickers in file.")
    if not 2 <= len(df) <= 60:
        raise ValueError("Use between 2 and 60 positions.")
    shares = pd.to_numeric(df["shares"], errors="coerce")
    if shares.isna().any() or (shares < 0).any():
        raise ValueError("Shares must be numbers that are zero or greater.")
    df["shares"] = shares
    bad = sorted(set(df["asset_class"]) - {"Equity", "Fixed Income", "Alternatives"})
    if bad:
        raise ValueError(f"asset_class must be Equity, Fixed Income or Alternatives (got {bad}).")
    return df.set_index("ticker"), str(d.get("benchmark", "VT")).upper().strip()


def clean_amounts(series: pd.Series, hi: float = MAX_AMOUNT) -> np.ndarray:
    """Blank/NaN/negative/inf cells become 0; huge values are capped."""
    arr = np.nan_to_num(pd.to_numeric(series, errors="coerce").to_numpy(float), nan=0.0, posinf=hi, neginf=0.0)
    return np.clip(arr, 0.0, hi)


def normalize(values: np.ndarray) -> np.ndarray | None:
    """Scale non-negative numbers to sum to exactly 1, or None if they are all zero."""
    total = float(values.sum())
    return None if total <= 0 else values / total


def reference_portfolio(universe: pd.DataFrame, md: MarketData, weights: np.ndarray, benchmark: str) -> Portfolio:
    """Whole-share book worth ~REF_VALUE that has the user's weights (to ~0.01%)."""
    prices = md.prices.loc[universe.index].to_numpy(float)
    pos = universe.copy()
    pos["shares"] = np.round(weights * REF_VALUE / prices)
    if pos["shares"].sum() <= 0:
        raise ValueError("Holdings are too small to build a plan.")
    return Portfolio(pos, benchmark)


def plan_from_targets(portfolio: Portfolio, md: MarketData, w0: np.ndarray, w_t: np.ndarray, tc_bps: float) -> RebalanceResult:
    """Exact trades to move from w0 to the user's target weights (no optimiser).

    Moves smaller than DUST_WEIGHT of the portfolio are skipped, so typing 12.3% for a 12.34% holding
    doesn't create a trade; the after-weights reflect only the trades actually listed.
    """
    total = float(REF_VALUE)
    prices = md.prices.loc[md.tickers].to_numpy(float)
    delta = np.where(np.abs(w_t - w0) > DUST_WEIGHT, w_t - w0, 0.0)
    w_after = w0 + delta
    trades = [
        TradeOrder(ticker=t, action="BUY" if delta[i] > 0 else "SELL", shares=int(round(abs(delta[i]) * total / prices[i])),
                   price=float(prices[i]), notional_usd=float(abs(delta[i]) * total), weight_before=float(w0[i]),
                   weight_after=float(w_after[i]), weight_delta=float(delta[i]))
        for i, t in enumerate(md.tickers) if delta[i] != 0.0
    ]
    trades.sort(key=lambda x: (x.action != "SELL", -x.notional_usd))
    gross = sum(t.notional_usd for t in trades)
    return RebalanceResult(
        status="OPTIMAL", pre_metrics=compute_metrics(w0, md, portfolio), post_metrics=compute_metrics(w_after, md, portfolio),
        trades=trades, one_way_turnover=0.5 * gross / total, gross_traded_usd=gross,
        estimated_tc_usd=transaction_cost_usd(gross, tc_bps), portfolio_value_usd=total,
        target_weights={t: float(w_t[i]) for i, t in enumerate(md.tickers)})


def _fund_buys_from_sells(trades: list[TradeOrder], v_usd: float) -> list[TradeOrder]:
    """Whole-share rounding can make buys cost more than the sells bring in (cash the user may not have).

    Trim one share at a time from the buy that was rounded up the most until buys <= sells.
    """
    trades = list(trades)
    sells = sum(t.notional_usd for t in trades if t.action == "SELL")
    while sum(t.notional_usd for t in trades if t.action == "BUY") > sells + 1e-9:
        buys = [i for i, t in enumerate(trades) if t.action == "BUY" and t.shares > 0]
        if not buys:
            break
        # overshoot = dollars actually bought minus dollars the optimizer wanted
        i = max(buys, key=lambda k: trades[k].notional_usd - abs(trades[k].weight_after - trades[k].weight_before) * v_usd)
        t = trades[i]
        trades[i] = t.model_copy(update={"shares": t.shares - 1, "notional_usd": (t.shares - 1) * t.price})
    return [t for t in trades if t.shares > 0]


def to_user_scale(r: RebalanceResult, v_usd: float, tc_bps: float, fractional: bool) -> RebalanceResult:
    """Re-express a reference-book result in the user's real USD amounts.

    Fixes the 'shares from a different-sized book' problem: share counts and notionals are
    recomputed from weight changes x the user's portfolio value, so they always agree.
    """
    if r.status != "OPTIMAL":
        return r.model_copy(update={"portfolio_value_usd": v_usd})
    trades: list[TradeOrder] = []
    for t in r.trades:
        value = abs(t.weight_after - t.weight_before) * v_usd
        if fractional:
            shares, value = 0, round(value, 2)  # dollar amounts; shares shown as value / price
            if value < 0.01:
                continue
        else:
            shares = int(round(value / t.price))
            if t.action == "SELL":  # never sell more than is held
                shares = min(shares, int(round(t.weight_before * v_usd / t.price)))
            value = shares * t.price
            if shares == 0:
                continue
        trades.append(t.model_copy(update={"shares": shares, "notional_usd": value}))
    if not fractional:
        trades = _fund_buys_from_sells(trades, v_usd)
    gross = sum(t.notional_usd for t in trades)
    return r.model_copy(update={
        "trades": trades, "gross_traded_usd": gross, "one_way_turnover": 0.5 * gross / v_usd,
        "estimated_tc_usd": transaction_cost_usd(gross, tc_bps), "portfolio_value_usd": v_usd,
        "cash_residual_usd": r.cash_residual_usd * v_usd / r.portfolio_value_usd if r.portfolio_value_usd else 0.0})


def reason_for(t: TradeOrder, r: RebalanceResult, c: RebalanceConstraints | None, sector: str, asset_class: str) -> str:
    """Data-driven one-liner for why a trade exists (no canned marketing text)."""
    if c is None:
        return "Moves toward your target %"
    pre = r.pre_metrics
    if t.action == "SELL":
        if t.ticker in c.exclude_tickers:
            return "You asked to exclude it"
        cap = c.sector_caps.get(sector)
        if cap is not None and pre.sector_exposures.get(sector, 0) > cap + 1e-9:
            return f"Brings {sector} under your {cap:.0%} cap"
        if t.weight_before > c.max_single_position_weight + 1e-9:
            return f"Trims a position above your {c.max_single_position_weight:.0%} limit"
        if pre.asset_class_exposures.get(asset_class, 0) > c.asset_class_bounds.get(asset_class, (0, 1))[1] + 1e-9:
            return f"Brings {asset_class} under your maximum"
        return "Funds better risk-adjusted buys"
    if pre.asset_class_exposures.get(asset_class, 1) < c.asset_class_bounds.get(asset_class, (0, 1))[0] - 1e-9:
        return f"Raises {asset_class} toward your minimum"
    return "Improves risk-adjusted return within your limits"


def prob_above(target: float, exp_return: float, vol: float) -> float:
    """Rough normal-distribution estimate of P(1-year return > target)."""
    if vol <= 1e-9:
        return 1.0 if exp_return > target else 0.0
    return 0.5 * (1.0 - math.erf((target - exp_return) / (vol * math.sqrt(2.0))))


def plan_signature(cfg: Settings, mode: str, weights: np.ndarray, targets: np.ndarray, total: float) -> tuple:
    """Everything that makes a stored plan out of date when it changes."""
    r = lambda a: tuple(np.round(a, 5))  # noqa: E731
    return (cfg.offline, round(cfg.risk, 4), round(cfg.tc, 4), cfg.currency, mode, r(weights),
            r(targets) if mode == MODE_TARGET else (), round(total, 2))


def price_date_label(md: MarketData) -> str:
    """Trust cue: tell the user how fresh the prices are."""
    if md.source == "synthetic":
        return "Simulated demo prices"
    try:
        return f"Live prices as of {pd.Timestamp(md.returns.index[-1]).strftime('%b %d, %Y')} close"
    except Exception:
        return "Latest daily close"


def fx_rate(currency: str) -> float:
    return FX_FROM_USD.get(currency, 1.0)


def money(usd: float, currency: str, cents: bool = False) -> str:
    v = usd * fx_rate(currency)
    sign = "-" if v < 0 else ""
    v = abs(v)
    return f"{sign}{CURRENCY_PREFIX.get(currency, '$')}{v:,.2f}" if cents or v < 1_000 else \
        f"{sign}{CURRENCY_PREFIX.get(currency, '$')}{v:,.0f}"


# ---------------------------------------------------------------------------- caching
@st.cache_data(ttl=3600, show_spinner="Loading latest market prices...")
def load_md(universe_json: str, offline: bool) -> MarketData:
    """Keyed by the universe only, so editing amounts never re-downloads prices or refits covariance."""
    df, bench = parse_portfolio_json(universe_json)
    pf = Portfolio(df, bench)
    return synthetic_market_data(pf) if offline else load_market_data(pf)


@st.cache_data(ttl=86_400, max_entries=128, show_spinner=False)
def cached_parse(prompt: str, sectors: tuple[str, ...], tickers: tuple[str, ...]) -> RebalanceConstraints:
    """Repeat requests (e.g. the example buttons) skip the LLM call. Errors are never cached."""
    return parse_constraints(prompt, list(sectors), list(tickers))


def universe_raw() -> str:
    return st.session_state.get("custom_universe") or DEFAULT_PORTFOLIO.read_text()


# ------------------------------------------------------------------------------ styling
def inject_css(large: bool) -> None:
    st.markdown(f"""
    <style>
      html {{ font-size: {"18px" if large else "16px"}; }}
      .block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }}
      h1, h2, h3 {{ font-family: Georgia, 'Times New Roman', serif !important; font-weight: 500 !important; letter-spacing: -0.01em; }}
      .hero {{ background: linear-gradient(135deg,#132A1E 0%,#1B4332 60%,#24523E 100%); color:#FAF9F6; border-radius:16px;
               padding:26px 30px; margin-bottom:1rem; border:1px solid rgba(200,169,110,.25); box-shadow:0 10px 28px rgba(20,42,30,.12); }}
      .hero .kicker {{ font-size:.74rem; text-transform:uppercase; letter-spacing:.14em; color:#C8A96E; font-weight:600; margin-bottom:6px; }}
      .hero h1 {{ font-size:clamp(1.5rem,3vw,2.2rem); line-height:1.15; margin:0 0 8px; padding:0; color:#FAF9F6 !important; }}
      .hero p {{ margin:0; max-width:760px; line-height:1.5; color:rgba(250,249,246,.92); }}
      .hero .meta {{ margin-top:12px; font-size:.78rem; color:rgba(250,249,246,.72); }}
      div[data-testid="stMetric"] {{ background:#fff; border:1px solid #E5E2DC; border-top:3px solid #1B4332; border-radius:14px;
               padding:12px 16px; box-shadow:0 2px 6px rgba(17,17,17,.03); }}
      div[data-testid="stMetricLabel"] {{ font-size:.74rem; text-transform:uppercase; letter-spacing:.05em; color:#6E6A63; }}
      .stButton > button, .stDownloadButton > button {{ border-radius:10px; border:1px solid #DCD8D0; background:#fff; color:#111; font-weight:500; }}
      .stButton > button:hover, .stDownloadButton > button:hover {{ border-color:#1B4332; color:#1B4332; background:#F4F7F5; }}
      .stButton > button[kind="primary"] {{ background:#1B4332; color:#FAF9F6; border:1px solid #1B4332; }}
      .stButton > button[kind="primary"]:hover {{ background:#132A1E; color:#fff; }}
      section[data-testid="stSidebar"] {{ border-right:1px solid #E5E2DC; }}
      @media (max-width: 640px) {{
        .block-container {{ padding: 1.1rem .9rem 2rem; }}
        .hero {{ padding: 18px 16px; }}
      }}
    </style>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------------- charts
def bars(title: str, labels: list[str], before: list[float], after: list[float] | None = None) -> go.Figure:
    """Horizontal grouped bars: long labels stay readable on phones, hover shows exact %."""
    fig = go.Figure()
    fig.add_bar(name="Current" if after is not None else "Now", y=labels, x=before, orientation="h", marker_color=BEFORE_C,
                hovertemplate="%{y}: %{x:.1%}<extra>Current</extra>")
    if after is not None:
        fig.add_bar(name="Target", y=labels, x=after, orientation="h", marker_color=AFTER_C,
                    hovertemplate="%{y}: %{x:.1%}<extra>Target</extra>")
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(family="Georgia, serif", size=17)), barmode="group", bargap=0.25,
        height=max(280, (34 if after is not None else 22) * len(labels) + 110), paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF", margin=dict(t=64, b=24, l=8, r=12), font=dict(size=12, color="#4A4741"),
        xaxis=dict(tickformat=".0%", gridcolor="#F0EDE6"), yaxis=dict(autorange="reversed", automargin=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0))
    return fig


def show_chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})


def allocation_figure(tickers: list[str], w_before: np.ndarray, w_after: np.ndarray) -> go.Figure:
    idx = [i for i in np.argsort(-np.maximum(w_before, w_after)) if max(w_before[i], w_after[i]) > 5e-4]
    return bars("Current vs. Target Allocation (by holding)", [tickers[i] for i in idx],
                [float(w_before[i]) for i in idx], [float(w_after[i]) for i in idx])


# --------------------------------------------------------------------------------- views
def sidebar() -> tuple[Settings, "st.delta_generator.DeltaGenerator"]:
    with st.sidebar:
        st.markdown("### Settings")
        value_slot = st.empty()
        currency = st.selectbox("Display currency", list(FX_FROM_USD), key="currency",
                                help="Amounts you type are read in this currency. Fixed illustrative FX; securities are USD-priced.")
        target_yoy = st.slider("Target yearly growth (%)", 2.0, 25.0, 10.0, 1.0,
                               help="Only used to estimate the chance of reaching it in one year.") / 100.0
        risk = st.slider("Calmness dial (risk aversion)", 0.1, 20.0, 1.0, 0.1, key="risk",
                         help="1 = balanced. Higher = the solver pays more to avoid big ups and downs.")
        tc = st.number_input("Broker fee per trade (bps)", 0.0, 200.0, 10.0, 1.0, key="tc",
                             help="10 bps = 0.10% of each buy and each sell.")
        st.toggle("Quant mode", key="quant_mode_toggle", help="Show Sharpe, VaR, CVaR, tracking error and the solver's constraints.")
        st.toggle("Large text", key="large_text_toggle", help="Bigger fonts for easier reading.")
        with st.expander("Advanced: own universe, offline demo"):
            up = st.file_uploader("Upload portfolio (.json)", type="json",
                                  help="Needs positions with ticker, name, asset_class, sector, shares.")
            if up is not None and st.session_state.get("_uploaded_name") != up.file_id:
                try:
                    raw = up.getvalue().decode()
                    parse_portfolio_json(raw)
                    st.session_state.update(custom_universe=raw, _uploaded_name=up.file_id, seed_from_shares=True)
                    st.session_state.pop("holdings", None)
                    st.session_state.pop("plan", None)
                    st.rerun()
                except ValueError as e:
                    st.error(f"Invalid portfolio file: {e}")
            st.download_button("Download sample JSON", DEFAULT_PORTFOLIO.read_text(), "portfolio.json", "application/json", width="stretch")
            offline = st.checkbox("Offline demo mode (simulated prices)", key="offline",
                                  help="Fake price history for demos with no internet. Never use for decisions.")
        if st.button("Reset everything", width="stretch"):
            for k in ("custom_universe", "_uploaded_name", "plan", "holdings", "prompt", "seed_from_shares"):
                st.session_state.pop(k, None)
            st.session_state["editor_v"] = st.session_state.get("editor_v", 0) + 1
            st.rerun()
    return Settings(currency, risk, tc, target_yoy, offline, st.session_state.get("quant_mode_toggle", False)), value_slot


def demo_frame(universe: pd.DataFrame, total: float) -> pd.DataFrame:
    px = universe["ref_price"] if "ref_price" in universe else pd.Series(1.0, index=universe.index)
    val = universe["shares"] * px
    w = val / val.sum() if val.sum() > 0 else pd.Series(1.0 / len(universe), index=universe.index)
    return pd.DataFrame({"Ticker": universe.index, "Name": universe["name"].values,
                         "You hold": np.round(w.to_numpy() * total, 2), "Target %": np.round(w.to_numpy() * 100, 1)})


def bump_editor() -> None:
    st.session_state["editor_v"] = st.session_state.get("editor_v", 0) + 1


def holdings_step(universe: pd.DataFrame, md: MarketData, cfg: Settings) -> pd.DataFrame:
    """Step 1. Returns the edited holdings table."""
    st.session_state.setdefault("editor_v", 0)
    hold = st.session_state.get("holdings")
    if hold is None or set(hold["Ticker"]) != set(universe.index):
        hold = demo_frame(universe, 1_000.0)
        if st.session_state.pop("seed_from_shares", False):  # uploaded file: start from its share counts
            amounts = universe["shares"].to_numpy(float) * md.prices.loc[universe.index].to_numpy(float) * fx_rate(cfg.currency)
            hold = demo_frame(universe, 1.0)
            hold["You hold"] = np.round(amounts, 2)
            hold["Target %"] = np.round(amounts / max(amounts.sum(), 1e-9) * 100, 1)
        st.session_state["holdings"] = hold
        bump_editor()

    with st.container(border=True):
        st.subheader("1 · What do you hold?")
        c1, c2, c3 = st.columns([1.3, 1, 1], vertical_alignment="bottom")
        size = c1.selectbox("Demo portfolio size", DEMO_AMOUNTS, index=2, key="demo_size",
                            format_func=lambda a: f"{DEMO_LABELS[a]} · {money(a / fx_rate(cfg.currency), cfg.currency)}",
                            help="Fills the table with a sample 20-holding mix, so you can try the tool in one click.")
        if c2.button("Load demo portfolio", width="stretch"):
            st.session_state["holdings"] = demo_frame(universe, size)
            bump_editor()
            st.rerun()
        if c3.button("Clear amounts", width="stretch", help="Set every amount to zero, then type your own."):
            cleared = st.session_state["holdings"].copy()
            cleared["You hold"] = 0.0
            st.session_state["holdings"] = cleared
            bump_editor()
            st.rerun()
        st.caption(f"Type the current value of each holding in **{cfg.currency}**. Leave 0 for things you don't own "
                   "(they can still be bought). Edit the table like a spreadsheet.")
        edited = st.data_editor(
            st.session_state["holdings"], key=f"holdings_editor_{st.session_state['editor_v']}", hide_index=True,
            width="stretch", height=min(36 * (len(universe) + 1) + 3, 520), disabled=["Ticker", "Name"],
            column_order=["Ticker", "Name", "You hold", "Target %"],
            column_config={
                "Ticker": st.column_config.TextColumn("Ticker", width="small"),
                "Name": st.column_config.TextColumn("Name", width="medium"),
                "You hold": st.column_config.NumberColumn("You hold", min_value=0.0, max_value=MAX_AMOUNT, step=1.0, format="%.2f",
                                                          help="Current value of this holding. Blank or negative counts as 0.",
                                                          required=False),
                "Target %": st.column_config.NumberColumn("Target %", min_value=0.0, max_value=100.0, step=0.5, format="%.1f",
                                                          help="Only used in 'Use my own target %' mode. Doesn't need to add to 100: "
                                                               "it is scaled proportionally.", required=False)})
    return edited


def money_metrics(total_usd: float, cfg: Settings, weights: np.ndarray, tickers: list[str]) -> None:
    k1, k2, k3 = st.columns(3)
    k1.metric("Portfolio value", money(total_usd, cfg.currency))
    k2.metric("Holdings with money", f"{int((weights > 1e-9).sum())} of {len(tickers)}")
    k3.metric("Largest position", f"{tickers[int(np.argmax(weights))]} · {weights.max():.0%}")


def diagnostics_df(r: RebalanceResult) -> pd.DataFrame:
    labels = {"single_position_cap": "single position cap", "excluded_tickers": "excluded tickers", "sector_caps": "sector caps",
              "asset_class_lower_bounds": "asset class minimums", "asset_class_upper_bounds": "asset class maximums"}
    cap = r.constraints_applied.max_turnover if r.constraints_applied else float("nan")
    d, need = r.diagnostics, r.diagnostics.get("all_but_turnover")
    rows = [{"Scenario": "Your requested trading limit", "Minimum trading needed": f"{cap:.1%}", "Works?": "-"},
            {"Scenario": "All your rules together", "Works?": "Yes" if need is not None and need <= cap else "No",
             "Minimum trading needed": "Impossible at any level" if need is None else f"{need:.1%}"}]
    for key, label in labels.items():
        if f"without_{key}" in d:
            v = d[f"without_{key}"]
            rows.append({"Scenario": f"If you relax the {label}", "Works?": "Yes" if v is not None and v <= cap else "No",
                         "Minimum trading needed": "Still impossible" if v is None else f"{v:.1%}"})
    return pd.DataFrame(rows)


def show_infeasible(r: RebalanceResult) -> None:
    st.warning("**These goals pull in opposite directions, so no trades were generated.** Here is what blocks the plan and the smallest fixes.")
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        st.markdown("#### What is blocking the plan?")
        st.dataframe(diagnostics_df(r), hide_index=True, width="stretch")
        with st.expander("Technical detail"):
            st.write(r.infeasibility_reason)
    with right:
        st.markdown("#### Easiest ways to fix it")
        tips = relaxation_suggestions(r)
        st.markdown("\n".join(f"- {t[0].upper() + t[1:]}" for t in tips) if tips
                    else "- Loosen two rules slightly at the same time.")


def trades_frame(r: RebalanceResult, universe: pd.DataFrame, c: RebalanceConstraints | None, md: MarketData, cfg: Settings) -> pd.DataFrame:
    fx = fx_rate(cfg.currency)
    hist = (md.returns.mean() * 252).to_dict()  # past 2-yr average log return, NOT the model's shrunk mu
    rows = []
    for t in r.trades:
        rows.append({
            "Action": "▼ Sell" if t.action == "SELL" else "▲ Buy", "Ticker": t.ticker,
            "Amount": t.notional_usd * fx, "≈ Shares": (t.shares if t.shares else t.notional_usd / t.price),
            "Price": t.price * fx, "Weight before": t.weight_before, "Weight after": t.weight_after,
            "Why": reason_for(t, r, c, universe.loc[t.ticker, "sector"], universe.loc[t.ticker, "asset_class"]),
            "Past 2-yr return / yr": hist.get(t.ticker, float("nan"))})
    return pd.DataFrame(rows)


def show_plan(plan: dict, cfg: Settings, universe: pd.DataFrame, md: MarketData, fractional: bool) -> None:
    r: RebalanceResult = plan["result"]
    with st.container(border=True):
        st.caption("YOUR DECISION SUMMARY")
        st.write(plan["memo"])
        if cfg.currency != "USD" and plan["mode"] == MODE_GOAL:
            st.caption("Dollar figures in this written summary are USD.")
    if r.status == "INFEASIBLE":
        show_infeasible(r)
        return
    a, b, v = r.pre_metrics, r.post_metrics, r.portfolio_value_usd
    exp_ret = b.annualized_return  # the model's own expected return; no hand-added constants
    p_pos = prob_above(0.0, exp_ret, b.annualized_volatility)
    p_tgt = prob_above(cfg.target_yoy, exp_ret, b.annualized_volatility)
    sells = sum(t.notional_usd for t in r.trades if t.action == "SELL")
    buys = sum(t.notional_usd for t in r.trades if t.action == "BUY")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Trades to make", len(r.trades), f"{r.one_way_turnover:.1%} of portfolio traded", delta_color="off")
    if cfg.quant:
        k2.metric("Annual volatility", f"{b.annualized_volatility:.2%}", f"{b.annualized_volatility - a.annualized_volatility:+.2%}", delta_color="inverse")
        k3.metric("Sharpe ratio", f"{b.sharpe_ratio:.2f}", f"{b.sharpe_ratio - a.sharpe_ratio:+.2f}")
    else:
        k2.metric("Typical yearly swing", f"±{money(v * b.annualized_volatility, cfg.currency)}",
                  f"{money(v * (b.annualized_volatility - a.annualized_volatility), cfg.currency)}/yr", delta_color="inverse",
                  help="Lower is calmer, not a loss of money. One standard deviation of yearly return on your balance.")
        k3.metric("Chance of a profit (1 yr)", f"{p_pos:.0%}", f"{p_tgt:.0%} chance of +{cfg.target_yoy:.0%}", delta_color="off",
                  help="Rough normal-curve estimate from 2 years of past data. Not a forecast.")
    cash_left = max(sells - buys, 0.0)
    k4.metric("Est. trading fees", money(r.estimated_tc_usd, cfg.currency, cents=True),
              f"{money(cash_left, cfg.currency, cents=True)} cash left", delta_color="off")
    st.caption(f"Model's expected return after trades: **{exp_ret:.1%}/yr** (historical estimate, heavily uncertain).")

    names = ["1 · Buy / sell plan", "2 · Current vs. target", "3 · Risk before / after"] + (["4 · Solver details"] if cfg.quant else [])
    tabs = st.tabs(names)
    with tabs[0]:
        m1, m2 = st.columns(2)
        m1.metric("Total to sell", money(sells, cfg.currency))
        m2.metric("Total to buy", money(buys, cfg.currency))
        if not r.trades:
            st.info("Your portfolio already satisfies every rule. No trades needed.")
        else:
            df = trades_frame(r, universe, plan["constraints"], md, cfg)
            view = df.copy()
            view["Weight"] = [f"{x:.1%} → {y:.1%}" for x, y in zip(df["Weight before"], df["Weight after"])]
            prefix = CURRENCY_PREFIX.get(cfg.currency, "$")
            cols = ["Action", "Ticker", "Amount", "≈ Shares", "Weight", "Why"] + (["Price", "Past 2-yr return / yr"] if cfg.quant else [])
            st.dataframe(view, hide_index=True, width="stretch", column_order=cols, column_config={
                "Amount": st.column_config.NumberColumn(f"Amount ({cfg.currency})", format=f"{prefix}%.2f"),
                "≈ Shares": st.column_config.NumberColumn("≈ Shares", format="%d" if not fractional else "%.3f",
                                                          help="Whole shares" if not fractional else "Fractional shares; round if your broker needs whole shares."),
                "Price": st.column_config.NumberColumn(f"Price ({cfg.currency})", format=f"{prefix}%.2f"),
                "Past 2-yr return / yr": st.column_config.NumberColumn(format="%.1f%%", help="Past average, shown for context only."),
                "Why": st.column_config.TextColumn("Why this move?", width="large")})
            st.download_button("Download plan (CSV)", df.to_csv(index=False), "rebalance_plan.csv", "text/csv")
            st.caption("Sell first, then buy. Amounts are in " + cfg.currency +
                       (". Share counts are rounded to whole shares." if not fractional else ". Fractional-share mode.") +
                       f" Cash left over: {money(cash_left, cfg.currency, cents=True)}.")
    with tabs[1]:
        show_chart(allocation_figure(plan["tickers"], plan["w0"], plan["w_post"]))
        c1, c2 = st.columns(2, gap="large")
        with c1:
            show_chart(bars("Sectors", sorted(a.sector_exposures), [a.sector_exposures[k] for k in sorted(a.sector_exposures)],
                            [b.sector_exposures.get(k, 0) for k in sorted(a.sector_exposures)]))
        with c2:
            show_chart(bars("Stocks / bonds / alternatives", sorted(a.asset_class_exposures),
                            [a.asset_class_exposures[k] for k in sorted(a.asset_class_exposures)],
                            [b.asset_class_exposures.get(k, 0) for k in sorted(a.asset_class_exposures)]))
    with tabs[2]:
        rows = [("Typical yearly swing (volatility)", a.annualized_volatility, b.annualized_volatility, "pct"),
                ("Biggest 5 positions combined", a.top_5_concentration, b.top_5_concentration, "pct")]
        if cfg.quant:
            rows += [("Sharpe ratio", a.sharpe_ratio, b.sharpe_ratio, "num"), ("95% VaR (1-day)", a.var_95, b.var_95, "pct"),
                     ("95% CVaR (1-day)", a.cvar_95, b.cvar_95, "pct"), ("Tracking error vs benchmark", a.tracking_error, b.tracking_error, "pct")]
        meaning = {"Typical yearly swing (volatility)": "How much value bounces around in a year",
                   "Biggest 5 positions combined": "Share held in your five largest holdings",
                   "Sharpe ratio": "Return per unit of risk", "95% VaR (1-day)": "Typical worst-day loss (95% of days)",
                   "95% CVaR (1-day)": "Average loss on the worst 5% of days", "Tracking error vs benchmark": "How far you drift from the benchmark"}
        st.dataframe(pd.DataFrame([{"Metric": n, "Meaning": meaning[n], "Before": f"{x:.2%}" if k == "pct" else f"{x:.2f}", "After": f"{y:.2%}" if k == "pct" else f"{y:.2f}",
                                    "Change": f"{'▲' if y - x > 1e-12 else '▼' if y - x < -1e-12 else '•'} {y - x:+.2%}" if k == "pct" else f"{y - x:+.2f}"}
                                   for n, x, y, k in rows]), hide_index=True, width="stretch")
        st.caption("Model estimates from 2 years of daily returns. Not future guarantees.")
    if cfg.quant:
        with tabs[3]:
            st.json(json.loads(plan["constraints"].model_dump_json()) if plan["constraints"] else {"mode": "user-supplied target weights"})


def show_baseline(md: MarketData, portfolio: Portfolio, w0: np.ndarray, cfg: Settings, v_usd: float) -> None:
    m = compute_metrics(w0, md, portfolio)
    st.subheader("Your portfolio today")
    k1, k2, k3 = st.columns(3)
    k1.metric("Typical yearly swing", f"±{money(v_usd * m.annualized_volatility, cfg.currency)}", f"{m.annualized_volatility:.1%} volatility", delta_color="off")
    k2.metric("Chance of a profit (1 yr)", f"{prob_above(0.0, m.annualized_return, m.annualized_volatility):.0%}", delta_color="off",
              help="Rough normal-curve estimate from 2 years of past data.")
    k3.metric("Biggest 5 positions", f"{m.top_5_concentration:.0%}", help="Share of the portfolio in the five largest holdings.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        show_chart(bars("Sectors", sorted(m.sector_exposures), [m.sector_exposures[k] for k in sorted(m.sector_exposures)]))
    with c2:
        show_chart(bars("Stocks / bonds / alternatives", sorted(m.asset_class_exposures), [m.asset_class_exposures[k] for k in sorted(m.asset_class_exposures)]))


def faq() -> None:
    with st.expander("How it works & FAQ: portfolio rebalancing calculator"):
        st.markdown("""
**What is portfolio rebalancing?** Over time winners grow and losers shrink, so your mix drifts away from what you intended. Rebalancing
means selling some of what grew and buying some of what lagged to restore the mix, or to meet new rules.

**How does this rebalancing calculator work?** You enter your holdings. Either (a) describe a goal in plain English, and an AI model turns it
into rules (position caps, sector caps, bond minimums, exclusions, a turnover limit) which a deterministic convex solver applies, or (b) type your own
target %, and the app computes the exact buy/sell amounts. The AI never calculates numbers; every figure comes from Python.

**How often should I rebalance?** Common rules of thumb are once a year or when a holding drifts about 5 percentage points from its target.
This tool does not decide that for you.

**What does "turnover" mean?** The share of your portfolio that is sold (and re-bought elsewhere). A 20% turnover limit keeps changes small and fees low.

**Does it include taxes?** No. Selling in a taxable account can trigger capital gains tax, and some accounts have trading rules. Check before you trade.

**Where do prices come from?** Free daily data from Yahoo Finance via `yfinance` (2 years), cached for an hour. Offline demo mode uses simulated data.

**Is my data stored?** Your table stays in your browser session and is not saved. In *Describe my goal* mode your sentence is sent to the Claude API (Anthropic)
to parse it, and the computed trade figures are sent to write the summary. *Use my own target %* mode makes no AI calls.

**Who is it for?** Self-directed investors who want a plain-English way to plan trades. It is not a robo-adviser, and it is long-only (no shorting or leverage).
""")


# ------------------------------------------------------------------------------- pipeline
def build_plan(universe: pd.DataFrame, bench: str, md: MarketData, cfg: Settings, mode: str, amounts: np.ndarray,
               targets: np.ndarray, total_usd: float, fractional: bool, prompt: str, manual_json: str) -> None:
    """Run the solver (or the target math) and store the plan in session state."""
    w = normalize(amounts)
    try:
        portfolio = reference_portfolio(universe, md, w, bench)
        w0, _ = current_weights(portfolio, md)
        if mode == MODE_TARGET:
            w_t = normalize(targets)
            ref = plan_from_targets(portfolio, md, w0, w_t, cfg.tc)
            constraints, memo_src = None, None
        else:
            if manual_json:
                parsed = RebalanceConstraints.model_validate_json(manual_json)
            else:
                with st.spinner("1/3 · Understanding your goal..."):
                    parsed = cached_parse(prompt, tuple(sorted(universe["sector"].unique())), tuple(universe.index))
            merged = parsed.model_dump()
            if "risk_aversion" not in parsed.model_fields_set:
                merged["risk_aversion"] = cfg.risk
            if "transaction_cost_bps" not in parsed.model_fields_set:
                merged["transaction_cost_bps"] = cfg.tc
            constraints = RebalanceConstraints(**merged)
            with st.spinner("2/3 · Calculating the best trades..."):
                ref = rebalance(portfolio, md, constraints)
            memo_src = prompt or "(constraints entered manually)"
        result = to_user_scale(ref, total_usd, cfg.tc, fractional)
        if memo_src is None:
            memo = summary_text(result, cfg)
        else:
            with st.spinner("3/3 · Writing your plain-English summary..."):
                memo = generate_client_memo(result, memo_src)
        post = w0.copy()
        for t in result.trades:
            post[md.tickers.index(t.ticker)] = t.weight_after
        st.session_state["plan"] = dict(result=result, memo=memo, constraints=constraints, mode=mode, w0=w0, w_post=post,
                                        tickers=list(md.tickers),
                                        sig=plan_signature(cfg, mode, w, normalize(targets) if mode == MODE_TARGET else w, total_usd))
    except (ConstraintParseError, ValueError) as e:
        st.session_state.pop("plan", None)
        st.error(str(e))
    except RuntimeError as e:
        st.session_state.pop("plan", None)
        st.error(str(e))
        st.info(f"No API key or solver problem? Switch step 2 to **{MODE_TARGET}**; it needs no AI.")
    except Exception as e:  # keep the page alive on anything unexpected
        st.session_state.pop("plan", None)
        st.error(f"Something unexpected went wrong ({type(e).__name__}: {e}). Your inputs are unchanged.")


def summary_text(r: RebalanceResult, cfg: Settings) -> str:
    sells = [t for t in r.trades if t.action == "SELL"]
    buys = [t for t in r.trades if t.action == "BUY"]
    if not r.trades:
        return "Your holdings already match your targets, so no trades are needed."
    a, b = r.pre_metrics.annualized_volatility, r.post_metrics.annualized_volatility
    v = r.portfolio_value_usd
    return (f"To reach your target mix, sell {money(sum(t.notional_usd for t in sells), cfg.currency)} across {len(sells)} holdings and buy "
            f"{money(sum(t.notional_usd for t in buys), cfg.currency)} across {len(buys)}. Estimated fees: "
            f"{money(r.estimated_tc_usd, cfg.currency, cents=True)}. Your typical yearly swing moves from ±{money(v * a, cfg.currency)} to "
            f"±{money(v * b, cfg.currency)} (model estimate, not a guarantee).")


def main() -> None:
    st.set_page_config(page_title=PAGE_TITLE, page_icon="⚖️", layout="wide", initial_sidebar_state="auto",
                       menu_items={"About": "Portfolio rebalancing calculator. Educational tool, not financial advice."})
    inject_css(st.session_state.get("large_text_toggle", False))
    cfg, value_slot = sidebar()
    try:
        universe, bench = parse_portfolio_json(universe_raw())
    except ValueError as e:
        st.error(f"Portfolio file problem: {e}")
        st.stop()

    st.markdown(f"""<div class="hero"><div class="kicker">Portfolio rebalancing calculator</div>
      <h1>Rebalance your portfolio in 3 steps</h1><p>{INTRO}</p>
      <div class="meta">Deterministic convex solver · long-only (no shorting or leverage) · 2 years of price history</div></div>""",
                unsafe_allow_html=True)

    try:
        md = load_md(universe_raw(), cfg.offline)
    except Exception as e:
        st.error(f"Could not load market prices: {e}")
        st.info("Open **Advanced** in the sidebar and tick **Offline demo mode** to try the app with simulated prices.")
        st.stop()
    if md.source == "synthetic":
        st.warning("**DEMO DATA.** Prices are simulated, not real. Do not act on these results.")
    else:
        st.caption(f"{price_date_label(md)} · source: Yahoo Finance")

    edited = holdings_step(universe, md, cfg)
    amounts = clean_amounts(edited["You hold"])
    targets = clean_amounts(edited["Target %"], 100.0)
    total_amt = float(amounts.sum())
    total_usd = total_amt / fx_rate(cfg.currency)
    value_slot.metric("Your portfolio", money(total_usd, cfg.currency))
    if total_amt < MIN_TOTAL:
        st.error(f"Enter at least {MIN_TOTAL:,.0f} {cfg.currency} across your holdings (or press **Load demo portfolio**).")
        faq()
        st.caption(DISCLAIMER)
        st.stop()
    weights = normalize(amounts)
    money_metrics(total_usd, cfg, weights, list(universe.index))
    st.session_state.setdefault("fractional", total_usd < 10_000)  # default once; never pass a changing value=
    fractional = st.toggle("My broker allows fractional shares", key="fractional",
                           help="On: exact dollar amounts. Off: whole-share trades.")

    auto_prompt: str | None = None
    run = False
    manual_json = ""
    with st.container(border=True):
        st.subheader("2 · What do you want to do?")
        mode = st.radio("Method", [MODE_GOAL, MODE_TARGET], horizontal=True, key="mode", label_visibility="collapsed",
                        help="'Describe my goal' uses AI + an optimiser. 'Use my own target %' just does the math on the Target % column.")
        if mode == MODE_GOAL:
            cols = st.columns(len(EXAMPLES), gap="medium")
            for col, (title, full, sub) in zip(cols, EXAMPLES):
                with col:
                    if st.button(title, width="stretch", help=sub):
                        st.session_state["prompt"] = full
                        auto_prompt = full
                    st.caption(sub)
            prompt = st.text_area("Or write your own goal", key="prompt", height=78, max_chars=500,
                                  placeholder="Example: Keep Tech under 15%, drop Exxon (XOM), and keep changes small",
                                  help="Mention caps (per stock or sector), minimums (e.g. bonds), tickers to exclude, and how much you're willing to trade.")
            if cfg.quant and st.checkbox("Skip AI: enter rules as JSON", key="manual"):
                manual_json = st.text_area("Constraints JSON", height=130, key="manual_json", value=RebalanceConstraints().model_dump_json(indent=2))
            run = st.button("Build my plan", type="primary", width="stretch", disabled=not (prompt.strip() or manual_json))
        else:
            prompt = ""
            t_sum = float(targets.sum())
            c1, c2 = st.columns([1, 1], vertical_alignment="center")
            c1.metric("Targets add up to", f"{t_sum:.1f}%", f"{t_sum - 100:+.1f} vs 100%" if abs(t_sum - 100) > 0.05 else "OK",
                      delta_color="off" if abs(t_sum - 100) <= 0.05 else "inverse")
            if t_sum <= 0:
                st.error("Enter at least one target % in the table above.")
            elif abs(t_sum - 100) > 0.05:
                st.warning(f"Your targets add up to {t_sum:.1f}%, not 100%. They'll be scaled proportionally, or fix them in the table.")
                if c2.button("Scale my targets to 100%", width="stretch"):
                    fixed = st.session_state["holdings"].copy()
                    fixed["You hold"] = amounts
                    fixed["Target %"] = np.round(targets / t_sum * 100, 1)
                    st.session_state["holdings"] = fixed
                    bump_editor()
                    st.rerun()
            run = st.button("Build my plan", type="primary", width="stretch", disabled=t_sum <= 0)

    if auto_prompt is not None:
        build_plan(universe, bench, md, cfg, MODE_GOAL, amounts, targets, total_usd, fractional, auto_prompt, "")
    elif run:
        build_plan(universe, bench, md, cfg, mode, amounts, targets, total_usd, fractional, prompt, manual_json)

    plan = st.session_state.get("plan")
    st.markdown("")
    if plan:
        if plan["sig"] != plan_signature(cfg, plan["mode"], weights, normalize(targets) if plan["mode"] == MODE_TARGET else weights, total_usd):
            st.warning("Your inputs changed after this plan was built. Press **Build my plan** to refresh it.")
        show_plan(plan, cfg, universe, md, fractional)
    else:
        portfolio = reference_portfolio(universe, md, weights, bench)
        w0, _ = current_weights(portfolio, md)
        show_baseline(md, portfolio, w0, cfg, total_usd)

    faq()
    st.divider()
    st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
