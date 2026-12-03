"""Portfolio Rebalancing Calculator (Streamlit). Run: streamlit run app.py"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

"""Portfolio Rebalancing Calculator (Streamlit). Run: streamlit run app.py"""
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
from src.i18n import render_sidebar_header, t
from src.llm import ConstraintParseError, generate_client_memo, parse_constraints, relaxation_suggestions
from src.optimizer import compute_metrics, current_weights, rebalance, transaction_cost_usd
from src.schemas import RebalanceConstraints, RebalanceResult, TradeOrder

# ── Single Page Config at Top ────────────────────────────────────────────────
st.set_page_config(
    page_title="Portfolio & Index Rebalancer | Vanguard, SMI, DAX, S&P 500 & Nasdaq",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "Educational index & portfolio rebalancing tool — not financial advice."},
)

STARTER_PACK_KEYS = [
    (
        "pack_steady",
        "pack_steady_desc",
        {
            "VT": 0.30,
            "CSSMI.SW": 0.20,
            "BND": 0.35,
            "GLD": 0.15,
        },
    ),
    (
        "pack_balanced",
        "pack_balanced_desc",
        {
            "VT": 0.30,
            "VOO": 0.25,
            "CSSMI.SW": 0.15,
            "EXS1.DE": 0.15,
            "BND": 0.15,
        },
    ),
    (
        "pack_growth",
        "pack_growth_desc",
        {
            "QQQ": 0.30,
            "VOO": 0.35,
            "VT": 0.20,
            "EEM": 0.15,
        },
    ),
    (
        "pack_hybrid",
        "pack_hybrid_desc",
        {
            "VOO": 0.35,
            "VT": 0.25,
            "NVDA": 0.12,
            "MSFT": 0.10,
            "AAPL": 0.08,
            "NESN.SW": 0.10,
        },
    ),
]

EXAMPLES = [
    (
        "Cap Nasdaq / Tech at 20%",
        "Cap US Tech & Growth at 20% and keep turnover under 25%",
        "Prevents one growth engine from dominating your mix.",
    ),
    (
        "Boost Bonds to ≥ 30%",
        "Increase Fixed Income to at least 30%",
        "Adds a steadier cushion if stocks pull back.",
    ),
    (
        "Stress Test · Conflicting Rules",
        "Cut volatility with max 5% per position and 5% turnover",
        "Shows when rules conflict and how to loosen them.",
    ),
]

FX_FROM_USD = {"USD": 1.0, "CHF": 0.88, "EUR": 0.92}
CURRENCY_PREFIX = {"USD": "$", "CHF": "CHF ", "EUR": "€"}
DEMO_AMOUNTS = [500.0, 2_500.0, 10_000.0, 25_000.0, 100_000.0]
DEMO_LABELS = {
    500.0: "First steps",
    2_500.0: "Starter",
    10_000.0: "Building",
    25_000.0: "Everyday saver",
    100_000.0: "Long-term",
}

REF_VALUE = 2_000_000.0
MAX_AMOUNT = 1_000_000_000.0
MIN_TOTAL = 10.0
DUST_WEIGHT = 1e-3
REQUIRED_COLUMNS = ["ticker", "name", "asset_class", "sector", "shares"]
PRIMARY_BLUE, POSITIVE_GREEN, MUTED_SLATE = "#1A73E8", "#137333", "#9AA0A6"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PORTFOLIO = BASE_DIR / "data" / "default_portfolio.json"


@dataclass(frozen=True)
class Settings:
    currency: str
    risk: float
    tc: float
    target_yoy: float
    offline: bool
    quant: bool


# ── Validation & Pure Math Helpers ───────────────────────────────────────────
def parse_portfolio_json(raw: str) -> tuple[pd.DataFrame, str]:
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
    arr = np.nan_to_num(pd.to_numeric(series, errors="coerce").to_numpy(float), nan=0.0, posinf=hi, neginf=0.0)
    return np.clip(arr, 0.0, hi)


def normalize(values: np.ndarray) -> np.ndarray | None:
    total = float(values.sum())
    return None if total <= 0 else values / total


def reference_portfolio(universe: pd.DataFrame, md: MarketData, weights: np.ndarray, benchmark: str) -> Portfolio:
    prices = md.prices.loc[universe.index].to_numpy(float)
    pos = universe.copy()
    pos["shares"] = np.round(weights * REF_VALUE / prices)
    if pos["shares"].sum() <= 0:
        raise ValueError("Holdings are too small to build a plan.")
    return Portfolio(pos, benchmark)


def plan_from_targets(portfolio: Portfolio, md: MarketData, w0: np.ndarray, w_t: np.ndarray, tc_bps: float) -> RebalanceResult:
    total = float(REF_VALUE)
    prices = md.prices.loc[md.tickers].to_numpy(float)
    delta = np.where(np.abs(w_t - w0) > DUST_WEIGHT, w_t - w0, 0.0)
    w_after = w0 + delta
    trades = [
        TradeOrder(
            ticker=tk,
            action="BUY" if delta[i] > 0 else "SELL",
            shares=int(round(abs(delta[i]) * total / prices[i])),
            price=float(prices[i]),
            notional_usd=float(abs(delta[i]) * total),
            weight_before=float(w0[i]),
            weight_after=float(w_after[i]),
            weight_delta=float(delta[i]),
        )
        for i, tk in enumerate(md.tickers)
        if delta[i] != 0.0
    ]
    trades.sort(key=lambda x: (x.action != "SELL", -x.notional_usd))
    gross = sum(tr.notional_usd for tr in trades)
    return RebalanceResult(
        status="OPTIMAL",
        pre_metrics=compute_metrics(w0, md, portfolio),
        post_metrics=compute_metrics(w_after, md, portfolio),
        trades=trades,
        one_way_turnover=0.5 * gross / total,
        gross_traded_usd=gross,
        estimated_tc_usd=transaction_cost_usd(gross, tc_bps),
        portfolio_value_usd=total,
        target_weights={tk: float(w_t[i]) for i, tk in enumerate(md.tickers)},
    )


def _fund_buys_from_sells(trades: list[TradeOrder], v_usd: float) -> list[TradeOrder]:
    trades = list(trades)
    sells = sum(tr.notional_usd for tr in trades if tr.action == "SELL")
    while sum(tr.notional_usd for tr in trades if tr.action == "BUY") > sells + 1e-9:
        buys = [i for i, tr in enumerate(trades) if tr.action == "BUY" and tr.shares > 0]
        if not buys:
            break
        i = max(buys, key=lambda k: trades[k].notional_usd - abs(trades[k].weight_after - trades[k].weight_before) * v_usd)
        tr = trades[i]
        trades[i] = tr.model_copy(update={"shares": tr.shares - 1, "notional_usd": (tr.shares - 1) * tr.price})
    return [tr for tr in trades if tr.shares > 0]


def to_user_scale(r: RebalanceResult, v_usd: float, tc_bps: float, fractional: bool) -> RebalanceResult:
    if r.status != "OPTIMAL":
        return r.model_copy(update={"portfolio_value_usd": v_usd})
    trades: list[TradeOrder] = []
    for tr in r.trades:
        value = abs(tr.weight_after - tr.weight_before) * v_usd
        if fractional:
            shares, value = 0, round(value, 2)
            if value < 0.01:
                continue
        else:
            shares = int(round(value / tr.price))
            if tr.action == "SELL":
                shares = min(shares, int(round(tr.weight_before * v_usd / tr.price)))
            value = shares * tr.price
            if shares == 0:
                continue
        trades.append(tr.model_copy(update={"shares": shares, "notional_usd": value}))
    if not fractional:
        trades = _fund_buys_from_sells(trades, v_usd)
    gross = sum(tr.notional_usd for tr in trades)
    return r.model_copy(
        update={
            "trades": trades,
            "gross_traded_usd": gross,
            "one_way_turnover": 0.5 * gross / v_usd,
            "estimated_tc_usd": transaction_cost_usd(gross, tc_bps),
            "portfolio_value_usd": v_usd,
            "cash_residual_usd": r.cash_residual_usd * v_usd / r.portfolio_value_usd if r.portfolio_value_usd else 0.0,
        }
    )


def reason_for(tr: TradeOrder, r: RebalanceResult, c: RebalanceConstraints | None, sector: str, asset_class: str) -> str:
    if c is None:
        return "Moves toward your target %"
    pre = r.pre_metrics
    if tr.action == "SELL":
        if tr.ticker in c.exclude_tickers:
            return "You asked to exclude it"
        cap = c.sector_caps.get(sector)
        if cap is not None and pre.sector_exposures.get(sector, 0) > cap + 1e-9:
            return f"Brings {sector} under your {cap:.0%} cap"
        if tr.weight_before > c.max_single_position_weight + 1e-9:
            return f"Trims a position above your {c.max_single_position_weight:.0%} limit"
        if pre.asset_class_exposures.get(asset_class, 0) > c.asset_class_bounds.get(asset_class, (0, 1))[1] + 1e-9:
            return f"Brings {asset_class} under your maximum"
        return "Funds higher-upside or better-balanced index buys"
    if pre.asset_class_exposures.get(asset_class, 1) < c.asset_class_bounds.get(asset_class, (0, 1))[0] - 1e-9:
        return f"Raises {asset_class} toward your minimum"
    return "Improves risk-adjusted return within your limits"


def prob_above(target: float, exp_return: float, vol: float) -> float:
    if vol <= 1e-9:
        return 1.0 if exp_return > target else 0.0
    return 0.5 * (1.0 - math.erf((target - exp_return) / (vol * math.sqrt(2.0))))


def plan_signature(cfg: Settings, mode_key: str, weights: np.ndarray, targets: np.ndarray, total: float) -> tuple:
    rnd = lambda a: tuple(np.round(a, 5))  # noqa: E731
    return (
        cfg.offline,
        round(cfg.risk, 4),
        round(cfg.tc, 4),
        cfg.currency,
        mode_key,
        rnd(weights),
        rnd(targets) if mode_key == "mode_target" else (),
        round(total, 2),
    )


def fx_rate(currency: str) -> float:
    return FX_FROM_USD.get(currency, 1.0)


def money(usd: float, currency: str, cents: bool = False) -> str:
    v = usd * fx_rate(currency)
    sign = "-" if v < 0 else ""
    v = abs(v)
    prefix = CURRENCY_PREFIX.get(currency, "$")
    return f"{sign}{prefix}{v:,.2f}" if cents or v < 1_000 else f"{sign}{prefix}{v:,.0f}"


def price_date_label(md: MarketData) -> str:
    if md.source == "synthetic":
        return "Simulated demo prices"
    try:
        return f"Live prices as of {pd.Timestamp(md.returns.index[-1]).strftime('%b %d, %Y')} close"
    except Exception:
        return "Latest daily close"


def _max_drift_pp(tickers: list[str], w_cur: np.ndarray, plan: dict | None) -> float:
    if plan and plan.get("result") and getattr(plan["result"], "trades", None):
        w_after = np.array(
            [next((tr.weight_after for tr in plan["result"].trades if tr.ticker == tk), w_cur[i]) for i, tk in enumerate(tickers)],
            dtype=float,
        )
        return float(np.max(np.abs(w_cur - w_after)) * 100.0)
    return 0.0


# ── Caching ──────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner="Loading latest index & market prices...")
def load_md(universe_json: str, offline: bool) -> MarketData:
    df, bench = parse_portfolio_json(universe_json)
    pf = Portfolio(df, bench)
    return synthetic_market_data(pf) if offline else load_market_data(pf)


@st.cache_data(ttl=86_400, max_entries=128, show_spinner=False)
def cached_parse(prompt: str, sectors: tuple[str, ...], tickers: tuple[str, ...]) -> RebalanceConstraints:
    return parse_constraints(prompt, list(sectors), list(tickers))


@st.cache_data(show_spinner=False)
def _base_portfolio_raw() -> str:
    return DEFAULT_PORTFOLIO.read_text()


def universe_raw() -> str:
    return st.session_state.get("custom_universe") or _base_portfolio_raw()


# ── Unified Clean Sans-Serif Styling ─────────────────────────────────────────
def inject_css(large: bool) -> None:
    base_size = "17px" if large else "15px"
    metric_val = "1.65rem" if large else "1.35rem"
    st.markdown(
        f"""
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

          html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            font-size: {base_size};
            color: #1F1F1F;
          }}
          h1, h2, h3 {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
            font-weight: 600 !important;
            letter-spacing: -0.02em;
            color: #1F1F1F;
          }}
          .block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1200px; }}

          .top-kicker {{
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #1A73E8;
            font-weight: 600;
            margin-bottom: 4px;
          }}
          .top-lead {{
            margin: 2px 0 6px 0;
            font-size: 1.02rem;
            font-weight: 500;
            color: #1F1F1F;
            line-height: 1.4;
          }}
          .top-sub {{
            margin: 0;
            max-width: 820px;
            line-height: 1.48;
            color: #5F6368;
            font-size: 0.9rem;
          }}
          .top-meta {{
            margin-top: 6px;
            font-size: 0.78rem;
            color: #5F6368;
            padding-bottom: 12px;
            border-bottom: 1px solid #E8EAED;
          }}

          .desk-strip {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            background: #F8F9FA;
            border: 1px solid #DADCE0;
            border-radius: 14px;
            padding: 12px 14px;
            margin: 12px 0 12px 0;
          }}
          .desk-cell {{
            background: #FFFFFF;
            border: 1px solid #E8EAED;
            border-radius: 10px;
            padding: 10px 14px;
          }}
          .desk-lbl {{
            font-size: 0.71rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #5F6368;
            font-weight: 600;
          }}
          .desk-val {{
            font-size: 1.2rem;
            font-weight: 700;
            color: #1F1F1F;
            margin-top: 2px;
          }}
          .desk-sub {{
            font-size: 0.77rem;
            color: #5F6368;
            margin-top: 2px;
          }}
          @media (max-width: 820px) {{
            .desk-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
          }}

          div[data-testid="stMetric"] {{
            background: #FFFFFF;
            border: 1px solid #DADCE0;
            border-radius: 12px;
            padding: 13px 16px;
            box-shadow: 0 1px 2px rgba(60, 64, 67, 0.05);
          }}
          div[data-testid="stMetricLabel"] {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #5F6368;
            font-weight: 600;
          }}
          div[data-testid="stMetricValue"] {{
            font-size: {metric_val};
            font-weight: 600;
            color: #1F1F1F;
          }}

          .stButton > button, .stDownloadButton > button {{
            border-radius: 10px;
            border: 1px solid #DADCE0;
            background: #FFFFFF;
            color: #1F1F1F;
            font-weight: 500;
            padding: 0.5rem 0.95rem;
          }}
          .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: #1A73E8;
            color: #1A73E8;
            background: #F8FAFF;
          }}
          .stButton > button[kind="primary"] {{
            background: #1A73E8;
            color: #FFFFFF;
            border: 1px solid #1A73E8;
            font-weight: 600;
          }}
          .stButton > button[kind="primary"]:hover {{
            background: #1557B0;
            border-color: #1557B0;
            color: #FFFFFF;
          }}
          section[data-testid="stSidebar"] {{ border-right: 1px solid #E8EAED; }}

          @media (max-width: 640px) {{
            .block-container {{ padding: 1.1rem 0.9rem 2rem; }}
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_desk_overview_strip(
    est_return_str: str,
    typ_swing_str: str,
    profit_odds_str: str,
    max_drift_pp: float,
) -> None:
    """Renders a compact 4-card overview strip + quick subpage jump links."""
    st.markdown(
        f"""
        <div class="desk-strip">
          <div class="desk-cell">
            <div class="desk-lbl">{t('est_return')}</div>
            <div class="desk-val">{est_return_str}</div>
            <div class="desk-sub">{t('desk_kicker')}</div>
          </div>
          <div class="desk-cell">
            <div class="desk-lbl">{t('typ_swing')}</div>
            <div class="desk-val">{typ_swing_str}</div>
            <div class="desk-sub">{t('top5_conc')}</div>
          </div>
          <div class="desk-cell">
            <div class="desk-lbl">{t('profit_odds')}</div>
            <div class="desk-val">{profit_odds_str}</div>
            <div class="desk-sub">1Y</div>
          </div>
          <div class="desk-cell">
            <div class="desk-lbl">{t('desk_drift')}</div>
            <div class="desk-val">{max_drift_pp:.1f} pp</div>
            <div class="desk-sub">Max vs. target</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    q1, q2, q3 = st.columns(3, gap="small")
    q1.page_link("pages/4_Drift_Monitor.py", label=t("desk_open_drift"), icon=":material/swap_vert:", width="stretch")
    q2.page_link("pages/5_Risk_Lab.py", label=t("desk_open_risk"), icon=":material/shield:", width="stretch")
    q3.page_link("pages/6_Scenario_Compare.py", label=t("desk_open_cmp"), icon=":material/compare_arrows:", width="stretch")


# ── Charts ───────────────────────────────────────────────────────────────────
def bars(title: str, labels: list[str], before: list[float], after: list[float] | None = None) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(
        name="Current" if after is not None else "Now",
        y=labels,
        x=before,
        orientation="h",
        marker_color=MUTED_SLATE if after is not None else PRIMARY_BLUE,
        hovertemplate="%{y}: %{x:.1%}<extra>Current</extra>",
    )
    if after is not None:
        fig.add_bar(
            name="Target",
            y=labels,
            x=after,
            orientation="h",
            marker_color=POSITIVE_GREEN,
            hovertemplate="%{y}: %{x:.1%}<extra>Target</extra>",
        )
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(family="Inter, sans-serif", size=15, color="#1F1F1F")),
        barmode="group",
        bargap=0.25,
        height=max(270, (32 if after is not None else 22) * len(labels) + 100),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(t=56, b=20, l=8, r=12),
        font=dict(family="Inter, sans-serif", size=12, color="#5F6368"),
        xaxis=dict(tickformat=".0%", gridcolor="#F1F3F4"),
        yaxis=dict(autorange="reversed", automargin=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def show_chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})


def allocation_figure(tickers: list[str], w_before: np.ndarray, w_after: np.ndarray) -> go.Figure:
    idx = [i for i in np.argsort(-np.maximum(w_before, w_after)) if max(w_before[i], w_after[i]) > 5e-4]
    return bars(
        "Current vs. Target Allocation (by Index / Fund)",
        [tickers[i] for i in idx],
        [float(w_before[i]) for i in idx],
        [float(w_after[i]) for i in idx],
    )


# ── Sidebar & Holdings Editor ────────────────────────────────────────────────
def sidebar() -> tuple[Settings, "st.delta_generator.DeltaGenerator"]:
    with st.sidebar:
        render_sidebar_header(BASE_DIR)

        st.markdown(f"### {t('settings_hdr')}")
        value_slot = st.empty()
        currency = st.selectbox(
            t("display_ccy"),
            list(FX_FROM_USD),
            key="currency",
            help="Amounts are displayed in this currency (illustrative fixed FX; underlying quotes are USD).",
        )
        target_yoy = (
            st.slider(
                t("target_yoy"),
                2.0,
                25.0,
                10.0,
                1.0,
                help="Used to estimate your 1-year probability of hitting this return.",
            )
            / 100.0
        )
        risk = st.slider(
            t("calmness_dial"),
            0.1,
            20.0,
            1.0,
            0.1,
            key="risk",
            help="1.0 = balanced. Higher values penalize price swings more strongly.",
        )
        tc = st.number_input(
            t("broker_fee"),
            0.0,
            200.0,
            10.0,
            1.0,
            key="tc",
            help="10 bps = 0.10% estimated fee per buy or sell trade.",
        )
        st.toggle(t("quant_mode"), key="quant_mode_toggle", help="Show Sharpe ratio, VaR/CVaR, tracking error, and JSON rules.")
        st.toggle(t("large_text"), key="large_text_toggle", help="Increase text size for easier reading.")

        with st.expander(t("adv_expander"), expanded=False):
            up = st.file_uploader(
                t("upload_json"),
                type="json",
                help="JSON with 'positions' containing ticker, name, asset_class, sector, and shares.",
            )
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

            st.download_button(
                t("download_json"),
                _base_portfolio_raw(),
                "portfolio.json",
                "application/json",
                width="stretch",
            )
            offline = st.checkbox(
                t("offline_mode"),
                key="offline",
                help="Uses simulated price data for offline testing.",
            )

        if st.button(t("reset_all"), width="stretch"):
            for k in ("custom_universe", "_uploaded_name", "plan", "holdings", "prompt", "seed_from_shares"):
                st.session_state.pop(k, None)
            st.session_state["editor_v"] = st.session_state.get("editor_v", 0) + 1
            st.rerun()

    return Settings(currency, risk, tc, target_yoy, offline, st.session_state.get("quant_mode_toggle", False)), value_slot


def pack_frame(universe: pd.DataFrame, total: float, weights_map: dict[str, float] | None) -> pd.DataFrame:
    if weights_map:
        w = np.array([weights_map.get(idx_t, 0.0) for idx_t in universe.index], dtype=float)
        if w.sum() <= 0:
            w = np.full(len(universe), 1.0 / len(universe))
        else:
            w = w / w.sum()
    else:
        px = universe["ref_price"] if "ref_price" in universe else pd.Series(1.0, index=universe.index)
        val = universe["shares"] * px
        w = val.to_numpy(float)
        w = w / w.sum() if w.sum() > 0 else np.full(len(universe), 1.0 / len(universe))

    return pd.DataFrame(
        {
            "Ticker": universe.index,
            "Name": universe["name"].values,
            "You hold": np.round(w * total, 2),
            "Target %": np.round(w * 100, 1),
        }
    )


def bump_editor() -> None:
    st.session_state["editor_v"] = st.session_state.get("editor_v", 0) + 1


def holdings_step(universe: pd.DataFrame, md: MarketData, cfg: Settings) -> pd.DataFrame:
    st.session_state.setdefault("editor_v", 0)
    hold = st.session_state.get("holdings")
    default_w = STARTER_PACK_KEYS[1][2]
    if hold is None or set(hold["Ticker"]) != set(universe.index):
        hold = pack_frame(universe, 2_500.0, default_w)
        if st.session_state.pop("seed_from_shares", False):
            amounts = universe["shares"].to_numpy(float) * md.prices.loc[universe.index].to_numpy(float) * fx_rate(cfg.currency)
            hold = pack_frame(universe, 1.0, None)
            hold["You hold"] = np.round(amounts, 2)
            hold["Target %"] = np.round(amounts / max(amounts.sum(), 1e-9) * 100, 1)
        st.session_state["holdings"] = hold
        bump_editor()

    with st.container(border=True):
        st.subheader(t("step1_title"))
        c1, c2, c3 = st.columns([1.3, 1, 1], vertical_alignment="bottom")
        size = c1.selectbox(
            t("start_amt"),
            DEMO_AMOUNTS,
            index=1,
            key="demo_size",
            format_func=lambda a: f"{DEMO_LABELS[a]} · {money(a / fx_rate(cfg.currency), cfg.currency)}",
        )
        if c2.button(t("apply_amt"), width="stretch"):
            cur_amt = clean_amounts(st.session_state["holdings"]["You hold"])
            cur_w = normalize(cur_amt)
            base_w = cur_w if cur_w is not None else np.full(len(universe), 1.0 / len(universe))
            nxt = st.session_state["holdings"].copy()
            nxt["You hold"] = np.round(base_w * size, 2)
            st.session_state["holdings"] = nxt
            bump_editor()
            st.rerun()
        if c3.button(t("start_zero"), width="stretch"):
            cleared = st.session_state["holdings"].copy()
            cleared["You hold"] = 0.0
            st.session_state["holdings"] = cleared
            bump_editor()
            st.rerun()

        st.markdown(f"**{t('starter_hdr')}**")
        p_cols = st.columns(len(STARTER_PACK_KEYS), gap="medium")
        for col, (title_key, desc_key, w_map) in zip(p_cols, STARTER_PACK_KEYS):
            with col:
                if st.button(t(title_key), width="stretch", key=f"pack_{title_key}"):
                    cur_sum = float(clean_amounts(st.session_state["holdings"]["You hold"]).sum())
                    target_total = cur_sum if cur_sum >= MIN_TOTAL else size
                    st.session_state["holdings"] = pack_frame(universe, target_total, w_map)
                    bump_editor()
                    st.rerun()
                st.caption(t(desc_key))

        st.caption(
            f"Enter how much you currently hold in **{cfg.currency}** (index ETFs like VT, VOO, QQQ, CSSMI.SW, EXS1.DE or single stocks). "
            f"In **{t('mode_target')}** mode, edit the **Target %** column directly."
        )
        return st.data_editor(
            st.session_state["holdings"],
            key=f"holdings_editor_{st.session_state['editor_v']}",
            hide_index=True,
            width="stretch",
            height=min(36 * (len(universe) + 1) + 3, 460),
            disabled=["Ticker", "Name"],
            column_order=["Ticker", "Name", "You hold", "Target %"],
            column_config={
                "Ticker": st.column_config.TextColumn("Ticker", width="small"),
                "Name": st.column_config.TextColumn("Name", width="medium"),
                "You hold": st.column_config.NumberColumn("You hold", min_value=0.0, max_value=MAX_AMOUNT, step=10.0, format="%.2f"),
                "Target %": st.column_config.NumberColumn("Target %", min_value=0.0, max_value=100.0, step=0.5, format="%.1f"),
            },
        )


# ── Results & Baseline Views ─────────────────────────────────────────────────
def diagnostics_df(r: RebalanceResult) -> pd.DataFrame:
    labels = {
        "single_position_cap": "single position cap",
        "excluded_tickers": "excluded tickers",
        "sector_caps": "sector caps",
        "asset_class_lower_bounds": "asset class minimums",
        "asset_class_upper_bounds": "asset class maximums",
    }
    cap = r.constraints_applied.max_turnover if r.constraints_applied else float("nan")
    d, need = r.diagnostics, r.diagnostics.get("all_but_turnover")
    rows = [
        {"Scenario": "Your requested trading limit", "Minimum trading needed": f"{cap:.1%}", "Works?": "-"},
        {
            "Scenario": "All your rules together",
            "Works?": "Yes" if need is not None and need <= cap else "No",
            "Minimum trading needed": "Impossible at any level" if need is None else f"{need:.1%}",
        },
    ]
    for key, label in labels.items():
        if f"without_{key}" in d:
            v = d[f"without_{key}"]
            rows.append(
                {
                    "Scenario": f"If you relax the {label}",
                    "Works?": "Yes" if v is not None and v <= cap else "No",
                    "Minimum trading needed": "Still impossible" if v is None else f"{v:.1%}",
                }
            )
    return pd.DataFrame(rows)


def show_infeasible(r: RebalanceResult) -> None:
    st.warning("**These goals pull in opposite directions, so no trades were generated.**")
    st.write(r.infeasibility_reason)
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        st.markdown("#### What is blocking the plan?")
        st.dataframe(diagnostics_df(r), hide_index=True, width="stretch")
    with right:
        st.markdown("#### Easiest ways to fix it")
        tips = relaxation_suggestions(r)
        st.markdown("\n".join(f"- {tip[0].upper() + tip[1:]}" for tip in tips) if tips else "- Loosen two rules slightly at the same time.")


def trades_frame(r: RebalanceResult, universe: pd.DataFrame, c: RebalanceConstraints | None, md: MarketData, cfg: Settings) -> pd.DataFrame:
    fx = fx_rate(cfg.currency)
    hist = (md.returns.mean() * 252).to_dict()
    return pd.DataFrame(
        [
            {
                "Action": "▼ Sell" if tr.action == "SELL" else "▲ Buy",
                "Ticker": tr.ticker,
                "Amount": tr.notional_usd * fx,
                "≈ Shares": (tr.shares if tr.shares else tr.notional_usd / tr.price),
                "Price": tr.price * fx,
                "Weight before": tr.weight_before,
                "Weight after": tr.weight_after,
                "Why": reason_for(tr, r, c, universe.loc[tr.ticker, "sector"], universe.loc[tr.ticker, "asset_class"]),
                "Past 2-yr return / yr": hist.get(tr.ticker, float("nan")),
            }
            for tr in r.trades
        ]
    )


def show_plan(plan: dict, cfg: Settings, universe: pd.DataFrame, md: MarketData, fractional: bool) -> None:
    r: RebalanceResult = plan["result"]
    with st.container(border=True):
        st.caption("YOUR DECISION SUMMARY")
        st.write(plan["memo"])

    if r.status == "INFEASIBLE":
        show_infeasible(r)
        return

    a, b, v = r.pre_metrics, r.post_metrics, r.portfolio_value_usd
    exp_ret = b.annualized_return
    p_pos = prob_above(0.0, exp_ret, b.annualized_volatility)
    p_tgt = prob_above(cfg.target_yoy, exp_ret, b.annualized_volatility)
    sells = sum(tr.notional_usd for tr in r.trades if tr.action == "SELL")
    buys = sum(tr.notional_usd for tr in r.trades if tr.action == "BUY")
    cash_left = max(sells - buys, 0.0)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Trades to make", len(r.trades), f"{r.one_way_turnover:.1%} traded", delta_color="off")
    if cfg.quant:
        k2.metric("Annual volatility", f"{b.annualized_volatility:.2%}", f"{b.annualized_volatility - a.annualized_volatility:+.2%}", delta_color="inverse")
        k3.metric("Sharpe ratio", f"{b.sharpe_ratio:.2f}", f"{b.sharpe_ratio - a.sharpe_ratio:+.2f}")
    else:
        k2.metric(
            t("typ_swing"),
            f"±{money(v * b.annualized_volatility, cfg.currency)}",
            f"{money(v * (b.annualized_volatility - a.annualized_volatility), cfg.currency)}/yr",
            delta_color="inverse",
        )
        k3.metric(t("profit_odds"), f"{p_pos:.0%}", f"{p_tgt:.0%} chance of +{cfg.target_yoy:.0%}", delta_color="off")
    k4.metric("Est. trading fees", money(r.estimated_tc_usd, cfg.currency, cents=True), f"{money(cash_left, cfg.currency, cents=True)} cash left", delta_color="off")

    st.markdown("")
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
            st.dataframe(
                view,
                hide_index=True,
                width="stretch",
                column_order=cols,
                column_config={
                    "Amount": st.column_config.NumberColumn(f"Amount ({cfg.currency})", format=f"{prefix}%.2f"),
                    "≈ Shares": st.column_config.NumberColumn("≈ Shares", format="%d" if not fractional else "%.3f"),
                    "Price": st.column_config.NumberColumn(f"Price ({cfg.currency})", format=f"{prefix}%.2f"),
                    "Past 2-yr return / yr": st.column_config.NumberColumn(format="%.1f%%"),
                    "Why": st.column_config.TextColumn("Why this move?", width="large"),
                },
            )
            st.download_button("Download plan (CSV)", df.to_csv(index=False), "rebalance_plan.csv", "text/csv")

    with tabs[1]:
        show_chart(allocation_figure(plan["tickers"], plan["w0"], plan["w_post"]))
        c1, c2 = st.columns(2, gap="large")
        with c1:
            show_chart(
                bars(
                    "Regions & Focus",
                    sorted(a.sector_exposures),
                    [a.sector_exposures[k] for k in sorted(a.sector_exposures)],
                    [b.sector_exposures.get(k, 0) for k in sorted(a.sector_exposures)],
                )
            )
        with c2:
            show_chart(
                bars(
                    "Asset classes",
                    sorted(a.asset_class_exposures),
                    [a.asset_class_exposures[k] for k in sorted(a.asset_class_exposures)],
                    [b.asset_class_exposures.get(k, 0) for k in sorted(a.asset_class_exposures)],
                )
            )

    with tabs[2]:
        rows = [
            ("Annualized volatility", a.annualized_volatility, b.annualized_volatility, "pct"),
            ("Top-5 concentration", a.top_5_concentration, b.top_5_concentration, "pct"),
        ]
        if cfg.quant:
            rows += [
                ("Sharpe ratio", a.sharpe_ratio, b.sharpe_ratio, "num"),
                ("95% VaR (1-day)", a.var_95, b.var_95, "pct"),
                ("95% CVaR (1-day)", a.cvar_95, b.cvar_95, "pct"),
                ("Tracking error", a.tracking_error, b.tracking_error, "pct"),
            ]
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Metric": n,
                        "Before": f"{x:.2%}" if k == "pct" else f"{x:.2f}",
                        "After": f"{y:.2%}" if k == "pct" else f"{y:.2f}",
                        "Change": f"{'▲' if y - x > 1e-12 else '▼' if y - x < -1e-12 else '•'} {y - x:+.2%}" if k == "pct" else f"{y - x:+.2f}",
                    }
                    for n, x, y, k in rows
                ]
            ),
            hide_index=True,
            width="stretch",
        )

    if cfg.quant:
        with tabs[3]:
            st.json(json.loads(plan["constraints"].model_dump_json()) if plan["constraints"] else {"mode": "user-supplied target weights"})


def show_baseline(md: MarketData, portfolio: Portfolio, w0: np.ndarray, cfg: Settings, v_usd: float) -> None:
    m = compute_metrics(w0, md, portfolio)
    st.subheader(t("baseline_hdr"))
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(t("est_return"), f"{m.annualized_return:+.1%}", delta_color="off")
    k2.metric(t("typ_swing"), f"±{money(v_usd * m.annualized_volatility, cfg.currency)}", f"{m.annualized_volatility:.1%}", delta_color="off")
    k3.metric(t("profit_odds"), f"{prob_above(0.0, m.annualized_return, m.annualized_volatility):.0%}", delta_color="off")
    k4.metric(t("top5_conc"), f"{m.top_5_concentration:.0%}")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        show_chart(bars("Regions & Focus", sorted(m.sector_exposures), [m.sector_exposures[k] for k in sorted(m.sector_exposures)]))
    with c2:
        show_chart(bars("Asset classes", sorted(m.asset_class_exposures), [m.asset_class_exposures[k] for k in sorted(m.asset_class_exposures)]))


def summary_text(r: RebalanceResult, cfg: Settings) -> str:
    sells = [tr for tr in r.trades if tr.action == "SELL"]
    buys = [tr for tr in r.trades if tr.action == "BUY"]
    if not r.trades:
        return "Your holdings already match your targets, so no trades are needed."
    a, b = r.pre_metrics.annualized_volatility, r.post_metrics.annualized_volatility
    v = r.portfolio_value_usd
    return (
        f"Sell {money(sum(tr.notional_usd for tr in sells), cfg.currency)} across {len(sells)} positions and buy "
        f"{money(sum(tr.notional_usd for tr in buys), cfg.currency)} across {len(buys)}. "
        f"Estimated fees: {money(r.estimated_tc_usd, cfg.currency, cents=True)}. "
        f"Typical yearly swing moves from ±{money(v * a, cfg.currency)} to ±{money(v * b, cfg.currency)}."
    )


def build_plan(
    universe: pd.DataFrame,
    bench: str,
    md: MarketData,
    cfg: Settings,
    mode_key: str,
    amounts: np.ndarray,
    targets: np.ndarray,
    total_usd: float,
    fractional: bool,
    prompt: str,
    manual_json: str,
) -> None:
    w = normalize(amounts)
    try:
        portfolio = reference_portfolio(universe, md, w, bench)
        w0, _ = current_weights(portfolio, md)
        if mode_key == "mode_target":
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
            with st.spinner("2/3 · Solving convex optimization..."):
                ref = rebalance(portfolio, md, constraints)
            memo_src = prompt or "(constraints entered manually)"

        result = to_user_scale(ref, total_usd, cfg.tc, fractional)
        if memo_src is None:
            memo = summary_text(result, cfg)
        else:
            with st.spinner("3/3 · Writing plain-English summary..."):
                memo = generate_client_memo(result, memo_src)

        post = w0.copy()
        for t_order in result.trades:
            post[md.tickers.index(t_order.ticker)] = t_order.weight_after

        st.session_state["plan"] = dict(
            result=result,
            memo=memo,
            constraints=constraints,
            mode_key=mode_key,
            w0=w0,
            w_post=post,
            tickers=list(md.tickers),
            sig=plan_signature(cfg, mode_key, w, normalize(targets) if mode_key == "mode_target" else w, total_usd),
        )
    except (ConstraintParseError, ValueError) as e:
        st.session_state.pop("plan", None)
        st.error(str(e))
    except RuntimeError as e:
        st.session_state.pop("plan", None)
        st.error(str(e))
        st.info(f"No API key? Switch to **{t('mode_target')}** to run without AI.")


def main() -> None:
    inject_css(st.session_state.get("large_text_toggle", False))
    cfg, value_slot = sidebar()
    try:
        universe, bench = parse_portfolio_json(universe_raw())
    except ValueError as e:
        st.error(f"Portfolio file problem: {e}")
        st.stop()

    st.markdown(f'<div class="top-kicker">{t("hero_kicker")}</div>', unsafe_allow_html=True)
    st.title(t("nav_portfolio"))
    st.markdown(
        f"""
        <div class="top-lead">{t('hero_title')}</div>
        <p class="top-sub">{t('hero_sub')}</p>
        <div class="top-meta">{t('hero_meta')}</div>
        """,
        unsafe_allow_html=True,
    )

    try:
        md = load_md(universe_raw(), cfg.offline)
    except Exception as e:
        st.error(f"Could not load market prices: {e}")
        st.stop()

    if md.source == "synthetic":
        st.warning("**DEMO DATA.** Prices are simulated, not real.")
    else:
        st.caption(f"{price_date_label(md)} · Yahoo Finance")

    edited = holdings_step(universe, md, cfg)
    amounts = clean_amounts(edited["You hold"])
    targets = clean_amounts(edited["Target %"], 100.0)
    total_amt = float(amounts.sum())
    total_usd = total_amt / fx_rate(cfg.currency)
    value_slot.metric(t("portfolio_val"), money(total_usd, cfg.currency))

    if total_amt < MIN_TOTAL:
        st.error(f"Enter at least {MIN_TOTAL:,.0f} {cfg.currency} across your holdings or pick a Starter Mix above.")
        st.stop()

    weights = normalize(amounts)
    st.session_state["active_weights"] = weights.tolist()
    st.session_state["active_tickers"] = list(universe.index)
    st.session_state["active_total_usd"] = total_usd

    ref_pf = reference_portfolio(universe, md, weights, bench)
    w0_base, _ = current_weights(ref_pf, md)
    base_m = compute_metrics(w0_base, md, ref_pf)
    est_ret = float(np.dot(w0_base, md.mu.to_numpy(dtype=float)))
    typ_swing = float(base_m.annualized_volatility)
    odds_1y = prob_above(0.0, est_ret, typ_swing)
    render_desk_overview_strip(
        est_return_str=f"{est_ret:+.1%}",
        typ_swing_str=f"±{money(total_usd * typ_swing, cfg.currency)}",
        profit_odds_str=f"{odds_1y:.0%}",
        max_drift_pp=_max_drift_pp(list(md.tickers), w0_base, st.session_state.get("plan")),
    )

    st.session_state.setdefault("fractional", total_usd < 10_000)
    fractional = st.toggle(t("fractional_lbl"), key="fractional", help="Use exact dollar/fractional amounts vs. whole shares.")

    auto_prompt: str | None = None
    run = False
    manual_json = ""
    with st.container(border=True):
        st.subheader(t("step2_title"))
        mode_labels = [t("mode_goal"), t("mode_target")]
        mode_keys = ["mode_goal", "mode_target"]
        chosen_mode_label = st.radio("Mode", mode_labels, horizontal=True, key="mode_radio", label_visibility="collapsed")
        mode_key = mode_keys[mode_labels.index(chosen_mode_label)]

        if mode_key == "mode_goal":
            cols = st.columns(len(EXAMPLES), gap="medium")
            for col, (title, full, sub) in zip(cols, EXAMPLES):
                with col:
                    if st.button(title, width="stretch", help=sub):
                        st.session_state["prompt"] = full
                        auto_prompt = full
                    st.caption(sub)
            prompt = st.text_area(
                "Or write your own goal",
                key="prompt",
                height=76,
                placeholder="Example: Keep US Tech & Growth under 20% and put at least 25% into Bonds",
            )
            if cfg.quant and st.checkbox("Skip AI: enter rules as JSON", key="manual"):
                manual_json = st.text_area("Constraints JSON", height=130, key="manual_json", value=RebalanceConstraints().model_dump_json(indent=2))
            run = st.button(t("build_plan"), type="primary", width="stretch", disabled=not (prompt.strip() or manual_json))
        else:
            prompt = ""
            t_sum = float(targets.sum())
            c1, c2 = st.columns([1, 1], vertical_alignment="center")
            c1.metric("Targets total", f"{t_sum:.1f}%", f"{t_sum - 100:+.1f}% vs 100%" if abs(t_sum - 100) > 0.05 else "Balanced", delta_color="off")
            if t_sum <= 0:
                st.error("Enter at least one Target % value in the table above.")
            elif abs(t_sum - 100) > 0.05:
                st.warning(f"Targets sum to {t_sum:.1f}%, not 100%. They will be normalized proportionally.")
                if c2.button("Scale targets to 100%", width="stretch"):
                    fixed = st.session_state["holdings"].copy()
                    fixed["You hold"] = amounts
                    fixed["Target %"] = np.round(targets / t_sum * 100, 1)
                    st.session_state["holdings"] = fixed
                    bump_editor()
                    st.rerun()
            run = st.button(t("build_plan"), type="primary", width="stretch", disabled=t_sum <= 0)

    if auto_prompt is not None:
        build_plan(universe, bench, md, cfg, "mode_goal", amounts, targets, total_usd, fractional, auto_prompt, "")
    elif run:
        build_plan(universe, bench, md, cfg, mode_key, amounts, targets, total_usd, fractional, prompt, manual_json)

    plan = st.session_state.get("plan")
    st.markdown("")
    if plan:
        if plan["sig"] != plan_signature(cfg, plan["mode_key"], weights, normalize(targets) if plan["mode_key"] == "mode_target" else weights, total_usd):
            st.warning("Your inputs changed after this plan was generated. Click **Build my plan** to refresh.")
        show_plan(plan, cfg, universe, md, fractional)
    else:
        show_baseline(md, ref_pf, w0_base, cfg, total_usd)

    with st.expander("How it works & FAQ", expanded=False):
        st.markdown(f"**How it works:** {t('disclaimer_short')}")


if __name__ == "__main__":
    main()

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data import MarketData, Portfolio, load_market_data, synthetic_market_data
from src.i18n import render_sidebar_header, t
from src.llm import ConstraintParseError, generate_client_memo, parse_constraints, relaxation_suggestions
from src.optimizer import compute_metrics, current_weights, rebalance, transaction_cost_usd
from src.schemas import RebalanceConstraints, RebalanceResult, TradeOrder

# ── Single Page Config at Top ────────────────────────────────────────────────
st.set_page_config(
    page_title="Portfolio & Index Rebalancer | Vanguard, SMI, DAX, S&P 500 & Nasdaq",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "Educational index & portfolio rebalancing tool — not financial advice."},
)

STARTER_PACK_KEYS = [
    (
        "pack_steady",
        "pack_steady_desc",
        {
            "VT": 0.30,
            "CSSMI.SW": 0.20,
            "BND": 0.35,
            "GLD": 0.15,
        },
    ),
    (
        "pack_balanced",
        "pack_balanced_desc",
        {
            "VT": 0.30,
            "VOO": 0.25,
            "CSSMI.SW": 0.15,
            "EXS1.DE": 0.15,
            "BND": 0.15,
        },
    ),
    (
        "pack_growth",
        "pack_growth_desc",
        {
            "QQQ": 0.30,
            "VOO": 0.35,
            "VT": 0.20,
            "EEM": 0.15,
        },
    ),
    (
        "pack_hybrid",
        "pack_hybrid_desc",
        {
            "VOO": 0.35,
            "VT": 0.25,
            "NVDA": 0.12,
            "MSFT": 0.10,
            "AAPL": 0.08,
            "NESN.SW": 0.10,
        },
    ),
]

EXAMPLES = [
    (
        "Cap Nasdaq / Tech at 20%",
        "Cap US Tech & Growth at 20% and keep turnover under 25%",
        "Prevents one growth engine from dominating your mix.",
    ),
    (
        "Boost Bonds to ≥ 30%",
        "Increase Fixed Income to at least 30%",
        "Adds a steadier cushion if stocks pull back.",
    ),
    (
        "Stress Test · Conflicting Rules",
        "Cut volatility with max 5% per position and 5% turnover",
        "Shows when rules conflict and how to loosen them.",
    ),
]

FX_FROM_USD = {"USD": 1.0, "CHF": 0.88, "EUR": 0.92}
CURRENCY_PREFIX = {"USD": "$", "CHF": "CHF ", "EUR": "€"}
DEMO_AMOUNTS = [500.0, 2_500.0, 10_000.0, 25_000.0, 100_000.0]
DEMO_LABELS = {
    500.0: "First steps",
    2_500.0: "Starter",
    10_000.0: "Building",
    25_000.0: "Everyday saver",
    100_000.0: "Long-term",
}

REF_VALUE = 2_000_000.0
MAX_AMOUNT = 1_000_000_000.0
MIN_TOTAL = 10.0
DUST_WEIGHT = 1e-3
REQUIRED_COLUMNS = ["ticker", "name", "asset_class", "sector", "shares"]
PRIMARY_BLUE, POSITIVE_GREEN, MUTED_SLATE = "#1A73E8", "#137333", "#9AA0A6"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PORTFOLIO = BASE_DIR / "data" / "default_portfolio.json"


@dataclass(frozen=True)
class Settings:
    currency: str
    risk: float
    tc: float
    target_yoy: float
    offline: bool
    quant: bool


# ── Validation & Pure Math Helpers ───────────────────────────────────────────
def parse_portfolio_json(raw: str) -> tuple[pd.DataFrame, str]:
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
    arr = np.nan_to_num(pd.to_numeric(series, errors="coerce").to_numpy(float), nan=0.0, posinf=hi, neginf=0.0)
    return np.clip(arr, 0.0, hi)


def normalize(values: np.ndarray) -> np.ndarray | None:
    total = float(values.sum())
    return None if total <= 0 else values / total


def reference_portfolio(universe: pd.DataFrame, md: MarketData, weights: np.ndarray, benchmark: str) -> Portfolio:
    prices = md.prices.loc[universe.index].to_numpy(float)
    pos = universe.copy()
    pos["shares"] = np.round(weights * REF_VALUE / prices)
    if pos["shares"].sum() <= 0:
        raise ValueError("Holdings are too small to build a plan.")
    return Portfolio(pos, benchmark)


def plan_from_targets(portfolio: Portfolio, md: MarketData, w0: np.ndarray, w_t: np.ndarray, tc_bps: float) -> RebalanceResult:
    total = float(REF_VALUE)
    prices = md.prices.loc[md.tickers].to_numpy(float)
    delta = np.where(np.abs(w_t - w0) > DUST_WEIGHT, w_t - w0, 0.0)
    w_after = w0 + delta
    trades = [
        TradeOrder(
            ticker=tk,
            action="BUY" if delta[i] > 0 else "SELL",
            shares=int(round(abs(delta[i]) * total / prices[i])),
            price=float(prices[i]),
            notional_usd=float(abs(delta[i]) * total),
            weight_before=float(w0[i]),
            weight_after=float(w_after[i]),
            weight_delta=float(delta[i]),
        )
        for i, tk in enumerate(md.tickers)
        if delta[i] != 0.0
    ]
    trades.sort(key=lambda x: (x.action != "SELL", -x.notional_usd))
    gross = sum(tr.notional_usd for tr in trades)
    return RebalanceResult(
        status="OPTIMAL",
        pre_metrics=compute_metrics(w0, md, portfolio),
        post_metrics=compute_metrics(w_after, md, portfolio),
        trades=trades,
        one_way_turnover=0.5 * gross / total,
        gross_traded_usd=gross,
        estimated_tc_usd=transaction_cost_usd(gross, tc_bps),
        portfolio_value_usd=total,
        target_weights={tk: float(w_t[i]) for i, tk in enumerate(md.tickers)},
    )


def _fund_buys_from_sells(trades: list[TradeOrder], v_usd: float) -> list[TradeOrder]:
    trades = list(trades)
    sells = sum(tr.notional_usd for tr in trades if tr.action == "SELL")
    while sum(tr.notional_usd for tr in trades if tr.action == "BUY") > sells + 1e-9:
        buys = [i for i, tr in enumerate(trades) if tr.action == "BUY" and tr.shares > 0]
        if not buys:
            break
        i = max(buys, key=lambda k: trades[k].notional_usd - abs(trades[k].weight_after - trades[k].weight_before) * v_usd)
        tr = trades[i]
        trades[i] = tr.model_copy(update={"shares": tr.shares - 1, "notional_usd": (tr.shares - 1) * tr.price})
    return [tr for tr in trades if tr.shares > 0]


def to_user_scale(r: RebalanceResult, v_usd: float, tc_bps: float, fractional: bool) -> RebalanceResult:
    if r.status != "OPTIMAL":
        return r.model_copy(update={"portfolio_value_usd": v_usd})
    trades: list[TradeOrder] = []
    for tr in r.trades:
        value = abs(tr.weight_after - tr.weight_before) * v_usd
        if fractional:
            shares, value = 0, round(value, 2)
            if value < 0.01:
                continue
        else:
            shares = int(round(value / tr.price))
            if tr.action == "SELL":
                shares = min(shares, int(round(tr.weight_before * v_usd / tr.price)))
            value = shares * tr.price
            if shares == 0:
                continue
        trades.append(tr.model_copy(update={"shares": shares, "notional_usd": value}))
    if not fractional:
        trades = _fund_buys_from_sells(trades, v_usd)
    gross = sum(tr.notional_usd for tr in trades)
    return r.model_copy(
        update={
            "trades": trades,
            "gross_traded_usd": gross,
            "one_way_turnover": 0.5 * gross / v_usd,
            "estimated_tc_usd": transaction_cost_usd(gross, tc_bps),
            "portfolio_value_usd": v_usd,
            "cash_residual_usd": r.cash_residual_usd * v_usd / r.portfolio_value_usd if r.portfolio_value_usd else 0.0,
        }
    )


def reason_for(tr: TradeOrder, r: RebalanceResult, c: RebalanceConstraints | None, sector: str, asset_class: str) -> str:
    if c is None:
        return "Moves toward your target %"
    pre = r.pre_metrics
    if tr.action == "SELL":
        if tr.ticker in c.exclude_tickers:
            return "You asked to exclude it"
        cap = c.sector_caps.get(sector)
        if cap is not None and pre.sector_exposures.get(sector, 0) > cap + 1e-9:
            return f"Brings {sector} under your {cap:.0%} cap"
        if tr.weight_before > c.max_single_position_weight + 1e-9:
            return f"Trims a position above your {c.max_single_position_weight:.0%} limit"
        if pre.asset_class_exposures.get(asset_class, 0) > c.asset_class_bounds.get(asset_class, (0, 1))[1] + 1e-9:
            return f"Brings {asset_class} under your maximum"
        return "Funds higher-upside or better-balanced index buys"
    if pre.asset_class_exposures.get(asset_class, 1) < c.asset_class_bounds.get(asset_class, (0, 1))[0] - 1e-9:
        return f"Raises {asset_class} toward your minimum"
    return "Improves risk-adjusted return within your limits"


def prob_above(target: float, exp_return: float, vol: float) -> float:
    if vol <= 1e-9:
        return 1.0 if exp_return > target else 0.0
    return 0.5 * (1.0 - math.erf((target - exp_return) / (vol * math.sqrt(2.0))))


def plan_signature(cfg: Settings, mode_key: str, weights: np.ndarray, targets: np.ndarray, total: float) -> tuple:
    rnd = lambda a: tuple(np.round(a, 5))  # noqa: E731
    return (
        cfg.offline,
        round(cfg.risk, 4),
        round(cfg.tc, 4),
        cfg.currency,
        mode_key,
        rnd(weights),
        rnd(targets) if mode_key == "mode_target" else (),
        round(total, 2),
    )


def fx_rate(currency: str) -> float:
    return FX_FROM_USD.get(currency, 1.0)


def money(usd: float, currency: str, cents: bool = False) -> str:
    v = usd * fx_rate(currency)
    sign = "-" if v < 0 else ""
    v = abs(v)
    prefix = CURRENCY_PREFIX.get(currency, "$")
    return f"{sign}{prefix}{v:,.2f}" if cents or v < 1_000 else f"{sign}{prefix}{v:,.0f}"


def price_date_label(md: MarketData) -> str:
    if md.source == "synthetic":
        return "Simulated demo prices"
    try:
        return f"Live prices as of {pd.Timestamp(md.returns.index[-1]).strftime('%b %d, %Y')} close"
    except Exception:
        return "Latest daily close"


def _max_drift_pp(tickers: list[str], w_cur: np.ndarray, plan: dict | None) -> float:
    if plan and plan.get("result") and getattr(plan["result"], "trades", None):
        w_after = np.array(
            [next((tr.weight_after for tr in plan["result"].trades if tr.ticker == tk), w_cur[i]) for i, tk in enumerate(tickers)],
            dtype=float,
        )
        return float(np.max(np.abs(w_cur - w_after)) * 100.0)
    return 0.0


# ── Caching ──────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner="Loading latest index & market prices...")
def load_md(universe_json: str, offline: bool) -> MarketData:
    df, bench = parse_portfolio_json(universe_json)
    pf = Portfolio(df, bench)
    return synthetic_market_data(pf) if offline else load_market_data(pf)


@st.cache_data(ttl=86_400, max_entries=128, show_spinner=False)
def cached_parse(prompt: str, sectors: tuple[str, ...], tickers: tuple[str, ...]) -> RebalanceConstraints:
    return parse_constraints(prompt, list(sectors), list(tickers))


@st.cache_data(show_spinner=False)
def _base_portfolio_raw() -> str:
    return DEFAULT_PORTFOLIO.read_text()


def universe_raw() -> str:
    return st.session_state.get("custom_universe") or _base_portfolio_raw()


# ── Google Finance / Robinhood Clean Sans-Serif Styling ──────────────────────
def inject_css(large: bool) -> None:
    base_size = "17px" if large else "15px"
    metric_val = "1.65rem" if large else "1.35rem"
    st.markdown(
        f"""
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

          html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            font-size: {base_size};
            color: #1F1F1F;
          }}
          h1, h2, h3 {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
            font-weight: 600 !important;
            letter-spacing: -0.02em;
            color: #1F1F1F;
          }}
          .block-container {{ padding-top: 2.1rem; padding-bottom: 3rem; max-width: 1200px; }}

          .top-header {{
            padding: 4px 0 14px 0;
            border-bottom: 1px solid #E8EAED;
            margin-bottom: 14px;
          }}
          .top-kicker {{
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #1A73E8;
            font-weight: 600;
            margin-bottom: 4px;
          }}
          .top-title {{
            font-size: clamp(1.5rem, 2.6vw, 2.05rem);
            font-weight: 700;
            letter-spacing: -0.03em;
            line-height: 1.18;
            color: #1F1F1F;
            margin: 0 0 6px 0;
          }}
          .top-sub {{
            margin: 0;
            max-width: 780px;
            line-height: 1.48;
            color: #5F6368;
            font-size: 0.94rem;
          }}
          .top-meta {{
            margin-top: 8px;
            font-size: 0.78rem;
            color: #5F6368;
          }}

          .desk-strip {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            background: #F8F9FA;
            border: 1px solid #DADCE0;
            border-radius: 14px;
            padding: 12px 14px;
            margin: 10px 0 12px 0;
          }}
          .desk-cell {{
            background: #FFFFFF;
            border: 1px solid #E8EAED;
            border-radius: 10px;
            padding: 10px 14px;
          }}
          .desk-lbl {{
            font-size: 0.71rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #5F6368;
            font-weight: 600;
          }}
          .desk-val {{
            font-size: 1.2rem;
            font-weight: 700;
            color: #1F1F1F;
            margin-top: 2px;
          }}
          .desk-sub {{
            font-size: 0.77rem;
            color: #5F6368;
            margin-top: 2px;
          }}
          @media (max-width: 820px) {{
            .desk-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
          }}

          div[data-testid="stMetric"] {{
            background: #FFFFFF;
            border: 1px solid #DADCE0;
            border-radius: 12px;
            padding: 13px 16px;
            box-shadow: 0 1px 2px rgba(60, 64, 67, 0.05);
          }}
          div[data-testid="stMetricLabel"] {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #5F6368;
            font-weight: 600;
          }}
          div[data-testid="stMetricValue"] {{
            font-size: {metric_val};
            font-weight: 600;
            color: #1F1F1F;
          }}

          .stButton > button, .stDownloadButton > button {{
            border-radius: 10px;
            border: 1px solid #DADCE0;
            background: #FFFFFF;
            color: #1F1F1F;
            font-weight: 500;
            padding: 0.5rem 0.95rem;
          }}
          .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: #1A73E8;
            color: #1A73E8;
            background: #F8FAFF;
          }}
          .stButton > button[kind="primary"] {{
            background: #1A73E8;
            color: #FFFFFF;
            border: 1px solid #1A73E8;
            font-weight: 600;
          }}
          .stButton > button[kind="primary"]:hover {{
            background: #1557B0;
            border-color: #1557B0;
            color: #FFFFFF;
          }}
          section[data-testid="stSidebar"] {{ border-right: 1px solid #E8EAED; }}

          @media (max-width: 640px) {{
            .block-container {{ padding: 1.1rem 0.9rem 2rem; }}
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_desk_overview_strip(
    est_return_str: str,
    typ_swing_str: str,
    profit_odds_str: str,
    max_drift_pp: float,
) -> None:
    """Renders a compact 4-card overview strip + quick subpage jump links."""
    st.markdown(
        f"""
        <div class="desk-strip">
          <div class="desk-cell">
            <div class="desk-lbl">{t('est_return')}</div>
            <div class="desk-val">{est_return_str}</div>
            <div class="desk-sub">{t('desk_kicker')}</div>
          </div>
          <div class="desk-cell">
            <div class="desk-lbl">{t('typ_swing')}</div>
            <div class="desk-val">{typ_swing_str}</div>
            <div class="desk-sub">{t('top5_conc')}</div>
          </div>
          <div class="desk-cell">
            <div class="desk-lbl">{t('profit_odds')}</div>
            <div class="desk-val">{profit_odds_str}</div>
            <div class="desk-sub">1Y</div>
          </div>
          <div class="desk-cell">
            <div class="desk-lbl">{t('desk_drift')}</div>
            <div class="desk-val">{max_drift_pp:.1f} pp</div>
            <div class="desk-sub">Max vs. target</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    q1, q2, q3 = st.columns(3, gap="small")
    q1.page_link("pages/4_Drift_Monitor.py", label=t("desk_open_drift"), icon=":material/swap_vert:", width="stretch")
    q2.page_link("pages/5_Risk_Lab.py", label=t("desk_open_risk"), icon=":material/shield:", width="stretch")
    q3.page_link("pages/6_Scenario_Compare.py", label=t("desk_open_cmp"), icon=":material/compare_arrows:", width="stretch")


# ── Charts ───────────────────────────────────────────────────────────────────
def bars(title: str, labels: list[str], before: list[float], after: list[float] | None = None) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(
        name="Current" if after is not None else "Now",
        y=labels,
        x=before,
        orientation="h",
        marker_color=MUTED_SLATE if after is not None else PRIMARY_BLUE,
        hovertemplate="%{y}: %{x:.1%}<extra>Current</extra>",
    )
    if after is not None:
        fig.add_bar(
            name="Target",
            y=labels,
            x=after,
            orientation="h",
            marker_color=POSITIVE_GREEN,
            hovertemplate="%{y}: %{x:.1%}<extra>Target</extra>",
        )
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(family="Inter, sans-serif", size=15, color="#1F1F1F")),
        barmode="group",
        bargap=0.25,
        height=max(270, (32 if after is not None else 22) * len(labels) + 100),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(t=56, b=20, l=8, r=12),
        font=dict(family="Inter, sans-serif", size=12, color="#5F6368"),
        xaxis=dict(tickformat=".0%", gridcolor="#F1F3F4"),
        yaxis=dict(autorange="reversed", automargin=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def show_chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})


def allocation_figure(tickers: list[str], w_before: np.ndarray, w_after: np.ndarray) -> go.Figure:
    idx = [i for i in np.argsort(-np.maximum(w_before, w_after)) if max(w_before[i], w_after[i]) > 5e-4]
    return bars(
        "Current vs. Target Allocation (by Index / Fund)",
        [tickers[i] for i in idx],
        [float(w_before[i]) for i in idx],
        [float(w_after[i]) for i in idx],
    )


# ── Sidebar & Holdings Editor ────────────────────────────────────────────────
def sidebar() -> tuple[Settings, "st.delta_generator.DeltaGenerator"]:
    with st.sidebar:
        render_sidebar_header(BASE_DIR)

        st.markdown(f"### {t('settings_hdr')}")
        value_slot = st.empty()
        currency = st.selectbox(
            t("display_ccy"),
            list(FX_FROM_USD),
            key="currency",
            help="Amounts are displayed in this currency (illustrative fixed FX; underlying quotes are USD).",
        )
        target_yoy = (
            st.slider(
                t("target_yoy"),
                2.0,
                25.0,
                10.0,
                1.0,
                help="Used to estimate your 1-year probability of hitting this return.",
            )
            / 100.0
        )
        risk = st.slider(
            t("calmness_dial"),
            0.1,
            20.0,
            1.0,
            0.1,
            key="risk",
            help="1.0 = balanced. Higher values penalize price swings more strongly.",
        )
        tc = st.number_input(
            t("broker_fee"),
            0.0,
            200.0,
            10.0,
            1.0,
            key="tc",
            help="10 bps = 0.10% estimated fee per buy or sell trade.",
        )
        st.toggle(t("quant_mode"), key="quant_mode_toggle", help="Show Sharpe ratio, VaR/CVaR, tracking error, and JSON rules.")
        st.toggle(t("large_text"), key="large_text_toggle", help="Increase text size for easier reading.")

        with st.expander(t("adv_expander"), expanded=False):
            up = st.file_uploader(
                t("upload_json"),
                type="json",
                help="JSON with 'positions' containing ticker, name, asset_class, sector, and shares.",
            )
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

            st.download_button(
                t("download_json"),
                _base_portfolio_raw(),
                "portfolio.json",
                "application/json",
                width="stretch",
            )
            offline = st.checkbox(
                t("offline_mode"),
                key="offline",
                help="Uses simulated price data for offline testing.",
            )

        if st.button(t("reset_all"), width="stretch"):
            for k in ("custom_universe", "_uploaded_name", "plan", "holdings", "prompt", "seed_from_shares"):
                st.session_state.pop(k, None)
            st.session_state["editor_v"] = st.session_state.get("editor_v", 0) + 1
            st.rerun()

    return Settings(currency, risk, tc, target_yoy, offline, st.session_state.get("quant_mode_toggle", False)), value_slot


def pack_frame(universe: pd.DataFrame, total: float, weights_map: dict[str, float] | None) -> pd.DataFrame:
    if weights_map:
        w = np.array([weights_map.get(idx_t, 0.0) for idx_t in universe.index], dtype=float)
        if w.sum() <= 0:
            w = np.full(len(universe), 1.0 / len(universe))
        else:
            w = w / w.sum()
    else:
        px = universe["ref_price"] if "ref_price" in universe else pd.Series(1.0, index=universe.index)
        val = universe["shares"] * px
        w = val.to_numpy(float)
        w = w / w.sum() if w.sum() > 0 else np.full(len(universe), 1.0 / len(universe))

    return pd.DataFrame(
        {
            "Ticker": universe.index,
            "Name": universe["name"].values,
            "You hold": np.round(w * total, 2),
            "Target %": np.round(w * 100, 1),
        }
    )


def bump_editor() -> None:
    st.session_state["editor_v"] = st.session_state.get("editor_v", 0) + 1


def holdings_step(universe: pd.DataFrame, md: MarketData, cfg: Settings) -> pd.DataFrame:
    st.session_state.setdefault("editor_v", 0)
    hold = st.session_state.get("holdings")
    default_w = STARTER_PACK_KEYS[1][2]
    if hold is None or set(hold["Ticker"]) != set(universe.index):
        hold = pack_frame(universe, 2_500.0, default_w)
        if st.session_state.pop("seed_from_shares", False):
            amounts = universe["shares"].to_numpy(float) * md.prices.loc[universe.index].to_numpy(float) * fx_rate(cfg.currency)
            hold = pack_frame(universe, 1.0, None)
            hold["You hold"] = np.round(amounts, 2)
            hold["Target %"] = np.round(amounts / max(amounts.sum(), 1e-9) * 100, 1)
        st.session_state["holdings"] = hold
        bump_editor()

    with st.container(border=True):
        st.subheader(t("step1_title"))
        c1, c2, c3 = st.columns([1.3, 1, 1], vertical_alignment="bottom")
        size = c1.selectbox(
            t("start_amt"),
            DEMO_AMOUNTS,
            index=1,
            key="demo_size",
            format_func=lambda a: f"{DEMO_LABELS[a]} · {money(a / fx_rate(cfg.currency), cfg.currency)}",
        )
        if c2.button(t("apply_amt"), width="stretch"):
            cur_amt = clean_amounts(st.session_state["holdings"]["You hold"])
            cur_w = normalize(cur_amt)
            base_w = cur_w if cur_w is not None else np.full(len(universe), 1.0 / len(universe))
            nxt = st.session_state["holdings"].copy()
            nxt["You hold"] = np.round(base_w * size, 2)
            st.session_state["holdings"] = nxt
            bump_editor()
            st.rerun()
        if c3.button(t("start_zero"), width="stretch"):
            cleared = st.session_state["holdings"].copy()
            cleared["You hold"] = 0.0
            st.session_state["holdings"] = cleared
            bump_editor()
            st.rerun()

        st.markdown(f"**{t('starter_hdr')}**")
        p_cols = st.columns(len(STARTER_PACK_KEYS), gap="medium")
        for col, (title_key, desc_key, w_map) in zip(p_cols, STARTER_PACK_KEYS):
            with col:
                if st.button(t(title_key), width="stretch", key=f"pack_{title_key}"):
                    cur_sum = float(clean_amounts(st.session_state["holdings"]["You hold"]).sum())
                    target_total = cur_sum if cur_sum >= MIN_TOTAL else size
                    st.session_state["holdings"] = pack_frame(universe, target_total, w_map)
                    bump_editor()
                    st.rerun()
                st.caption(t(desc_key))

        st.caption(
            f"Enter how much you currently hold in **{cfg.currency}** (index ETFs like VT, VOO, QQQ, CSSMI.SW, EXS1.DE or single stocks). "
            f"In **{t('mode_target')}** mode, edit the **Target %** column directly."
        )
        return st.data_editor(
            st.session_state["holdings"],
            key=f"holdings_editor_{st.session_state['editor_v']}",
            hide_index=True,
            width="stretch",
            height=min(36 * (len(universe) + 1) + 3, 460),
            disabled=["Ticker", "Name"],
            column_order=["Ticker", "Name", "You hold", "Target %"],
            column_config={
                "Ticker": st.column_config.TextColumn("Ticker", width="small"),
                "Name": st.column_config.TextColumn("Name", width="medium"),
                "You hold": st.column_config.NumberColumn("You hold", min_value=0.0, max_value=MAX_AMOUNT, step=10.0, format="%.2f"),
                "Target %": st.column_config.NumberColumn("Target %", min_value=0.0, max_value=100.0, step=0.5, format="%.1f"),
            },
        )


# ── Results & Baseline Views ─────────────────────────────────────────────────
def diagnostics_df(r: RebalanceResult) -> pd.DataFrame:
    labels = {
        "single_position_cap": "single position cap",
        "excluded_tickers": "excluded tickers",
        "sector_caps": "sector caps",
        "asset_class_lower_bounds": "asset class minimums",
        "asset_class_upper_bounds": "asset class maximums",
    }
    cap = r.constraints_applied.max_turnover if r.constraints_applied else float("nan")
    d, need = r.diagnostics, r.diagnostics.get("all_but_turnover")
    rows = [
        {"Scenario": "Your requested trading limit", "Minimum trading needed": f"{cap:.1%}", "Works?": "-"},
        {
            "Scenario": "All your rules together",
            "Works?": "Yes" if need is not None and need <= cap else "No",
            "Minimum trading needed": "Impossible at any level" if need is None else f"{need:.1%}",
        },
    ]
    for key, label in labels.items():
        if f"without_{key}" in d:
            v = d[f"without_{key}"]
            rows.append(
                {
                    "Scenario": f"If you relax the {label}",
                    "Works?": "Yes" if v is not None and v <= cap else "No",
                    "Minimum trading needed": "Still impossible" if v is None else f"{v:.1%}",
                }
            )
    return pd.DataFrame(rows)


def show_infeasible(r: RebalanceResult) -> None:
    st.warning("**These goals pull in opposite directions, so no trades were generated.**")
    st.write(r.infeasibility_reason)
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        st.markdown("#### What is blocking the plan?")
        st.dataframe(diagnostics_df(r), hide_index=True, width="stretch")
    with right:
        st.markdown("#### Easiest ways to fix it")
        tips = relaxation_suggestions(r)
        st.markdown("\n".join(f"- {tip[0].upper() + tip[1:]}" for tip in tips) if tips else "- Loosen two rules slightly at the same time.")


def trades_frame(r: RebalanceResult, universe: pd.DataFrame, c: RebalanceConstraints | None, md: MarketData, cfg: Settings) -> pd.DataFrame:
    fx = fx_rate(cfg.currency)
    hist = (md.returns.mean() * 252).to_dict()
    return pd.DataFrame(
        [
            {
                "Action": "▼ Sell" if tr.action == "SELL" else "▲ Buy",
                "Ticker": tr.ticker,
                "Amount": tr.notional_usd * fx,
                "≈ Shares": (tr.shares if tr.shares else tr.notional_usd / tr.price),
                "Price": tr.price * fx,
                "Weight before": tr.weight_before,
                "Weight after": tr.weight_after,
                "Why": reason_for(tr, r, c, universe.loc[tr.ticker, "sector"], universe.loc[tr.ticker, "asset_class"]),
                "Past 2-yr return / yr": hist.get(tr.ticker, float("nan")),
            }
            for tr in r.trades
        ]
    )


def show_plan(plan: dict, cfg: Settings, universe: pd.DataFrame, md: MarketData, fractional: bool) -> None:
    r: RebalanceResult = plan["result"]
    with st.container(border=True):
        st.caption("YOUR DECISION SUMMARY")
        st.write(plan["memo"])

    if r.status == "INFEASIBLE":
        show_infeasible(r)
        return

    a, b, v = r.pre_metrics, r.post_metrics, r.portfolio_value_usd
    exp_ret = b.annualized_return
    p_pos = prob_above(0.0, exp_ret, b.annualized_volatility)
    p_tgt = prob_above(cfg.target_yoy, exp_ret, b.annualized_volatility)
    sells = sum(tr.notional_usd for tr in r.trades if tr.action == "SELL")
    buys = sum(tr.notional_usd for tr in r.trades if tr.action == "BUY")
    cash_left = max(sells - buys, 0.0)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Trades to make", len(r.trades), f"{r.one_way_turnover:.1%} traded", delta_color="off")
    if cfg.quant:
        k2.metric("Annual volatility", f"{b.annualized_volatility:.2%}", f"{b.annualized_volatility - a.annualized_volatility:+.2%}", delta_color="inverse")
        k3.metric("Sharpe ratio", f"{b.sharpe_ratio:.2f}", f"{b.sharpe_ratio - a.sharpe_ratio:+.2f}")
    else:
        k2.metric(
            t("typ_swing"),
            f"±{money(v * b.annualized_volatility, cfg.currency)}",
            f"{money(v * (b.annualized_volatility - a.annualized_volatility), cfg.currency)}/yr",
            delta_color="inverse",
        )
        k3.metric(t("profit_odds"), f"{p_pos:.0%}", f"{p_tgt:.0%} chance of +{cfg.target_yoy:.0%}", delta_color="off")
    k4.metric("Est. trading fees", money(r.estimated_tc_usd, cfg.currency, cents=True), f"{money(cash_left, cfg.currency, cents=True)} cash left", delta_color="off")

    st.markdown("")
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
            st.dataframe(
                view,
                hide_index=True,
                width="stretch",
                column_order=cols,
                column_config={
                    "Amount": st.column_config.NumberColumn(f"Amount ({cfg.currency})", format=f"{prefix}%.2f"),
                    "≈ Shares": st.column_config.NumberColumn("≈ Shares", format="%d" if not fractional else "%.3f"),
                    "Price": st.column_config.NumberColumn(f"Price ({cfg.currency})", format=f"{prefix}%.2f"),
                    "Past 2-yr return / yr": st.column_config.NumberColumn(format="%.1f%%"),
                    "Why": st.column_config.TextColumn("Why this move?", width="large"),
                },
            )
            st.download_button("Download plan (CSV)", df.to_csv(index=False), "rebalance_plan.csv", "text/csv")

    with tabs[1]:
        show_chart(allocation_figure(plan["tickers"], plan["w0"], plan["w_post"]))
        c1, c2 = st.columns(2, gap="large")
        with c1:
            show_chart(
                bars(
                    "Regions & Focus",
                    sorted(a.sector_exposures),
                    [a.sector_exposures[k] for k in sorted(a.sector_exposures)],
                    [b.sector_exposures.get(k, 0) for k in sorted(a.sector_exposures)],
                )
            )
        with c2:
            show_chart(
                bars(
                    "Asset classes",
                    sorted(a.asset_class_exposures),
                    [a.asset_class_exposures[k] for k in sorted(a.asset_class_exposures)],
                    [b.asset_class_exposures.get(k, 0) for k in sorted(a.asset_class_exposures)],
                )
            )

    with tabs[2]:
        rows = [
            ("Annualized volatility", a.annualized_volatility, b.annualized_volatility, "pct"),
            ("Top-5 concentration", a.top_5_concentration, b.top_5_concentration, "pct"),
        ]
        if cfg.quant:
            rows += [
                ("Sharpe ratio", a.sharpe_ratio, b.sharpe_ratio, "num"),
                ("95% VaR (1-day)", a.var_95, b.var_95, "pct"),
                ("95% CVaR (1-day)", a.cvar_95, b.cvar_95, "pct"),
                ("Tracking error", a.tracking_error, b.tracking_error, "pct"),
            ]
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Metric": n,
                        "Before": f"{x:.2%}" if k == "pct" else f"{x:.2f}",
                        "After": f"{y:.2%}" if k == "pct" else f"{y:.2f}",
                        "Change": f"{'▲' if y - x > 1e-12 else '▼' if y - x < -1e-12 else '•'} {y - x:+.2%}" if k == "pct" else f"{y - x:+.2f}",
                    }
                    for n, x, y, k in rows
                ]
            ),
            hide_index=True,
            width="stretch",
        )

    if cfg.quant:
        with tabs[3]:
            st.json(json.loads(plan["constraints"].model_dump_json()) if plan["constraints"] else {"mode": "user-supplied target weights"})


def show_baseline(md: MarketData, portfolio: Portfolio, w0: np.ndarray, cfg: Settings, v_usd: float) -> None:
    m = compute_metrics(w0, md, portfolio)
    st.subheader(t("baseline_hdr"))
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(t("est_return"), f"{m.annualized_return:+.1%}", delta_color="off")
    k2.metric(t("typ_swing"), f"±{money(v_usd * m.annualized_volatility, cfg.currency)}", f"{m.annualized_volatility:.1%}", delta_color="off")
    k3.metric(t("profit_odds"), f"{prob_above(0.0, m.annualized_return, m.annualized_volatility):.0%}", delta_color="off")
    k4.metric(t("top5_conc"), f"{m.top_5_concentration:.0%}")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        show_chart(bars("Regions & Focus", sorted(m.sector_exposures), [m.sector_exposures[k] for k in sorted(m.sector_exposures)]))
    with c2:
        show_chart(bars("Asset classes", sorted(m.asset_class_exposures), [m.asset_class_exposures[k] for k in sorted(m.asset_class_exposures)]))


def summary_text(r: RebalanceResult, cfg: Settings) -> str:
    sells = [tr for tr in r.trades if tr.action == "SELL"]
    buys = [tr for tr in r.trades if tr.action == "BUY"]
    if not r.trades:
        return "Your holdings already match your targets, so no trades are needed."
    a, b = r.pre_metrics.annualized_volatility, r.post_metrics.annualized_volatility
    v = r.portfolio_value_usd
    return (
        f"Sell {money(sum(tr.notional_usd for tr in sells), cfg.currency)} across {len(sells)} positions and buy "
        f"{money(sum(tr.notional_usd for tr in buys), cfg.currency)} across {len(buys)}. "
        f"Estimated fees: {money(r.estimated_tc_usd, cfg.currency, cents=True)}. "
        f"Typical yearly swing moves from ±{money(v * a, cfg.currency)} to ±{money(v * b, cfg.currency)}."
    )


def build_plan(
    universe: pd.DataFrame,
    bench: str,
    md: MarketData,
    cfg: Settings,
    mode_key: str,
    amounts: np.ndarray,
    targets: np.ndarray,
    total_usd: float,
    fractional: bool,
    prompt: str,
    manual_json: str,
) -> None:
    w = normalize(amounts)
    try:
        portfolio = reference_portfolio(universe, md, w, bench)
        w0, _ = current_weights(portfolio, md)
        if mode_key == "mode_target":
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
            with st.spinner("2/3 · Solving convex optimization..."):
                ref = rebalance(portfolio, md, constraints)
            memo_src = prompt or "(constraints entered manually)"

        result = to_user_scale(ref, total_usd, cfg.tc, fractional)
        if memo_src is None:
            memo = summary_text(result, cfg)
        else:
            with st.spinner("3/3 · Writing plain-English summary..."):
                memo = generate_client_memo(result, memo_src)

        post = w0.copy()
        for t_order in result.trades:
            post[md.tickers.index(t_order.ticker)] = t_order.weight_after

        st.session_state["plan"] = dict(
            result=result,
            memo=memo,
            constraints=constraints,
            mode_key=mode_key,
            w0=w0,
            w_post=post,
            tickers=list(md.tickers),
            sig=plan_signature(cfg, mode_key, w, normalize(targets) if mode_key == "mode_target" else w, total_usd),
        )
    except (ConstraintParseError, ValueError) as e:
        st.session_state.pop("plan", None)
        st.error(str(e))
    except RuntimeError as e:
        st.session_state.pop("plan", None)
        st.error(str(e))
        st.info(f"No API key? Switch to **{t('mode_target')}** to run without AI.")


def main() -> None:
    inject_css(st.session_state.get("large_text_toggle", False))
    cfg, value_slot = sidebar()
    try:
        universe, bench = parse_portfolio_json(universe_raw())
    except ValueError as e:
        st.error(f"Portfolio file problem: {e}")
        st.stop()

    st.markdown(
        f"""
        <div class="top-header">
          <div class="top-kicker">{t('hero_kicker')}</div>
          <div class="top-title">{t('hero_title')}</div>
          <p class="top-sub">{t('hero_sub')}</p>
          <div class="top-meta">{t('hero_meta')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        md = load_md(universe_raw(), cfg.offline)
    except Exception as e:
        st.error(f"Could not load market prices: {e}")
        st.stop()

    if md.source == "synthetic":
        st.warning("**DEMO DATA.** Prices are simulated, not real.")
    else:
        st.caption(f"{price_date_label(md)} · Yahoo Finance")

    edited = holdings_step(universe, md, cfg)
    amounts = clean_amounts(edited["You hold"])
    targets = clean_amounts(edited["Target %"], 100.0)
    total_amt = float(amounts.sum())
    total_usd = total_amt / fx_rate(cfg.currency)
    value_slot.metric(t("portfolio_val"), money(total_usd, cfg.currency))

    if total_amt < MIN_TOTAL:
        st.error(f"Enter at least {MIN_TOTAL:,.0f} {cfg.currency} across your holdings or pick a Starter Mix above.")
        st.stop()

    weights = normalize(amounts)
    st.session_state["active_weights"] = weights.tolist()
    st.session_state["active_tickers"] = list(universe.index)
    st.session_state["active_total_usd"] = total_usd

    ref_pf = reference_portfolio(universe, md, weights, bench)
    w0_base, _ = current_weights(ref_pf, md)
    base_m = compute_metrics(w0_base, md, ref_pf)
    est_ret = float(np.dot(w0_base, md.mu.to_numpy(dtype=float)))
    typ_swing = float(base_m.annualized_volatility)
    odds_1y = prob_above(0.0, est_ret, typ_swing)
    render_desk_overview_strip(
        est_return_str=f"{est_ret:+.1%}",
        typ_swing_str=f"±{money(total_usd * typ_swing, cfg.currency)}",
        profit_odds_str=f"{odds_1y:.0%}",
        max_drift_pp=_max_drift_pp(list(md.tickers), w0_base, st.session_state.get("plan")),
    )

    st.session_state.setdefault("fractional", total_usd < 10_000)
    fractional = st.toggle(t("fractional_lbl"), key="fractional", help="Use exact dollar/fractional amounts vs. whole shares.")

    auto_prompt: str | None = None
    run = False
    manual_json = ""
    with st.container(border=True):
        st.subheader(t("step2_title"))
        mode_labels = [t("mode_goal"), t("mode_target")]
        mode_keys = ["mode_goal", "mode_target"]
        chosen_mode_label = st.radio("Mode", mode_labels, horizontal=True, key="mode_radio", label_visibility="collapsed")
        mode_key = mode_keys[mode_labels.index(chosen_mode_label)]

        if mode_key == "mode_goal":
            cols = st.columns(len(EXAMPLES), gap="medium")
            for col, (title, full, sub) in zip(cols, EXAMPLES):
                with col:
                    if st.button(title, width="stretch", help=sub):
                        st.session_state["prompt"] = full
                        auto_prompt = full
                    st.caption(sub)
            prompt = st.text_area(
                "Or write your own goal",
                key="prompt",
                height=76,
                placeholder="Example: Keep US Tech & Growth under 20% and put at least 25% into Bonds",
            )
            if cfg.quant and st.checkbox("Skip AI: enter rules as JSON", key="manual"):
                manual_json = st.text_area("Constraints JSON", height=130, key="manual_json", value=RebalanceConstraints().model_dump_json(indent=2))
            run = st.button(t("build_plan"), type="primary", width="stretch", disabled=not (prompt.strip() or manual_json))
        else:
            prompt = ""
            t_sum = float(targets.sum())
            c1, c2 = st.columns([1, 1], vertical_alignment="center")
            c1.metric("Targets total", f"{t_sum:.1f}%", f"{t_sum - 100:+.1f}% vs 100%" if abs(t_sum - 100) > 0.05 else "Balanced", delta_color="off")
            if t_sum <= 0:
                st.error("Enter at least one Target % value in the table above.")
            elif abs(t_sum - 100) > 0.05:
                st.warning(f"Targets sum to {t_sum:.1f}%, not 100%. They will be normalized proportionally.")
                if c2.button("Scale targets to 100%", width="stretch"):
                    fixed = st.session_state["holdings"].copy()
                    fixed["You hold"] = amounts
                    fixed["Target %"] = np.round(targets / t_sum * 100, 1)
                    st.session_state["holdings"] = fixed
                    bump_editor()
                    st.rerun()
            run = st.button(t("build_plan"), type="primary", width="stretch", disabled=t_sum <= 0)

    if auto_prompt is not None:
        build_plan(universe, bench, md, cfg, "mode_goal", amounts, targets, total_usd, fractional, auto_prompt, "")
    elif run:
        build_plan(universe, bench, md, cfg, mode_key, amounts, targets, total_usd, fractional, prompt, manual_json)

    plan = st.session_state.get("plan")
    st.markdown("")
    if plan:
        if plan["sig"] != plan_signature(cfg, plan["mode_key"], weights, normalize(targets) if plan["mode_key"] == "mode_target" else weights, total_usd):
            st.warning("Your inputs changed after this plan was generated. Click **Build my plan** to refresh.")
        show_plan(plan, cfg, universe, md, fractional)
    else:
        show_baseline(md, ref_pf, w0_base, cfg, total_usd)

    with st.expander("How it works & FAQ", expanded=False):
        st.markdown(f"**How it works:** {t('disclaimer_short')}")


if __name__ == "__main__":
    main()
