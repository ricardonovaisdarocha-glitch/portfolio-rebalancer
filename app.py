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

STARTER_PACKS = {
    "Steady Core (Calmer Ride)": {
        "desc": "More bonds & gold + world/SMI trackers so drops feel milder.",
        "weights": {
            "VT": 0.30,
            "CSSMI.SW": 0.20,
            "BND": 0.35,
            "GLD": 0.15,
        },
    },
    "Balanced World & DACH": {
        "desc": "Broad global + S&P 500 + Swiss SMI + German DAX with a bond cushion.",
        "weights": {
            "VT": 0.30,
            "VOO": 0.25,
            "CSSMI.SW": 0.15,
            "EXS1.DE": 0.15,
            "BND": 0.15,
        },
    },
    "Higher Margin (Growth & Tech)": {
        "desc": "Tilts toward Nasdaq 100, S&P 500 & Emerging Markets for higher upside—expect bigger swings.",
        "weights": {
            "QQQ": 0.30,
            "VOO": 0.35,
            "VT": 0.20,
            "EEM": 0.15,
        },
    },
   STARTER_PACKS = {
    "Steady Core (Calmer Ride)": {
        "desc": "More bonds & gold + world/SMI trackers so drops feel milder.",
        "weights": {
            "VT": 0.30,
            "CSSMI.SW": 0.20,
            "BND": 0.35,
            "GLD": 0.15,
        },
    },
    "Balanced World & DACH": {
        "desc": "Broad global + S&P 500 + Swiss SMI + German DAX with a bond cushion.",
        "weights": {
            "VT": 0.30,
            "VOO": 0.25,
            "CSSMI.SW": 0.15,
            "EXS1.DE": 0.15,
            "BND": 0.15,
        },
    },
    "Higher Margin (Growth & Tech)": {
        "desc": "Tilts toward Nasdaq 100, S&P 500 & Emerging Markets for higher upside—expect bigger swings.",
        "weights": {
            "QQQ": 0.30,
            "VOO": 0.35,
            "VT": 0.20,
            "EEM": 0.15,
        },
    },
    "Core + Active Stocks": {
        "desc": "60% S&P 500 & World index core paired with high-conviction single stocks.",
        "weights": {
            "VOO": 0.35,
            "VT": 0.25,
            "NVDA": 0.12,
            "MSFT": 0.10,
            "AAPL": 0.08,
            "NESN.SW": 0.10,
        },
    },
}
    },
}
        },
    },
    "Balanced World & DACH": {
        "desc": "Broad global + S&P 500 + Swiss SMI + German DAX with a bond cushion.",
        "weights": {
            "VT": 0.30,
            "VOO": 0.25,
            "CSSMI.SW": 0.15,
            "EXS1.DE": 0.15,
            "BND": 0.15,
        },
    },
    "Higher Margin (Growth & Tech)": {
        "desc": "Tilts toward Nasdaq 100, S&P 500 & Emerging Markets for higher upside—expect bigger swings.",
        "weights": {
            "QQQ": 0.30,
            "VOO": 0.35,
            "VT": 0.20,
            "EEM": 0.15,
        },
    },
}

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

MODE_GOAL, MODE_TARGET = "Describe my goal", "Use my own target %"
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
OBSIDIAN, FOREST, MUTED = "#1D1D1F", "#1B4332", "#8C8577"
BASE_DIR = Path(__file__).parent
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
            ticker=t,
            action="BUY" if delta[i] > 0 else "SELL",
            shares=int(round(abs(delta[i]) * total / prices[i])),
            price=float(prices[i]),
            notional_usd=float(abs(delta[i]) * total),
            weight_before=float(w0[i]),
            weight_after=float(w_after[i]),
            weight_delta=float(delta[i]),
        )
        for i, t in enumerate(md.tickers)
        if delta[i] != 0.0
    ]
    trades.sort(key=lambda x: (x.action != "SELL", -x.notional_usd))
    gross = sum(t.notional_usd for t in trades)
    return RebalanceResult(
        status="OPTIMAL",
        pre_metrics=compute_metrics(w0, md, portfolio),
        post_metrics=compute_metrics(w_after, md, portfolio),
        trades=trades,
        one_way_turnover=0.5 * gross / total,
        gross_traded_usd=gross,
        estimated_tc_usd=transaction_cost_usd(gross, tc_bps),
        portfolio_value_usd=total,
        target_weights={t: float(w_t[i]) for i, t in enumerate(md.tickers)},
    )


def _fund_buys_from_sells(trades: list[TradeOrder], v_usd: float) -> list[TradeOrder]:
    trades = list(trades)
    sells = sum(t.notional_usd for t in trades if t.action == "SELL")
    while sum(t.notional_usd for t in trades if t.action == "BUY") > sells + 1e-9:
        buys = [i for i, t in enumerate(trades) if t.action == "BUY" and t.shares > 0]
        if not buys:
            break
        i = max(buys, key=lambda k: trades[k].notional_usd - abs(trades[k].weight_after - trades[k].weight_before) * v_usd)
        t = trades[i]
        trades[i] = t.model_copy(update={"shares": t.shares - 1, "notional_usd": (t.shares - 1) * t.price})
    return [t for t in trades if t.shares > 0]


def to_user_scale(r: RebalanceResult, v_usd: float, tc_bps: float, fractional: bool) -> RebalanceResult:
    if r.status != "OPTIMAL":
        return r.model_copy(update={"portfolio_value_usd": v_usd})
    trades: list[TradeOrder] = []
    for t in r.trades:
        value = abs(t.weight_after - t.weight_before) * v_usd
        if fractional:
            shares, value = 0, round(value, 2)
            if value < 0.01:
                continue
        else:
            shares = int(round(value / t.price))
            if t.action == "SELL":
                shares = min(shares, int(round(t.weight_before * v_usd / t.price)))
            value = shares * t.price
            if shares == 0:
                continue
        trades.append(t.model_copy(update={"shares": shares, "notional_usd": value}))
    if not fractional:
        trades = _fund_buys_from_sells(trades, v_usd)
    gross = sum(t.notional_usd for t in trades)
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


def reason_for(t: TradeOrder, r: RebalanceResult, c: RebalanceConstraints | None, sector: str, asset_class: str) -> str:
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
        return "Funds higher-upside or better-balanced index buys"
    if pre.asset_class_exposures.get(asset_class, 1) < c.asset_class_bounds.get(asset_class, (0, 1))[0] - 1e-9:
        return f"Raises {asset_class} toward your minimum"
    return "Improves risk-adjusted return within your limits"


def prob_above(target: float, exp_return: float, vol: float) -> float:
    if vol <= 1e-9:
        return 1.0 if exp_return > target else 0.0
    return 0.5 * (1.0 - math.erf((target - exp_return) / (vol * math.sqrt(2.0))))


def plan_signature(cfg: Settings, mode: str, weights: np.ndarray, targets: np.ndarray, total: float) -> tuple:
    rnd = lambda a: tuple(np.round(a, 5))  # noqa: E731
    return (
        cfg.offline,
        round(cfg.risk, 4),
        round(cfg.tc, 4),
        cfg.currency,
        mode,
        rnd(weights),
        rnd(targets) if mode == MODE_TARGET else (),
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


# ── Quiet-Luxury Styling ─────────────────────────────────────────────────────
def inject_css(large: bool) -> None:
    base_size = "18px" if large else "15px"
    metric_val = "1.7rem" if large else "1.4rem"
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
          .block-container {{ padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1180px; }}

          .hero {{
            background: linear-gradient(135deg, #132A1E 0%, #1B4332 60%, #24523E 100%);
            color: #FAF9F6;
            border-radius: 18px;
            padding: 26px 30px;
            margin-bottom: 1.2rem;
            border: 1px solid rgba(200, 169, 110, 0.25);
            box-shadow: 0 10px 28px rgba(20, 42, 30, 0.12);
          }}
          .hero .kicker {{
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.14em;
            color: #C8A96E;
            font-weight: 600;
            margin-bottom: 6px;
          }}
          .hero h1 {{
            font-size: clamp(1.6rem, 3vw, 2.25rem);
            line-height: 1.15;
            margin: 0 0 8px;
            padding: 0;
            color: #FAF9F6 !important;
          }}
          .hero p {{ margin: 0; max-width: 760px; line-height: 1.5; color: rgba(250, 249, 246, 0.92); }}
          .hero .meta {{ margin-top: 12px; font-size: 0.78rem; color: rgba(250, 249, 246, 0.74); }}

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

          .stButton > button, .stDownloadButton > button {{
            border-radius: 10px;
            border: 1px solid #DCD8D0;
            background: #FFFFFF;
            color: #111111;
            font-weight: 500;
            padding: 0.55rem 1rem;
          }}
          .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: #1B4332;
            color: #1B4332;
            background: #F4F7F5;
          }}
          .stButton > button[kind="primary"] {{
            background: #1B4332;
            color: #FAF9F6;
            border: 1px solid #1B4332;
          }}
          .stButton > button[kind="primary"]:hover {{ background: #132A1E; color: #FFFFFF; }}
          section[data-testid="stSidebar"] {{ border-right: 1px solid #E5E2DC; }}

          @media (max-width: 640px) {{
            .block-container {{ padding: 1.1rem 0.9rem 2rem; }}
            .hero {{ padding: 18px 16px; }}
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ── Charts ───────────────────────────────────────────────────────────────────
def bars(title: str, labels: list[str], before: list[float], after: list[float] | None = None) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(
        name="Current" if after is not None else "Now",
        y=labels,
        x=before,
        orientation="h",
        marker_color=MUTED if after is not None else OBSIDIAN,
        hovertemplate="%{y}: %{x:.1%}<extra>Current</extra>",
    )
    if after is not None:
        fig.add_bar(
            name="Target",
            y=labels,
            x=after,
            orientation="h",
            marker_color=FOREST,
            hovertemplate="%{y}: %{x:.1%}<extra>Target</extra>",
        )
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(family="Newsreader, Georgia, serif", size=17, color="#111111")),
        barmode="group",
        bargap=0.25,
        height=max(280, (34 if after is not None else 22) * len(labels) + 110),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(t=64, b=24, l=8, r=12),
        font=dict(size=12, color="#4A4741"),
        xaxis=dict(tickformat=".0%", gridcolor="#F0EDE6"),
        yaxis=dict(autorange="reversed", automargin=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def show_chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "responsive": True})


def allocation_figure(tickers: list[str], w_before: np.ndarray, w_after: np.ndarray) -> go.Figure:
    idx = [i for i in np.argsort(-np.maximum(w_before, w_after)) if max(w_before[i], w_after[i]) > 5e-4]
    return bars(
        "Current vs. Target Allocation (by Index / Fund)",
        [tickers[i] for i in idx],
        [float(w_before[i]) for i in idx],
        [float(w_after[i]) for i in idx],
    )


# ── Sidebar & Holdings Editor ────────────────────────────────────────────────
def _render_nav() -> None:
    st.page_link("app.py", label="Portfolio", icon=":material/account_balance:")
    if (BASE_DIR / "pages" / "1_Live_Market_Ticker.py").exists():
        st.page_link("pages/1_Live_Market_Ticker.py", label="Market Pulse", icon=":material/show_chart:")
    if (BASE_DIR / "pages" / "2_Market_News.py").exists():
        st.page_link("pages/2_Market_News.py", label="Market News", icon=":material/newspaper:")
    if (BASE_DIR / "pages" / "3_Prognosis_&_Probabilities.py").exists():
        st.page_link("pages/3_Prognosis_&_Probabilities.py", label="Prognosis & Odds", icon=":material/trending_up:")
    st.divider()


def sidebar() -> tuple[Settings, "st.delta_generator.DeltaGenerator"]:
    with st.sidebar:
        _render_nav()

        st.markdown("### Settings")
        value_slot = st.empty()
        currency = st.selectbox(
            "Display currency",
            list(FX_FROM_USD),
            key="currency",
            help="Amounts are displayed in this currency (illustrative fixed FX; underlying quotes are USD).",
        )
        target_yoy = (
            st.slider(
                "Target yearly growth (%)",
                2.0,
                25.0,
                10.0,
                1.0,
                help="Used to estimate your 1-year probability of hitting this return.",
            )
            / 100.0
        )
        risk = st.slider(
            "Calmness dial (risk aversion)",
            0.1,
            20.0,
            1.0,
            0.1,
            key="risk",
            help="1.0 = balanced. Higher values penalize price swings more strongly.",
        )
        tc = st.number_input(
            "Broker fee per trade (bps)",
            0.0,
            200.0,
            10.0,
            1.0,
            key="tc",
            help="10 bps = 0.10% estimated fee per buy or sell trade.",
        )
        st.toggle("Quant mode", key="quant_mode_toggle", help="Show Sharpe ratio, VaR/CVaR, tracking error, and JSON rules.")
        st.toggle("Large text", key="large_text_toggle", help="Increase text size for easier reading.")

        with st.expander("Advanced: custom JSON & demo mode", expanded=False):
            up = st.file_uploader(
                "Upload portfolio (.json)",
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
                "Download sample JSON",
                _base_portfolio_raw(),
                "portfolio.json",
                "application/json",
                use_container_width=True,
            )
            offline = st.checkbox(
                "Offline demo mode (simulated prices)",
                key="offline",
                help="Uses simulated price data for offline testing.",
            )

        if st.button("Reset everything", use_container_width=True):
            for k in ("custom_universe", "_uploaded_name", "plan", "holdings", "prompt", "seed_from_shares"):
                st.session_state.pop(k, None)
            st.session_state["editor_v"] = st.session_state.get("editor_v", 0) + 1
            st.rerun()

    return Settings(currency, risk, tc, target_yoy, offline, st.session_state.get("quant_mode_toggle", False)), value_slot


def pack_frame(universe: pd.DataFrame, total: float, pack_name: str | None) -> pd.DataFrame:
    if pack_name and pack_name in STARTER_PACKS:
        w_map = STARTER_PACKS[pack_name]["weights"]
        w = np.array([w_map.get(t, 0.0) for t in universe.index], dtype=float)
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
    if hold is None or set(hold["Ticker"]) != set(universe.index):
        hold = pack_frame(universe, 2_500.0, "Balanced World & DACH")
        if st.session_state.pop("seed_from_shares", False):
            amounts = universe["shares"].to_numpy(float) * md.prices.loc[universe.index].to_numpy(float) * fx_rate(cfg.currency)
            hold = pack_frame(universe, 1.0, None)
            hold["You hold"] = np.round(amounts, 2)
            hold["Target %"] = np.round(amounts / max(amounts.sum(), 1e-9) * 100, 1)
        st.session_state["holdings"] = hold
        bump_editor()

    with st.container(border=True):
        st.subheader("1 · Choose an Index Starter or Enter Your Holdings")
        c1, c2, c3 = st.columns([1.3, 1, 1], vertical_alignment="bottom")
        size = c1.selectbox(
            "Starting / demo amount",
            DEMO_AMOUNTS,
            index=1,
            key="demo_size",
            format_func=lambda a: f"{DEMO_LABELS[a]} · {money(a / fx_rate(cfg.currency), cfg.currency)}",
        )
        if c2.button("Apply amount to mix", use_container_width=True):
            cur_amt = clean_amounts(st.session_state["holdings"]["You hold"])
            cur_w = normalize(cur_amt)
            base_w = cur_w if cur_w is not None else np.full(len(universe), 1.0 / len(universe))
            nxt = st.session_state["holdings"].copy()
            nxt["You hold"] = np.round(base_w * size, 2)
            st.session_state["holdings"] = nxt
            bump_editor()
            st.rerun()
        if c3.button("Start from 0 (fresh cash)", use_container_width=True):
            cleared = st.session_state["holdings"].copy()
            cleared["You hold"] = 0.0
            st.session_state["holdings"] = cleared
            bump_editor()
            st.rerun()

        st.markdown("**Quick Index Starter Mixes (Vanguard, SMI, DAX, S&P 500, Nasdaq 100):**")
        p_cols = st.columns(len(STARTER_PACKS), gap="medium")
        for col, (p_name, p_info) in zip(p_cols, STARTER_PACKS.items()):
            with col:
                if st.button(p_name, use_container_width=True, key=f"pack_{p_name}"):
                    cur_sum = float(clean_amounts(st.session_state["holdings"]["You hold"]).sum())
                    target_total = cur_sum if cur_sum >= MIN_TOTAL else size
                    st.session_state["holdings"] = pack_frame(universe, target_total, p_name)
                    bump_editor()
                    st.rerun()
                st.caption(p_info["desc"])

        st.caption(
            f"Enter how much you currently hold in **{cfg.currency}** (including index ETFs like VT, VOO, QQQ, CSSMI.SW, EXS1.DE). "
            "In **Use my own target %** mode, edit the **Target %** column directly."
        )
        return st.data_editor(
            st.session_state["holdings"],
            key=f"holdings_editor_{st.session_state['editor_v']}",
            hide_index=True,
            use_container_width=True,
            height=min(36 * (len(universe) + 1) + 3, 460),
            disabled=["Ticker", "Name"],
            column_order=["Ticker", "Name", "You hold", "Target %"],
            column_config={
                "Ticker": st.column_config.TextColumn("Ticker", width="small"),
                "Name": st.column_config.TextColumn("Index / Fund Name", width="medium"),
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
        st.dataframe(diagnostics_df(r), hide_index=True, use_container_width=True)
    with right:
        st.markdown("#### Easiest ways to fix it")
        tips = relaxation_suggestions(r)
        st.markdown("\n".join(f"- {t[0].upper() + t[1:]}" for t in tips) if tips else "- Loosen two rules slightly at the same time.")


def trades_frame(r: RebalanceResult, universe: pd.DataFrame, c: RebalanceConstraints | None, md: MarketData, cfg: Settings) -> pd.DataFrame:
    fx = fx_rate(cfg.currency)
    hist = (md.returns.mean() * 252).to_dict()
    return pd.DataFrame(
        [
            {
                "Action": "▼ Sell" if t.action == "SELL" else "▲ Buy",
                "Ticker": t.ticker,
                "Amount": t.notional_usd * fx,
                "≈ Shares": (t.shares if t.shares else t.notional_usd / t.price),
                "Price": t.price * fx,
                "Weight before": t.weight_before,
                "Weight after": t.weight_after,
                "Why": reason_for(t, r, c, universe.loc[t.ticker, "sector"], universe.loc[t.ticker, "asset_class"]),
                "Past 2-yr return / yr": hist.get(t.ticker, float("nan")),
            }
            for t in r.trades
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
    sells = sum(t.notional_usd for t in r.trades if t.action == "SELL")
    buys = sum(t.notional_usd for t in r.trades if t.action == "BUY")
    cash_left = max(sells - buys, 0.0)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Trades to make", len(r.trades), f"{r.one_way_turnover:.1%} traded", delta_color="off")
    if cfg.quant:
        k2.metric("Annual volatility", f"{b.annualized_volatility:.2%}", f"{b.annualized_volatility - a.annualized_volatility:+.2%}", delta_color="inverse")
        k3.metric("Sharpe ratio", f"{b.sharpe_ratio:.2f}", f"{b.sharpe_ratio - a.sharpe_ratio:+.2f}")
    else:
        k2.metric(
            "Typical yearly swing",
            f"±{money(v * b.annualized_volatility, cfg.currency)}",
            f"{money(v * (b.annualized_volatility - a.annualized_volatility), cfg.currency)}/yr",
            delta_color="inverse",
            help="Lower swing (green down arrow) means a calmer portfolio, not a loss.",
        )
        k3.metric("1-yr profit odds", f"{p_pos:.0%}", f"{p_tgt:.0%} chance of +{cfg.target_yoy:.0%}", delta_color="off")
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
                use_container_width=True,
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
            use_container_width=True,
        )

    if cfg.quant:
        with tabs[3]:
            st.json(json.loads(plan["constraints"].model_dump_json()) if plan["constraints"] else {"mode": "user-supplied target weights"})


def show_baseline(md: MarketData, portfolio: Portfolio, w0: np.ndarray, cfg: Settings, v_usd: float) -> None:
    m = compute_metrics(w0, md, portfolio)
    st.subheader("Your index mix today — Return vs. Swing Tradeoff")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Model est. yearly return", f"{m.annualized_return:+.1%}", "Higher upside vs. risk", delta_color="off")
    k2.metric("Typical yearly swing", f"±{money(v_usd * m.annualized_volatility, cfg.currency)}", f"{m.annualized_volatility:.1%} volatility", delta_color="off")
    k3.metric("1-yr profit odds", f"{prob_above(0.0, m.annualized_return, m.annualized_volatility):.0%}", delta_color="off")
    k4.metric("Top-5 concentration", f"{m.top_5_concentration:.0%}")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        show_chart(bars("Regions & Focus", sorted(m.sector_exposures), [m.sector_exposures[k] for k in sorted(m.sector_exposures)]))
    with c2:
        show_chart(bars("Asset classes", sorted(m.asset_class_exposures), [m.asset_class_exposures[k] for k in sorted(m.asset_class_exposures)]))


def summary_text(r: RebalanceResult, cfg: Settings) -> str:
    sells = [t for t in r.trades if t.action == "SELL"]
    buys = [t for t in r.trades if t.action == "BUY"]
    if not r.trades:
        return "Your holdings already match your targets, so no trades are needed."
    a, b = r.pre_metrics.annualized_volatility, r.post_metrics.annualized_volatility
    v = r.portfolio_value_usd
    return (
        f"Sell {money(sum(t.notional_usd for t in sells), cfg.currency)} across {len(sells)} positions and buy "
        f"{money(sum(t.notional_usd for t in buys), cfg.currency)} across {len(buys)}. "
        f"Estimated fees: {money(r.estimated_tc_usd, cfg.currency, cents=True)}. "
        f"Typical yearly swing moves from ±{money(v * a, cfg.currency)} to ±{money(v * b, cfg.currency)}."
    )


def build_plan(
    universe: pd.DataFrame,
    bench: str,
    md: MarketData,
    cfg: Settings,
    mode: str,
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
        for t in result.trades:
            post[md.tickers.index(t.ticker)] = t.weight_after

        st.session_state["plan"] = dict(
            result=result,
            memo=memo,
            constraints=constraints,
            mode=mode,
            w0=w0,
            w_post=post,
            tickers=list(md.tickers),
            sig=plan_signature(cfg, mode, w, normalize(targets) if mode == MODE_TARGET else w, total_usd),
        )
    except (ConstraintParseError, ValueError) as e:
        st.session_state.pop("plan", None)
        st.error(str(e))
    except RuntimeError as e:
        st.session_state.pop("plan", None)
        st.error(str(e))
        st.info(f"No API key? Switch to **{MODE_TARGET}** to run without AI.")


def main() -> None:
    inject_css(st.session_state.get("large_text_toggle", False))
    cfg, value_slot = sidebar()
    try:
        universe, bench = parse_portfolio_json(universe_raw())
    except ValueError as e:
        st.error(f"Portfolio file problem: {e}")
        st.stop()

    st.markdown(
        """
        <div class="hero">
          <div class="kicker">Index & Portfolio Rebalancer · Vanguard, SMI, DAX, S&P 500 & Nasdaq</div>
          <h1>Start with simple index funds — and see how higher margin trades off against risk</h1>
          <p><strong>1.</strong> Pick an index starter mix or type what you hold. <strong>2.</strong> Choose a goal or set target %. <strong>3.</strong> See exact Buy/Sell moves, risk swings, and 1-to-10-year probability ranges.</p>
          <div class="meta">Deterministic convex solver · Long-only (no shorting) · Historical index data</div>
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
    value_slot.metric("Portfolio Value", money(total_usd, cfg.currency))

    if total_amt < MIN_TOTAL:
        st.error(f"Enter at least {MIN_TOTAL:,.0f} {cfg.currency} across your holdings or pick an Index Starter above.")
        st.stop()

    weights = normalize(amounts)
    st.session_state["active_weights"] = weights.tolist()
    st.session_state["active_tickers"] = list(universe.index)
    st.session_state["active_total_usd"] = total_usd

    st.session_state.setdefault("fractional", total_usd < 10_000)
    fractional = st.toggle("Fractional shares enabled", key="fractional", help="Use exact dollar/fractional amounts vs. whole shares.")

    auto_prompt: str | None = None
    run = False
    manual_json = ""
    with st.container(border=True):
        st.subheader("2 · Shape Your Mix or Goal")
        mode = st.radio("Mode", [MODE_GOAL, MODE_TARGET], horizontal=True, key="mode", label_visibility="collapsed")
        if mode == MODE_GOAL:
            cols = st.columns(len(EXAMPLES), gap="medium")
            for col, (title, full, sub) in zip(cols, EXAMPLES):
                with col:
                    if st.button(title, use_container_width=True, help=sub):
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
            run = st.button("Build my plan", type="primary", use_container_width=True, disabled=not (prompt.strip() or manual_json))
        else:
            prompt = ""
            t_sum = float(targets.sum())
            c1, c2 = st.columns([1, 1], vertical_alignment="center")
            c1.metric("Targets total", f"{t_sum:.1f}%", f"{t_sum - 100:+.1f}% vs 100%" if abs(t_sum - 100) > 0.05 else "Balanced", delta_color="off")
            if t_sum <= 0:
                st.error("Enter at least one Target % value in the table above.")
            elif abs(t_sum - 100) > 0.05:
                st.warning(f"Targets sum to {t_sum:.1f}%, not 100%. They will be normalized proportionally.")
                if c2.button("Scale targets to 100%", use_container_width=True):
                    fixed = st.session_state["holdings"].copy()
                    fixed["You hold"] = amounts
                    fixed["Target %"] = np.round(targets / t_sum * 100, 1)
                    st.session_state["holdings"] = fixed
                    bump_editor()
                    st.rerun()
            run = st.button("Build my plan", type="primary", use_container_width=True, disabled=t_sum <= 0)

    if auto_prompt is not None:
        build_plan(universe, bench, md, cfg, MODE_GOAL, amounts, targets, total_usd, fractional, auto_prompt, "")
    elif run:
        build_plan(universe, bench, md, cfg, mode, amounts, targets, total_usd, fractional, prompt, manual_json)

    plan = st.session_state.get("plan")
    st.markdown("")
    if plan:
        if plan["sig"] != plan_signature(cfg, plan["mode"], weights, normalize(targets) if plan["mode"] == MODE_TARGET else weights, total_usd):
            st.warning("Your inputs changed after this plan was generated. Click **Build my plan** to refresh.")
        show_plan(plan, cfg, universe, md, fractional)
    else:
        portfolio = reference_portfolio(universe, md, weights, bench)
        w0, _ = current_weights(portfolio, md)
        show_baseline(md, portfolio, w0, cfg, total_usd)

    with st.expander("How it works & FAQ", expanded=False):
        st.markdown(
            "**How it works:** Pick a familiar index mix (like Vanguard World/S&P 500, Nasdaq 100, Swiss SMI, or German DAX), "
            "describe a rule in plain English or set target %, and see exact trades plus historical risk/return estimates. "
            "**Disclaimer:** Educational tool only—not financial, tax, or investment advice."
        )


if __name__ == "__main__":
    main()
