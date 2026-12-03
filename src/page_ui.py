"""Shared Streamlit layer for the Drift, Risk, Compare and Fees pages: setup, data context, charts, formatting."""
from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data import MarketData, Portfolio, load_market_data, synthetic_market_data
from src.i18n import get_lang, render_sidebar_header
from src.optimizer import current_weights
from src.page_text import PAGE_TEXT

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PORTFOLIO = ROOT / "data" / "default_portfolio.json"
FX_FROM_USD = {"USD": 1.0, "CHF": 0.88, "EUR": 0.92}
CURRENCY_PREFIX = {"USD": "$", "CHF": "CHF ", "EUR": "€"}
BEFORE_C, AFTER_C, BAD_C, GOOD_C = "#8C8577", "#1B4332", "#B23A3A", "#2F7D5B"

CSS = """
<style>
  html, body, [class*="css"] { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  h1, h2, h3 { font-family: Georgia, 'Times New Roman', serif !important; font-weight: 500 !important; }
  .block-container { padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1160px; }
  .pg-hero { background: linear-gradient(135deg,#132A1E 0%,#1B4332 60%,#24523E 100%); color:#FAF9F6; border-radius:18px;
             padding:24px 28px; margin-bottom:1.2rem; border:1px solid rgba(200,169,110,.25); }
  .pg-hero .kicker { font-size:.72rem; text-transform:uppercase; letter-spacing:.14em; color:#C8A96E; font-weight:600; margin-bottom:4px; }
  .pg-hero h1 { color:#FAF9F6 !important; margin:0 0 6px 0; padding:0; font-size:clamp(1.6rem,3vw,2.15rem); }
  .pg-hero p { margin:0; color:rgba(250,249,246,.9); font-size:.95rem; max-width:780px; line-height:1.5; }
  div[data-testid="stMetric"] { background:#fff; border:1px solid #E5E2DC; border-top:3px solid #1B4332; border-radius:14px; padding:12px 16px; }
  div[data-testid="stMetricLabel"] { font-size:.74rem; text-transform:uppercase; letter-spacing:.05em; color:#6E6A63; }
  section[data-testid="stSidebar"] { border-right:1px solid #E5E2DC; }
  @media (max-width: 640px) { .block-container { padding: 1.1rem .9rem 2rem; } .pg-hero { padding: 18px 16px; } }
</style>
"""


def tx(key: str) -> str:
    """Translate a page string (falls back to English, then to the key)."""
    return PAGE_TEXT.get(get_lang(), PAGE_TEXT["EN"]).get(key, PAGE_TEXT["EN"].get(key, key))


@dataclass
class Ctx:
    portfolio: Portfolio
    md: MarketData
    raw: str
    offline: bool
    tickers: list[str]
    names: list[str]
    classes: list[str]
    sectors: list[str]
    w: np.ndarray          # current weights (from the Portfolio page when available)
    total_usd: float
    currency: str
    fx: float


@st.cache_data(ttl=3600, show_spinner=False)
def _market(raw_json: str, offline: bool) -> tuple[Portfolio, MarketData]:
    import json
    d = json.loads(raw_json)
    df = pd.DataFrame(d["positions"]).set_index("ticker")
    pf = Portfolio(df, d.get("benchmark", "VT"))
    return pf, (synthetic_market_data(pf) if offline else load_market_data(pf))


def setup(title_key: str, icon: str) -> bool:
    """First call on every page: page config, CSS, shared sidebar. Returns the offline-demo flag."""
    st.set_page_config(page_title=f"{tx(title_key)} | Portfolio Rebalancer", page_icon=icon, layout="wide", initial_sidebar_state="auto")
    st.markdown(CSS, unsafe_allow_html=True)
    ss = st.session_state
    with st.sidebar:
        render_sidebar_header(ROOT)
        default = bool(ss.get("offline", ss.get("_offline_keep", False)))
        offline = st.checkbox(tx("pg_offline"), value=default, key="pg_offline_box")
    ss["_offline_keep"] = offline  # widget state is dropped when a page is left, so keep our own copy
    if "currency" in ss:
        ss["_currency_keep"] = ss["currency"]
    return offline


def context(offline: bool) -> Ctx | None:
    """Market data plus the portfolio the user is working with. None (after showing a message) if data can't load."""
    ss = st.session_state
    raw = ss.get("custom_universe") or DEFAULT_PORTFOLIO.read_text()
    try:
        pf, md = _market(raw, offline)
    except Exception as e:  # network, bad symbols, ...
        st.error(f"{tx('pg_load_err')}: {e}")
        st.info(tx("pg_try_offline"))
        return None
    if md.source == "synthetic":
        st.warning(tx("pg_demo_warn"))
    w_def, raw_total = current_weights(pf, md)
    w = w_def
    at, aw = ss.get("active_tickers"), ss.get("active_weights")
    if at and aw and len(at) == len(aw):
        amap = dict(zip(at, aw))
        cand = np.array([float(amap.get(t, 0.0)) for t in md.tickers])
        if cand.sum() > 0 and set(at) == set(md.tickers):
            w = cand / cand.sum()
    total = float(ss.get("active_total_usd", raw_total))
    ccy = ss.get("currency", ss.get("_currency_keep", "USD"))
    pos = pf.positions.loc[md.tickers]
    return Ctx(pf, md, raw, offline, list(md.tickers), pos["name"].astype(str).tolist(), pos["asset_class"].tolist(),
               pos["sector"].tolist(), w, max(total, 0.0), ccy, FX_FROM_USD.get(ccy, 1.0))


def hero(kicker: str, title: str, sub: str) -> None:
    e = html.escape
    st.markdown(f'<div class="pg-hero"><div class="kicker">{e(kicker)}</div><h1>{e(title)}</h1><p>{e(sub)}</p></div>',
                unsafe_allow_html=True)


def footer() -> None:
    st.divider()
    st.caption(tx("pg_disclaimer"))


def money(usd: float, ccy: str, cents: bool = False) -> str:
    v = usd * FX_FROM_USD.get(ccy, 1.0)
    p = CURRENCY_PREFIX.get(ccy, "$")
    sign = "-" if v < 0 else ""
    v = abs(v)
    return f"{sign}{p}{v:,.2f}" if cents or v < 100 else f"{sign}{p}{v:,.0f}"


def pct(x: float, signed: bool = False, digits: int = 1) -> str:
    return f"{x:+.{digits}%}" if signed else f"{x:.{digits}%}"


def bars(title: str, labels: list[str], series: list[tuple[str, list[float], str]], pct_axis: bool = True) -> go.Figure:
    """Horizontal grouped bars (long labels stay readable on phones)."""
    fig = go.Figure()
    for name, vals, color in series:
        fig.add_bar(name=name, y=labels, x=vals, orientation="h", marker_color=color,
                    hovertemplate="%{y}: %{x:.1%}<extra>" + name + "</extra>")
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(family="Georgia, serif", size=17)), barmode="group", bargap=0.25,
        height=max(280, (14 + 12 * len(series)) * len(labels) + 110), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        margin=dict(t=64, b=24, l=8, r=12), font=dict(size=12, color="#4A4741"),
        xaxis=dict(tickformat=".0%" if pct_axis else None, gridcolor="#F0EDE6", zerolinecolor="#C9C4B8"),
        yaxis=dict(autorange="reversed", automargin=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0))
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})
