"""Shared Streamlit layer for the Drift, Risk, Compare and Fees pages: setup, data context, charts, formatting."""
from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from src.data import MarketData, Portfolio, load_market_data, synthetic_market_data
from src.i18n import get_lang, render_sidebar_header
from src.optimizer import current_weights
from src.page_text import PAGE_TEXT

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PORTFOLIO = ROOT / "data" / "default_portfolio.json"
FALLBACK_FX = {"USD": 1.0, "CHF": 0.88, "EUR": 0.92}
CURRENCY_PREFIX = {"USD": "$", "CHF": "CHF ", "EUR": "€"}
PRIMARY, PRIMARY_HOVER = "#1B4332", "#2D6A4F"
INK, INK_MUTED, LINE = "#111111", "#5E5E5A", "#E3DFD6"
BEFORE_C, AFTER_C, BAD_C, GOOD_C = "#A8A59C", "#1B4332", "#B23A3A", "#40916C"

CSS = f"""
<style>
  h1, h2, h3 {{ font-weight: 650 !important; letter-spacing: -0.02em; }}
  .block-container {{ padding-top: 4rem; padding-bottom: 3rem; max-width: 1200px; }}

  .top-kicker {{
    font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em;
    color: {PRIMARY_HOVER}; font-weight: 700; margin-bottom: 4px;
  }}
  .top-sub {{
    margin: 2px 0 0 0; max-width: 820px; line-height: 1.5; color: {INK_MUTED}; font-size: 0.92rem;
    padding-bottom: 12px; border-bottom: 1px solid {LINE};
  }}

  div[data-testid="stMetric"] {{
    background: #FFFFFF; border: 1px solid {LINE}; border-radius: 12px;
    padding: 13px 16px; box-shadow: 0 1px 2px rgba(17, 17, 17, 0.04);
  }}
  div[data-testid="stMetricLabel"] {{
    font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; color: {INK_MUTED}; font-weight: 700;
  }}
  div[data-testid="stMetricValue"] {{ font-size: 1.4rem; font-weight: 650; font-variant-numeric: tabular-nums; }}

  .stButton > button, .stDownloadButton > button {{ border-radius: 10px; font-weight: 500; }}
  .stButton > button:hover, .stDownloadButton > button:hover {{ border-color: {PRIMARY}; color: {PRIMARY}; }}
  section[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}

  @media (max-width: 640px) {{ .block-container {{ padding: 3.5rem 0.9rem 2rem; }} }}
</style>
"""


def tx(key: str) -> str:
    """Translate a page string (falls back to English, then to the key)."""
    return PAGE_TEXT.get(get_lang(), PAGE_TEXT["EN"]).get(key, PAGE_TEXT["EN"].get(key, key))


@st.cache_data(ttl=900, show_spinner=False)
def live_fx_rates() -> dict[str, float]:
    """Fetch latest USD->CHF and USD->EUR rates via Yahoo Finance with safe fallback."""
    rates = dict(FALLBACK_FX)
    try:
        raw = yf.download(["USDCHF=X", "EURUSD=X"], period="5d", interval="1d", progress=False)["Close"]
        if "USDCHF=X" in raw:
            chf_s = raw["USDCHF=X"].dropna()
            if not chf_s.empty and float(chf_s.iloc[-1]) > 0:
                rates["CHF"] = round(float(chf_s.iloc[-1]), 4)
        if "EURUSD=X" in raw:
            eur_s = raw["EURUSD=X"].dropna()
            if not eur_s.empty and float(eur_s.iloc[-1]) > 0:
                rates["EUR"] = round(1.0 / float(eur_s.iloc[-1]), 4)
    except Exception:
        pass
    return rates


def get_fx_rate(ccy: str, use_live: bool = True) -> float:
    table = live_fx_rates() if use_live else FALLBACK_FX
    return table.get(ccy, FALLBACK_FX.get(ccy, 1.0))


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
    w: np.ndarray
    total_usd: float
    currency: str
    fx: float
    live_fx: bool


@st.cache_data(ttl=3600, show_spinner=False)
def _market(raw_json: str, offline: bool) -> tuple[Portfolio, MarketData]:
    d = json.loads(raw_json)
    df = pd.DataFrame(d["positions"]).set_index("ticker")
    pf = Portfolio(df, d.get("benchmark", "VT"))
    return pf, (synthetic_market_data(pf) if offline else load_market_data(pf))


def setup(title_key: str, icon: str) -> bool:
    """First call on every page: page config, CSS, shared sidebar. Returns the offline-demo flag."""
    st.set_page_config(
        page_title=f"{tx(title_key)} | Portfolio Rebalancer",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    ss = st.session_state
    with st.sidebar:
        render_sidebar_header(ROOT)
        default_off = bool(ss.get("offline", ss.get("_offline_keep", False)))
        offline = st.checkbox(tx("pg_offline"), value=default_off, key="pg_offline_box")
        default_fx = bool(ss.get("use_live_fx", True))
        use_live_fx = st.checkbox("Live FX (USD/CHF/EUR)", value=default_fx, key="pg_live_fx_box")
    ss["_offline_keep"] = offline
    ss["use_live_fx"] = use_live_fx
    if "currency" in ss:
        ss["_currency_keep"] = ss["currency"]
    return offline


def context(offline: bool) -> Ctx | None:
    """Market data plus the portfolio the user is working with."""
    ss = st.session_state
    raw = ss.get("custom_universe") or DEFAULT_PORTFOLIO.read_text()
    try:
        pf, md = _market(raw, offline)
    except Exception as e:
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
        cand = np.array([float(amap.get(tk, 0.0)) for tk in md.tickers], dtype=float)
        if cand.sum() > 0 and set(at) == set(md.tickers):
            w = cand / cand.sum()
    total = float(ss.get("active_total_usd", raw_total))
    ccy = ss.get("currency", ss.get("_currency_keep", "USD"))
    use_live = bool(ss.get("use_live_fx", True)) and not offline
    fx = get_fx_rate(ccy, use_live=use_live)
    pos = pf.positions.loc[md.tickers]
    return Ctx(
        pf,
        md,
        raw,
        offline,
        list(md.tickers),
        pos["name"].astype(str).tolist(),
        pos["asset_class"].tolist(),
        pos["sector"].tolist(),
        w,
        max(total, 0.0),
        ccy,
        fx,
        use_live,
    )


def hero(kicker: str, title: str, sub: str) -> None:
    e = html.escape
    st.markdown(f'<div class="top-kicker">{e(kicker)}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="top-sub">{e(sub)}</p>', unsafe_allow_html=True)
    st.markdown("")


def footer() -> None:
    st.divider()
    st.caption(tx("pg_disclaimer"))


def money(usd: float, ccy: str, cents: bool = False, fx_override: float | None = None) -> str:
    rate = fx_override if fx_override is not None else get_fx_rate(ccy, use_live=bool(st.session_state.get("use_live_fx", True)))
    v = usd * rate
    p = CURRENCY_PREFIX.get(ccy, "$")
    sign = "-" if v < 0 else ""
    v = abs(v)
    return f"{sign}{p}{v:,.2f}" if cents or v < 100 else f"{sign}{p}{v:,.0f}"


def pct(x: float, signed: bool = False, digits: int = 1) -> str:
    return f"{x:+.{digits}%}" if signed else f"{x:.{digits}%}"


def bars(title: str, labels: list[str], series: list[tuple[str, list[float], str]], pct_axis: bool = True) -> go.Figure:
    fig = go.Figure()
    for name, vals, color in series:
        fig.add_bar(
            name=name,
            y=labels,
            x=vals,
            orientation="h",
            marker_color=color,
            hovertemplate="%{y}: %{x:.1%}<extra>" + name + "</extra>",
        )
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=15, color=INK)),
        barmode="group",
        bargap=0.25,
        height=max(280, (14 + 12 * len(series)) * len(labels) + 110),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=56, b=20, l=8, r=12),
        font=dict(size=12, color=INK_MUTED),
        xaxis=dict(tickformat=".0%" if pct_axis else None, gridcolor="rgba(0,0,0,0.07)"),
        yaxis=dict(autorange="reversed", automargin=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})
