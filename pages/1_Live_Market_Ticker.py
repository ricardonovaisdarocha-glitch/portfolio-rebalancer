"""Live Market Ticker, Visible Heat Gauges & Google/Robinhood Chart View."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from src.i18n import get_lang, render_sidebar_header, t

st.set_page_config(
    page_title="Market Pulse | Heat Gauges & Charts",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

      html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        color: #1F1F1F;
      }
      h1, h2, h3 {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
        color: #1F1F1F;
      }
      .block-container {
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        max-width: 1240px;
      }

      .tile-box {
        background: #FFFFFF;
        border: 1px solid #DADCE0;
        border-bottom: none;
        border-radius: 14px 14px 0 0;
        padding: 14px 16px 6px 16px;
      }
      .tile-box-active {
        border-color: #1A73E8;
        background: #F8FAFF;
      }
      .tile-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
      }
      .tile-sym {
        font-weight: 700;
        font-size: 1.02rem;
        color: #1F1F1F;
      }
      .tile-price-row {
        display: flex;
        align-items: baseline;
        gap: 8px;
        margin-top: 4px;
      }
      .tile-price {
        font-size: 1.3rem;
        font-weight: 600;
        color: #1F1F1F;
      }
      .pill-up {
        display: inline-flex;
        align-items: center;
        background: #E6F4EA;
        color: #137333;
        font-weight: 600;
        font-size: 0.78rem;
        padding: 2px 8px;
        border-radius: 999px;
      }
      .pill-dn {
        display: inline-flex;
        align-items: center;
        background: #FCE8E6;
        color: #C5221F;
        font-weight: 600;
        font-size: 0.78rem;
        padding: 2px 8px;
        border-radius: 999px;
      }
      .pill-neu {
        display: inline-flex;
        align-items: center;
        background: #FEF7E0;
        color: #9A6700;
        font-weight: 600;
        font-size: 0.78rem;
        padding: 2px 8px;
        border-radius: 999px;
      }
      .tile-note {
        font-size: 0.78rem;
        color: #5F6368;
        margin-top: 4px;
        line-height: 1.35;
        min-height: 2.6em;
      }

      /* Gauge wrapper inside card */
      div[data-testid="stVerticalBlock"] > div:has(> div.gauge-slot) + div {
        background: #FFFFFF;
        border-left: 1px solid #DADCE0;
        border-right: 1px solid #DADCE0;
        padding: 0 8px;
        margin-top: -16px;
        margin-bottom: -16px;
      }

      /* Attached bottom action bar on each card */
      div[data-testid="stVerticalBlock"] > div:has(> div.btn-slot) + div button {
        border-radius: 0 0 14px 14px !important;
        border: 1px solid #DADCE0 !important;
        border-top: 1px solid #F1F3F4 !important;
        background: #F8F9FA !important;
        color: #1A73E8 !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
        padding: 7px 12px !important;
        margin-bottom: 10px !important;
      }
      div[data-testid="stVerticalBlock"] > div:has(> div.btn-slot) + div button:hover {
        background: #E8F0FE !important;
        border-color: #1A73E8 !important;
      }

      .quote-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-start;
        gap: 16px;
        padding-bottom: 12px;
        border-bottom: 1px solid #E8EAED;
        margin-bottom: 12px;
      }
      .quote-big-price {
        font-size: 2.15rem;
        font-weight: 600;
        letter-spacing: -0.03em;
        color: #1F1F1F;
        line-height: 1.1;
      }
      .quote-ccy {
        font-size: 0.9rem;
        font-weight: 500;
        color: #5F6368;
        margin-left: 4px;
      }
      .quote-sub {
        font-size: 0.82rem;
        color: #5F6368;
        margin-top: 6px;
      }
      .fund-label {
        font-size: 0.72rem;
        color: #5F6368;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        font-weight: 500;
      }
      .fund-val {
        font-size: 1.02rem;
        font-weight: 600;
        color: #1F1F1F;
        margin-top: 3px;
      }
      .chk-row {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 12px;
        padding: 10px 0;
        border-bottom: 1px solid #F1F3F4;
      }
      .chk-row:last-child { border-bottom: none; padding-bottom: 2px; }
      .chk-title { font-weight: 600; font-size: 0.88rem; color: #1F1F1F; }
      .chk-desc { font-size: 0.82rem; color: #5F6368; margin-top: 2px; line-height: 1.4; }
      .verdict-box {
        background: #F8F9FA;
        border: 1px solid #E8EAED;
        border-left: 3px solid #1A73E8;
        border-radius: 8px;
        padding: 12px 14px;
        margin-top: 10px;
        font-size: 0.83rem;
        color: #3C4043;
        line-height: 1.45;
      }
      section[data-testid="stSidebar"] { border-right: 1px solid #E8EAED; }
    </style>
    """,
    unsafe_allow_html=True,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PORTFOLIO = ROOT_DIR / "data" / "default_portfolio.json"
EXTRA_WATCHLIST = [
    "VT", "VOO", "QQQ", "URTH", "CSSMI.SW", "EXS1.DE", "EEM", "BND", "GLD",
    "AAPL", "NVDA", "MSFT", "AMZN", "TSLA", "NESN.SW", "NOVN.SW", "ROG.SW",
]

RANGE_DAYS: dict[str, int | None] = {
    "1M": 22,
    "3M": 66,
    "6M": 132,
    "1Y": 252,
    "MAX": None,
}

PULSE_TEXT = {
    "EN": {
        "today": "today",
        "as_of": "Updated",
        "active": "active tickers",
        "open_chart": "Open chart & checklist",
        "load_err": "Unable to fetch market quotes right now. Please try again shortly.",
        "sma50": "50-day avg",
        "sma200": "200-day avg",
        "ref_line": "Start / prev. level",
        "gauge_title": "Heat Gauge · 0 Calm → 100 Hot",
        "for_budget": "for",
        "r_hot": "Heat {score}/100 · Vol {vol:.0%}/yr, RSI {rsi:.0f} — hot or volatile.",
        "r_weak": "Below 50 & 200d avg (RSI {rsi:.0f}, Heat {score}/100) — soft trend.",
        "r_buy": "Above/near 50d avg (Heat {score}/100 · RSI {rsi:.0f}) — steady trend.",
        "r_watch": "Heat {score}/100 (RSI {rsi:.0f}) — neutral / consolidating.",
        "chk_hdr": "Quick Check & Verdict",
        "chk_pass": "PASS",
        "chk_caution": "CAUTION",
        "chk_flag": "WATCH OUT",
        "chk_1_t": "1 · Trend & Moving Averages",
        "chk_2_t": "2 · Valuation & Earnings",
        "chk_3_t": "3 · 52-Week Range Position",
        "chk_4_t": "4 · Volatility & Heat Check",
        "v_known": "What's clear:",
        "v_unknown": "What's missing:",
        "v_next": "Next question:",
    },
    "DE": {
        "today": "heute",
        "as_of": "Stand",
        "active": "Titel aktiv",
        "open_chart": "Chart & Check öffnen",
        "load_err": "Aktuell konnten keine Kursdaten geladen werden. Bitte gleich noch einmal versuchen.",
        "sma50": "50-Tage-Schnitt",
        "sma200": "200-Tage-Schnitt",
        "ref_line": "Start-/Vergleichswert",
        "gauge_title": "Heat Gauge · 0 Ruhig → 100 Heiß",
        "for_budget": "für",
        "r_hot": "Hitze {score}/100 · Vola {vol:.0%}/J, RSI {rsi:.0f} — überhitzt oder schwankend.",
        "r_weak": "Unter 50- & 200-Tage-Linie (RSI {rsi:.0f}, Hitze {score}/100) — schwacher Trend.",
        "r_buy": "Nahe/über 50-Tage-Schnitt (Hitze {score}/100 · RSI {rsi:.0f}) — solider Trend.",
        "r_watch": "Hitze {score}/100 (RSI {rsi:.0f}) — seitwärts / abwartend.",
        "chk_hdr": "Klartext-Check & Fazit",
        "chk_pass": "SOLIDE",
        "chk_caution": "PRÜFEN",
        "chk_flag": "VORSICHT",
        "chk_1_t": "1 · Trend & Gleitende Durchschnitte",
        "chk_2_t": "2 · Bewertung & Gewinn (KGV / EPS)",
        "chk_3_t": "3 · Position in der 52-Wochen-Spanne",
        "chk_4_t": "4 · Schwankung & Hitze-Check",
        "v_known": "Was klar ist:",
        "v_unknown": "Was offen bleibt:",
        "v_next": "Nächste Frage:",
    },
    "FR": {
        "today": "aujourd'hui",
        "as_of": "Mise à jour",
        "active": "titres actifs",
        "open_chart": "Ouvrir graphique & check",
        "load_err": "Impossible de charger les cours pour le moment. Veuillez réessayer.",
        "sma50": "Moyenne 50 j.",
        "sma200": "Moyenne 200 j.",
        "ref_line": "Niveau de référence",
        "gauge_title": "Jauge de Chaleur · 0 Calme → 100 Chaud",
        "for_budget": "pour",
        "r_hot": "Chaleur {score}/100 · Vol {vol:.0%}/an, RSI {rsi:.0f} — chaud ou volatil.",
        "r_weak": "Sous MM50 & MM200 (RSI {rsi:.0f}, Chaleur {score}/100) — tendance faible.",
        "r_buy": "Près/au-dessus de la MM50 (Chaleur {score}/100 · RSI {rsi:.0f}) — tendance saine.",
        "r_watch": "Chaleur {score}/100 (RSI {rsi:.0f}) — consolidation en cours.",
        "chk_hdr": "Check-list & Verdict Clair",
        "chk_pass": "OK",
        "chk_caution": "NUANCÉ",
        "chk_flag": "VIGILANCE",
        "chk_1_t": "1 · Tendance & Moyennes Mobiles",
        "chk_2_t": "2 · Valorisation & Bénéfices (P/E)",
        "chk_3_t": "3 · Position sur 52 Semaines",
        "chk_4_t": "4 · Volatilité & Chaleur",
        "v_known": "Ce qui est clair :",
        "v_unknown": "Ce qui manque :",
        "v_next": "Prochaine question :",
    },
    "PT": {
        "today": "hoje",
        "as_of": "Atualizado",
        "active": "ativos monitorados",
        "open_chart": "Abrir gráfico & checklist",
        "load_err": "Não foi possível carregar as cotações agora. Tente novamente em instantes.",
        "sma50": "Média 50 dias",
        "sma200": "Média 200 dias",
        "ref_line": "Nível de referência",
        "gauge_title": "Medidor de Calor · 0 Calmo → 100 Quente",
        "for_budget": "para",
        "r_hot": "Calor {score}/100 · Vol {vol:.0%}/ano, RSI {rsi:.0f} — quente ou instável.",
        "r_weak": "Abaixo das médias 50d e 200d (RSI {rsi:.0f}, Calor {score}/100) — tendência fraca.",
        "r_buy": "Perto/acima da média 50d (Calor {score}/100 · RSI {rsi:.0f}) — tendência firme.",
        "r_watch": "Calor {score}/100 (RSI {rsi:.0f}) — em consolidação.",
        "chk_hdr": "Checklist & Veredito Direto",
        "chk_pass": "OK",
        "chk_caution": "ATENÇÃO",
        "chk_flag": "CUIDADO",
        "chk_1_t": "1 · Tendência & Médias Móveis",
        "chk_2_t": "2 · Valuation & Lucro (P/L)",
        "chk_3_t": "3 · Posição na Faixa de 52 Semanas",
        "chk_4_t": "4 · Volatilidade & Calor",
        "v_known": "O que está claro:",
        "v_unknown": "O que falta:",
        "v_next": "Próxima pergunta:",
    },
}


def _pt(key: str) -> str:
    lang = get_lang()
    return PULSE_TEXT.get(lang, PULSE_TEXT["EN"]).get(key, PULSE_TEXT["EN"][key])


def _default_universe_tickers() -> list[str]:
    """Combines all tickers from the active portfolio JSON with the extended watchlist."""
    from_pf: list[str] = []
    try:
        raw = st.session_state.get("custom_universe") or DEFAULT_PORTFOLIO.read_text()
        data = json.loads(raw)
        from_pf = [str(p["ticker"]).upper().strip() for p in data.get("positions", []) if p.get("ticker")]
    except Exception:
        pass
    active = [str(t_sym).upper().strip() for t_sym in st.session_state.get("active_tickers", [])]
    return list(dict.fromkeys(active + from_pf + EXTRA_WATCHLIST))


def _ccy_for(sym: str) -> tuple[str, str]:
    if sym.endswith(".SW"):
        return "CHF ", "CHF"
    if sym.endswith(".DE"):
        return "€", "EUR"
    return "$", "USD"


def _fmt_compact(val: float | None, prefix: str = "") -> str:
    if val is None or not np.isfinite(val) or val == 0:
        return "—"
    abs_v = abs(val)
    if abs_v >= 1e12:
        return f"{prefix}{val / 1e12:.2f}T"
    if abs_v >= 1e9:
        return f"{prefix}{val / 1e9:.2f}B"
    if abs_v >= 1e6:
        return f"{prefix}{val / 1e6:.2f}M"
    return f"{prefix}{val:,.2f}"


@st.cache_data(ttl=55, show_spinner=False)
def fetch_ticker_data(tickers: list[str]) -> dict[str, pd.DataFrame]:
    if not tickers:
        return {}
    raw = yf.download(tickers, period="2y", interval="1d", group_by="ticker", auto_adjust=True, progress=False)
    out: dict[str, pd.DataFrame] = {}
    for t_sym in tickers:
        try:
            df = raw[t_sym] if len(tickers) > 1 else raw
            df = df.dropna(subset=["Close"])
            if len(df) >= 20:
                out[t_sym] = df
        except Exception:
            continue
    return out


@st.cache_data(ttl=300, show_spinner=False)
def fetch_fundamentals(ticker: str) -> dict:
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        info = {}
    div_yield = info.get("dividendYield")
    if div_yield is not None and div_yield > 1.0:
        div_yield = div_yield / 100.0
    return {
        "quote_type": str(info.get("quoteType") or "").upper(),
        "market_cap": info.get("marketCap"),
        "pe_ratio": info.get("trailingPE"),
        "eps": info.get("trailingEps"),
        "div_yield": div_yield,
        "high_52w": info.get("fiftyTwoWeekHigh"),
        "low_52w": info.get("fiftyTwoWeekLow"),
    }


def compute_signal(df: pd.DataFrame) -> dict:
    close = df["Close"].squeeze()
    price = float(close.iloc[-1])
    prev = float(close.iloc[-2]) if len(close) > 1 else price
    day_chg = (price - prev) / prev if prev else 0.0

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = float((100 - (100 / (1 + rs))).iloc[-1]) if not rs.isna().all() else 50.0

    sma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else float(close.mean())
    sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else sma50
    vol_30d = float(close.pct_change().tail(30).std() * np.sqrt(252))

    heat_score = int(np.clip(round(0.55 * rsi + 0.45 * min(vol_30d * 130, 100)), 0, 100))

    if vol_30d > 0.48 or heat_score >= 72:
        signal, badge_cls = "TRIM / HOT", "pill-dn"
        reason = _pt("r_hot").format(score=heat_score, vol=vol_30d, rsi=rsi)
    elif price < sma50 and price < sma200 and rsi < 42:
        signal, badge_cls = "TRIM / WEAK", "pill-dn"
        reason = _pt("r_weak").format(score=heat_score, rsi=rsi)
    elif price >= sma50 * 0.985 and 32 <= rsi <= 68 and heat_score <= 58:
        signal, badge_cls = "BUY", "pill-up"
        reason = _pt("r_buy").format(score=heat_score, rsi=rsi)
    else:
        signal, badge_cls = "WATCH", "pill-neu"
        reason = _pt("r_watch").format(score=heat_score, rsi=rsi)

    return {
        "price": price,
        "prev": prev,
        "day_chg": day_chg,
        "rsi": rsi,
        "sma50": sma50,
        "sma200": sma200,
        "vol_30d": vol_30d,
        "heat_score": heat_score,
        "signal": signal,
        "badge_cls": badge_cls,
        "reason": reason,
        "series": close,
    }


def build_checklist(ticker: str, info: dict, fund: dict, curr: str) -> tuple[list[tuple[str, str, str, str]], dict[str, str]]:
    price = info["price"]
    sma50 = info["sma50"]
    sma200 = info["sma200"]
    vol = info["vol_30d"]
    heat = info["heat_score"]
    pe = fund.get("pe_ratio")
    eps = fund.get("eps")
    hi = fund.get("high_52w")
    lo = fund.get("low_52w")
    is_etf = fund.get("quote_type") == "ETF" or (pe is None and eps is None)

    if price >= sma50 and price >= sma200:
        r1 = (_pt("chk_1_t"), _pt("chk_pass"), "pill-up", f"Above 50d ({curr}{sma50:,.2f}) and 200d ({curr}{sma200:,.2f}) averages.")
    elif price < sma50 and price < sma200:
        r1 = (_pt("chk_1_t"), _pt("chk_flag"), "pill-dn", f"Below 50d ({curr}{sma50:,.2f}) and 200d ({curr}{sma200:,.2f}) averages.")
    else:
        r1 = (_pt("chk_1_t"), _pt("chk_caution"), "pill-neu", f"Mixed between 50d ({curr}{sma50:,.2f}) and 200d ({curr}{sma200:,.2f}) averages.")

    if is_etf:
        r2 = (_pt("chk_2_t"), _pt("chk_pass"), "pill-up", "Diversified ETF / index fund — single-company P/E does not apply.")
    elif pe is not None and np.isfinite(pe):
        if pe <= 28 and (eps is None or eps > 0):
            r2 = (_pt("chk_2_t"), _pt("chk_pass"), "pill-up", f"P/E {pe:.1f}x with positive earnings (EPS {curr}{eps:,.2f}).")
        elif pe <= 45:
            r2 = (_pt("chk_2_t"), _pt("chk_caution"), "pill-neu", f"P/E {pe:.1f}x trailing earnings — growth expectations priced in.")
        else:
            r2 = (_pt("chk_2_t"), _pt("chk_flag"), "pill-dn", f"High multiple ({pe:.1f}x P/E) — sensitive to any growth slowdown.")
    else:
        r2 = (_pt("chk_2_t"), _pt("chk_caution"), "pill-neu", "P/E unavailable.")

    if hi and lo and hi > lo:
        pos_pct = np.clip((price - lo) / (hi - lo), 0.0, 1.0)
        dd_pct = (price - hi) / hi
        if pos_pct >= 0.90:
            r3 = (_pt("chk_3_t"), _pt("chk_caution"), "pill-neu", f"Near 52W high ({pos_pct:.0%} of range; {dd_pct:+.1%} vs {curr}{hi:,.2f}).")
        elif pos_pct <= 0.25:
            r3 = (_pt("chk_3_t"), _pt("chk_caution"), "pill-neu", f"Lower quartile of 52W range ({dd_pct:+.1%} from {curr}{hi:,.2f} high).")
        else:
            r3 = (_pt("chk_3_t"), _pt("chk_pass"), "pill-up", f"Healthy 52W zone ({pos_pct:.0%}; {dd_pct:+.1%} vs {curr}{hi:,.2f} high).")
    else:
        r3 = (_pt("chk_3_t"), _pt("chk_caution"), "pill-neu", "52W range unavailable.")

    if heat >= 72 or vol > 0.48:
        r4 = (_pt("chk_4_t"), _pt("chk_flag"), "pill-dn", f"Heat {heat}/100 and {vol:.0%}/yr volatility — size carefully.")
    elif heat >= 58 or vol > 0.30:
        r4 = (_pt("chk_4_t"), _pt("chk_caution"), "pill-neu", f"Moderate heat ({heat}/100) and {vol:.0%}/yr swing.")
    else:
        r4 = (_pt("chk_4_t"), _pt("chk_pass"), "pill-up", f"Calm profile (Heat {heat}/100 · {vol:.0%}/yr volatility).")

    verdict = {
        "known": f"{ticker} is at {curr}{price:,.2f} ({info['day_chg']:+.2%}), {vol:.0%}/yr vol, Heat {heat}/100.",
        "unknown": "Upcoming catalysts, earnings revisions, and macro/sector shifts (see Market News).",
        "next": f"Does {ticker}'s weight in your portfolio fit a {vol:.0%}/yr typical swing?",
    }
    return [r1, r2, r3, r4], verdict


def mini_heat_gauge(score: int) -> go.Figure:
    """Compact semicircular Heat Gauge rendered directly inside every watchlist card."""
    bar_color = "#137333" if score < 35 else ("#E37400" if score < 70 else "#D93025")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "/100", "font": {"size": 15, "color": "#1F1F1F", "family": "Inter, sans-serif"}},
            gauge={
                "axis": {"range": [0, 100], "tickvals": [0, 50, 100], "tickfont": {"size": 9, "color": "#5F6368"}},
                "bar": {"color": bar_color, "thickness": 0.30},
                "bgcolor": "#FFFFFF",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 35], "color": "#E6F4EA"},
                    {"range": [35, 70], "color": "#FEF7E0"},
                    {"range": [70, 100], "color": "#FCE8E6"},
                ],
            },
        )
    )
    fig.update_layout(
        height=105,
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=8, b=2, l=16, r=16),
        font=dict(family="Inter, sans-serif"),
    )
    return fig


def sentiment_gauge(score: int) -> go.Figure:
    bar_color = "#137333" if score < 35 else ("#E37400" if score < 70 else "#D93025")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 22, "color": "#1F1F1F", "family": "Inter, sans-serif"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#9AA0A6", "tickfont": {"size": 10}},
                "bar": {"color": bar_color, "thickness": 0.25},
                "bgcolor": "#FFFFFF",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 35], "color": "#E6F4EA"},
                    {"range": [35, 70], "color": "#FEF7E0"},
                    {"range": [70, 100], "color": "#FCE8E6"},
                ],
            },
        )
    )
    fig.update_layout(
        title=dict(
            text=_pt("gauge_title"),
            x=0.5,
            xanchor="center",
            font=dict(size=12, color="#5F6368", family="Inter, sans-serif"),
        ),
        height=210,
        paper_bgcolor="#FFFFFF",
        margin=dict(t=38, b=6, l=22, r=22),
        font=dict(family="Inter, sans-serif"),
    )
    return fig


def google_style_chart(ticker: str, info: dict, horizon: str) -> go.Figure:
    """Google Finance / Robinhood style line chart with tight y-axis and valid tonexty fill."""
    days = RANGE_DAYS.get(horizon, 66)
    s = info["series"].tail(days) if days is not None else info["series"]
    start_val = float(s.iloc[0])
    end_val = float(s.iloc[-1])
    is_pos = end_val >= start_val

    line_color = "#137333" if is_pos else "#D93025"
    fill_color = "rgba(19, 115, 51, 0.10)" if is_pos else "rgba(217, 48, 37, 0.10)"

    lo_min = float(min(s.min(), start_val))
    hi_max = float(max(s.max(), start_val))
    pad = max((hi_max - lo_min) * 0.08, 1e-4)
    floor_y = lo_min - pad

    fig = go.Figure()
    # Invisible baseline trace so fill="tonexty" shades cleanly down to the bottom of the y-window
    fig.add_trace(
        go.Scatter(
            x=s.index,
            y=[floor_y] * len(s),
            mode="lines",
            line=dict(width=0, color="rgba(0,0,0,0)"),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=s.index,
            y=s.values,
            mode="lines",
            name=ticker,
            line=dict(color=line_color, width=2.2),
            fill="tonexty",
            fillcolor=fill_color,
            hovertemplate="%{x|%b %d, %Y}<br><b>%{y:,.2f}</b><extra>" + ticker + "</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[s.index[0], s.index[-1]],
            y=[start_val, start_val],
            mode="lines",
            name=_pt("ref_line"),
            line=dict(color="#9AA0A6", width=1.2, dash="dot"),
            hovertemplate=_pt("ref_line") + ": %{y:,.2f}<extra></extra>",
        )
    )
    if len(s) >= 50:
        fig.add_trace(
            go.Scatter(
                x=s.index,
                y=s.rolling(50).mean(),
                mode="lines",
                name=_pt("sma50"),
                line=dict(color="#1A73E8", width=1.3, dash="dash"),
                hovertemplate=_pt("sma50") + ": %{y:,.2f}<extra></extra>",
            )
        )

    fig.update_layout(
        height=310,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(t=12, b=28, l=8, r=12),
        hovermode="x unified",
        font=dict(family="Inter, sans-serif", size=12, color="#5F6368"),
        xaxis=dict(
            showgrid=False,
            linecolor="#DADCE0",
            tickfont=dict(size=11, color="#5F6368"),
        ),
        yaxis=dict(
            side="right",
            range=[floor_y, hi_max + pad],
            gridcolor="#F1F3F4",
            zeroline=False,
            tickfont=dict(size=11, color="#5F6368"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            font=dict(size=11),
        ),
    )
    return fig


def render_inspector_body(pick: str, info: dict, key_prefix: str) -> None:
    curr, ccy_code = _ccy_for(pick)
    horizon = st.session_state.get(f"{key_prefix}_range", "3M")
    days = RANGE_DAYS.get(horizon, 66)
    s = info["series"].tail(days) if days is not None else info["series"]
    period_pct = (float(s.iloc[-1]) / float(s.iloc[0]) - 1.0) if len(s) > 1 and float(s.iloc[0]) > 0 else info["day_chg"]
    pill_cls = "pill-up" if period_pct >= 0 else "pill-dn"
    arrow = "↑" if period_pct >= 0 else "↓"

    st.markdown(
        f"""
        <div class="quote-header">
          <div>
            <div class="quote-big-price">{curr}{info['price']:,.2f}<span class="quote-ccy">{ccy_code}</span></div>
            <div class="quote-sub">{pick} · {info['reason']}</div>
          </div>
          <div>
            <span class="{pill_cls}">{arrow} {abs(period_pct):.2%} ({horizon})</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    r_cols = st.columns(len(RANGE_DAYS), gap="small")
    for col, r_lbl in zip(r_cols, RANGE_DAYS.keys()):
        is_sel = horizon == r_lbl
        if col.button(r_lbl, key=f"{key_prefix}_btn_{r_lbl}", type="primary" if is_sel else "secondary", width="stretch"):
            st.session_state[f"{key_prefix}_range"] = r_lbl
            st.rerun()

    with st.container(border=True):
        st.plotly_chart(google_style_chart(pick, info, horizon), width="stretch", config={"displayModeBar": False})

    sample_budget = st.number_input(
        t("test_budget"),
        min_value=10.0,
        max_value=250_000.0,
        value=100.0,
        step=10.0,
        key=f"{key_prefix}_budget",
    )
    approx_shares = sample_budget / info["price"] if info["price"] > 0 else 0.0
    fund = fetch_fundamentals(pick)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(t("signal_lbl"), info["signal"])
    m2.metric(t("approx_shares"), f"{approx_shares:.2f}", f"{_pt('for_budget')} {curr}{sample_budget:,.0f}", delta_color="off")
    m3.metric(_pt("sma50"), f"{curr}{info['sma50']:,.2f}")
    m4.metric(t("vol_30d"), f"{info['vol_30d']:.1%}", f"RSI {info['rsi']:.0f}", delta_color="off")

    st.markdown("")
    with st.container(border=True):
        st.markdown(f"**{t('fund_hdr')}**")
        fc1, fc2, fc3, fc4, fc5, fc6 = st.columns(6)
        fc1.markdown(f'<div class="fund-label">Market Cap</div><div class="fund-val">{_fmt_compact(fund["market_cap"], curr)}</div>', unsafe_allow_html=True)
        fc2.markdown(f'<div class="fund-label">P/E</div><div class="fund-val">{_fmt_compact(fund["pe_ratio"])}</div>', unsafe_allow_html=True)
        fc3.markdown(f'<div class="fund-label">EPS</div><div class="fund-val">{_fmt_compact(fund["eps"], curr)}</div>', unsafe_allow_html=True)
        fc4.markdown(f'<div class="fund-label">Div. Yield</div><div class="fund-val">{f"{fund['div_yield']:.2%}" if fund["div_yield"] else "—"}</div>', unsafe_allow_html=True)
        fc5.markdown(f'<div class="fund-label">52W High</div><div class="fund-val">{f"{curr}{fund['high_52w']:,.2f}" if fund["high_52w"] else "—"}</div>', unsafe_allow_html=True)
        fc6.markdown(f'<div class="fund-label">52W Low</div><div class="fund-val">{f"{curr}{fund['low_52w']:,.2f}" if fund["low_52w"] else "—"}</div>', unsafe_allow_html=True)

    st.markdown("")
    chk_rows, verdict = build_checklist(pick, info, fund, curr)
    with st.container(border=True):
        st.markdown(f"**{_pt('chk_hdr')} — {pick}**")
        rows_html = "".join(
            f'<div class="chk-row"><div><div class="chk-title">{r_t}</div><div class="chk-desc">{r_d}</div></div>'
            f'<span class="{r_css}">{r_b}</span></div>'
            for r_t, r_b, r_css, r_d in chk_rows
        )
        st.markdown(rows_html, unsafe_allow_html=True)
        st.markdown(
            f'<div class="verdict-box">'
            f'<strong>{_pt("v_known")}</strong> {verdict["known"]}<br>'
            f'<strong>{_pt("v_unknown")}</strong> {verdict["unknown"]}<br>'
            f'<strong>{_pt("v_next")}</strong> {verdict["next"]}'
            f'</div>',
            unsafe_allow_html=True,
        )


@st.dialog("Chart & Asset View", width="large")
def open_asset_modal(pick: str, info: dict) -> None:
    st.caption(f"{pick} · Heat {info['heat_score']}/100 · {info['signal']}")
    render_inspector_body(pick, info, key_prefix=f"modal_{pick}")


def main() -> None:
    with st.sidebar:
        render_sidebar_header(ROOT_DIR)
        if st.button(t("reset_watch"), width="stretch"):
            st.session_state["watchlist"] = _default_universe_tickers()
            st.rerun()

    st.title(t("nav_pulse"))
    st.caption(t("pulse_sub"))

    if "watchlist" not in st.session_state:
        st.session_state["watchlist"] = _default_universe_tickers()

    all_sig_label = t("all_signals")
    c1, c2, c3 = st.columns([2.2, 1.2, 1.0])
    with c1:
        new_ticker = (
            st.text_input(
                t("add_ticker_ph"),
                placeholder=t("add_ticker_ph"),
                label_visibility="collapsed",
            )
            .strip()
            .upper()
        )
        if new_ticker and new_ticker not in st.session_state["watchlist"]:
            st.session_state["watchlist"].insert(0, new_ticker)
    with c2:
        signal_filter = st.selectbox(
            "Filter",
            [all_sig_label, "BUY", "WATCH", "TRIM / HOT", "TRIM / WEAK"],
            label_visibility="collapsed",
        )
    with c3:
        auto_refresh = st.toggle(t("auto_refresh"), value=True)

    tickers = st.session_state["watchlist"]
    data = fetch_ticker_data(tickers)
    if not data:
        st.warning(_pt("load_err"))
        return

    results = {sym: compute_signal(df) for sym, df in data.items()}
    if st.session_state.get("pulse_pick") not in results:
        st.session_state["pulse_pick"] = next(iter(results))

    modal_sym = st.session_state.pop("_open_modal_ticker", None)
    if modal_sym and modal_sym in results:
        open_asset_modal(modal_sym, results[modal_sym])

    run_interval = 60 if auto_refresh else None

    @st.fragment(run_every=run_interval)
    def render_live_board() -> None:
        live_data = fetch_ticker_data(st.session_state["watchlist"])
        live_results = {sym: compute_signal(df) for sym, df in live_data.items()} if live_data else results
        st.caption(f"{_pt('as_of')}: **{datetime.now().strftime('%H:%M:%S')}** · {len(live_results)} {_pt('active')}")

        shown = [
            (sym, info)
            for sym, info in live_results.items()
            if signal_filter == all_sig_label or info["signal"] == signal_filter
        ]
        active_sym = st.session_state.get("pulse_pick")
        cols = st.columns(3, gap="medium")
        for idx, (sym, info) in enumerate(shown):
            curr, _ = _ccy_for(sym)
            chg_cls = "pill-up" if info["day_chg"] >= 0 else "pill-dn"
            arrow = "▲" if info["day_chg"] >= 0 else "▼"
            active_cls = " tile-box-active" if sym == active_sym else ""
            with cols[idx % 3]:
                st.markdown(
                    f"""
                    <div class="tile-box{active_cls}">
                      <div class="tile-head">
                        <span class="tile-sym">{sym}</span>
                        <span class="{info['badge_cls']}">{info['signal']}</span>
                      </div>
                      <div class="tile-price-row">
                        <span class="tile-price">{curr}{info['price']:,.2f}</span>
                        <span class="{chg_cls}">{arrow} {info['day_chg']:+.2%}</span>
                      </div>
                      <div class="tile-note">{info['reason']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown('<div class="gauge-slot"></div>', unsafe_allow_html=True)
                st.plotly_chart(
                    mini_heat_gauge(info["heat_score"]),
                    width="stretch",
                    config={"displayModeBar": False},
                    key=f"mini_gauge_{sym}",
                )
                st.markdown('<div class="btn-slot"></div>', unsafe_allow_html=True)
                if st.button(f"📈 {sym} · {_pt('open_chart')}", key=f"tile_{sym}", width="stretch"):
                    st.session_state["pulse_pick"] = sym
                    st.session_state["_open_modal_ticker"] = sym
                    st.rerun()

    render_live_board()

    st.divider()
    st.subheader(t("detail_hdr"))
    pick = st.selectbox(t("pick_asset"), list(results.keys()), key="pulse_pick")
    info = results[pick]

    g_col, d_col = st.columns([1.0, 2.2], gap="large")
    with g_col:
        with st.container(border=True):
            st.plotly_chart(sentiment_gauge(info["heat_score"]), width="stretch", config={"displayModeBar": False})
    with d_col:
        render_inspector_body(pick, info, key_prefix="main_inspector")

    st.caption(f"**Note:** {t('disclaimer_short')}")


if __name__ == "__main__":
    main()
