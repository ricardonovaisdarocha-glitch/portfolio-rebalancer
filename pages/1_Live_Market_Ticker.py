"""Live Market Ticker, Heat Gauge, Fundamentals & Slide-Over Chart Drawer."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from src.i18n import get_lang, render_sidebar_header, t

st.set_page_config(
    page_title="Market Pulse | Heat Gauge & Fundamentals",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500&family=Inter:wght@400;500;600&display=swap');
      html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
      h1, h2, h3 { font-family: 'Newsreader', Georgia, serif !important; font-weight: 500 !important; color: #111111; }
      .block-container { padding-top: 3rem; padding-bottom: 3rem; max-width: 1200px; }

      .ticker-card {
        background: #FFFFFF;
        border: 1px solid #E5E2DC;
        border-radius: 14px;
        padding: 16px 18px;
        margin-bottom: 6px;
        box-shadow: 0 2px 6px rgba(17, 17, 17, 0.03);
        transition: border-color 0.15s ease;
      }
      .ticker-card-active {
        border: 1.5px solid #1B4332;
        background: #FAFBF9;
      }
      .ticker-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; }
      .ticker-sym { font-weight: 600; font-size: 1.05rem; color: #111111; }
      .ticker-price { font-size: 1.35rem; font-weight: 600; color: #111111; margin: 2px 0; }
      .chg-up { color: #1B4332; font-weight: 600; font-size: 0.85rem; }
      .chg-dn { color: #9B2226; font-weight: 600; font-size: 0.85rem; }
      .reason-txt { font-size: 0.8rem; color: #5C5852; margin-top: 8px; line-height: 1.35; min-height: 2.7em; }

      .badge {
        padding: 4px 10px; border-radius: 999px; font-size: 0.72rem;
        font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase; white-space: nowrap;
      }
      .badge-buy { background: #E6F4EA; color: #1B4332; border: 1px solid #B7E4C7; }
      .badge-sell { background: #FCE8E6; color: #9B2226; border: 1px solid #F5C2C7; }
      .badge-hold { background: #FEF7E0; color: #8C6D1F; border: 1px solid #F6E09D; }

      .fund-label { font-size: 0.74rem; color: #6E6A63; text-transform: uppercase; letter-spacing: 0.04em; }
      .fund-val { font-size: 1.05rem; font-weight: 600; color: #111111; margin-top: 3px; }

      .chk-row {
        display: flex; justify-content: space-between; align-items: flex-start; gap: 12px;
        padding: 10px 0; border-bottom: 1px solid #F0EDE6;
      }
      .chk-row:last-child { border-bottom: none; padding-bottom: 2px; }
      .chk-title { font-weight: 600; font-size: 0.9rem; color: #111111; }
      .chk-desc { font-size: 0.83rem; color: #4A4741; margin-top: 2px; line-height: 1.4; }
      .verdict-box {
        background: #FAF9F6; border: 1px solid #E5E2DC; border-left: 3px solid #1B4332;
        border-radius: 10px; padding: 12px 14px; margin-top: 10px; font-size: 0.84rem; line-height: 1.45;
      }
      section[data-testid="stSidebar"] { border-right: 1px solid #E5E2DC; }
    </style>
    """,
    unsafe_allow_html=True,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WATCHLIST = [
    "VT", "VOO", "QQQ", "CSSMI.SW", "EXS1.DE",
    "AAPL", "NVDA", "MSFT", "NESN.SW", "GLD",
]

RANGE_DAYS = {
    "1M": 22,
    "3M": 66,
    "6M": 132,
    "1Y": 252,
}

PULSE_TEXT = {
    "EN": {
        "today": "today",
        "as_of": "Updated",
        "active": "active tickers",
        "open_chart": "Open chart & details",
        "load_err": "Unable to fetch market quotes right now. Please try again shortly.",
        "sma50": "50-Day Avg",
        "sma200": "200-Day Avg",
        "chart_suffix": "Price & 50-Day Trend",
        "gauge_title": "Heat Gauge · 0 Green (Calm) → 100 Red (Hot)",
        "for_budget": "for",
        "r_hot": "High heat ({score}/100 · Vol {vol:.0%}/yr, RSI {rsi:.0f}) — overheated or choppy.",
        "r_weak": "Below 50 & 200-day trend (RSI {rsi:.0f}, Heat {score}/100) — weak momentum.",
        "r_buy": "Healthy trend near/above 50-day avg (Heat {score}/100 · RSI {rsi:.0f}).",
        "r_watch": "Heat {score}/100 (RSI {rsi:.0f}) — awaiting a clearer uptrend.",
        "chk_hdr": "Plain-Language Check & Verdict",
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
        "open_chart": "Chart & Details öffnen",
        "load_err": "Aktuell konnten keine Kursdaten geladen werden. Bitte gleich noch einmal versuchen.",
        "sma50": "50-Tage-Schnitt",
        "sma200": "200-Tage-Schnitt",
        "chart_suffix": "Verlauf & 50-Tage-Trend",
        "gauge_title": "Heat Gauge · 0 Grün (Ruhig) → 100 Rot (Heiß)",
        "for_budget": "für",
        "r_hot": "Hohe Hitze ({score}/100 · Vola {vol:.0%}/J, RSI {rsi:.0f}) — überhitzt oder schwankend.",
        "r_weak": "Unter 50- & 200-Tage-Linie (RSI {rsi:.0f}, Hitze {score}/100) — schwacher Trend.",
        "r_buy": "Solider Trend nahe/über 50-Tage-Schnitt (Hitze {score}/100 · RSI {rsi:.0f}).",
        "r_watch": "Hitze {score}/100 (RSI {rsi:.0f}) — noch kein klarer Aufwärtstrend.",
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
        "open_chart": "Ouvrir graphique & détails",
        "load_err": "Impossible de charger les cours pour le moment. Veuillez réessayer.",
        "sma50": "Moyenne 50 j.",
        "sma200": "Moyenne 200 j.",
        "chart_suffix": "Cours & Tendance 50 j.",
        "gauge_title": "Jauge de Chaleur · 0 Vert (Calme) → 100 Rouge (Chaud)",
        "for_budget": "pour",
        "r_hot": "Forte chaleur ({score}/100 · Vol {vol:.0%}/an, RSI {rsi:.0f}) — surchauffé ou volatil.",
        "r_weak": "Sous les moyennes 50 et 200 j. (RSI {rsi:.0f}, Chaleur {score}/100) — dynamique faible.",
        "r_buy": "Tendance saine proche/au-dessus de la MM50 (Chaleur {score}/100 · RSI {rsi:.0f}).",
        "r_watch": "Chaleur {score}/100 (RSI {rsi:.0f}) — en attente d'une tendance plus nette.",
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
        "open_chart": "Abrir gráfico & detalhes",
        "load_err": "Não foi possível carregar as cotações agora. Tente novamente em instantes.",
        "sma50": "Média 50 dias",
        "sma200": "Média 200 dias",
        "chart_suffix": "Histórico & Tendência 50d",
        "gauge_title": "Medidor de Calor · 0 Verde (Calmo) → 100 Vermelho (Quente)",
        "for_budget": "para",
        "r_hot": "Calor elevado ({score}/100 · Vol {vol:.0%}/ano, RSI {rsi:.0f}) — superaquecido ou instável.",
        "r_weak": "Abaixo das médias de 50 e 200 dias (RSI {rsi:.0f}, Calor {score}/100) — tendência fraca.",
        "r_buy": "Tendência sólida perto/acima da média de 50d (Calor {score}/100 · RSI {rsi:.0f}).",
        "r_watch": "Calor {score}/100 (RSI {rsi:.0f}) — aguardando tendência mais clara.",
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
    raw = yf.download(tickers, period="1y", interval="1d", group_by="ticker", auto_adjust=True, progress=False)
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
        signal, css = "TRIM / HOT", "badge-sell"
        reason = _pt("r_hot").format(score=heat_score, vol=vol_30d, rsi=rsi)
    elif price < sma50 and price < sma200 and rsi < 42:
        signal, css = "TRIM / WEAK", "badge-sell"
        reason = _pt("r_weak").format(score=heat_score, rsi=rsi)
    elif price >= sma50 * 0.985 and 32 <= rsi <= 68 and heat_score <= 58:
        signal, css = "BUY", "badge-buy"
        reason = _pt("r_buy").format(score=heat_score, rsi=rsi)
    else:
        signal, css = "WATCH", "badge-hold"
        reason = _pt("r_watch").format(score=heat_score, rsi=rsi)

    return {
        "price": price,
        "day_chg": day_chg,
        "rsi": rsi,
        "sma50": sma50,
        "sma200": sma200,
        "vol_30d": vol_30d,
        "heat_score": heat_score,
        "signal": signal,
        "css": css,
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
        r1 = (_pt("chk_1_t"), _pt("chk_pass"), "badge-buy", f"Trading above both 50-day ({curr}{sma50:,.2f}) and 200-day ({curr}{sma200:,.2f}) averages.")
    elif price < sma50 and price < sma200:
        r1 = (_pt("chk_1_t"), _pt("chk_flag"), "badge-sell", f"Below both 50-day ({curr}{sma50:,.2f}) and 200-day ({curr}{sma200:,.2f}) averages — downtrend.")
    else:
        r1 = (_pt("chk_1_t"), _pt("chk_caution"), "badge-hold", f"Mixed trend between 50-day ({curr}{sma50:,.2f}) and 200-day ({curr}{sma200:,.2f}) averages.")

    if is_etf:
        r2 = (_pt("chk_2_t"), _pt("chk_pass"), "badge-buy", "Diversified fund / ETF — single-company P/E multiples do not apply.")
    elif pe is not None and np.isfinite(pe):
        if pe <= 28 and (eps is None or eps > 0):
            r2 = (_pt("chk_2_t"), _pt("chk_pass"), "badge-buy", f"Trailing P/E {pe:.1f}x with positive earnings (EPS {curr}{eps:,.2f}).")
        elif pe <= 45:
            r2 = (_pt("chk_2_t"), _pt("chk_caution"), "badge-hold", f"Growth multiple at {pe:.1f}x trailing earnings — priced for continued expansion.")
        else:
            r2 = (_pt("chk_2_t"), _pt("chk_flag"), "badge-sell", f"Rich valuation at {pe:.1f}x earnings — high sensitivity to growth slowdowns.")
    else:
        r2 = (_pt("chk_2_t"), _pt("chk_caution"), "badge-hold", "Trailing P/E unavailable (unprofitable or missing data).")

    if hi and lo and hi > lo:
        pos_pct = np.clip((price - lo) / (hi - lo), 0.0, 1.0)
        dd_pct = (price - hi) / hi
        if pos_pct >= 0.90:
            r3 = (_pt("chk_3_t"), _pt("chk_caution"), "badge-hold", f"Near 52-week high ({pos_pct:.0%} of range; {dd_pct:+.1%} from {curr}{hi:,.2f}) — limited pullback buffer.")
        elif pos_pct <= 0.25:
            r3 = (_pt("chk_3_t"), _pt("chk_caution"), "badge-hold", f"In bottom quartile of 52-week range ({dd_pct:+.1%} off high) — check whether thesis is intact.")
        else:
            r3 = (_pt("chk_3_t"), _pt("chk_pass"), "badge-buy", f"Mid-to-upper 52-week range ({pos_pct:.0%}; {dd_pct:+.1%} from {curr}{hi:,.2f} high).")
    else:
        r3 = (_pt("chk_3_t"), _pt("chk_caution"), "badge-hold", "52-week range unavailable.")

    if heat >= 72 or vol > 0.48:
        r4 = (_pt("chk_4_t"), _pt("chk_flag"), "badge-sell", f"Heat {heat}/100 and {vol:.0%}/yr volatility — size positions conservatively.")
    elif heat >= 58 or vol > 0.30:
        r4 = (_pt("chk_4_t"), _pt("chk_caution"), "badge-hold", f"Moderate heat ({heat}/100) and {vol:.0%}/yr annualized swing.")
    else:
        r4 = (_pt("chk_4_t"), _pt("chk_pass"), "badge-buy", f"Calm profile (Heat {heat}/100 · {vol:.0%}/yr annualized volatility).")

    verdict = {
        "known": f"{ticker} trades at {curr}{price:,.2f} ({info['day_chg']:+.2%}) with {vol:.0%}/yr realized volatility and Heat {heat}/100.",
        "unknown": "Forward earnings revisions, balance-sheet debt, and upcoming catalysts (check Market News).",
        "next": f"Does {ticker}'s position size in your Portfolio match a {vol:.0%}/yr typical swing?",
    }
    return [r1, r2, r3, r4], verdict


def sentiment_gauge(score: int) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 26, "color": "#111111"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#6E6A63"},
                "bar": {"color": "#111111", "thickness": 0.24},
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": "#E5E2DC",
                "steps": [
                    {"range": [0, 35], "color": "#B7E4C7"},
                    {"range": [35, 70], "color": "#F6E09D"},
                    {"range": [70, 100], "color": "#F5C2C7"},
                ],
                "threshold": {
                    "line": {"color": "#9B2226", "width": 3},
                    "thickness": 0.8,
                    "value": 72,
                },
            },
        )
    )
    fig.update_layout(
        title=dict(
            text=_pt("gauge_title"),
            x=0.5,
            xanchor="center",
            font=dict(size=13, color="#4A4741"),
        ),
        height=255,
        paper_bgcolor="#FFFFFF",
        margin=dict(t=46, b=10, l=28, r=28),
        font=dict(family="Inter, sans-serif"),
    )
    return fig


def price_chart(ticker: str, info: dict, horizon: str) -> go.Figure:
    days = RANGE_DAYS.get(horizon, 66)
    s = info["series"].tail(days)
    color = "#1B4332" if info["day_chg"] >= 0 else "#9B2226"
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=s.index,
            y=s.values,
            mode="lines",
            name=ticker,
            line=dict(color=color, width=2.2),
            fill="tozeroy",
            fillcolor="rgba(27,67,50,0.08)" if info["day_chg"] >= 0 else "rgba(155,34,38,0.08)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=s.index,
            y=s.rolling(50).mean(),
            mode="lines",
            name=_pt("sma50"),
            line=dict(color="#8C6D1F", width=1.4, dash="dot"),
        )
    )
    fig.update_layout(
        title=dict(text=f"{ticker} · {horizon} {_pt('chart_suffix')}", font=dict(family="Newsreader, Georgia, serif", size=18)),
        height=320,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(t=52, b=20, l=20, r=20),
        xaxis=dict(showgrid=False, linecolor="#E5E2DC"),
        yaxis=dict(gridcolor="#F0EDE6"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def render_inspector(pick: str, info: dict, key_prefix: str) -> None:
    """Shared detail view rendered both in the slide-over drawer and the bottom inspector."""
    curr = "CHF " if pick.endswith(".SW") else ("€" if pick.endswith(".DE") else "$")
    ctrl_h, ctrl_b = st.columns([1.0, 1.3])
    with ctrl_h:
        horizon = st.selectbox(t("horizon_lbl"), list(RANGE_DAYS.keys()), index=1, key=f"{key_prefix}_horizon")
    with ctrl_b:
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

    with st.container(border=True):
        st.plotly_chart(price_chart(pick, info, horizon), width="stretch", config={"displayModeBar": False})

    top_l, top_r = st.columns([1.2, 1.8], gap="large")
    with top_l:
        with st.container(border=True):
            st.plotly_chart(sentiment_gauge(info["heat_score"]), width="stretch", config={"displayModeBar": False})
            st.caption(info["reason"])
    with top_r:
        m1, m2, m3 = st.columns(3)
        m1.metric(t("signal_lbl"), info["signal"])
        m2.metric(t("cur_price"), f"{curr}{info['price']:,.2f}", f"{info['day_chg']:+.2%}")
        m3.metric(t("approx_shares"), f"{approx_shares:.2f}", f"{_pt('for_budget')} {curr}{sample_budget:,.0f}", delta_color="off")

        st.markdown("")
        f1, f2, f3 = st.columns(3)
        f1.metric(_pt("sma50"), f"{curr}{info['sma50']:,.2f}")
        f2.metric(_pt("sma200"), f"{curr}{info['sma200']:,.2f}")
        f3.metric(t("vol_30d"), f"{info['vol_30d']:.1%}", f"RSI {info['rsi']:.0f}", delta_color="off")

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
            f'<span class="badge {r_css}">{r_b}</span></div>'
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


@st.dialog("Chart & Asset Inspector", width="large", position="right")
def open_asset_drawer(pick: str, info: dict) -> None:
    st.subheader(f"{pick} · {info['signal']} ({info['heat_score']}/100)")
    render_inspector(pick, info, key_prefix=f"drawer_{pick}")


def main() -> None:
    with st.sidebar:
        render_sidebar_header(ROOT_DIR)
        if st.button(t("reset_watch"), width="stretch"):
            st.session_state["watchlist"] = DEFAULT_WATCHLIST.copy()
            st.rerun()

    st.title(t("nav_pulse"))
    st.caption(t("pulse_sub"))

    if "watchlist" not in st.session_state:
        st.session_state["watchlist"] = DEFAULT_WATCHLIST.copy()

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

    # Open the slide-over chart drawer if triggered by a card button
    drawer_sym = st.session_state.pop("_open_drawer_ticker", None)
    if drawer_sym and drawer_sym in results:
        open_asset_drawer(drawer_sym, results[drawer_sym])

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
            chg_cls = "chg-up" if info["day_chg"] >= 0 else "chg-dn"
            arrow = "▲" if info["day_chg"] >= 0 else "▼"
            curr = "CHF " if sym.endswith(".SW") else ("€" if sym.endswith(".DE") else "$")
            active_cls = " ticker-card-active" if sym == active_sym else ""
            with cols[idx % 3]:
                st.markdown(
                    f"""
                    <div class="ticker-card{active_cls}">
                      <div class="ticker-top">
                        <span class="ticker-sym">{sym}</span>
                        <span class="badge {info['css']}">{info['signal']} · {info['heat_score']}/100</span>
                      </div>
                      <div class="ticker-price">{curr}{info['price']:,.2f}</div>
                      <div class="{chg_cls}">{arrow} {info['day_chg']:+.2%} {_pt('today')}</div>
                      <div class="reason-txt">{info['reason']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(f"📈 {_pt('open_chart')}", key=f"inspect_{sym}", width="stretch"):
                    st.session_state["pulse_pick"] = sym
                    st.session_state["_open_drawer_ticker"] = sym
                    st.rerun()

    render_live_board()

    st.divider()
    st.subheader(t("detail_hdr"))
    pick = st.selectbox(t("pick_asset"), list(results.keys()), key="pulse_pick")
    render_inspector(pick, results[pick], key_prefix="main_inspector")

    st.caption(f"**Note:** {t('disclaimer_short')}")


if __name__ == "__main__":
    main()
