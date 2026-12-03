"""Market News Feed for Watchlist & Custom Tickers."""
from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import streamlit as st
import yfinance as yf

from src.i18n import get_lang, render_sidebar_header, t

st.set_page_config(
    page_title="Market News | Headlines & Catalysts",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TICKERS = ["VT", "VOO", "QQQ", "CSSMI.SW", "AAPL", "NVDA", "MSFT", "NESN.SW"]
TICKER_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=^]{0,14}$")
LOCAL_TZ = ZoneInfo("Europe/Zurich")
MAX_ITEMS = 12
FALLBACK_CCY = {".SW": "CHF", ".DE": "EUR", ".PA": "EUR", ".MI": "EUR", ".AS": "EUR", ".L": "GBP"}
CCY_PREFIX = {"USD": "$", "CHF": "CHF ", "EUR": "€", "GBP": "£"}

NEWS_TEXT = {
    "EN": {
        "spinner": "Loading latest headlines...",
        "custom_ph": "e.g. UBSG.SW, AMD, SPY",
        "filter_ph": "e.g. earnings, AI, dividend",
        "bad_ticker": "Invalid ticker. Use letters, numbers, and . - = ^ (e.g. NESN.SW).",
        "load_err": "Unable to load headlines for **{sym}** right now (Yahoo Finance unavailable or rate-limited). Please try again shortly.",
        "with_filter": ' matching "{q}"',
        "no_items": "No headlines currently available for **{sym}**{flt}.",
    },
    "DE": {
        "spinner": "Lade aktuelle Meldungen...",
        "custom_ph": "z. B. UBSG.SW, AMD, SPY",
        "filter_ph": "z. B. earnings, AI, dividend",
        "bad_ticker": "Ungültiger Ticker. Erlaubt sind Buchstaben, Ziffern und . - = ^ (z. B. NESN.SW).",
        "load_err": "Meldungen für **{sym}** konnten gerade nicht geladen werden (Yahoo Finance nicht erreichbar oder begrenzt). Bitte später erneut versuchen.",
        "with_filter": ' mit Filter „{q}“',
        "no_items": "Für **{sym}**{flt} liegen aktuell keine Meldungen vor.",
    },
    "FR": {
        "spinner": "Chargement des actualités...",
        "custom_ph": "ex. UBSG.SW, AMD, SPY",
        "filter_ph": "ex. résultats, IA, dividende",
        "bad_ticker": "Symbole invalide. Utilisez lettres, chiffres et . - = ^ (ex. NESN.SW).",
        "load_err": "Impossible de charger les actualités pour **{sym}** pour le moment. Veuillez réessayer.",
        "with_filter": ' avec le filtre « {q} »',
        "no_items": "Aucune actualité disponible pour **{sym}**{flt}.",
    },
    "PT": {
        "spinner": "Carregando últimas notícias...",
        "custom_ph": "ex. UBSG.SW, AMD, SPY",
        "filter_ph": "ex. resultados, IA, dividendo",
        "bad_ticker": "Ticker inválido. Use letras, números e . - = ^ (ex. NESN.SW).",
        "load_err": "Não foi possível carregar notícias para **{sym}** agora. Tente novamente em instantes.",
        "with_filter": ' com o filtro "{q}"',
        "no_items": "Nenhuma notícia disponível para **{sym}**{flt}.",
    },
}


def _nt(key: str) -> str:
    lang = get_lang()
    return NEWS_TEXT.get(lang, NEWS_TEXT["EN"]).get(key, NEWS_TEXT["EN"][key])


CSS = """
<style>
  h1, h2, h3 { font-weight: 650 !important; letter-spacing: -0.02em; }
  .block-container { padding-top: 4rem; padding-bottom: 3rem; max-width: 1200px; }

  .top-kicker {
    font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em;
    color: #2D6A4F; font-weight: 700; margin-bottom: 4px;
  }
  .top-sub {
    margin: 2px 0 0 0; max-width: 820px; line-height: 1.5; color: #5E5E5A; font-size: 0.92rem;
    padding-bottom: 12px; border-bottom: 1px solid #E3DFD6;
  }

  div[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #E3DFD6; border-radius: 12px;
    padding: 13px 16px; box-shadow: 0 1px 2px rgba(17, 17, 17, 0.04);
  }
  div[data-testid="stMetricLabel"] {
    font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; color: #5E5E5A; font-weight: 700;
  }
  div[data-testid="stMetricValue"] { font-size: 1.4rem; font-weight: 650; font-variant-numeric: tabular-nums; }

  .news-card {
    background: #FFFFFF; border: 1px solid #E3DFD6; border-left: 4px solid #1B4332; border-radius: 12px;
    padding: 15px 18px; margin-bottom: 10px; box-shadow: 0 1px 2px rgba(17, 17, 17, 0.04);
  }
  .news-meta { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 0.78rem; color: #5E5E5A; margin-bottom: 5px; }
  .src-pill { background: #F3F1EC; color: #1B4332; font-weight: 700; padding: 2px 8px; border-radius: 999px; font-size: 0.72rem; }
  .news-headline { font-size: 1.02rem; font-weight: 600; line-height: 1.4; margin: 0; overflow-wrap: anywhere; }
  .news-headline a { color: #111111; text-decoration: none; }
  .news-headline a:hover { color: #1B4332; text-decoration: underline; }
  .news-summary { font-size: 0.85rem; color: #4A4741; margin-top: 6px; line-height: 1.45; }

  .stButton > button { border-radius: 10px; font-weight: 500; }
  .stButton > button:hover { border-color: #1B4332; color: #1B4332; }
  section[data-testid="stSidebar"] { border-right: 1px solid #E3DFD6; }
</style>
"""


# ── Pure Helpers ─────────────────────────────────────────────────────────────
def clean_text(raw: object, limit: int | None = None) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(raw or "")))
    text = re.sub(r"\s+", " ", text).strip()
    if limit and len(text) > limit:
        text = text[:limit].rstrip() + "…"
    return text


def safe_url(url: object) -> str:
    u = str(url or "").strip()
    p = urlparse(u)
    return u if p.scheme in ("http", "https") and p.netloc else ""


def to_datetime(raw: object) -> datetime | None:
    try:
        if isinstance(raw, (int, float)):
            return datetime.fromtimestamp(raw, tz=timezone.utc)
        if raw:
            dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (ValueError, OSError, OverflowError):
        pass
    return None


def format_when(dt: datetime | None) -> str:
    return dt.astimezone(LOCAL_TZ).strftime("%d.%m.%Y · %H:%M") if dt else ""


def parse_item(item: object) -> dict | None:
    if not isinstance(item, dict):
        return None
    content = item.get("content")
    if isinstance(content, dict):
        title = content.get("title")
        provider = (content.get("provider") or {}).get("displayName")
        when = to_datetime(content.get("pubDate"))
        summary = content.get("summary") or content.get("description")
        url = (content.get("canonicalUrl") or {}).get("url") or (content.get("clickThroughUrl") or {}).get("url")
    else:
        title, provider = item.get("title"), item.get("publisher")
        when = to_datetime(item.get("providerPublishTime"))
        summary, url = item.get("summary"), item.get("link")
    title = clean_text(title)
    if not title:
        return None
    return {
        "title": title,
        "provider": clean_text(provider) or "Market Report",
        "when": when,
        "summary": clean_text(summary, 220),
        "url": safe_url(url),
    }


def prepare(raw_items: list, query: str = "", limit: int = MAX_ITEMS) -> list[dict]:
    seen, out = set(), []
    for it in raw_items:
        a = parse_item(it)
        if a and a["title"].casefold() not in seen:
            seen.add(a["title"].casefold())
            out.append(a)
    out.sort(key=lambda a: a["when"] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    q = query.strip().casefold()
    if q:
        out = [a for a in out if q in a["title"].casefold() or q in a["summary"].casefold()]
    return out[:limit]


def card_html(a: dict, symbol: str) -> str:
    e = html.escape
    url = safe_url(a.get("url"))
    headline = (
        f'<a href="{e(url, quote=True)}" target="_blank" rel="noopener noreferrer">{e(a["title"])} ↗</a>'
        if url
        else e(a["title"])
    )
    when = f"<span>· {e(format_when(a['when']))}</span>" if a["when"] else ""
    summary = f'<div class="news-summary">{e(a["summary"])}</div>' if a["summary"] else ""
    return (
        f'<div class="news-card"><div class="news-meta"><span class="src-pill">{e(symbol)}</span>'
        f'<span>{e(a["provider"])}</span>{when}</div><div class="news-headline">{headline}</div>{summary}</div>'
    )


def parse_ticker(text: str) -> str | None:
    sym = text.strip().upper()
    return sym if TICKER_RE.match(sym) else None


# ── Cached Fetchers ──────────────────────────────────────────────────────────
@st.cache_data(ttl=300, show_spinner=False)
def fetch_news(symbol: str) -> list:
    return list(yf.Ticker(symbol).news or [])


@st.cache_data(ttl=120, show_spinner=False)
def fetch_quick_quote(symbol: str) -> dict | None:
    tk = yf.Ticker(symbol)
    close = tk.history(period="5d", interval="1d", auto_adjust=True)["Close"].dropna()
    if close.empty:
        return None
    last = float(close.iloc[-1])
    prev = float(close.iloc[-2]) if len(close) > 1 else last
    ccy = None
    try:
        ccy = tk.fast_info.get("currency")
    except Exception:
        pass
    ccy = ccy or next((c for suf, c in FALLBACK_CCY.items() if symbol.endswith(suf)), "USD")
    return {"price": last, "chg": (last - prev) / prev if prev else 0.0, "ccy": str(ccy).upper()}


def _cb_pick_chip(symbol: str) -> None:
    st.session_state["news_select"] = symbol
    st.session_state["news_custom"] = ""


# ── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)

    with st.sidebar:
        render_sidebar_header(ROOT_DIR)

    st.markdown(f'<div class="top-kicker">{t("news_kicker")}</div>', unsafe_allow_html=True)
    st.title(t("nav_news"))
    st.markdown(f'<p class="top-sub">{t("news_sub")}</p>', unsafe_allow_html=True)
    st.markdown("")

    watchlist = [str(sym).upper() for sym in st.session_state.get("watchlist", [])]
    active = [str(sym).upper() for sym in st.session_state.get("active_tickers", [])]
    choices = list(dict.fromkeys(watchlist + active + DEFAULT_TICKERS))
    if st.session_state.get("news_select") not in choices:
        st.session_state["news_select"] = choices[0]

    chips = choices[:8]
    for col, sym in zip(st.columns(len(chips), gap="small"), chips):
        col.button(sym, width="stretch", key=f"chip_{sym}", on_click=_cb_pick_chip, args=(sym,))

    c1, c2, c3 = st.columns([1.3, 1.3, 1.4])
    selected = c1.selectbox(t("choose_ticker"), choices, key="news_select")
    custom_raw = c2.text_input(t("or_ticker"), key="news_custom", max_chars=15, placeholder=_nt("custom_ph"))
    query = c3.text_input(t("filter_news"), key="news_query", max_chars=60, placeholder=_nt("filter_ph"))

    target = selected
    if custom_raw.strip():
        parsed = parse_ticker(custom_raw)
        if parsed:
            target = parsed
        else:
            st.warning(_nt("bad_ticker"))

    try:
        with st.spinner(_nt("spinner")):
            quote = fetch_quick_quote(target)
            raw_items = fetch_news(target)
    except Exception:
        st.warning(_nt("load_err").format(sym=target))
        st.caption(f"**Note:** {t('news_note')}")
        return

    items = prepare(raw_items, query)

    if quote:
        k1, k2, k3 = st.columns(3)
        k1.metric(t("active_ticker"), target)
        k2.metric(
            t("last_price"),
            f"{CCY_PREFIX.get(quote['ccy'], quote['ccy'] + ' ')}{quote['price']:,.2f}",
            f"{quote['chg']:+.2%}",
        )
        k3.metric(t("found_news"), f"{len(items)}")

    st.markdown("")
    if not items:
        flt = _nt("with_filter").format(q=query.strip()) if query.strip() else ""
        st.info(_nt("no_items").format(sym=target, flt=flt))
    for a in items:
        st.markdown(card_html(a, target), unsafe_allow_html=True)

    st.caption(f"**Note:** {t('news_note')}")


if __name__ == "__main__":
    main()
