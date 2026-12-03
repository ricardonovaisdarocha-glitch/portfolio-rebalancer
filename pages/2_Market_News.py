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

from src.i18n import render_sidebar_header, t

st.set_page_config(
    page_title="Market News | Headlines & Catalysts",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TICKERS = ["VT", "VOO", "QQQ", "CSSMI.SW", "EXS1.DE", "AAPL", "NVDA"]
TICKER_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=^]{0,14}$")
LOCAL_TZ = ZoneInfo("Europe/Zurich")
MAX_ITEMS = 12
FALLBACK_CCY = {".SW": "CHF", ".DE": "EUR", ".PA": "EUR", ".MI": "EUR", ".AS": "EUR", ".L": "GBP"}
CCY_PREFIX = {"USD": "$", "CHF": "CHF ", "EUR": "€", "GBP": "£"}

CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500&family=Inter:wght@400;500;600&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
  h1, h2, h3 { font-family: 'Newsreader', Georgia, serif !important; font-weight: 500 !important; color: #111111; }
  .block-container { padding-top: 3rem; padding-bottom: 3rem; max-width: 1120px; }
  .news-hero {
    background: linear-gradient(135deg, #132A1E 0%, #1B4332 65%, #24523E 100%);
    color: #FAF9F6; border-radius: 18px; padding: 22px 26px; margin-bottom: 1.2rem;
    border: 1px solid rgba(200, 169, 110, 0.25);
  }
  .news-hero .kicker { font-size: .72rem; text-transform: uppercase; letter-spacing: .14em; color: #C8A96E; font-weight: 600; margin-bottom: 4px; }
  .news-hero h1 { color: #FAF9F6 !important; margin: 0 0 6px 0; font-size: clamp(1.6rem, 3vw, 2.1rem); }
  .news-hero p { margin: 0; color: rgba(250, 249, 246, .88); font-size: .94rem; }
  .news-card {
    background: #fff; border: 1px solid #E5E2DC; border-left: 4px solid #1B4332; border-radius: 14px;
    padding: 16px 20px; margin-bottom: 12px; box-shadow: 0 2px 6px rgba(17, 17, 17, .03);
  }
  .news-meta { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: .78rem; color: #6E6A63; margin-bottom: 6px; }
  .src-pill { background: #F3F1EC; color: #1B4332; font-weight: 600; padding: 2px 8px; border-radius: 999px; font-size: .72rem; }
  .news-headline { font-size: 1.06rem; font-weight: 600; line-height: 1.4; margin: 0; overflow-wrap: anywhere; }
  .news-headline a { color: #111; text-decoration: none; }
  .news-headline a:hover { color: #1B4332; text-decoration: underline; }
  .news-summary { font-size: .86rem; color: #4A4741; margin-top: 6px; line-height: 1.45; }
  section[data-testid="stSidebar"] { border-right: 1px solid #E5E2DC; }
</style>
"""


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
        "provider": clean_text(provider) or "Yahoo Finance",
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
    t_sym = text.strip().upper()
    return t_sym if TICKER_RE.match(t_sym) else None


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


def pick_chip(symbol: str) -> None:
    st.session_state["news_select"] = symbol
    st.session_state["news_custom"] = ""


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)

    with st.sidebar:
        render_sidebar_header(ROOT_DIR)

    st.markdown(
        f"""
        <div class="news-hero">
          <div class="kicker">{t('news_kicker')}</div>
          <h1>{t('nav_news')}</h1>
          <p>{t('news_sub')}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    watchlist = [str(sym).upper() for sym in st.session_state.get("watchlist", DEFAULT_TICKERS)]
    choices = list(dict.fromkeys(watchlist + DEFAULT_TICKERS))
    if st.session_state.get("news_select") not in choices:
        st.session_state["news_select"] = choices[0]

    chips = choices[:7]
    for col, sym in zip(st.columns(len(chips), gap="small"), chips):
        col.button(sym, use_container_width=True, key=f"chip_{sym}", on_click=pick_chip, args=(sym,))

    c1, c2, c3 = st.columns([1.3, 1.3, 1.4])
    selected = c1.selectbox(t("choose_ticker"), choices, key="news_select")
    custom_raw = c2.text_input(t("or_ticker"), key="news_custom", max_chars=15, placeholder="UBSG.SW, AMD, QQQ")
    query = c3.text_input(t("filter_news"), key="news_query", max_chars=60, placeholder="earnings, AI, SMI, rate")

    target = selected
    if custom_raw.strip():
        parsed = parse_ticker(custom_raw)
        if parsed:
            target = parsed
        else:
            st.warning(f"Invalid ticker: {custom_raw.strip()}")

    try:
        quote = fetch_quick_quote(target)
        raw_items = fetch_news(target)
    except Exception:
        st.warning(f"Could not load feed for **{target}** right now.")
        st.caption(t("news_note"))
        return

    items = prepare(raw_items, query)

    if quote:
        k1, k2, k3 = st.columns(3)
        k1.metric(t("active_ticker"), target)
        k2.metric(t("last_price"), f"{CCY_PREFIX.get(quote['ccy'], quote['ccy'] + ' ')}{quote['price']:,.2f}", f"{quote['chg']:+.2%}")
        k3.metric(t("found_news"), f"{len(items)}")

    st.markdown("")
    if not items:
        st.info(t("no_news"))
    for a in items:
        st.markdown(card_html(a, target), unsafe_allow_html=True)

    st.caption(t("news_note"))


if __name__ == "__main__":
    main()
