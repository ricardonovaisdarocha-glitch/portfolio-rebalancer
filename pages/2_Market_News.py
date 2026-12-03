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
from streamlit.errors import StreamlitPageNotFoundError

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TICKERS = ["AAPL", "NVDA", "MSFT", "TSLA", "NESN.SW", "NOVN.SW"]
TICKER_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=^]{0,14}$")
LOCAL_TZ = ZoneInfo("Europe/Zurich")
MAX_ITEMS = 12
FALLBACK_CCY = {".SW": "CHF", ".DE": "EUR", ".PA": "EUR", ".MI": "EUR", ".AS": "EUR", ".L": "GBP"}
CCY_PREFIX = {"USD": "$", "CHF": "CHF ", "EUR": "€", "GBP": "£"}

CSS = """
<style>
  html, body, [class*="css"] { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  h1, h2, h3 { font-family: Georgia, 'Times New Roman', serif !important; font-weight: 500 !important; }
  .block-container { padding-top: 3rem; padding-bottom: 3rem; max-width: 1120px; }
  .news-hero { background: linear-gradient(135deg, #132A1E 0%, #1B4332 65%, #24523E 100%); color: #FAF9F6; border-radius: 18px;
               padding: 22px 26px; margin-bottom: 1.2rem; border: 1px solid rgba(200,169,110,.25); }
  .news-hero .kicker { font-size: .72rem; text-transform: uppercase; letter-spacing: .14em; color: #C8A96E; font-weight: 600; margin-bottom: 4px; }
  .news-hero h1 { color: #FAF9F6 !important; margin: 0 0 6px 0; font-size: clamp(1.6rem, 3vw, 2.1rem); }
  .news-hero p { margin: 0; color: rgba(250,249,246,.88); font-size: .94rem; }
  .news-card { background: #fff; border: 1px solid #E5E2DC; border-left: 4px solid #1B4332; border-radius: 14px;
               padding: 16px 20px; margin-bottom: 12px; box-shadow: 0 2px 6px rgba(17,17,17,.03); }
  .news-meta { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: .78rem; color: #6E6A63; margin-bottom: 6px; }
  .src-pill { background: #F3F1EC; color: #1B4332; font-weight: 600; padding: 2px 8px; border-radius: 999px; font-size: .72rem; }
  .news-headline { font-size: 1.06rem; font-weight: 600; line-height: 1.4; margin: 0; overflow-wrap: anywhere; }
  .news-headline a { color: #111; text-decoration: none; }
  .news-headline a:hover { color: #1B4332; text-decoration: underline; }
  .news-summary { font-size: .86rem; color: #4A4741; margin-top: 6px; line-height: 1.45; }
  section[data-testid="stSidebar"] { border-right: 1px solid #E5E2DC; }
</style>
"""


# ------------------------------------------------------------------ pure helpers (tested)
def clean_text(raw: object, limit: int | None = None) -> str:
    """Plain text from feed content: strip tags, collapse spaces, optionally truncate (before escaping)."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(raw or "")))
    text = re.sub(r"\s+", " ", text).strip()
    if limit and len(text) > limit:
        text = text[:limit].rstrip() + "…"
    return text


def safe_url(url: object) -> str:
    """Only http(s) links with a host survive (blocks javascript: and data: URLs)."""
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
    """Normalise both yfinance news formats; None when there is no headline."""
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
    return {"title": title, "provider": clean_text(provider) or "Marktbericht", "when": when, "summary": clean_text(summary, 220),
            "url": safe_url(url)}


def prepare(raw_items: list, query: str = "", limit: int = MAX_ITEMS) -> list[dict]:
    """Parse, drop duplicate headlines, newest first, then filter."""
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
    """One news card. Every dynamic value is HTML-escaped because the page renders with unsafe_allow_html."""
    e = html.escape
    url = safe_url(a.get("url"))  # re-checked here so the renderer is safe even if called with raw data
    headline = (f'<a href="{e(url, quote=True)}" target="_blank" rel="noopener noreferrer">{e(a["title"])} ↗</a>'
                if url else e(a["title"]))
    when = f"<span>· {e(format_when(a['when']))}</span>" if a["when"] else ""
    summary = f'<div class="news-summary">{e(a["summary"])}</div>' if a["summary"] else ""
    return (f'<div class="news-card"><div class="news-meta"><span class="src-pill">{e(symbol)}</span>'
            f'<span>{e(a["provider"])}</span>{when}</div><div class="news-headline">{headline}</div>{summary}</div>')


def parse_ticker(text: str) -> str | None:
    t = text.strip().upper()
    return t if TICKER_RE.match(t) else None


def sidebar_pages(root: Path) -> list[tuple[str, str]]:
    folder = root / "pages"
    if not folder.is_dir():
        return []
    return [(f"pages/{f.name}", f.stem.lstrip("0123456789").lstrip("_ ").replace("_", " ") or f.stem) for f in sorted(folder.glob("*.py"))]


# ------------------------------------------------------------------------ cached fetchers
@st.cache_data(ttl=300, show_spinner="Lade aktuelle Meldungen...")
def fetch_news(symbol: str) -> list:
    """Raises on network errors, so a failed call is never cached as 'no news'."""
    return list(yf.Ticker(symbol).news or [])


@st.cache_data(ttl=120, show_spinner=False)
def fetch_quick_quote(symbol: str) -> dict | None:
    t = yf.Ticker(symbol)
    close = t.history(period="5d", interval="1d", auto_adjust=True)["Close"].dropna()
    if close.empty:
        return None
    last = float(close.iloc[-1])
    prev = float(close.iloc[-2]) if len(close) > 1 else last
    ccy = None
    try:
        ccy = t.fast_info.get("currency")
    except Exception:
        pass
    ccy = ccy or next((c for suf, c in FALLBACK_CCY.items() if symbol.endswith(suf)), "USD")
    return {"price": last, "chg": (last - prev) / prev if prev else 0.0, "ccy": str(ccy).upper()}


def pick_chip(symbol: str) -> None:
    st.session_state["news_select"] = symbol
    st.session_state["news_custom"] = ""


# ------------------------------------------------------------------------------- page
def main() -> None:
    st.set_page_config(page_title="Market News | Headlines & Catalysts", page_icon="📰", layout="wide", initial_sidebar_state="auto")
    st.markdown(CSS, unsafe_allow_html=True)

    with st.sidebar:
        links = [("app.py", "Portfolio", ":material/account_balance:")]
        links += [(p, lbl, ":material/newspaper:" if "News" in lbl else ":material/show_chart:") for p, lbl in sidebar_pages(ROOT_DIR)]
        for path, label, icon in links:
            try:
                st.page_link(path, label=label, icon=icon)
            except StreamlitPageNotFoundError:  # e.g. page run on its own: never crash the page over a nav link
                continue

    st.markdown(
        """<div class="news-hero"><div class="kicker">Live Headlines & Catalysts</div><h1>Market News</h1>
        <p>Aktuelle Meldungen direkt zu deinen Watchlist-Titeln. Klicke auf eine Schlagzeile, um die Quelle zu öffnen.</p></div>""",
        unsafe_allow_html=True)

    watchlist = [str(t).upper() for t in st.session_state.get("watchlist", DEFAULT_TICKERS)]
    choices = list(dict.fromkeys(watchlist + DEFAULT_TICKERS))
    if st.session_state.get("news_select") not in choices:
        st.session_state["news_select"] = choices[0]

    chips = choices[:6]
    for col, sym in zip(st.columns(len(chips), gap="small"), chips):
        col.button(sym, width="stretch", key=f"chip_{sym}", on_click=pick_chip, args=(sym,))

    c1, c2, c3 = st.columns([1.3, 1.3, 1.4])
    selected = c1.selectbox("Titel wählen", choices, key="news_select")
    custom_raw = c2.text_input("Oder Ticker eingeben", key="news_custom", max_chars=15, placeholder="z. B. UBSG.SW, AMD")
    query = c3.text_input("Schlagzeilen filtern", key="news_query", max_chars=60, placeholder="z. B. earnings, AI, dividend")

    target = selected
    if custom_raw.strip():
        parsed = parse_ticker(custom_raw)
        if parsed:
            target = parsed
        else:
            st.warning("Ungültiger Ticker. Erlaubt sind Buchstaben, Ziffern und . - = ^ (z. B. NESN.SW).")

    try:
        quote = fetch_quick_quote(target)
        raw_items = fetch_news(target)
    except Exception:
        st.warning(f"Daten für **{target}** konnten gerade nicht geladen werden (Yahoo Finance nicht erreichbar oder begrenzt). Bitte später erneut versuchen.")
        st.caption("**Hinweis:** Meldungen dienen der schnellen Orientierung und stellen keine Anlageberatung dar.")
        return
    items = prepare(raw_items, query)

    if quote:
        k1, k2, k3 = st.columns(3)
        k1.metric("Aktiver Titel", target)
        k2.metric("Letzter Kurs", f"{CCY_PREFIX.get(quote['ccy'], quote['ccy'] + ' ')}{quote['price']:,.2f}", f"{quote['chg']:+.2%}")
        k3.metric("Gefundene Meldungen", f"{len(items)}")

    st.markdown("")
    if not items:
        flt = f" mit Filter „{query}“" if query.strip() else ""
        st.info(f"Für **{target}**{flt} liegen aktuell keine Meldungen vor.")
    for a in items:
        st.markdown(card_html(a, target), unsafe_allow_html=True)

    st.caption("**Hinweis:** Meldungen dienen der schnellen Orientierung und stellen keine Anlageberatung dar. Quelle: Yahoo Finance.")


if __name__ == "__main__":
    main()
