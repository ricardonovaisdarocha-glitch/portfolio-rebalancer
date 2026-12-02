"""Market News Feed for Watchlist & Custom Tickers."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="Market News | Headlines & Catalysts",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500&family=Inter:wght@400;500;600&display=swap');
      html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
      h1, h2, h3 { font-family: 'Newsreader', Georgia, serif !important; font-weight: 500 !important; color: #111111; }
      .block-container { padding-top: 3rem; padding-bottom: 3rem; max-width: 1100px; }
      .news-card {
        background: #FFFFFF;
        border: 1px solid #E5E2DC;
        border-radius: 14px;
        padding: 16px 20px;
        margin-bottom: 12px;
      }
      .news-meta { font-size: 0.78rem; color: #6E6A63; margin-bottom: 6px; }
      .news-title { font-size: 1.05rem; font-weight: 600; color: #111111; margin-bottom: 8px; }
      section[data-testid="stSidebar"] { border-right: 1px solid #E5E2DC; }
    </style>
    """,
    unsafe_allow_html=True,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TICKERS = ["AAPL", "NVDA", "MSFT", "TSLA", "NESN.SW", "NOVN.SW"]


@st.cache_data(ttl=300, show_spinner="Lade aktuelle Meldungen...")
def fetch_news(symbol: str) -> list[dict]:
    try:
        raw_items = yf.Ticker(symbol).news or []
    except Exception:
        return []
    out: list[dict] = []
    for item in raw_items:
        content = item.get("content") if isinstance(item, dict) else None
        if isinstance(content, dict):
            title = content.get("title")
            provider = (content.get("provider") or {}).get("displayName") or "Yahoo Finance"
            pub_date = content.get("pubDate") or ""
            url = ((content.get("canonicalUrl") or {}).get("url")) or ((content.get("clickThroughUrl") or {}).get("url")) or ""
        else:
            title = item.get("title")
            provider = item.get("publisher") or "Yahoo Finance"
            ts = item.get("providerPublishTime")
            pub_date = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if ts else ""
            url = item.get("link") or ""
        if title:
            out.append({"title": title, "provider": provider, "date": pub_date, "url": url})
    return out


def main() -> None:
    with st.sidebar:
        st.page_link("app.py", label="Portfolio", icon=":material/account_balance:")
        if (ROOT_DIR / "pages" / "1_Live_Market_Ticker.py").exists():
            st.page_link("pages/1_Live_Market_Ticker.py", label="Market Pulse", icon=":material/show_chart:")
        st.page_link("pages/2_Market_News.py", label="Market News", icon=":material/newspaper:")

    st.title("Market News")
    st.caption("Aktuelle Schlagzeilen zu deiner Watchlist oder einem frei gewählten Ticker.")

    watchlist = st.session_state.get("watchlist", DEFAULT_TICKERS)
    choices = sorted(set(watchlist) | set(DEFAULT_TICKERS))

    c1, c2 = st.columns([1.4, 1.6])
    with c1:
        selected = st.selectbox("Titel aus Watchlist wählen", choices, index=0)
    with c2:
        custom = st.text_input("Oder beliebigen Ticker eingeben (z. B. UBSG.SW, AMD)", placeholder="Symbol eingeben").strip().upper()

    target = custom or selected
    items = fetch_news(target)

    if not items:
        st.info(f"Für **{target}** liegen aktuell keine Meldungen vor oder der Datenanbieter liefert gerade keinen Feed.")
    else:
        for art in items[:10]:
            link_md = f"[Artikel öffnen]({art['url']})" if art["url"] else ""
            st.markdown(
                f"""
                <div class="news-card">
                  <div class="news-meta"><strong>{target}</strong> · {art['provider']} {f"· {art['date']}" if art['date'] else ""}</div>
                  <div class="news-title">{art['title']}</div>
                  <div>{link_md}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption("**Hinweis:** Schlagzeilen dienen der schnellen Marktübersicht und ersetzen keine eigene Recherche.")


main()
