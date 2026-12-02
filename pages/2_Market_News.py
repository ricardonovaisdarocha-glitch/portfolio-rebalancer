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
      .block-container { padding-top: 3rem; padding-bottom: 3rem; max-width: 1120px; }

      .news-hero {
        background: linear-gradient(135deg, #132A1E 0%, #1B4332 65%, #24523E 100%);
        color: #FAF9F6;
        border-radius: 18px;
        padding: 22px 26px;
        margin-bottom: 1.2rem;
        border: 1px solid rgba(200, 169, 110, 0.25);
      }
      .news-hero .kicker {
        font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.14em;
        color: #C8A96E; font-weight: 600; margin-bottom: 4px;
      }
      .news-hero h1 { color: #FAF9F6 !important; margin: 0 0 6px 0; font-size: clamp(1.6rem, 3vw, 2.1rem); }
      .news-hero p { margin: 0; color: rgba(250, 249, 246, 0.88); font-size: 0.94rem; }

      .news-card {
        background: #FFFFFF;
        border: 1px solid #E5E2DC;
        border-left: 4px solid #1B4332;
        border-radius: 14px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 2px 6px rgba(17, 17, 17, 0.03);
      }
      .news-meta {
        display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
        font-size: 0.78rem; color: #6E6A63; margin-bottom: 6px;
      }
      .src-pill {
        background: #F3F1EC; color: #1B4332; font-weight: 600;
        padding: 2px 8px; border-radius: 999px; font-size: 0.72rem;
      }
      .news-headline {
        font-size: 1.06rem; font-weight: 600; line-height: 1.4; margin: 0;
      }
      .news-headline a {
        color: #111111; text-decoration: none;
      }
      .news-headline a:hover {
        color: #1B4332; text-decoration: underline;
      }
      section[data-testid="stSidebar"] { border-right: 1px solid #E5E2DC; }
    </style>
    """,
    unsafe_allow_html=True,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TICKERS = ["AAPL", "NVDA", "MSFT", "TSLA", "NESN.SW", "NOVN.SW"]


def _format_date(raw_date: str | None) -> str:
    if not raw_date:
        return ""
    try:
        dt = datetime.fromisoformat(str(raw_date).replace("Z", "+00:00"))
        return dt.strftime("%d.%m.%Y · %H:%M")
    except Exception:
        return str(raw_date).replace("T", " ").replace("Z", "")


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
            provider = (content.get("provider") or {}).get("displayName") or "Marktbericht"
            pub_date = _format_date(content.get("pubDate"))
            summary = content.get("summary") or ""
            url = ((content.get("canonicalUrl") or {}).get("url")) or ((content.get("clickThroughUrl") or {}).get("url")) or ""
        else:
            title = item.get("title")
            provider = item.get("publisher") or "Marktbericht"
            ts = item.get("providerPublishTime")
            pub_date = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%d.%m.%Y · %H:%M UTC") if ts else ""
            summary = ""
            url = item.get("link") or ""
        if title:
            out.append({"title": title, "provider": provider, "date": pub_date, "summary": summary, "url": url})
    return out


@st.cache_data(ttl=120, show_spinner=False)
def fetch_quick_quote(symbol: str) -> dict | None:
    try:
        hist = yf.Ticker(symbol).history(period="5d", interval="1d", auto_adjust=True)
        if hist is None or hist.empty:
            return None
        close = hist["Close"].dropna()
        if close.empty:
            return None
        last_px = float(close.iloc[-1])
        prev_px = float(close.iloc[-2]) if len(close) > 1 else last_px
        chg = (last_px - prev_px) / prev_px if prev_px else 0.0
        return {"price": last_px, "chg": chg}
    except Exception:
        return None


def main() -> None:
    with st.sidebar:
        st.page_link("app.py", label="Portfolio", icon=":material/account_balance:")
        if (ROOT_DIR / "pages" / "1_Live_Market_Ticker.py").exists():
            st.page_link("pages/1_Live_Market_Ticker.py", label="Market Pulse", icon=":material/show_chart:")
        st.page_link("pages/2_Market_News.py", label="Market News", icon=":material/newspaper:")

    st.markdown(
        """
        <div class="news-hero">
          <div class="kicker">Live Headlines & Catalysts</div>
          <h1>Market News</h1>
          <p>Aktuelle Meldungen direkt zu deinen Watchlist-Titeln — klicke auf eine Schlagzeile, um die Quelle zu öffnen.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    watchlist = st.session_state.get("watchlist", DEFAULT_TICKERS)
    choices = list(dict.fromkeys(list(watchlist) + DEFAULT_TICKERS))

    # Schnell-Chips zum direkten Wechseln
    chip_cols = st.columns(min(len(choices[:6]), 6), gap="small")
    picked_chip: str | None = None
    for col, sym in zip(chip_cols, choices[:6]):
        with col:
            if st.button(sym, use_container_width=True, key=f"chip_{sym}"):
                picked_chip = sym

    c1, c2, c3 = st.columns([1.3, 1.3, 1.4])
    with c1:
        default_idx = choices.index(picked_chip) if picked_chip in choices else 0
        selected = st.selectbox("Titel wählen", choices, index=default_idx)
    with c2:
        custom = st.text_input("Oder Ticker eingeben", value=picked_chip if picked_chip and picked_chip not in choices else "", placeholder="z. B. UBSG.SW, AMD").strip().upper()
    with c3:
        query = st.text_input("Schlagzeilen filtern", placeholder="z. B. earnings, AI, dividend").strip().lower()

    target = custom or selected
    quote = fetch_quick_quote(target)
    items = fetch_news(target)
    if query:
        items = [a for a in items if query in a["title"].lower() or query in a["summary"].lower()]

    if quote:
        curr = "CHF " if target.endswith(".SW") else "$"
        k1, k2, k3 = st.columns(3)
        k1.metric("Aktiver Titel", target)
        k2.metric("Letzter Kurs", f"{curr}{quote['price']:,.2f}", f"{quote['chg']:+.2%}")
        k3.metric("Gefundene Meldungen", f"{len(items)}")

    st.markdown("")
    if not items:
        st.info(f"Für **{target}** {f'mit Filter „{query}“ ' if query else ''}liegen aktuell keine Meldungen vor.")
    else:
        for art in items[:12]:
            headline_html = (
                f'<a href="{art["url"]}" target="_blank" rel="noopener noreferrer">{art["title"]} ↗</a>'
                if art["url"]
                else art["title"]
            )
            summary_html = f'<div style="font-size:0.86rem;color:#4A4741;margin-top:6px;line-height:1.45;">{art["summary"][:220]}{"…" if len(art["summary"]) > 220 else ""}</div>' if art["summary"] else ""
            st.markdown(
                f"""
                <div class="news-card">
                  <div class="news-meta">
                    <span class="src-pill">{target}</span>
                    <span>{art['provider']}</span>
                    {f"<span>· {art['date']}</span>" if art["date"] else ""}
                  </div>
                  <div class="news-headline">{headline_html}</div>
                  {summary_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption("**Hinweis:** Meldungen dienen der schnellen Orientierung und stellen keine Anlageberatung dar.")


main()
