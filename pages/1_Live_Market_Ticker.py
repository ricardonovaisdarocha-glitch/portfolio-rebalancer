"""Live Market Ticker & Signal Scanner (Swissquote / Robinhood Style)."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="Market Pulse | Buy, Sell or Don't Touch",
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
        margin-bottom: 12px;
        box-shadow: 0 2px 6px rgba(17, 17, 17, 0.03);
      }
      .ticker-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
      .ticker-sym { font-weight: 600; font-size: 1.05rem; color: #111111; }
      .ticker-price { font-size: 1.35rem; font-weight: 600; color: #111111; margin: 2px 0; }
      .chg-up { color: #1B4332; font-weight: 600; font-size: 0.85rem; }
      .chg-dn { color: #9B2226; font-weight: 600; font-size: 0.85rem; }
      .reason-txt { font-size: 0.8rem; color: #5C5852; margin-top: 8px; line-height: 1.35; }

      .badge {
        padding: 4px 10px; border-radius: 999px; font-size: 0.72rem;
        font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
      }
      .badge-buy { background: #E6F4EA; color: #1B4332; border: 1px solid #B7E4C7; }
      .badge-sell { background: #FCE8E6; color: #9B2226; border: 1px solid #F5C2C7; }
      .badge-hold { background: #FEF7E0; color: #8C6D1F; border: 1px solid #F6E09D; }
      section[data-testid="stSidebar"] { border-right: 1px solid #E5E2DC; }
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_WATCHLIST = [
    "AAPL", "NVDA", "MSFT", "AMZN", "TSLA",
    "VOO", "GLD", "NESN.SW", "NOVN.SW", "ROG.SW",
]


@st.cache_data(ttl=55, show_spinner=False)
def fetch_ticker_data(tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Download 1 year of daily bars for all tickers in one batched call."""
    if not tickers:
        return {}
    raw = yf.download(tickers, period="1y", interval="1d", group_by="ticker", auto_adjust=True, progress=False)
    out: dict[str, pd.DataFrame] = {}
    for t in tickers:
        try:
            df = raw[t] if len(tickers) > 1 else raw
            df = df.dropna(subset=["Close"])
            if len(df) >= 20:
                out[t] = df
        except Exception:
            continue
    return out


def compute_signal(df: pd.DataFrame) -> dict:
    """Rule-based Buy / Sell / Don't Touch signal using Trend, RSI(14), and Volatility."""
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

    if vol_30d > 0.45:
        signal, css, reason = "DON'T TOUCH", "badge-hold", f"High volatility ({vol_30d:.0%}/yr) — too bumpy for calm investing."
    elif rsi > 72:
        signal, css, reason = "SELL / TRIM", "badge-sell", f"Overheated momentum (RSI {rsi:.0f}) — consider taking partial profits."
    elif price < sma50 and price < sma200 and rsi < 45:
        signal, css, reason = "SELL / TRIM", "badge-sell", f"Below 50 & 200-day trend (RSI {rsi:.0f}) — weak momentum."
    elif price > sma50 and 35 <= rsi <= 68:
        signal, css, reason = "BUY", "badge-buy", f"Healthy uptrend above 50-day avg (RSI {rsi:.0f}, vol {vol_30d:.0%})."
    else:
        signal, css, reason = "DON'T TOUCH", "badge-hold", f"Sideways / mixed trend (RSI {rsi:.0f}) — wait for a clearer setup."

    return {
        "price": price,
        "day_chg": day_chg,
        "rsi": rsi,
        "sma50": sma50,
        "vol_30d": vol_30d,
        "signal": signal,
        "css": css,
        "reason": reason,
        "series": close,
    }


def sparkline_chart(ticker: str, info: dict) -> go.Figure:
    s = info["series"].tail(90)
    color = "#1B4332" if info["day_chg"] >= 0 else "#9B2226"
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=s.index, y=s.values, mode="lines", name=ticker,
        line=dict(color=color, width=2.2),
        fill="tozeroy",
        fillcolor="rgba(27,67,50,0.08)" if info["day_chg"] >= 0 else "rgba(155,34,38,0.08)",
    ))
    fig.add_trace(go.Scatter(
        x=s.index, y=s.rolling(50).mean(), mode="lines", name="50-Day Avg",
        line=dict(color="#8C6D1F", width=1.4, dash="dot"),
    ))
    fig.update_layout(
        title=dict(text=f"{ticker} · 90-Day Price & Trend", font=dict(family="Newsreader, Georgia, serif", size=19)),
        height=340,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(t=55, b=20, l=20, r=20),
        xaxis=dict(showgrid=False, linecolor="#E5E2DC"),
        yaxis=dict(gridcolor="#F0EDE6"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def main() -> None:
    with st.sidebar:
        st.page_link("app.py", label="Portfolio", icon=":material/account_balance:")
        st.page_link("pages/1_Live_Market_Ticker.py", label="Market Pulse", icon=":material/show_chart:")
        st.divider()
        if st.button("Reset Watchlist", use_container_width=True):
            st.session_state["watchlist"] = DEFAULT_WATCHLIST.copy()
            st.rerun()

    st.title("Market Pulse")
    st.caption("Swissquote & Robinhood-inspired watchlist · Rule-based Buy / Sell / Don't Touch signals updated live.")

    if "watchlist" not in st.session_state:
        st.session_state["watchlist"] = DEFAULT_WATCHLIST.copy()

    c1, c2, c3 = st.columns([2.2, 1.2, 1.0])
    with c1:
        new_ticker = st.text_input(
            "Add ticker (e.g., UBSG.SW, META, SPY)",
            placeholder="Type symbol and press Enter",
            label_visibility="collapsed",
        ).strip().upper()
        if new_ticker and new_ticker not in st.session_state["watchlist"]:
            st.session_state["watchlist"].insert(0, new_ticker)
    with c2:
        signal_filter = st.selectbox("Filter signal", ["All Signals", "BUY", "SELL / TRIM", "DON'T TOUCH"], label_visibility="collapsed")
    with c3:
        auto_refresh = st.toggle("Live Auto-Refresh (60s)", value=True)

    run_interval = 60 if auto_refresh else None

    @st.fragment(run_every=run_interval)
    def render_live_board() -> None:
        tickers = st.session_state["watchlist"]
        data = fetch_ticker_data(tickers)
        if not data:
            st.warning("Could not load quotes right now. Try refreshing in a moment.")
            return

        results = {t: compute_signal(df) for t, df in data.items()}
        st.caption(f"Last updated: **{datetime.now().strftime('%H:%M:%S')}** · Showing {len(results)} symbols (US & SIX Swiss Exchange)")

        shown = [
            (t, info) for t, info in results.items()
            if signal_filter == "All Signals" or info["signal"] == signal_filter
        ]
        cols = st.columns(3, gap="medium")
        for idx, (t, info) in enumerate(shown):
            chg_cls = "chg-up" if info["day_chg"] >= 0 else "chg-dn"
            arrow = "▲" if info["day_chg"] >= 0 else "▼"
            curr = "CHF " if t.endswith(".SW") else "$"
            with cols[idx % 3]:
                st.markdown(
                    f"""
                    <div class="ticker-card">
                      <div class="ticker-top">
                        <span class="ticker-sym">{t}</span>
                        <span class="badge {info['css']}">{info['signal']}</span>
                      </div>
                      <div class="ticker-price">{curr}{info['price']:,.2f}</div>
                      <div class="{chg_cls}">{arrow} {info['day_chg']:+.2%} today</div>
                      <div class="reason-txt">{info['reason']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.divider()
        st.subheader("Stock Inspector")
        pick = st.selectbox("Select a stock to inspect its 90-day chart & indicators", list(results.keys()))
        info = results[pick]
        m1, m2, m3, m4 = st.columns(4)
        curr = "CHF " if pick.endswith(".SW") else "$"
        m1.metric("Signal", info["signal"])
        m2.metric("Latest Price", f"{curr}{info['price']:,.2f}", f"{info['day_chg']:+.2%}")
        m3.metric("14-Day RSI", f"{info['rsi']:.1f}", help="Below 30 = oversold, above 70 = overheated.")
        m4.metric("30-Day Volatility", f"{info['vol_30d']:.1%}", help="Annualized price swing over the last 30 trading days.")

        with st.container(border=True):
            st.plotly_chart(sparkline_chart(pick, info), use_container_width=True, config={"displayModeBar": False})

    render_live_board()

    st.caption(
        "**Educational Notice:** Buy / Sell / Don't Touch badges are automated technical indicators (RSI, moving averages, volatility) "
        "for educational exploration only and are not financial advice."
    )


main()
