"""Prognosis & Probabilities Subpage (Monte Carlo Wealth Ranges)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data import Portfolio, load_market_data, synthetic_market_data
from src.optimizer import compute_metrics, current_weights

st.set_page_config(
    page_title="Prognosis & Probabilities | Future Wealth Ranges",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500&family=Inter:wght@400;500;600&display=swap');
      html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
      h1, h2, h3 { font-family: 'Newsreader', Georgia, serif !important; font-weight: 500 !important; color: #111111; }
      .block-container { padding-top: 2.6rem; padding-bottom: 3rem; max-width: 1160px; }
      .prog-hero {
        background: linear-gradient(135deg, #132A1E 0%, #1B4332 60%, #24523E 100%);
        color: #FAF9F6; border-radius: 18px; padding: 24px 28px; margin-bottom: 1.2rem;
        border: 1px solid rgba(200, 169, 110, 0.25);
      }
      .prog-hero .kicker { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.14em; color: #C8A96E; font-weight: 600; margin-bottom: 4px; }
      .prog-hero h1 { color: #FAF9F6 !important; margin: 0 0 6px 0; font-size: clamp(1.6rem, 3vw, 2.15rem); }
      .prog-hero p { margin: 0; color: rgba(250, 249, 246, 0.9); font-size: 0.95rem; }
      section[data-testid="stSidebar"] { border-right: 1px solid #E5E2DC; }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PORTFOLIO = BASE_DIR / "data" / "default_portfolio.json"
FX_FROM_USD = {"USD": 1.0, "CHF": 0.88, "EUR": 0.92}
CURRENCY_PREFIX = {"USD": "$", "CHF": "CHF ", "EUR": "€"}


def _money(usd: float, currency: str) -> str:
    v = usd * FX_FROM_USD.get(currency, 1.0)
    sign = "-" if v < 0 else ""
    prefix = CURRENCY_PREFIX.get(currency, "$")
    return f"{sign}{prefix}{abs(v):,.0f}"


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


@st.cache_data(ttl=3600, show_spinner="Loading market data for simulation...")
def _get_market(raw_json: str, offline: bool):
    d = json.loads(raw_json)
    df = pd.DataFrame(d["positions"]).set_index("ticker")
    pf = Portfolio(df, d.get("benchmark", "VT"))
    md = synthetic_market_data(pf) if offline else load_market_data(pf)
    return pf, md


def _simulate_paths(
    start_usd: float,
    monthly_add_usd: float,
    ann_return: float,
    ann_vol: float,
    years: int,
    n_sims: int = 1500,
    seed: int = 42,
) -> np.ndarray:
    """Monthly geometric return paths with optional monthly contributions. Shape: (years+1, n_sims)."""
    rng = np.random.default_rng(seed)
    steps = years * 12
    dt = 1.0 / 12.0
    sigma = max(ann_vol, 0.01)
    drift = (ann_return - 0.5 * sigma * sigma) * dt
    vol_step = sigma * math.sqrt(dt)

    shocks = rng.normal(loc=drift, scale=vol_step, size=(steps, n_sims))
    growth = np.exp(shocks)

    bal = np.full(n_sims, float(start_usd))
    yearly = [bal.copy()]
    for m in range(steps):
        bal = bal * growth[m] + monthly_add_usd
        if (m + 1) % 12 == 0:
            yearly.append(bal.copy())
    return np.vstack(yearly)


def main() -> None:
    with st.sidebar:
        st.page_link("app.py", label="Portfolio", icon=":material/account_balance:")
        if (BASE_DIR / "pages" / "1_Live_Market_Ticker.py").exists():
            st.page_link("pages/1_Live_Market_Ticker.py", label="Market Pulse", icon=":material/show_chart:")
        if (BASE_DIR / "pages" / "2_Market_News.py").exists():
            st.page_link("pages/2_Market_News.py", label="Market News", icon=":material/newspaper:")
        st.page_link("pages/3_Prognosis_&_Probabilities.py", label="Prognosis & Odds", icon=":material/trending_up:")

    st.markdown(
        """
        <div class="prog-hero">
          <div class="kicker">Forward Scenarios & Probabilities</div>
          <h1>Prognosis & Return Probabilities</h1>
          <p>Explore plausible 1-to-10-year wealth ranges, upside vs. downside spreads, and odds of hitting a target return based on your mix's historical drift and volatility.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    currency = st.session_state.get("currency", "USD")
    offline = bool(st.session_state.get("offline", False))
    raw_json = st.session_state.get("custom_universe") or DEFAULT_PORTFOLIO.read_text()

    try:
        pf, md = _get_market(raw_json, offline)
    except Exception as e:
        st.error(f"Could not load market data: {e}")
        return

    w0_default, raw_total = current_weights(pf, md)
    if "active_weights" in st.session_state and len(st.session_state["active_weights"]) == len(md.tickers):
        w = np.array(st.session_state["active_weights"], dtype=float)
        w = w / w.sum() if w.sum() > 0 else w0_default
    else:
        w = w0_default

    default_start = float(st.session_state.get("active_total_usd", max(raw_total, 2_500.0)))
    m = compute_metrics(w, md, pf)

    with st.container(border=True):
        st.subheader("Adjust Scenario Assumptions")
        c1, c2, c3, c4 = st.columns(4)
        start_display = c1.number_input(
            f"Starting balance ({currency})",
            min_value=10.0,
            max_value=5_000_000.0,
            value=round(default_start * FX_FROM_USD.get(currency, 1.0), 2),
            step=100.0,
        )
        monthly_display = c2.number_input(
            f"Monthly contribution ({currency})",
            min_value=0.0,
            max_value=50_000.0,
            value=200.0,
            step=25.0,
        )
        horizon_yrs = c3.slider("Time horizon (years)", min_value=1, max_value=15, value=5, step=1)
        goal_cagr = c4.slider("Annualized return goal (%)", min_value=2.0, max_value=20.0, value=8.0, step=0.5) / 100.0

    start_usd = start_display / FX_FROM_USD.get(currency, 1.0)
    monthly_usd = monthly_display / FX_FROM_USD.get(currency, 1.0)

    exp_ret = float(m.annualized_return)
    ann_vol = float(m.annualized_volatility)
    paths = _simulate_paths(start_usd, monthly_usd, exp_ret, ann_vol, horizon_yrs)

    p10 = np.percentile(paths, 10, axis=1)
    p50 = np.percentile(paths, 50, axis=1)
    p90 = np.percentile(paths, 90, axis=1)
    contributed_usd = start_usd + monthly_usd * 12 * horizon_yrs
    end_vals = paths[-1]
    prob_beat_contrib = float(np.mean(end_vals > contributed_usd))

    # Compounded target value with monthly additions approximation
    r_m = goal_cagr / 12.0
    n_m = horizon_yrs * 12
    if abs(r_m) < 1e-9:
        goal_val_usd = contributed_usd
    else:
        goal_val_usd = start_usd * ((1.0 + r_m) ** n_m) + monthly_usd * (((1.0 + r_m) ** n_m - 1.0) / r_m)
    prob_hit_goal = float(np.mean(end_vals >= goal_val_usd))

    # 1-year normal-approximation probability check
    z_1y = (goal_cagr - exp_ret) / max(ann_vol, 1e-6)
    prob_1y_goal = 1.0 - _norm_cdf(z_1y)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Median in {horizon_yrs} yr", _money(float(p50[-1]), currency), f"Total put in: {_money(contributed_usd, currency)}", delta_color="off")
    k2.metric("10th–90th pct range", f"{_money(float(p10[-1]), currency)} – {_money(float(p90[-1]), currency)}", "80% simulated band", delta_color="off")
    k3.metric(f"Odds > total put in ({horizon_yrs}y)", f"{prob_beat_contrib:.0%}", "Simulated paths", delta_color="off")
    k4.metric(f"Odds of {goal_cagr:.1%}/yr goal", f"{prob_hit_goal:.0%}", f"1-yr odds: {prob_1y_goal:.0%}", delta_color="off")

    years_axis = list(range(horizon_yrs + 1))
    fx = FX_FROM_USD.get(currency, 1.0)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=years_axis,
            y=p90 * fx,
            mode="lines",
            name="90th Percentile (Strong)",
            line=dict(color="#1B4332", width=1.5, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=years_axis,
            y=p10 * fx,
            mode="lines",
            name="10th Percentile (Rough)",
            line=dict(color="#9B2226", width=1.5, dash="dash"),
            fill="tonexty",
            fillcolor="rgba(27, 67, 50, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=years_axis,
            y=p50 * fx,
            mode="lines+markers",
            name="Median (50th Percentile)",
            line=dict(color="#111111", width=2.8),
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Simulated Wealth Range Over {horizon_yrs} Year(s) ({currency})",
            font=dict(family="Newsreader, Georgia, serif", size=18, color="#111111"),
        ),
        height=380,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        xaxis=dict(title="Years from now", dtick=1, showgrid=False, linecolor="#E5E2DC"),
        yaxis=dict(title=currency, gridcolor="#F0EDE6"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        margin=dict(t=64, b=36, l=16, r=16),
    )

    st.markdown("")
    with st.container(border=True):
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.caption(
        f"**Model inputs:** Historical annualized return estimate **{exp_ret:+.1%}** and annualized volatility **{ann_vol:.1%}** "
        f"across {len(md.tickers)} holdings (1,500 simulated paths). Past performance and normal-return simulations do not guarantee future results."
    )


main()
