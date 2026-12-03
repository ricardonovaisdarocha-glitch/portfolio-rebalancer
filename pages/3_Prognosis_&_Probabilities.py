"""Prognosis & Return Probabilities (1-to-15-Year Monte Carlo Fan & Goal Odds)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data import Portfolio, load_market_data, synthetic_market_data
from src.i18n import get_lang, render_sidebar_header, t
from src.optimizer import compute_metrics, current_weights

st.set_page_config(
    page_title="Prognosis & Return Probabilities",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PORTFOLIO = ROOT_DIR / "data" / "default_portfolio.json"
PRIMARY, PRIMARY_HOVER, POSITIVE_GREEN = "#1B4332", "#2D6A4F", "#40916C"
INK, INK_MUTED, LINE = "#111111", "#5E5E5A", "#E3DFD6"

FX_FROM_USD = {"USD": 1.0, "CHF": 0.88, "EUR": 0.92}
CURRENCY_PREFIX = {"USD": "$", "CHF": "CHF ", "EUR": "€"}

PROG_TEXT = {
    "EN": {
        "years": "yrs",
        "put_in": "Total put in",
        "fan_title": "Simulated Wealth Fan (10th · 25th · Median · 75th · 90th Percentile)",
        "median_lbl": "Median (50th pct)",
        "band_50": "25th–75th pct",
        "band_80": "10th–90th pct",
        "contrib_lbl": "Total contributions",
        "assump_note": "Based on your active portfolio mix ({ret:+.1%}/yr expected return, {vol:.1%}/yr volatility · {src}).",
        "sim_err": "Unable to load portfolio market statistics right now.",
        "post_toggle": "Simulate Post-Trade Rebalanced Mix (from Portfolio plan)",
    },
    "DE": {
        "years": "J.",
        "put_in": "Einzahlungen gesamt",
        "fan_title": "Simulierte Vermögens-Bandbreite (10. · 25. · Median · 75. · 90. Perzentil)",
        "median_lbl": "Median (50. Perzentil)",
        "band_50": "25.–75. Perzentil",
        "band_80": "10.–90. Perzentil",
        "contrib_lbl": "Eingezahltes Kapital",
        "assump_note": "Auf Basis deines aktiven Mixes ({ret:+.1%}/J. erwartete Rendite, {vol:.1%}/J. Schwankung · {src}).",
        "sim_err": "Portfoliodaten konnten gerade nicht geladen werden.",
        "post_toggle": "Rebalancierten Mix nach Plan simulieren (aus Portfolio)",
    },
    "FR": {
        "years": "ans",
        "put_in": "Apports totaux",
        "fan_title": "Éventail de Patrimoine Simulé (10e · 25e · Médiane · 75e · 90e Percentile)",
        "median_lbl": "Médiane (50e pct)",
        "band_50": "25e–75e pct",
        "band_80": "10e–90e pct",
        "contrib_lbl": "Apports cumulés",
        "assump_note": "Basé sur votre mix actif ({ret:+.1%}/an rendement attendu, {vol:.1%}/an volatilité · {src}).",
        "sim_err": "Impossible de charger les statistiques du portefeuille.",
        "post_toggle": "Simuler le mix rééquilibré après plan (depuis Portefeuille)",
    },
    "PT": {
        "years": "anos",
        "put_in": "Total investido",
        "fan_title": "Projeção de Patrimônio (10º · 25º · Mediana · 75º · 90º Percentil)",
        "median_lbl": "Mediana (50º pct)",
        "band_50": "25º–75º pct",
        "band_80": "10º–90º pct",
        "contrib_lbl": "Aportes acumulados",
        "assump_note": "Com base no seu mix ativo ({ret:+.1%}/ano retorno esperado, {vol:.1%}/ano volatilidade · {src}).",
        "sim_err": "Não foi possível carregar as estatísticas do portfólio agora.",
        "post_toggle": "Simular mix pós-rebalanceamento (do plano do Portfólio)",
    },
}


def _prt(key: str) -> str:
    lang = get_lang()
    return PROG_TEXT.get(lang, PROG_TEXT["EN"]).get(key, PROG_TEXT["EN"][key])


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
  div[data-testid="stMetricValue"] {{ font-size: 1.38rem; font-weight: 650; font-variant-numeric: tabular-nums; }}
  section[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
</style>
"""


def _money(val_ccy: float, ccy: str) -> str:
    prefix = CURRENCY_PREFIX.get(ccy, "$")
    return f"{prefix}{val_ccy:,.0f}"


@st.cache_data(ttl=3600, show_spinner=False)
def _load_stats(universe_json: str, offline: bool):
    raw = json.loads(universe_json)
    pf = Portfolio(pd.DataFrame(raw["positions"]).set_index("ticker"), raw.get("benchmark", "VT"))
    md = synthetic_market_data(pf) if offline else load_market_data(pf)
    return pf, md


def simulate_paths(
    start_bal: float,
    monthly_add: float,
    years: int,
    ann_ret: float,
    ann_vol: float,
    n_sims: int = 2000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Monthly geometric Brownian motion with recurring monthly contributions."""
    rng = np.random.default_rng(seed)
    months = years * 12
    dt = 1.0 / 12.0
    mu_m = (ann_ret - 0.5 * ann_vol**2) * dt
    sig_m = ann_vol * np.sqrt(dt)

    shocks = rng.normal(mu_m, sig_m, size=(n_sims, months))
    growth = np.exp(shocks)

    paths = np.empty((n_sims, months + 1), dtype=float)
    paths[:, 0] = start_bal
    for m in range(months):
        paths[:, m + 1] = paths[:, m] * growth[:, m] + monthly_add

    contrib = start_bal + monthly_add * np.arange(months + 1, dtype=float)
    return paths, contrib


def build_fan_chart(paths: np.ndarray, contrib: np.ndarray, ccy: str) -> go.Figure:
    months = paths.shape[1] - 1
    x_yrs = np.arange(months + 1) / 12.0
    p10, p25, p50, p75, p90 = np.percentile(paths, [10, 25, 50, 75, 90], axis=0)
    prefix = CURRENCY_PREFIX.get(ccy, "$")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_yrs, y=p90, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=x_yrs,
            y=p10,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(64, 145, 108, 0.12)",
            name=_prt("band_80"),
            hoverinfo="skip",
        )
    )
    fig.add_trace(go.Scatter(x=x_yrs, y=p75, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=x_yrs,
            y=p25,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(27, 67, 50, 0.18)",
            name=_prt("band_50"),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_yrs,
            y=p50,
            mode="lines",
            name=_prt("median_lbl"),
            line=dict(color=PRIMARY, width=2.5),
            hovertemplate=f"Year %{{x:.1f}}<br><b>{prefix}%{{y:,.0f}}</b><extra>{_prt('median_lbl')}</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_yrs,
            y=contrib,
            mode="lines",
            name=_prt("contrib_lbl"),
            line=dict(color=INK_MUTED, width=1.5, dash="dot"),
            hovertemplate=f"{prefix}%{{y:,.0f}}<extra>{_prt('contrib_lbl')}</extra>",
        )
    )
    fig.update_layout(
        title=dict(text=_prt("fan_title"), x=0, font=dict(size=15, color=INK)),
        height=370,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=56, b=24, l=8, r=12),
        hovermode="x unified",
        font=dict(size=12, color=INK_MUTED),
        xaxis=dict(title=t("horizon_yrs"), gridcolor="rgba(0,0,0,0.06)"),
        yaxis=dict(tickprefix=prefix, gridcolor="rgba(0,0,0,0.07)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)

    with st.sidebar:
        render_sidebar_header(ROOT_DIR)

    st.markdown(f'<div class="top-kicker">{t("prog_kicker")}</div>', unsafe_allow_html=True)
    st.title(t("prog_title"))
    st.markdown(f'<p class="top-sub">{t("prog_sub")}</p>', unsafe_allow_html=True)
    st.markdown("")

    universe_json = st.session_state.get("custom_universe") or DEFAULT_PORTFOLIO.read_text()
    offline = bool(st.session_state.get("offline", False))
    ccy = str(st.session_state.get("currency", "USD"))
    fx = FX_FROM_USD.get(ccy, 1.0)

    try:
        pf, md = _load_stats(universe_json, offline)
    except Exception:
        st.error(_prt("sim_err"))
        return

    w_session = st.session_state.get("active_weights")
    if w_session is not None and len(w_session) == len(md.tickers):
        w = np.asarray(w_session, dtype=float)
        w = w / w.sum() if w.sum() > 0 else np.full(len(md.tickers), 1.0 / len(md.tickers))
    else:
        w, _ = current_weights(pf, md)

    plan = st.session_state.get("plan")
    if plan and plan.get("w_post") is not None and list(plan.get("tickers", [])) == list(md.tickers):
        use_post = st.toggle(_prt("post_toggle"), value=True, key="prog_use_post_plan")
        if use_post:
            w_post = np.asarray(plan["w_post"], dtype=float)
            if w_post.sum() > 0:
                w = w_post / w_post.sum()

    metrics = compute_metrics(w, md, pf)
    ann_ret = float(metrics.annualized_return)
    ann_vol = float(metrics.annualized_volatility)
    default_start = round(float(st.session_state.get("active_total_usd", 2500.0)) * fx, -1)

    with st.container(border=True):
        st.subheader(t("prog_assump"))
        c1, c2, c3, c4 = st.columns(4)
        start_bal = c1.number_input(
            f"{t('start_bal')} ({ccy})",
            min_value=0.0,
            max_value=50_000_000.0,
            value=max(default_start, 100.0),
            step=250.0,
        )
        monthly_add = c2.number_input(
            f"{t('monthly_add')} ({ccy})",
            min_value=0.0,
            max_value=500_000.0,
            value=250.0,
            step=50.0,
        )
        years = c3.slider(t("horizon_yrs"), min_value=1, max_value=15, value=7)
        goal_cagr = c4.slider(t("goal_cagr"), min_value=2.0, max_value=20.0, value=8.0, step=0.5) / 100.0

    paths, contrib = simulate_paths(start_bal, monthly_add, years, ann_ret, ann_vol)
    end_vals = paths[:, -1]
    total_put_in = float(contrib[-1])
    p10_end, p50_end, p90_end = np.percentile(end_vals, [10, 50, 90])
    odds_beat = float(np.mean(end_vals > total_put_in))

    r_m = (1.0 + goal_cagr) ** (1.0 / 12.0) - 1.0
    m_tot = years * 12
    goal_target = start_bal * ((1.0 + r_m) ** m_tot) + (
        monthly_add * (((1.0 + r_m) ** m_tot - 1.0) / r_m) if r_m > 0 else monthly_add * m_tot
    )
    odds_goal = float(np.mean(end_vals >= goal_target))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"{t('median_in')} {years} {_prt('years')}", _money(p50_end, ccy), f"{_prt('put_in')}: {_money(total_put_in, ccy)}", delta_color="off")
    k2.metric(t("range_10_90"), f"{_money(p10_end, ccy)} – {_money(p90_end, ccy)}", delta_color="off")
    k3.metric(t("odds_beat"), f"{odds_beat:.0%}", delta_color="off")
    k4.metric(f"{t('odds_goal')} ({goal_cagr:.1%})", f"{odds_goal:.0%}", _money(goal_target, ccy), delta_color="off")

    st.markdown("")
    st.plotly_chart(build_fan_chart(paths, contrib, ccy), width="stretch", config={"displayModeBar": False, "responsive": True})
    st.caption(_prt("assump_note").format(ret=ann_ret, vol=ann_vol, src=md.source))
    st.caption(f"**Note:** {t('disclaimer_short')}")


if __name__ == "__main__":
    main()
