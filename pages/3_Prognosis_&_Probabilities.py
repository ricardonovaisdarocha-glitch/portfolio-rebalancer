"""Prognosis & Return Probabilities (Monte Carlo Paths, Percentile Fan & Terminal Distribution)."""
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
PRIMARY, PRIMARY_HOVER, POSITIVE_GREEN, ACCENT_BLUE = "#1B4332", "#2D6A4F", "#40916C", "#2B6CB0"
INK, INK_MUTED, LINE = "#111111", "#5E5E5A", "#E3DFD6"

FX_FROM_USD = {"USD": 1.0, "CHF": 0.88, "EUR": 0.92}
CURRENCY_PREFIX = {"USD": "$", "CHF": "CHF ", "EUR": "€"}

REGIMES = {
    "base": {"ret_adj": 0.0, "vol_mult": 1.0},
    "conservative": {"ret_adj": -0.02, "vol_mult": 1.05},
    "choppy": {"ret_adj": -0.01, "vol_mult": 1.25},
}

PROG_TEXT = {
    "EN": {
        "years": "yrs",
        "put_in": "Total put in",
        "fan_title": "Stochastic Wealth Paths & Percentile Fan",
        "dist_title": "Terminal Wealth Distribution (End of Horizon)",
        "median_lbl": "Median (P50)",
        "band_50": "P25–P75 IQR",
        "band_80": "P10–P90 range",
        "sample_lbl": "Sample paths",
        "contrib_lbl": "Contributions",
        "goal_lbl": "Goal curve",
        "regime_lbl": "Regime",
        "reg_base": "Model baseline",
        "reg_conservative": "Conservative (-2%)",
        "reg_choppy": "Choppy (+25% vol)",
        "paths_lbl": "Paths",
        "med_dd": "Median max drawdown",
        "tail_dd": "P90 worst drawdown",
        "dist_x": "Ending portfolio value",
        "dist_y": "Simulated paths",
        "assump_note": "GBM simulation ({n_paths:,} paths, monthly steps) · Drift μ = {ret:+.1%}/yr, Vol σ = {vol:.1%}/yr ({src}).",
        "sim_err": "Unable to load portfolio market statistics right now.",
        "post_toggle": "Use Post-Trade Rebalanced Mix (from Portfolio plan)",
    },
    "DE": {
        "years": "J.",
        "put_in": "Einzahlungen gesamt",
        "fan_title": "Stochastische Pfade & Perzentil-Fächer",
        "dist_title": "Endvermögens-Verteilung am Horizontende",
        "median_lbl": "Median (P50)",
        "band_50": "P25–P75 Bereich",
        "band_80": "P10–P90 Spanne",
        "sample_lbl": "Beispielpfade",
        "contrib_lbl": "Einzahlungen",
        "goal_lbl": "Zielkurve",
        "regime_lbl": "Markt-Regime",
        "reg_base": "Modell-Basis",
        "reg_conservative": "Konservativ (-2 %)",
        "reg_choppy": "Unruhig (+25 % Vola)",
        "paths_lbl": "Pfade",
        "med_dd": "Median Max-Drawdown",
        "tail_dd": "P90 Max-Drawdown",
        "dist_x": "Endkapital",
        "dist_y": "Simulierte Pfade",
        "assump_note": "GBM-Simulation ({n_paths:,} Pfade, monatlich) · Drift μ = {ret:+.1%}/J., Vola σ = {vol:.1%}/J. ({src}).",
        "sim_err": "Portfoliodaten konnten gerade nicht geladen werden.",
        "post_toggle": "Rebalancierten Mix nach Plan nutzen (aus Portfolio)",
    },
    "FR": {
        "years": "ans",
        "put_in": "Apports totaux",
        "fan_title": "Trajectoires Stochastiques & Éventail de Percentiles",
        "dist_title": "Distribution du Capital Final",
        "median_lbl": "Médiane (P50)",
        "band_50": "Intervalle P25–P75",
        "band_80": "Fourchette P10–P90",
        "sample_lbl": "Trajectoires types",
        "contrib_lbl": "Apports",
        "goal_lbl": "Courbe objectif",
        "regime_lbl": "Régime",
        "reg_base": "Base du modèle",
        "reg_conservative": "Conservateur (-2 %)",
        "reg_choppy": "Agité (+25 % vol.)",
        "paths_lbl": "Trajectoires",
        "med_dd": "Drawdown max médian",
        "tail_dd": "Pire baisse (P90)",
        "dist_x": "Valeur finale",
        "dist_y": "Trajectoires simulées",
        "assump_note": "Simulation GBM ({n_paths:,} trajectoires, pas mensuels) · Dérive μ = {ret:+.1%}/an, Vol σ = {vol:.1%}/an ({src}).",
        "sim_err": "Impossible de charger les statistiques du portefeuille.",
        "post_toggle": "Utiliser le mix rééquilibré après plan (depuis Portefeuille)",
    },
    "PT": {
        "years": "anos",
        "put_in": "Total investido",
        "fan_title": "Trajetórias Estocásticas & Leque de Percentis",
        "dist_title": "Distribuição do Patrimônio Final",
        "median_lbl": "Mediana (P50)",
        "band_50": "Faixa P25–P75",
        "band_80": "Intervalo P10–P90",
        "sample_lbl": "Trajetórias exemplo",
        "contrib_lbl": "Aportes",
        "goal_lbl": "Curva da meta",
        "regime_lbl": "Regime",
        "reg_base": "Base do modelo",
        "reg_conservative": "Conservador (-2%)",
        "reg_choppy": "Volátil (+25% vol.)",
        "paths_lbl": "Simulações",
        "med_dd": "Drawdown máx. mediano",
        "tail_dd": "Pior queda (P90)",
        "dist_x": "Patrimônio final",
        "dist_y": "Simulações",
        "assump_note": "Simulação GBM ({n_paths:,} caminhos, passos mensais) · Drift μ = {ret:+.1%}/ano, Vol σ = {vol:.1%}/ano ({src}).",
        "sim_err": "Não foi possível carregar as estatísticas do portfólio agora.",
        "post_toggle": "Usar mix pós-rebalanceamento (do plano do Portfólio)",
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

  /* Keep assumption labels compact so inputs, sliders, and selects align evenly */
  div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stWidgetLabel"] p {{
    font-size: 0.84rem;
    font-weight: 500;
    line-height: 1.25;
    margin-bottom: 2px;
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
    n_sims: int = 1000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Monthly GBM with recurring contributions; returns (paths, contrib_curve, max_drawdowns)."""
    rng = np.random.default_rng(seed)
    months = years * 12
    dt = 1.0 / 12.0
    mu_m = (ann_ret - 0.5 * ann_vol**2) * dt
    sig_m = ann_vol * np.sqrt(dt)

    growth = np.exp(rng.normal(mu_m, sig_m, size=(n_sims, months)))
    paths = np.empty((n_sims, months + 1), dtype=float)
    paths[:, 0] = start_bal
    for m in range(months):
        paths[:, m + 1] = paths[:, m] * growth[:, m] + monthly_add

    running_peak = np.maximum.accumulate(paths, axis=1)
    drawdowns = (paths - running_peak) / np.maximum(running_peak, 1e-9)
    max_dd = np.min(drawdowns, axis=1)

    contrib = start_bal + monthly_add * np.arange(months + 1, dtype=float)
    return paths, contrib, max_dd


def build_fan_chart(
    paths: np.ndarray,
    contrib: np.ndarray,
    goal_curve: np.ndarray,
    ccy: str,
) -> go.Figure:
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
            fillcolor="rgba(27, 67, 50, 0.20)",
            name=_prt("band_50"),
            hoverinfo="skip",
        )
    )

    sample_count = min(40, paths.shape[0])
    for idx in range(sample_count):
        fig.add_trace(
            go.Scatter(
                x=x_yrs,
                y=paths[idx],
                mode="lines",
                line=dict(color="rgba(43, 108, 176, 0.16)", width=1.1),
                name=_prt("sample_lbl") if idx == 0 else None,
                legendgroup="samples",
                showlegend=(idx == 0),
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=x_yrs,
            y=goal_curve,
            mode="lines",
            name=_prt("goal_lbl"),
            line=dict(color=POSITIVE_GREEN, width=1.8, dash="dash"),
            hovertemplate=f"{prefix}%{{y:,.0f}}<extra>{_prt('goal_lbl')}</extra>",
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
    fig.add_trace(
        go.Scatter(
            x=x_yrs,
            y=p50,
            mode="lines",
            name=_prt("median_lbl"),
            line=dict(color=PRIMARY, width=2.8),
            hovertemplate=f"Year %{{x:.1f}}<br><b>{prefix}%{{y:,.0f}}</b><extra>{_prt('median_lbl')}</extra>",
        )
    )
    fig.update_layout(
        title=dict(text=_prt("fan_title"), x=0, font=dict(size=15, color=INK)),
        height=390,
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


def build_terminal_dist_chart(end_vals: np.ndarray, goal_target: float, ccy: str) -> go.Figure:
    prefix = CURRENCY_PREFIX.get(ccy, "$")
    fig = go.Figure(
        go.Histogram(
            x=end_vals,
            nbinsx=32,
            marker_color=PRIMARY,
            opacity=0.82,
            hovertemplate=f"{prefix}%{{x:,.0f}}<br>%{{y}} paths<extra></extra>",
        )
    )
    fig.add_vline(
        x=goal_target,
        line_width=2,
        line_dash="dash",
        line_color=POSITIVE_GREEN,
        annotation_text=_prt("goal_lbl"),
        annotation_position="top right",
    )
    fig.update_layout(
        title=dict(text=_prt("dist_title"), x=0, font=dict(size=15, color=INK)),
        height=310,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=52, b=28, l=8, r=12),
        font=dict(size=12, color=INK_MUTED),
        xaxis=dict(title=_prt("dist_x"), tickprefix=prefix, gridcolor="rgba(0,0,0,0.06)"),
        yaxis=dict(title=_prt("dist_y"), gridcolor="rgba(0,0,0,0.07)"),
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
    raw_ret = float(metrics.annualized_return)
    raw_vol = float(metrics.annualized_volatility)
    default_start = round(float(st.session_state.get("active_total_usd", 2500.0)) * fx, -1)

    with st.container(border=True):
        st.subheader(t("prog_assump"))
        c1, c2, c3, c4, c5, c6 = st.columns([1.15, 1.15, 1.05, 1.05, 1.15, 0.95], vertical_alignment="bottom")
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
        regime_key = c5.selectbox(
            _prt("regime_lbl"),
            list(REGIMES.keys()),
            format_func=lambda k: _prt(f"reg_{k}"),
            key="prog_regime",
        )
        n_paths = c6.selectbox(_prt("paths_lbl"), [250, 1000, 2500], index=1, key="prog_n_paths")

    reg = REGIMES[regime_key]
    ann_ret = raw_ret + reg["ret_adj"]
    ann_vol = max(raw_vol * reg["vol_mult"], 0.01)

    paths, contrib, max_dd = simulate_paths(start_bal, monthly_add, years, ann_ret, ann_vol, n_sims=int(n_paths))
    end_vals = paths[:, -1]
    total_put_in = float(contrib[-1])
    p10_end, p50_end, p90_end = np.percentile(end_vals, [10, 50, 90])
    odds_beat = float(np.mean(end_vals > total_put_in))

    r_m = (1.0 + goal_cagr) ** (1.0 / 12.0) - 1.0
    m_tot = years * 12
    step_idx = np.arange(m_tot + 1, dtype=float)
    goal_curve = start_bal * ((1.0 + r_m) ** step_idx) + np.where(
        np.full_like(step_idx, r_m) > 0,
        monthly_add * (((1.0 + r_m) ** step_idx - 1.0) / max(r_m, 1e-12)),
        monthly_add * step_idx,
    )
    goal_target = float(goal_curve[-1])
    odds_goal = float(np.mean(end_vals >= goal_target))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        f"{t('median_in')} {years} {_prt('years')}",
        _money(p50_end, ccy),
        f"{_prt('put_in')}: {_money(total_put_in, ccy)}",
        delta_color="off",
    )
    k2.metric(t("range_10_90"), f"{_money(p10_end, ccy)} – {_money(p90_end, ccy)}", delta_color="off")
    k3.metric(t("odds_beat"), f"{odds_beat:.0%}", delta_color="off")
    k4.metric(f"{t('odds_goal')} ({goal_cagr:.1%})", f"{odds_goal:.0%}", _money(goal_target, ccy), delta_color="off")

    st.markdown("")
    st.plotly_chart(build_fan_chart(paths, contrib, goal_curve, ccy), width="stretch", config={"displayModeBar": False, "responsive": True})

    dd_med, dd_90 = np.percentile(max_dd, [50, 10])
    st.markdown("")
    left_dist, right_stats = st.columns([1.8, 1.0], gap="large")
    with left_dist:
        st.plotly_chart(
            build_terminal_dist_chart(end_vals, goal_target, ccy),
            width="stretch",
            config={"displayModeBar": False, "responsive": True},
        )
    with right_stats:
        st.markdown("")
        st.metric(_prt("med_dd"), f"{dd_med:.1%}", delta_color="off")
        st.markdown("")
        st.metric(_prt("tail_dd"), f"{dd_90:.1%}", delta_color="off")

    st.caption(_prt("assump_note").format(n_paths=int(n_paths), ret=ann_ret, vol=ann_vol, src=md.source))
    st.caption(f"**Note:** {t('disclaimer_short')}")


if __name__ == "__main__":
    main()
