"""Risk Lab: what-if stress tests plus the worst days and months in the real price history."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import page_tools as pt
from src.optimizer import compute_metrics
from src.page_ui import BAD_C, GOOD_C, INK, INK_MUTED, context, footer, hero, money, pct, setup, show, tx

SCENARIO_KEYS = [*pt.SCENARIOS, "custom"]


def main() -> None:
    offline = setup("risk_title", "🛡️")
    hero(tx("risk_kicker"), tx("risk_title"), tx("risk_sub"))
    ctx = context(offline)
    if ctx is None:
        footer()
        return

    sel = st.selectbox(tx("risk_scn"), SCENARIO_KEYS, format_func=lambda k: tx(f"scn_{k}"), key="risk_scenario")
    custom: dict[str, float] = {}
    with st.expander(tx("risk_custom"), expanded=sel == "custom"):
        cols = st.columns(3)
        for i, sector in enumerate(sorted(set(ctx.sectors))):
            custom[sector] = cols[i % 3].slider(sector, -60, 40, 0, 1, key=f"risk_shock_{sector}") / 100.0

    shocks = pt.scenario_shocks(sel, ctx.classes, ctx.sectors, custom)
    total, contrib = pt.portfolio_impact(ctx.w, shocks)
    worst = int(np.argmin(contrib))
    k1, k2, k3 = st.columns(3)
    k1.metric(tx("risk_change"), pct(total, signed=True), delta_color="off")
    k2.metric(tx("risk_change_usd"), money(total * ctx.total_usd, ctx.currency), delta_color="off")
    k3.metric(tx("risk_hardest"), ctx.tickers[worst], pct(float(contrib[worst]), signed=True), delta_color="off")

    allres = {k: pt.portfolio_impact(ctx.w, pt.scenario_shocks(k, ctx.classes, ctx.sectors, custom))[0] for k in SCENARIO_KEYS}
    fig = go.Figure(
        go.Bar(
            x=[allres[k] for k in SCENARIO_KEYS],
            y=[tx(f"scn_{k}") for k in SCENARIO_KEYS],
            orientation="h",
            marker_color=[BAD_C if allres[k] < 0 else GOOD_C for k in SCENARIO_KEYS],
            hovertemplate="%{y}: %{x:+.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=tx("risk_compare"), x=0, font=dict(size=15, color=INK)),
        height=300,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=56, b=24, l=8, r=12),
        font=dict(size=12, color=INK_MUTED),
        xaxis=dict(tickformat=".0%", gridcolor="rgba(0,0,0,0.07)", zerolinecolor="rgba(0,0,0,0.2)"),
        yaxis=dict(autorange="reversed", automargin=True),
    )
    show(fig)

    st.subheader(tx("risk_contrib"))
    top = np.argsort(-np.abs(contrib))[:6]
    st.dataframe(
        pd.DataFrame(
            {
                tx("pg_holding"): [ctx.tickers[i] for i in top],
                "%": [pct(float(ctx.w[i])) for i in top],
                tx("risk_change"): [pct(float(shocks[i]), signed=True, digits=0) for i in top],
                "→": [pct(float(contrib[i]), signed=True, digits=2) for i in top],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(tx("risk_note"))

    st.subheader(tx("risk_hist"))
    win = pt.worst_windows(ctx.md.returns, ctx.w)
    cols = st.columns(4)
    for col, (k, label) in zip(cols[:3], ((1, "risk_w1"), (5, "risk_w5"), (21, "risk_w21"))):
        if k in win:
            r, end = win[k]
            col.metric(tx(label), pct(r, signed=True, digits=2), f"{tx('risk_on')} {pd.Timestamp(end):%d.%m.%Y}", delta_color="off")
    m = compute_metrics(ctx.w, ctx.md, ctx.portfolio)
    cols[3].metric(tx("risk_var"), f"-{m.var_95:.2%} / -{m.cvar_95:.2%}", help=tx("risk_var_help"), delta_color="off")
    footer()


main()
