"""Scenario Compare: the same rules solved with three risk settings, side by side."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import page_tools as pt
from src.optimizer import compute_metrics, transaction_cost_usd
from src.page_ui import AFTER_C, BEFORE_C, INK, INK_MUTED, _market, bars, context, footer, hero, money, pct, setup, show, tx

PROFILE_COLORS = {"today": BEFORE_C, "calm": "#4F7CAC", "balanced": AFTER_C, "growth": "#C8873E"}


@st.cache_data(ttl=600, show_spinner=False, max_entries=24)
def _run(raw: str, offline: bool, w: tuple, sector: str | None, cap: float, turn: float, pos: float, bps: float):
    pf, md = _market(raw, offline)
    return pt.compare_profiles(pf, md, np.array(w), sector, cap, turn, pos, bps)


def main() -> None:
    offline = setup("cmp_title", "⚖️")
    hero(tx("cmp_kicker"), tx("cmp_title"), tx("cmp_sub"))
    ctx = context(offline)
    if ctx is None:
        footer()
        return

    sectors = sorted(set(ctx.sectors))
    options = [None, *sectors]
    c1, c2, c3, c4, c5 = st.columns([1.4, 1, 1, 1, 1])
    sector = c1.selectbox(
        tx("cmp_sector"),
        options,
        index=options.index("Technology") if "Technology" in sectors else 0,
        format_func=lambda s: tx("cmp_none") if s is None else s,
        key="cmp_sector_sel",
    )
    cap = c2.slider(tx("cmp_cap"), 5, 60, 25, 1, disabled=sector is None, key="cmp_cap_val") / 100.0
    turn = c3.slider(tx("cmp_turn"), 5, 100, 30, 5, key="cmp_turn_val") / 100.0
    pos = c4.slider(tx("cmp_pos"), 5, 50, 25, 1, key="cmp_pos_val") / 100.0
    bps = c5.number_input("bps", 0.0, 200.0, 10.0, 1.0, key="cmp_bps", help="10 bps = 0.10% per buy and per sell")

    try:
        with st.spinner("…"):
            _w0, res = _run(ctx.raw, ctx.offline, tuple(np.round(ctx.w, 6)), sector, cap, turn, pos, bps)
    except Exception as e:
        st.error(f"{tx('cmp_run_err')}: {e}")
        footer()
        return

    names = {"today": tx("cmp_today"), "calm": tx("cmp_calm"), "balanced": tx("cmp_balanced"), "growth": tx("cmp_growth")}
    bad = [names[k] for k, r in res.items() if r.status != "OPTIMAL"]
    ok = {k: r for k, r in res.items() if r.status == "OPTIMAL"}
    if bad:
        st.warning(f"{tx('cmp_infeasible')}: {', '.join(bad)}")
        first = next(r for r in res.values() if r.status != "OPTIMAL")
        with st.expander("Details"):
            st.write(first.infeasibility_reason)
    if not ok:
        footer()
        return

    today = compute_metrics(ctx.w, ctx.md, ctx.portfolio)
    cols = {"today": today, **{k: r.post_metrics for k, r in ok.items()}}

    def fees(r) -> str:
        return money(transaction_cost_usd(2 * r.one_way_turnover * ctx.total_usd, bps), ctx.currency, cents=True)

    def row(label, today_val="-", prof=lambda k, r, m: "-"):
        return {"": label, names["today"]: today_val, **{names[k]: (prof(k, ok[k], cols[k]) if k in ok else "-") for k in res}}

    table = pd.DataFrame(
        [
            row(tx("cmp_m_vol"), pct(today.annualized_volatility), lambda k, r, m: pct(m.annualized_volatility)),
            row(tx("cmp_m_ret"), pct(today.annualized_return), lambda k, r, m: pct(m.annualized_return)),
            row(tx("cmp_m_sharpe"), f"{today.sharpe_ratio:.2f}", lambda k, r, m: f"{m.sharpe_ratio:.2f}"),
            row(tx("cmp_m_top5"), pct(today.top_5_concentration), lambda k, r, m: pct(m.top_5_concentration)),
            row(tx("cmp_m_turn"), "-", lambda k, r, m: pct(r.one_way_turnover)),
            row(tx("cmp_m_fees"), "-", lambda k, r, m: fees(r)),
            row(tx("cmp_m_trades"), "-", lambda k, r, m: str(len(r.trades))),
        ]
    )
    st.dataframe(table, hide_index=True, width="stretch")

    fig = go.Figure()
    for k, m in cols.items():
        fig.add_trace(
            go.Scatter(
                x=[m.annualized_volatility],
                y=[m.annualized_return],
                mode="markers+text",
                text=[names[k]],
                textposition="top center",
                marker=dict(size=16, color=PROFILE_COLORS[k]),
                name=names[k],
                hovertemplate=names[k] + "<br>%{x:.1%} swing, %{y:.1%} return<extra></extra>",
            )
        )
    fig.update_layout(
        title=dict(text=tx("cmp_frontier"), x=0, font=dict(size=15, color=INK)),
        height=360,
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=56, b=40, l=8, r=12),
        font=dict(size=12, color=INK_MUTED),
        xaxis=dict(title=tx("cmp_m_vol"), tickformat=".0%", gridcolor="rgba(0,0,0,0.07)"),
        yaxis=dict(title=tx("cmp_m_ret"), tickformat=".0%", gridcolor="rgba(0,0,0,0.07)"),
    )
    show(fig)

    classes = sorted(today.asset_class_exposures)
    show(
        bars(
            tx("cmp_assets"),
            classes,
            [(names[k], [m.asset_class_exposures.get(c, 0.0) for c in classes], PROFILE_COLORS[k]) for k, m in cols.items()],
        )
    )
    st.caption(tx("cmp_note"))
    footer()


main()
