"""Fees & Tax: rough cost of acting on a plan, and which sales are cheapest."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src import page_tools as pt
from src.page_ui import context, footer, hero, money, pct, setup, tx


def main() -> None:
    offline = setup("fee_title", "🧾")
    hero(tx("fee_kicker"), tx("fee_title"), tx("fee_sub"))
    ctx = context(offline)
    if ctx is None:
        footer()
        return
    ss = st.session_state
    ccy, fx = ctx.currency, ctx.fx

    c1, c2, c3 = st.columns(3)
    typical = c1.slider(tx("fee_gain"), -50, 200, 20, 5, key="fee_typical_gain", help=tx("fee_gain_help"))
    tax_rate = c2.slider(tx("fee_tax"), 0, 50, 20, 1, key="fee_tax_rate", help=tx("fee_tax_help"))
    bps = c3.number_input(tx("fee_bps"), 0.0, 200.0, 10.0, 1.0, key="fee_bps", help="10 bps = 0.10%")
    reinvest = st.checkbox(tx("fee_reinvest"), value=True, key="fee_reinvest")

    plan = ss.get("plan")
    plan_sells: dict[str, float] = {}
    if plan and getattr(plan.get("result"), "status", "") == "OPTIMAL":
        plan_sells = {tr.ticker: float(tr.notional_usd) for tr in plan["result"].trades if tr.action == "SELL"}
    value_now = ctx.w * ctx.total_usd * fx
    sig = (tuple(ctx.tickers), tuple(sorted(plan_sells.items())), round(ctx.total_usd, 2), ccy)
    if ss.get("_fee_sig") != sig:
        ss["_fee_sig"] = sig
        ss["_fee_df"] = pd.DataFrame(
            {
                "Ticker": ctx.tickers,
                tx("fee_col_value"): np.round(value_now, 2),
                tx("fee_col_sell"): [round(plan_sells.get(tk, 0.0) * fx, 2) for tk in ctx.tickers],
                tx("fee_col_gain"): [None] * len(ctx.tickers),
            }
        )
        ss["_fee_ver"] = ss.get("_fee_ver", 0) + 1

    st.subheader(tx("fee_editor"))
    st.caption(tx("fee_from_plan") if plan_sells else tx("fee_no_plan"))
    edited = st.data_editor(
        ss["_fee_df"],
        key=f"fee_editor_{ss['_fee_ver']}",
        hide_index=True,
        width="stretch",
        disabled=["Ticker", tx("fee_col_value")],
        column_config={
            tx("fee_col_sell"): st.column_config.NumberColumn(min_value=0.0, step=10.0, format="%.2f"),
            tx("fee_col_value"): st.column_config.NumberColumn(format="%.2f"),
            tx("fee_col_gain"): st.column_config.NumberColumn(min_value=-99.0, max_value=10_000.0, step=1.0, format="%.1f"),
        },
    )

    sell_disp = np.nan_to_num(pd.to_numeric(edited[tx("fee_col_sell")], errors="coerce").to_numpy(dtype=float), nan=0.0)
    sell_disp = np.clip(sell_disp, 0.0, None)
    capped = np.minimum(sell_disp, value_now)
    if (capped < sell_disp - 1e-9).any():
        st.caption(tx("fee_capped"))
    own = pd.to_numeric(edited[tx("fee_col_gain")], errors="coerce").to_numpy(dtype=float)
    gain = np.where(np.isnan(own), float(typical), own)
    sell_usd = capped / fx
    out = pt.sale_costs(sell_usd, gain, float(tax_rate), float(bps), reinvest)

    if out["total_sold"] <= 0:
        st.info(tx("fee_none"))
        footer()
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(tx("fee_sold"), money(out["total_sold"], ccy), delta_color="off")
    k2.metric(tx("fee_fees"), money(out["fees"], ccy, cents=True), delta_color="off")
    k3.metric(tx("fee_tax_m"), money(out["tax"], ccy, cents=True), delta_color="off")
    share = out["total_cost"] / ctx.total_usd if ctx.total_usd > 0 else 0.0
    k4.metric(tx("fee_total"), money(out["total_cost"], ccy, cents=True), f"{pct(share, digits=2)} {tx('fee_pct')}", delta_color="off")

    idx = [i for i in np.argsort(out["cost_per_100"]) if sell_usd[i] > 0]
    st.subheader(tx("fee_table"))
    st.dataframe(
        pd.DataFrame(
            {
                tx("pg_holding"): [ctx.tickers[i] for i in idx],
                tx("fee_col_sell"): [money(float(sell_usd[i]), ccy, cents=True) for i in idx],
                "Gain %": [f"{gain[i]:+.1f}" for i in idx],
                tx("fee_col_cost"): [money(float(out["cost_per_100"][i]) / fx, ccy, cents=True) for i in idx],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(tx("fee_note"))
    footer()


main()
