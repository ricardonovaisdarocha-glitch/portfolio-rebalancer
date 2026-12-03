"""Fees & Tax: rough cost of acting on a plan, Swiss/EU tax presets, and break-even check."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src import page_tools as pt
from src.i18n import get_lang
from src.page_ui import context, footer, hero, money, pct, setup, tx

JURISDICTION_NOTES = {
    "EN": {
        "ch_preset": "Switzerland (0% Private Capital Gains · Stamp Duty Option)",
        "eu_preset": "EU / Germany / France (~25–30% Capital Gains Tax)",
        "custom_preset": "Custom Tax & Fee Assumptions",
        "stamp_lbl": "Include Swiss Stamp Duty (Umsatzabgabe: 0.075% CH / 0.15% Foreign)",
        "fx_lbl": "Live FX rate",
        "breakeven_hdr": "Rebalance Cost vs. 1-Year Risk/Return Benefit",
        "breakeven_ok": "Estimated annual risk-adjusted improvement ({benefit}) outweighs the one-off switching cost ({cost}).",
        "breakeven_wait": "One-off switching cost ({cost}) exceeds the estimated 1-year gain ({benefit}) — consider rebalancing via fresh cash inflows or dividends instead.",
        "ch_tip": "Swiss private investors generally pay 0% capital gains tax (unless classified as professional traders), while Swiss securities dealers charge 0.075% stamp duty on domestic and 0.15% on foreign securities.",
    },
    "DE": {
        "ch_preset": "Schweiz (0 % private Kapitalgewinne · Option Umsatzabgabe)",
        "eu_preset": "EU / Deutschland / Österreich (~25–27.5 % Kapitalertragsteuer)",
        "custom_preset": "Eigene Steuer- & Gebührensätze",
        "stamp_lbl": "Schweizer Umsatzabgabe einrechnen (0.075 % CH / 0.15 % Ausland)",
        "fx_lbl": "Live-Wechselkurs",
        "breakeven_hdr": "Umschichtungskosten vs. 1-Jahres-Nutzen",
        "breakeven_ok": "Die geschätzte jährliche Verbesserung ({benefit}) übersteigt die einmaligen Umschichtungskosten ({cost}).",
        "breakeven_wait": "Die einmaligen Umschichtungskosten ({cost}) liegen über dem geschätzten 1-Jahres-Vorteil ({benefit}) — Rebalancing über frische Einzahlungen oder Dividenden prüfen.",
        "ch_tip": "Privatanleger in der Schweiz zahlen in der Regel 0 % Kapitalgewinnsteuer (ausser gewerbsmässiger Wertschriftenhandel); über Schweizer Effektenhändler fällt jedoch die Umsatzabgabe an (0.075 % Inland / 0.15 % Ausland).",
    },
    "FR": {
        "ch_preset": "Suisse (0 % impôt sur gains privés · Option droit de timbre)",
        "eu_preset": "UE / France (~30 % PFU / Flat Tax)",
        "custom_preset": "Paramètres fiscaux personnalisés",
        "stamp_lbl": "Inclure le droit de timbre suisse (0.075 % CH / 0.15 % Étranger)",
        "fx_lbl": "Taux de change en direct",
        "breakeven_hdr": "Coût du rééquilibrage vs. Gain estimé sur 1 an",
        "breakeven_ok": "L'amélioration annuelle estimée ({benefit}) dépasse le coût ponctuel de transaction ({cost}).",
        "breakeven_wait": "Le coût ponctuel ({cost}) dépasse le gain estimé sur 1 an ({benefit}) — privilégiez le rééquilibrage via nouveaux apports ou dividendes.",
        "ch_tip": "Les investisseurs privés suisses sont généralement exonérés d'impôt sur les gains en capital privés, mais le droit de timbre fédéral (0.075 % Suisse / 0.15 % étranger) s'applique via un courtier suisse.",
    },
    "PT": {
        "ch_preset": "Suíça (0% mais-valias privadas · Opção imposto de selo)",
        "eu_preset": "UE / Portugal (~28% imposto sobre mais-valias)",
        "custom_preset": "Taxas e impostos personalizados",
        "stamp_lbl": "Incluir imposto de selo suíço (0.075% CH / 0.15% Estrangeiro)",
        "fx_lbl": "Câmbio ao vivo",
        "breakeven_hdr": "Custo de Rebalanceamento vs. Benefício em 1 Ano",
        "breakeven_ok": "A melhoria anual estimada ({benefit}) supera o custo único de troca ({cost}).",
        "breakeven_wait": "O custo único ({cost}) supera o ganho estimado em 1 ano ({benefit}) — considere rebalancear usando novos aportes ou dividendos.",
        "ch_tip": "Investidores privados na Suíça geralmente têm 0% de imposto sobre ganhos de capital privados, mas corretoras suíças cobram imposto de selo (0.075% títulos suíços / 0.15% estrangeiros).",
    },
}


def _jt(key: str) -> str:
    lang = get_lang()
    return JURISDICTION_NOTES.get(lang, JURISDICTION_NOTES["EN"]).get(key, JURISDICTION_NOTES["EN"][key])


def main() -> None:
    offline = setup("fee_title", "🧾")
    hero(tx("fee_kicker"), tx("fee_title"), tx("fee_sub"))
    ctx = context(offline)
    if ctx is None:
        footer()
        return
    ss = st.session_state
    ccy, fx = ctx.currency, ctx.fx

    if ccy != "USD":
        st.caption(f"{_jt('fx_lbl')}: **1 USD = {fx:.4f} {ccy}**")

    preset_keys = ["ch_preset", "eu_preset", "custom_preset"]
    default_idx = 0 if ccy == "CHF" else 1
    preset = st.radio(
        "Tax & Fee Profile",
        preset_keys,
        index=default_idx,
        horizontal=True,
        format_func=_jt,
        key="fee_jurisdiction_preset",
        label_visibility="collapsed",
    )

    c1, c2, c3 = st.columns(3)
    typical = c1.slider(tx("fee_gain"), -50, 200, 20, 5, key="fee_typical_gain", help=tx("fee_gain_help"))
    default_tax = 0 if preset == "ch_preset" else (26 if preset == "eu_preset" else 20)
    tax_rate = c2.slider(
        tx("fee_tax"),
        0,
        50,
        default_tax,
        1,
        disabled=preset in ("ch_preset", "eu_preset"),
        help=tx("fee_tax_help"),
    )
    bps = c3.number_input(tx("fee_bps"), 0.0, 200.0, 10.0, 1.0, key="fee_bps", help="10 bps = 0.10%")

    col_a, col_b = st.columns(2)
    reinvest = col_a.checkbox(tx("fee_reinvest"), value=True, key="fee_reinvest")
    ch_stamp = col_b.checkbox(_jt("stamp_lbl"), value=(preset == "ch_preset"), key="fee_ch_stamp")

    if preset == "ch_preset":
        st.info(_jt("ch_tip"))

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

    stamp_bps_vec = np.array([7.5 if tk.endswith(".SW") else 15.0 for tk in ctx.tickers], dtype=float) if ch_stamp else np.zeros(len(ctx.tickers))
    stamp_usd = float(np.sum(sell_usd * (stamp_bps_vec / 10_000.0)))
    if reinvest:
        stamp_usd *= 2.0

    out = pt.sale_costs(sell_usd, gain, float(tax_rate), float(bps), reinvest)
    total_fees_usd = float(out["fees"]) + stamp_usd
    total_cost_usd = float(out["total_cost"]) + stamp_usd

    if out["total_sold"] <= 0:
        st.info(tx("fee_none"))
        footer()
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(tx("fee_sold"), money(out["total_sold"], ccy, fx_override=fx), delta_color="off")
    k2.metric(tx("fee_fees"), money(total_fees_usd, ccy, cents=True, fx_override=fx), delta_color="off")
    k3.metric(tx("fee_tax_m"), money(out["tax"], ccy, cents=True, fx_override=fx), delta_color="off")
    share = total_cost_usd / ctx.total_usd if ctx.total_usd > 0 else 0.0
    k4.metric(tx("fee_total"), money(total_cost_usd, ccy, cents=True, fx_override=fx), f"{pct(share, digits=2)} {tx('fee_pct')}", delta_color="off")

    # Break-even comparison when an active rebalance plan exists
    if plan and getattr(plan.get("result"), "status", "") == "OPTIMAL":
        res = plan["result"]
        ret_gain_usd = max(res.post_metrics.annualized_return - res.pre_metrics.annualized_return, 0.0) * ctx.total_usd
        vol_drop_usd = max(res.pre_metrics.annualized_volatility - res.post_metrics.annualized_volatility, 0.0) * ctx.total_usd * 0.5
        est_benefit_usd = ret_gain_usd + vol_drop_usd
        st.markdown("")
        with st.container(border=True):
            st.markdown(f"**{_jt('breakeven_hdr')}**")
            msg_key = "breakeven_ok" if est_benefit_usd >= total_cost_usd else "breakeven_wait"
            st.write(
                _jt(msg_key).format(
                    benefit=money(est_benefit_usd, ccy, cents=True, fx_override=fx),
                    cost=money(total_cost_usd, ccy, cents=True, fx_override=fx),
                )
            )

    idx = [i for i in np.argsort(out["cost_per_100"]) if sell_usd[i] > 0]
    st.subheader(tx("fee_table"))
    st.dataframe(
        pd.DataFrame(
            {
                tx("pg_holding"): [ctx.tickers[i] for i in idx],
                tx("fee_col_sell"): [money(float(sell_usd[i]), ccy, cents=True, fx_override=fx) for i in idx],
                "Gain %": [f"{gain[i]:+.1f}" for i in idx],
                tx("fee_col_cost"): [money(float(out["cost_per_100"][i]), ccy, cents=True, fx_override=fx) for i in idx],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(tx("fee_note"))
    footer()


main()
