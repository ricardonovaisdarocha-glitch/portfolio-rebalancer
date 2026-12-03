"""Drift Monitor: which holdings drifted from their targets, and the exact trades to restore them."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src import page_tools as pt
from src.page_ui import AFTER_C, BEFORE_C, bars, context, footer, hero, money, pct, setup, show, tx


def main() -> None:
    offline = setup("drift_title", "🧭")
    hero(tx("drift_kicker"), tx("drift_title"), tx("drift_sub"))
    ctx = context(offline)
    if ctx is None:
        footer()
        return
    ss = st.session_state

    app_targets = pt.align_targets(ctx.tickers, ss.get("holdings"))
    base = app_targets if app_targets is not None else ctx.w
    if app_targets is None:
        st.caption(tx("drift_no_targets"))

    # Editable targets. The input frame only changes when the source targets change, so edits survive reruns.
    sig = (tuple(ctx.tickers), tuple(np.round(base, 4)))
    if ss.get("_drift_sig") != sig:
        ss["_drift_sig"] = sig
        ss["_drift_df"] = pd.DataFrame({"Ticker": ctx.tickers, "Target %": np.round(base * 100, 2)})
        ss["_drift_ver"] = ss.get("_drift_ver", 0) + 1
    with st.expander(tx("drift_edit")):
        st.caption(tx("drift_edit_help"))
        edited = st.data_editor(
            ss["_drift_df"],
            key=f"drift_editor_{ss['_drift_ver']}",
            hide_index=True,
            width="stretch",
            disabled=["Ticker"],
            column_config={
                "Target %": st.column_config.NumberColumn(
                    "Target %", min_value=0.0, max_value=100.0, step=0.5, format="%.1f"
                )
            },
        )
    w_tgt = pt.normalize(pd.to_numeric(edited["Target %"], errors="coerce").to_numpy(dtype=float))
    if w_tgt is None:
        w_tgt = base

    c1, c2, c3 = st.columns([1.4, 1, 1], vertical_alignment="bottom")
    source = c1.radio(tx("drift_source"), ["hold", "past"], format_func=lambda k: tx(f"drift_src_{k}"), key="drift_source")
    threshold = c2.slider(tx("drift_threshold"), 1.0, 20.0, 5.0, 0.5, key="drift_threshold", help=tx("drift_threshold_help"))
    if source == "past":
        months = c3.slider(tx("drift_months"), 1, 24, 12, key="drift_months")
        w_cur = pt.drifted_weights(w_tgt, ctx.md.returns, months * 21)
    else:
        w_cur = ctx.w

    df = pt.drift_table(ctx.tickers, ctx.names, w_cur, w_tgt, threshold, ctx.total_usd)
    n_out = int((df["status"] != "ok").sum())
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(tx("drift_max"), f"{df['drift_pp'].abs().max():.1f} pp")
    k2.metric(tx("drift_out"), f"{n_out} / {len(df)}")
    k3.metric(tx("drift_status"), tx("drift_yes") if n_out else tx("drift_no"))
    k4.metric(
        tx("drift_turnover"),
        pct(pt.restore_turnover(w_cur, w_tgt)),
        f"{money(ctx.total_usd * pt.restore_turnover(w_cur, w_tgt), ctx.currency)}",
        delta_color="off",
    )

    order = np.argsort(-np.maximum(w_cur, w_tgt))
    keep = [i for i in order if max(w_cur[i], w_tgt[i]) > 5e-4]
    show(
        bars(
            tx("drift_chart"),
            [ctx.tickers[i] for i in keep],
            [
                (tx("drift_current"), [float(w_cur[i]) for i in keep], BEFORE_C),
                (tx("drift_target"), [float(w_tgt[i]) for i in keep], AFTER_C),
            ],
        )
    )

    badge = {
        "over": f"▲ {tx('drift_over')}",
        "under": f"▼ {tx('drift_under')}",
        "ok": f"• {tx('drift_ok')}",
    }
    view = pd.DataFrame(
        {
            tx("pg_holding"): df["ticker"],
            tx("drift_target"): df["target"].map(pct),
            tx("drift_current"): df["current"].map(pct),
            tx("drift_drift"): df["drift_pp"].map(lambda x: f"{x:+.1f}"),
            tx("drift_state"): df["status"].map(badge),
            tx("drift_trade"): df["trade_usd"].map(lambda x: money(x, ctx.currency, cents=ctx.total_usd < 1_000)),
        }
    )
    st.dataframe(view, hide_index=True, width="stretch")
    st.caption(tx("drift_note"))

    st.subheader(tx("drift_class"))
    g = pt.group_drift(ctx.classes, w_cur, w_tgt)
    show(
        bars(
            tx("drift_class"),
            g["label"].tolist(),
            [
                (tx("drift_current"), g["current"].tolist(), BEFORE_C),
                (tx("drift_target"), g["target"].tolist(), AFTER_C),
            ],
        )
    )
    st.info(tx("drift_next"))
    footer()


main()
```[cite: 9]

### Roadmap From Here (Next Items in Order)
1. **Translation consistency (`i18n.py` + `page_text.py`):** Make sure every label across all pages resolves cleanly in `EN`, `DE`, `FR`, and `PT` without missing keys or mixed helpers[cite: 13, 14].
2. **Streamlit compatibility & edge cases:** Check `width="stretch"` vs. `use_container_width=True` and any edge cases when switching between the original pages and the new 4–7 subpages[cite: 9, 10, 11, 12, 16].
3. **Tests (`pytest`):** Run `test_page_tools.py` to confirm all pure helper functions pass after edits[cite: 15, 18].

Ready for **Step 2** (translation consistency across `i18n.py` and `page_text.py`), or did you spot anything else on Drift Monitor?
