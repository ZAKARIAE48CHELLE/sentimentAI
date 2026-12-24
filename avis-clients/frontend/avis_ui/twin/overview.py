"""Observed state and snapshot history."""
import streamlit as st

from avis_ui import charts
from avis_ui.config import LABELS
from avis_ui.fmt import dec, delta_pp, esc, num, pct, signed
from avis_ui.session import call
from avis_ui.widgets import OBSERVED, api_errors, chart, kpis, local_date, shares_table

UNIT = {"day": "jour", "week": "semaine", "month": "mois"}
HISTORY_LIMIT = 100


def render(scope: dict) -> None:
    with api_errors():
        _state(call("GET", "/digital-twin/state", params=scope))
    with api_errors():
        _history()


def _state(s: dict) -> None:
    quality, k = s["data_quality"], s["kpis"]
    with st.container(border=True):
        st.subheader("État observé")
        st.markdown(OBSERVED)
        span = f" · du {quality['earliest_review']} au {quality['latest_review']}" if quality["earliest_review"] else ""
        st.caption(f"Instantané {s['snapshot_id'] or '—'} · mis à jour {local_date(s['updated_at'])} · {num(s['total'])} avis{span}")
        for w in quality["warnings"]:
            st.warning(w)
        kpis([{"label": "Avis analysés", "value": num(s["total"]), "sub": f"{quality['periods']} période(s)"},
              {"label": "Indice de satisfaction", "value": signed(s["index"]), "sub": "% positifs − % négatifs"},
              *({"label": lab, "value": num(s["counts"][lab]), "spark": [p["counts"][lab] for p in s["by_period"]],
                 "sub": f"{pct(s['shares'][lab])} · IC 95 % \\[{dec(k['ci'][lab][0])} ; {dec(k['ci'][lab][1])}\\]"} for lab in LABELS)])
        models = ", ".join(f"{esc(m)} ({num(n)})" for m, n in k["models"].items()) or "—"
        st.caption(f"Confiance moyenne du classifieur {pct(100 * k['avg_confidence'])} · {num(k['low_confidence_count'])} avis à faible confiance "
                   f"({pct(k['low_confidence_share'])}) · modèle(s) : {models}. "
                   "Les parts sont des estimations issues du classifieur, pas des étiquettes humaines.")
        if s["by_period"]:
            st.markdown(f"**Avis par période ({UNIT[s['granularity']]}), empilés par classe**")
            chart(charts.stacked_periods([{"period": p["period"], **p["counts"]} for p in s["by_period"]]), height=280, key="twin_periods")
        shares_table("Par période", "Période", [(p["period"], p) for p in s["by_period"]])
        left, right = st.columns(2)
        with left:
            shares_table("Par source", "Source", list(s["by_source"].items()))
        with right:
            shares_table("Par produit", "Produit", list(s["by_product"].items()))


def _history() -> None:
    with st.container(border=True):
        st.subheader("Historique du jumeau")
        st.markdown(OBSERVED)
        st.caption("Un instantané est enregistré après chaque import ou classification validés ; chaque point est l'état cumulé à ce moment-là.")
        if st.button("Actualiser le jumeau maintenant", icon=":material/refresh:", key="twin_refresh"):
            call("POST", "/digital-twin/refresh")
            st.rerun()  # the observed state above shows the new snapshot
        items = {i["snapshot_id"]: i for i in call("GET", "/digital-twin/history", params={"limit": HISTORY_LIMIT})["items"]}
        if not items:
            st.info("Aucun instantané : importez des avis pour initialiser le jumeau.")
            return
        base = st.selectbox("Comparer l'état actuel à l'instantané", list(items), key="twin_base",
                            format_func=lambda i: f"#{i} — {local_date(items[i]['created_at'])} — {num(items[i]['total'])} avis")
        diff = call("GET", "/digital-twin/diff", params={"base_snapshot_id": base})
        changes = " · ".join(f"{lab} {delta_pp(diff['delta_pp'][lab])}" for lab in LABELS)
        st.markdown(f"Depuis l'instantané #{base} : **{signed(diff['added_reviews'])} avis** · indice {delta_pp(diff['index_delta'])} · {changes}")
        st.markdown("**Parts (%) de chaque instantané**")
        chart(charts.snapshot_shares(list(items.values())), height=260, key="twin_snapshots")
