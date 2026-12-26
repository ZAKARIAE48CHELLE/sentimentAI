import math

import pandas as pd
import streamlit as st

from avis_ui.config import LABELS
from avis_ui.fmt import num
from avis_ui.session import call, fetch_bytes, is_admin
from avis_ui.widgets import api_errors, local_date

PAGE_SIZE = 20
PAGE, EXPORT = "history_page", "history_export"


def first_page() -> None:
    st.session_state[PAGE] = 1


def filters() -> dict:
    keep = {"persist_state": "session"}
    with st.form("history_filters"), st.container(horizontal=True, vertical_alignment="bottom"):
        params = {
            "label": st.selectbox("Classe", ["", *LABELS], format_func=lambda v: v or "Toutes", key="history_label", **keep),
            "source": st.text_input("Source", key="history_source", **keep),
            "date_from": st.date_input("Du", None, format="DD/MM/YYYY", key="history_from", **keep),
            "date_to": st.date_input("Au", None, format="DD/MM/YYYY", key="history_to", **keep),
            "job_id": st.text_input("Job", max_chars=36, key="history_job", **keep),
            "scope": "all" if is_admin() and st.checkbox("Tous les utilisateurs", key="history_all", **keep) else "mine",
        }
        st.form_submit_button("Appliquer", type="primary", on_click=first_page)
    return params


def export(params: dict) -> None:
    """Two steps: the file is only built when asked for, then offered while the filters stay the same."""
    with st.container(horizontal=True):
        if st.button("Préparer l'export CSV", icon=":material/table_view:"):
            with api_errors(), st.spinner("Préparation…"):
                st.session_state[EXPORT] = (params, fetch_bytes("/history/export", params={**params, "format": "csv"}))
        ready = st.session_state.get(EXPORT)
        if ready and ready[0] == params:
            st.download_button("Télécharger historique.csv", ready[1], "historique.csv", "text/csv", icon=":material/download:", on_click="ignore")


def table(items: list[dict]) -> None:
    rows = [{"Date": local_date(r["predicted_at"]), "Utilisateur": r["user"], "Texte": r["text"], "Source": r["source"] or "", "Produit": r["product"] or "",
             "Période": r["period_date"], "Classe": r["label"], "Confiance": r["confidence"],
             "Fiabilité": "⚠ faible" if r["low_confidence"] else "ok", "Modèle": r["model_version"]} for r in items]
    st.dataframe(pd.DataFrame(rows), hide_index=True, height="content", alt="Prédictions enregistrées, les plus récentes d'abord", column_config={
        "Texte": st.column_config.TextColumn(width="medium"), "Confiance": st.column_config.NumberColumn(format="percent")})


st.title("Historique")
st.caption("Toutes les prédictions enregistrées, filtrables et exportables.")
params = filters()
with api_errors():
    page = st.session_state.get(PAGE, 1)
    data = call("GET", "/history", params={**params, "page": page, "page_size": PAGE_SIZE})
    total = data["total"]
    if total and not data["items"]:  # rows disappeared since the last run
        first_page()
        st.rerun()
    if not total:
        st.info("Aucune prédiction ne correspond à ces filtres.")
    else:
        first = (page - 1) * PAGE_SIZE + 1
        st.caption(f"{num(total)} résultat{'s' if total > 1 else ''} · {num(first)}–{num(first + len(data['items']) - 1)} affichés")
        table(data["items"])
        st.pagination(math.ceil(total / PAGE_SIZE), key=PAGE, persist_state="session")
        export(params)
