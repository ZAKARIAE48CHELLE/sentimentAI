import pandas as pd
import streamlit as st

from avis_ui import charts
from avis_ui.config import GRANULARITIES, LABELS
from avis_ui.fmt import num, pct
from avis_ui.session import call
from avis_ui.widgets import api_errors, chart, kpis, percent_columns

OPTIONS = "stats_options"
UNIT = {"day": "jour", "week": "semaine", "month": "mois"}


def options_of(data: dict) -> dict:
    return {"sources": data["sources"], "models": data["model_versions"]}


def filters() -> dict:
    known = st.session_state.get(OPTIONS, {"sources": [], "models": []})
    keep = {"persist_state": "session"}
    with st.form("stats_filters"), st.container(horizontal=True, vertical_alignment="bottom"):
        params = {
            "date_from": st.date_input("Du", None, format="DD/MM/YYYY", key="stats_from", **keep),
            "date_to": st.date_input("Au", None, format="DD/MM/YYYY", key="stats_to", **keep),
            "source": st.selectbox("Source", ["", *known["sources"]], format_func=lambda v: v or "Toutes", key="stats_source", **keep),
            "label": st.selectbox("Classe", ["", *LABELS], format_func=lambda v: v or "Toutes", key="stats_label", **keep),
            "model_version": st.selectbox("Modèle", ["", *known["models"]], format_func=lambda v: v or "Tous", key="stats_model", **keep),
            "granularity": st.selectbox("Granularité", list(GRANULARITIES), format_func=GRANULARITIES.get, key="stats_granularity", **keep),
        }
        st.form_submit_button("Appliquer", type="primary")
    return params


def show_kpis(data: dict) -> None:
    series, total = data["timeseries"], data["total"]
    low = data["low_confidence_count"]
    kpis([{"label": "Total avis", "value": num(total), "sub": f"{num(len(series))} périodes", "spark": [r["total"] for r in series]},
          *({"label": lab, "value": num(data["counts"][lab]), "sub": f"{pct(data['shares'][lab])} du total", "spark": [r[lab] for r in series]}
            for lab in LABELS),
          {"label": "Confiance faible (< 55 %)", "value": num(low), "sub": f"{pct(100 * low / total if total else 0)} des avis"}])


def show_charts(data: dict, granularity: str) -> None:
    with st.card("Évolution dans le temps", caption=f"Avis par {UNIT[granularity]}, empilés par classe"):
        chart(charts.stacked_periods(data["timeseries"]), key="stats_time")
    left, right = st.columns(2)
    with left, st.card("Répartition des classes"):
        chart(charts.donut(data["counts"], data["shares"], data["total"]), key="stats_donut")
    with right, st.card("Par source"):
        chart(charts.grouped_sources(data["by_source"]), key="stats_sources")
    with st.card("Par modèle"):
        rows = [{"Version": m["model_version"], "Avis": m["total"], "Part": 100 * m["total"] / data["total"]} for m in data["by_model"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Avis classés par chaque modèle", column_config=percent_columns(["Part"]))


st.title("Statistiques")
st.caption("Répartition et évolution du sentiment sur les avis observés.")
with api_errors():
    if OPTIONS not in st.session_state:
        st.session_state[OPTIONS] = options_of(call("GET", "/sentiment/statistics"))
params = filters()
with api_errors():
    data = call("GET", "/sentiment/statistics", params=params)
    if options_of(data) != st.session_state.get(OPTIONS):  # a new source or model appeared: refresh the lists
        st.session_state[OPTIONS] = options_of(data)
        st.rerun()
    show_kpis(data)
    if data["total"]:
        show_charts(data, params["granularity"])
    else:
        st.info("Aucune donnée pour ces filtres.")
