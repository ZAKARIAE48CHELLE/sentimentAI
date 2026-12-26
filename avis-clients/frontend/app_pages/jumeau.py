import streamlit as st

from avis_ui.config import GRANULARITIES, MAX_META_CHARS
from avis_ui.twin import alerts, heatmap, overview, scenarios, simulate, trend

SECTIONS = {"overview": "Vue d'ensemble", "map": "Carte mondiale", "trend": "Tendance et projection", "alerts": "Alertes", "simulate": "Simulation", "scenarios": "Scénarios"}


def scope_filters() -> dict:
    """The scope and the open section live in the URL, so a view can be bookmarked."""
    url = {"bind": "query-params"}
    with st.form("twin_filters"), st.container(horizontal=True, vertical_alignment="bottom"):
        scope = {
            "date_from": st.date_input("Du", None, format="DD/MM/YYYY", key="date_from", **url),
            "date_to": st.date_input("Au", None, format="DD/MM/YYYY", key="date_to", **url),
            "source": st.text_input("Source", max_chars=MAX_META_CHARS, key="source", **url),
            "product": st.text_input("Produit", max_chars=MAX_META_CHARS, key="product", **url),
            "granularity": st.selectbox("Granularité", ["auto", *GRANULARITIES], format_func=lambda g: GRANULARITIES.get(g, "Automatique"),
                                        key="granularity", **url),
        }
        st.form_submit_button("Appliquer", type="primary")
    return {k: v for k, v in scope.items() if v}


st.title("Jumeau numérique")
st.caption("État observé des avis, tendance projetée, alertes et scénarios hypothétiques — toujours distingués visuellement.")
scope = scope_filters()
section = st.segmented_control("Section", list(SECTIONS), format_func=SECTIONS.get, default="overview", required=True, key="tab",
                               bind="query-params", label_visibility="collapsed")
if section == "overview":
    overview.render(scope)
elif section == "map":
    heatmap.render(scope)
elif section == "trend":
    trend.render(scope)
elif section == "alerts":
    alerts.render(scope)
elif section == "simulate":
    simulate.render(scope)
else:
    scenarios.render()
