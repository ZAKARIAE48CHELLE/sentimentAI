"""Threshold and statistical-anomaly alerts."""
import streamlit as st

from avis_ui.fmt import esc, num, p_value, to_csv, to_json
from avis_ui.session import call
from avis_ui.widgets import OBSERVED, api_errors, exports

SEVERITIES = {"critical": ("Critique", "red"), "warning": ("Attention", "orange"), "info": ("Information", "blue")}
CSV_METRICS = ("z", "p_value", "adjusted_p_value")


def render(scope: dict) -> None:
    with st.container(border=True):
        st.subheader("Alertes")
        st.markdown(OBSERVED)
        st.caption("Calculées sur les prédictions enregistrées : dépassement du seuil de négatifs (avec intervalle de confiance) et écarts atypiques "
                   "d'une période ou d'un segment par rapport aux autres (test z de comparaison de proportions).")
        settings = _settings()
        with api_errors():
            _show(call("GET", "/digital-twin/alerts", params={**scope, **settings}))


def _settings() -> dict:
    keep = {"persist_state": "session"}
    with st.form("alert_settings", border=False), st.container(horizontal=True, vertical_alignment="bottom"):
        settings = {"negative_threshold": st.number_input("Seuil de négatifs (%)", 0.0, 100.0, 50.0, 0.5, key="alert_negative", **keep),
                    "z_threshold": st.number_input("Seuil |z| (sensibilité)", 1.0, 10.0, 3.0, 0.5, key="alert_z", **keep),
                    "min_volume": st.number_input("Volume minimal par groupe", 5, 100_000, 30, 5, key="alert_volume", **keep)}
        st.form_submit_button("Recalculer", type="primary")
    return settings


def _show(data: dict) -> None:
    summary = " ".join(f":{color}-badge[{num(data['summary'][k])} {text.lower()}]" for k, (text, color) in SEVERITIES.items())
    st.markdown(f"{summary} sur {num(data['total_reviews'])} avis · granularité {data['granularity']}")
    found = data["alerts"]
    if not found:
        st.info("Aucune alerte : aucun seuil dépassé ni écart atypique avec ces réglages.")
        return
    rows = [[a["id"], a["severity"], a["type"], a["scope"], a["message"], *(a["metrics"].get(m) for m in CSV_METRICS)] for a in found]
    exports("digital-twin-alerts", to_csv(["id", "severity", "type", "scope", "message", *CSV_METRICS], rows), to_json(data), key="alerts_export")
    for a in found:
        text, color = SEVERITIES[a["severity"]]
        adjusted = a["metrics"].get("adjusted_p_value")
        note = f" :gray[· p\\_adj (BH) = {esc(p_value(adjusted))}]" if adjusted is not None else ""
        st.markdown(f":{color}-badge[{text}] {esc(a['message'])}{note}")
