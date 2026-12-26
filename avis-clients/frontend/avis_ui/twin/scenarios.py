"""Saved scenarios: details, replay, delete and side-by-side comparison."""
import math

import pandas as pd
import streamlit as st

from avis_ui import charts
from avis_ui.config import LABELS
from avis_ui.fmt import delta_pp, esc, fmt_params, num, signed, to_csv, to_json
from avis_ui.session import call, current_user, is_admin
from avis_ui.twin import result
from avis_ui.twin.result import TYPE_LABELS
from avis_ui.widgets import SIMULATED, api_errors, chart, exports, local_date

PAGE_SIZE = 10
MAX_PICKED = 6
PAGE, PICKED, COMPARED, FLASH = "scenarios_page", "scenarios_picked", "scenarios_compared", "scenarios_flash"


def render() -> None:
    with st.container(border=True):
        st.subheader("Scénarios enregistrés")
        st.markdown(SIMULATED)
        if flash := st.session_state.pop(FLASH, None):
            st.success(flash)
        with api_errors():
            _list()
    if compared := st.session_state.get(COMPARED):
        _comparison(compared)


def _list() -> None:
    data = call("GET", "/digital-twin/scenarios", params={"page": st.session_state.get(PAGE, 1), "page_size": PAGE_SIZE})
    if data["total"] and not data["items"]:  # the last scenario of the last page was deleted
        st.session_state[PAGE] = 1
        st.rerun()
    if not data["items"]:
        st.info("Aucun scénario enregistré pour l'instant.")
        return
    picked = st.session_state.get(PICKED, [])
    for s in data["items"]:
        _row(s, picked)
    st.pagination(math.ceil(data["total"] / PAGE_SIZE), key=PAGE, persist_state="session")
    if st.button(f"Comparer la sélection ({len(picked)})", key="compare_scenarios", disabled=len(picked) < 2, type="primary"):
        st.session_state[COMPARED] = call("GET", "/digital-twin/scenarios/compare", params={"ids": ",".join(map(str, picked))})["scenarios"]
    st.caption(f"Cochez 2 à {MAX_PICKED} scénarios pour les comparer. « Rejouer » applique la même hypothèse aux données observées d'aujourd'hui et "
               "crée un nouveau scénario.")


def _toggle(scenario_id: int) -> None:
    picked = st.session_state.get(PICKED, [])
    st.session_state[PICKED] = [i for i in picked if i != scenario_id] if scenario_id in picked else [*picked, scenario_id]


def _row(s: dict, picked: list[int]) -> None:
    sid = s["scenario_id"]
    with st.container(border=True):
        check, text, actions = st.columns([1, 12, 8], vertical_alignment="center")
        check.checkbox(f"Comparer le scénario {sid}", value=sid in picked, key=f"pick_{sid}", on_change=_toggle, args=(sid,),
                       disabled=sid not in picked and len(picked) >= MAX_PICKED, label_visibility="collapsed")
        changes = " · ".join(f"{lab} {delta_pp(s['delta_pp'][lab])}" for lab in LABELS)
        text.markdown(f"**#{sid} {esc(s['name'])}** — {TYPE_LABELS.get(s['params'].get('type'), '—')}  \n{changes}")
        text.caption(f"{esc(s['author'])} · {local_date(s['created_at'])} · {esc(fmt_params(s['params'])) or 'tout le périmètre'}")
        with actions, st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
            opened = st.toggle("Détail", key=f"open_{sid}")
            if st.button("Rejouer", key=f"rerun_{sid}", help="Appliquer la même hypothèse aux données d'aujourd'hui"):
                _replay(sid)
            if (is_admin() or current_user()["username"] == s["author"]) and st.button("Supprimer", key=f"delete_{sid}"):
                _confirm_delete(sid)
        if opened:
            result.render(s, key=f"scenario_{sid}")


def _replay(sid: int) -> None:
    with st.spinner("Calcul en cours…"):
        new = call("POST", f"/digital-twin/scenarios/{sid}/rerun")
    st.session_state[FLASH] = f"Scénario #{sid} rejoué : nouveau scénario #{new['scenario_id']}."
    st.session_state[PAGE] = 1  # newest first
    st.rerun()


@st.dialog("Supprimer le scénario ?")
def _confirm_delete(sid: int) -> None:
    st.markdown(f"Le scénario #{sid} sera supprimé définitivement. Les données observées ne sont pas touchées.")
    if st.button("Supprimer définitivement", type="primary", key="confirm_delete"):
        with api_errors():
            call("DELETE", f"/digital-twin/scenarios/{sid}")
            st.session_state[PICKED] = [i for i in st.session_state.get(PICKED, []) if i != sid]
            st.session_state.pop(COMPARED, None)
            st.session_state[FLASH] = f"Scénario #{sid} supprimé."
            st.rerun()


def _comparison(scenarios: list[dict]) -> None:
    with st.container(border=True):
        st.subheader("Comparaison de scénarios")
        st.markdown(SIMULATED)
        headers = ["scenario_id", "name", "type", "author", "observed_total", "simulated_total", "simulated_index", "index_delta",
                   *(f"{lab}_{c}" for lab in LABELS for c in ("sim_pct", "delta_pp"))]
        rows = [[s["scenario_id"], s["name"], s["params"].get("type"), s["author"], s["observed"]["total"], s["simulated"]["total"],
                 s["simulated"]["index"], s["details"].get("index_delta"),
                 *(v for lab in LABELS for v in (s["simulated"]["shares"][lab], s["delta_pp"][lab]))] for s in scenarios]
        exports("digital-twin-scenarios-compare", to_csv(headers, rows), to_json({"scenarios": scenarios}), key="compare_export")
        st.markdown("**Parts simulées (%) de chaque scénario**")
        chart(charts.scenario_shares(scenarios), key="scenarios_chart")
        table = [{"Scénario": f"#{s['scenario_id']} {s['name']}", "Avis simulés": num(s["simulated"]["total"]),
                  "Indice": f"{signed(s['simulated']['index'])} ({delta_pp(s['details'].get('index_delta'))})",
                  **{f"Δ {lab}": delta_pp(s["delta_pp"][lab]) for lab in LABELS}} for s in scenarios]
        st.dataframe(pd.DataFrame(table), hide_index=True, alt="Écarts de chaque scénario avec les données observées")
