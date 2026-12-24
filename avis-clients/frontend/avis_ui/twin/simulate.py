"""New simulation form. A scenario is stored apart and never changes observed data."""
from datetime import date

import streamlit as st

from avis_ui.config import LABELS, MAX_META_CHARS
from avis_ui.session import call, models_info
from avis_ui.twin import result
from avis_ui.twin.result import TYPE_LABELS
from avis_ui.widgets import api_errors, model_select

RESULT = "sim_result"
HELP = {
    "add_reviews": "Que devient la répartition si N % d'avis d'une classe s'ajoutent ?",
    "shift_share": "Que devient-elle si X points de pourcentage passent d'une classe à une autre ?",
    "reach_target": "Combien d'avis faudrait-il ajouter pour qu'une classe atteigne X % ?",
    "model_counterfactual": "Que serait la répartition si un autre modèle avait classé un échantillon réel ? Les avis sont réellement reclassés : "
                            "le modèle XLM-R peut prendre plusieurs dizaines de secondes.",
    "inject_reviews": "Que devient la répartition si ces avis (que vous écrivez) arrivaient ? Ils sont classés par le vrai modèle.",
    "monte_carlo": "Tirages aléatoires du prochain lot d'avis, avec l'incertitude de la répartition observée, pour estimer un risque.",
}
NEGATIVE = LABELS.index("negatif")


def _add_reviews() -> dict:
    return {"label": st.selectbox("Classe ajoutée", LABELS, index=NEGATIVE), "percent": st.number_input("Pourcentage du total (%)", 0.01, 1000.0, 10.0)}


def _shift_share() -> dict:
    return {"from_label": st.selectbox("De", LABELS), "to_label": st.selectbox("Vers", LABELS, index=NEGATIVE),
            "points": st.number_input("Points de pourcentage", 0.01, 100.0, 5.0)}


def _reach_target() -> dict:
    return {"label": st.selectbox("Classe visée", LABELS, index=NEGATIVE), "target_pct": st.number_input("Part cible (%)", 0.1, 99.9, 70.0)}


def _counterfactual() -> dict:
    versions = {v["version"]: v for v in models_info()["versions"] if v["loaded"]}
    names = sorted(versions, key=lambda n: versions[n]["active"])  # another model first, the active one last
    picked = st.selectbox("Autre modèle", names, index=0 if names else None, placeholder="Aucun modèle disponible",
                          format_func=lambda n: n + (" (actif)" if versions[n]["active"] else ""))
    return {"model_version": picked, "sample_size": st.number_input("Taille de l'échantillon", 30, 2000, 500, 10)}


def _inject() -> dict:
    texts = st.text_area("Un avis par ligne (max 200)", max_chars=100_000, height=140, placeholder="9lawi, service khayb\nLivraison rapide, merci bzaf")
    model = model_select(models_info(), key="sim_inject_model", default_label="Modèle actif")
    return {"texts": [t.strip() for t in texts.splitlines() if t.strip()], **({"model_version": model} if model else {})}


def _monte_carlo() -> dict:
    return {"batch_size": st.number_input("Taille du lot d'avis", 1, 1_000_000, 500), "draws": st.number_input("Tirages", 200, 20_000, 2000, 100),
            "negative_boost": st.number_input("Coefficient de négatifs", 0.1, 10.0, 1.0, 0.1),
            "threshold_pct": st.number_input("Seuil de négatifs (%)", 0.0, 100.0, 50.0, 1.0)}


FIELDS = {"add_reviews": _add_reviews, "shift_share": _shift_share, "reach_target": _reach_target, "model_counterfactual": _counterfactual,
          "inject_reviews": _inject, "monte_carlo": _monte_carlo}


def _missing(body: dict) -> str | None:
    if body["type"] == "model_counterfactual" and not body["model_version"]:
        return "Aucun modèle n'est disponible pour cette simulation."
    if body["type"] == "inject_reviews" and not body["texts"]:
        return "Écrivez au moins un avis."
    return None


def build_body(kind: str, fields: dict, scope: dict, name: str) -> dict:
    """The granularity is a display choice, not part of a scenario."""
    filters = {k: (v.isoformat() if isinstance(v, date) else v) for k, v in scope.items() if k != "granularity" and v}
    return {"type": kind, **filters, **fields, **({"name": name.strip()} if name.strip() else {})}


def _run(body: dict) -> None:
    st.session_state.pop(RESULT, None)
    if problem := _missing(body):
        st.error(problem)
        return
    with st.spinner("Calcul en cours…"):
        st.session_state[RESULT] = call("POST", "/digital-twin/simulate", json=body)


def render(scope: dict) -> None:
    with st.container(border=True):
        st.subheader("Nouvelle simulation")
        st.caption("Le scénario porte sur le périmètre filtré en haut de page. Il est enregistré à part et ne modifie jamais les données observées.")
        kind = st.segmented_control("Type de scénario", list(TYPE_LABELS), format_func=TYPE_LABELS.get, default="add_reviews", required=True,
                                    key="sim_type", persist_state="session")
        st.caption(HELP[kind])
        with st.form(f"simulate_{kind}", border=False), api_errors():
            fields = FIELDS[kind]()
            name = st.text_input("Nom (optionnel)", max_chars=MAX_META_CHARS)
            if st.form_submit_button("Simuler", type="primary"):
                _run(build_body(kind, fields, scope, name))
    if done := st.session_state.get(RESULT):
        result.render(done, key="sim")
