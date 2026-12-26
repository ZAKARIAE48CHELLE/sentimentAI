import pandas as pd
import streamlit as st

from avis_ui import charts
from avis_ui.config import LABELS, MAX_META_CHARS, MAX_TEXT_CHARS
from avis_ui.fmt import dec, ratio
from avis_ui.session import call, models_info
from avis_ui.widgets import api_errors, chart, label_badge, local_date, model_select

RESULT, COMPARISON, CORRECTED = "classify_result", "classify_comparison", "classify_corrected"


def reset() -> None:
    for key in (RESULT, COMPARISON, CORRECTED):
        st.session_state.pop(key, None)


def predict(text: str, source: str, product: str, city: str, model: str | None) -> None:
    body = {"text": text, **({"source": source.strip()} if source.strip() else {}), **({"product": product.strip()} if product.strip() else {}),
            **({"city": city.strip()} if city.strip() else {})}
    with st.spinner("Classification…"):
        st.session_state[RESULT] = call("POST", "/sentiment/predict", params={"model_version": model}, json=body)


def compare(text: str) -> None:
    with st.spinner("Comparaison…"):
        st.session_state[COMPARISON] = call("POST", "/sentiment/compare", json={"text": text})


def correction(res: dict) -> None:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption("Ce n'est pas la bonne classe ? Corrigez :", width="content")
        for lab in (x for x in LABELS if x != res["label"]):
            if st.button(lab, key=f"correct_{lab}"):
                with api_errors():
                    st.session_state[CORRECTED] = call("POST", "/sentiment/feedback", json={"review_id": res["id"], "label": lab})["corrected_label"]
    if corrected := st.session_state.get(CORRECTED):
        st.success(f"Correction enregistrée : {label_badge(corrected)}. Elle servira au prochain réentraînement et aux statistiques de désaccord.")


def show_result(res: dict) -> None:
    with st.container(border=True):
        st.subheader(f"Résultat : {label_badge(res['label'])}")
        chart(charts.score_bars(res["scores"]), height=130)
        st.markdown(f"Confiance : **{ratio(res['confidence'])}**")
        if res["low_confidence"]:
            st.warning("Confiance faible (< 55 %) : à vérifier manuellement.")
        correction(res)
        st.caption(f"Modèle {res['model_version']} · {local_date(res['predicted_at'])} · {dec(res['inference_ms'], 1)} ms")


def show_comparison(cmp: dict) -> None:
    with st.container(border=True):
        st.subheader("Comparaison des modèles")
        done = [r for r in cmp["results"] if not r.get("error")]
        if not done:
            st.error("Aucun modèle n'est disponible.")
        elif cmp["agreement"]:
            st.success("Tous les modèles disponibles donnent la même classe.")
        else:
            st.warning("Les modèles ne sont pas d'accord sur cet avis.")
        rows = [{"Modèle": r["model_version"], "Type": r["classifier"], "Classe": r["label"] or r["error"], **(r["scores"] or {}),
                 "Confiance": r["confidence"], "Fiabilité": "" if r.get("error") else "⚠ faible" if r["low_confidence"] else "ok",
                 "Temps (ms)": r["inference_ms"], "F1 macro (test)": r["test_macro_f1"]} for r in cmp["results"]]
        bars = {lab: st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1) for lab in LABELS}
        st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Classe et scores donnés par chaque modèle au même avis", column_config={
            **bars, "Confiance": st.column_config.NumberColumn(format="percent"), "Temps (ms)": st.column_config.NumberColumn(format="%.1f")})
        st.caption("Même avis passé à tous les modèles disponibles · rien n'est enregistré dans l'historique")


st.title("Classer un avis")
st.caption("Analysez le sentiment d'un avis ou comparez les modèles.")
info = None
with api_errors():
    info = models_info()

with st.form("classify"):
    text = st.text_area("Texte de l'avis", max_chars=MAX_TEXT_CHARS, height=140, key="classify_text")
    left, middle, town, right = st.columns(4)
    source = left.text_input("Source (optionnel)", max_chars=MAX_META_CHARS, key="classify_source")
    product = middle.text_input("Produit (optionnel)", max_chars=MAX_META_CHARS, key="classify_product")
    city = town.text_input("Ville (optionnel)", max_chars=MAX_META_CHARS, key="classify_city", help="Affichée sur la carte mondiale du jumeau numérique.")
    with right:
        model = model_select(info, key="classify_model")
    with st.container(horizontal=True):
        do_predict = st.form_submit_button("Classer", type="primary")
        do_compare = st.form_submit_button("Comparer tous les modèles")
    st.caption("« Classer » enregistre l'avis (historique, statistiques, jumeau). « Comparer » interroge tous les modèles sans rien enregistrer.")

if do_predict or do_compare:
    reset()
    if not text.strip():
        st.error("Saisissez le texte de l'avis.")
    else:
        with api_errors():
            if do_predict:
                predict(text, source, product, city, model)
            else:
                compare(text)

if res := st.session_state.get(RESULT):
    show_result(res)
if cmp := st.session_state.get(COMPARISON):
    show_comparison(cmp)
