import pandas as pd
import streamlit as st

from avis_ui.config import MAX_UPLOAD_MB
from avis_ui.fmt import dec, num
from avis_ui.session import call, models_info
from avis_ui.widgets import api_errors, kpis, model_select

RESULT = "import_result"


def show(res: dict) -> None:
    kpis([{"label": "Lignes", "value": num(res["total_rows"])}, {"label": "Valides", "value": num(res["valid_rows"])},
          {"label": "Invalides", "value": num(res["invalid_rows"])}, {"label": "Durée", "value": f"{dec(res['duration_ms'], 0)} ms"}])
    st.caption(f"Job {res['job_id']} · modèle {res['model_version']}")
    if res["errors"]:
        st.subheader(f"Lignes invalides ({num(len(res['errors']))})")
        st.dataframe(pd.DataFrame(res["errors"]).rename(columns={"line": "Ligne", "field": "Champ", "message": "Message"}),
                     hide_index=True, alt="Lignes refusées avec le champ et le motif")
    st.subheader(f"Résultats ({num(len(res['results']))})")
    rows = [{"Ligne": r["line"], "Id": r["external_id"] or "", "Classe": r["label"], "Confiance": r["confidence"],
             "Fiabilité": "⚠ faible" if r["low_confidence"] else "ok"} for r in res["results"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Classe et confiance de chaque ligne importée",
                 column_config={"Confiance": st.column_config.NumberColumn(format="percent")})


st.title("Import CSV")
st.caption("Classez un fichier CSV d'avis en une fois (5 Mo, 10 000 lignes max).")
st.markdown("CSV UTF-8, séparateur virgule, en-tête obligatoire avec la colonne `text` ; colonnes optionnelles `id`, `date` (AAAA-MM-JJ), "
            "`source`, `product`, `city` (ou `ville`).")
info = None
with api_errors():
    info = models_info()

with st.container(border=True):
    file = st.file_uploader("Fichier CSV", type="csv", max_upload_size=MAX_UPLOAD_MB, key="import_file")
    model = model_select(info, key="import_model")
    submitted = st.button("Importer", type="primary", disabled=file is None)

if submitted:
    st.session_state.pop(RESULT, None)
    with api_errors(), st.spinner("Import en cours…"):
        st.session_state[RESULT] = call("POST", "/sentiment/batch", params={"model_version": model},
                                        files={"file": (file.name, file.getvalue(), "text/csv")})
if res := st.session_state.get(RESULT):
    show(res)
