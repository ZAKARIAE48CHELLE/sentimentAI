import pandas as pd
import streamlit as st

from avis_ui import charts
from avis_ui.config import LABELS
from avis_ui.fmt import dec, num
from avis_ui.session import models_info
from avis_ui.widgets import api_errors, chart, kpis, label_badge, local_date

MIN_RELIABLE_N = 100
SPLITS = {"train": "Entraînement", "val": "Validation", "test": "Test"}
LEAKS = {"val_in_train": "validation ∩ train", "test_in_train": "test ∩ train", "val_in_test": "validation ∩ test"}
KNOWN = {"model_version", "classifier", "n_test", "accuracy", "macro_f1", "per_class", "per_language_macro_f1", "inference", "device",
         "leakage_removed", "split_sizes", "confusion_matrix", "labels"}


def as_dict(v) -> dict:
    """metrics.json is written by the training scripts: a section may be missing or have another shape."""
    return v if isinstance(v, dict) else {}


def batch_ms(inference: dict) -> float | None:
    if inference.get("batch_1000_ms") is not None:
        return inference["batch_1000_ms"]
    per_review = inference.get("ms_per_review_batch")
    return None if per_review is None else per_review * 1000


def ms(v: float | None) -> str:
    return "—" if v is None else f"{dec(v, 1)} ms"


def model_card(v: dict, best: float | None) -> None:
    m = as_dict(v.get("metrics"))
    inference, per_class = as_dict(m.get("inference")), as_dict(m.get("per_class"))
    f1 = m.get("macro_f1")
    with st.container(border=True, height="stretch"):
        tags = (" :green-badge[★ Meilleur F1]" if f1 is not None and f1 == best else "") + (" :blue-badge[par défaut]" if v["active"] else "")
        st.markdown(f"**{v['version']}**{tags}")
        st.caption(f"{v['classifier']} · {'✔ chargé' if v['loaded'] else '✖ indisponible'}")
        st.metric("F1 macro", dec(f1))
        st.caption(f"Accuracy {dec(m.get('accuracy'))} · 1 avis {ms(inference.get('single_median_ms'))} · 1 000 avis {ms(batch_ms(inference))}")
        for lab in LABELS:
            if (score := as_dict(per_class.get(lab)).get("f1")) is not None:
                st.progress(score, text=f"{label_badge(lab)} F1 {dec(score, 3)}")


def confusion_card(version: str, metrics: dict, default_labels: list[str]) -> None:
    cm = as_dict(metrics.get("confusion_matrix"))
    if not cm.get("matrix"):
        return
    with st.card(f"Matrice de confusion — {version}", caption="Lignes : classe réelle · colonnes : classe prédite · teinte = part de la ligne"):
        chart(charts.confusion(cm.get("labels") or default_labels, cm["matrix"]), height=340, key="model_confusion")


def class_section(per_class: dict) -> None:
    rows = [{"Classe": lab, "Précision": per_class[lab].get("precision"), "Rappel": per_class[lab].get("recall"), "F1": per_class[lab].get("f1"),
             "Avis": per_class[lab].get("support")} for lab in LABELS if as_dict(per_class.get(lab))]
    if rows:
        with st.card("Par classe"):
            bars = {c: st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1) for c in ("Précision", "Rappel", "F1")}
            st.dataframe(pd.DataFrame(rows), hide_index=True, column_config=bars, alt="Précision, rappel et F1 de chaque classe")


def language_section(by_language: dict) -> None:
    langs = [{"langue": k, "f1": v.get("macro_f1") if isinstance(v, dict) else v, "n": v.get("n") if isinstance(v, dict) else None}
             for k, v in by_language.items()]
    langs = sorted((x for x in langs if isinstance(x["f1"], (int, float))), key=lambda x: -x["f1"])
    if not langs:
        return
    with st.card("F1 macro par langue"):
        chart(charts.language_f1(langs), height=60 + 30 * len(langs), key="model_languages")
        st.caption(" · ".join(f"{x['langue']} : {num(x['n'])} avis" for x in langs if x["n"] is not None))
        if any(x["n"] is not None and x["n"] < MIN_RELIABLE_N for x in langs):
            st.caption(f"⚠ Les groupes de moins de {MIN_RELIABLE_N} avis donnent un score peu fiable.")


def data_section(metrics: dict) -> None:
    split, leak = as_dict(metrics.get("split_sizes")), as_dict(metrics.get("leakage_removed"))
    if not split and not leak:
        return
    with st.card("Données"):
        if split:
            kpis([{"label": text, "value": num(split.get(k))} for k, text in SPLITS.items()])
        if leak:
            st.caption("Fuite supprimée : avis en double entre deux jeux, retirés pour que le test reste inédit.")
            kpis([{"label": LEAKS.get(k, k), "value": num(v)} for k, v in leak.items()])


def metrics_section(version: str, m: dict) -> None:
    inference = as_dict(m.get("inference"))
    st.subheader(f"Métriques — {version}")
    kpis([{"label": "F1 macro (principale)", "value": dec(m.get("macro_f1"))}, {"label": "Accuracy", "value": dec(m.get("accuracy"))},
          {"label": "Avis de test", "value": num(m.get("n_test"))}, {"label": "Matériel", "value": str(m.get("device") or "—")},
          {"label": "1 avis (médiane)", "value": ms(inference.get("single_median_ms"))},
          {"label": "Lot de 1 000 avis", "value": ms(batch_ms(inference))}])
    left, right = st.columns(2)
    with left:
        class_section(as_dict(m.get("per_class")))
        data_section(m)
    with right:
        language_section(as_dict(m.get("per_language_macro_f1")))
    if rest := {k: v for k, v in m.items() if k not in KNOWN}:
        with st.expander("Données brutes"):
            st.json(rest)


def show(info: dict) -> None:
    active, versions = info["active_version"], info["versions"]
    with st.container(border=True):  # plain text: st.metric would cut these values
        st.markdown(f"Version active : **{active or '—'}** · {'✔ chargée' if info['loaded'] else '✖ non chargée'} · entraînée le "
                    f"{local_date(info['trained_at'])} · classes : {', '.join(info['labels'])}")
    if not info["loaded"]:
        st.warning("Le modèle n'est pas chargé : la classification renverra « service NLP indisponible » (503).")
    shown, metrics = active, info["metrics"]
    if versions:
        st.subheader("Comparaison des modèles (même jeu de test)")
        st.caption("F1 macro = métrique principale · temps mesurés lors de l'évaluation")
        best = max((f1 for v in versions if (f1 := as_dict(v.get("metrics")).get("macro_f1")) is not None), default=None)
        with st.grid(3, min_column_width=280):
            for v in versions:
                model_card(v, best)
        names = [v["version"] for v in versions]
        shown = st.selectbox("Détails du modèle", names, index=names.index(active) if active in names else 0, key="model_shown")
        metrics = as_dict(versions[names.index(shown)].get("metrics"))
    confusion_card(shown, metrics, info["labels"])
    metrics_section(shown, metrics)


st.title("Modèle")
st.caption("Performances des versions de modèle sur le même jeu de test.")
with api_errors():
    show(models_info())
