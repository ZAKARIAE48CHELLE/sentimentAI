"""One scenario: observed next to simulated. Used right after a simulation and for a saved scenario."""
import pandas as pd
import streamlit as st

from avis_ui import charts
from avis_ui.config import LABELS
from avis_ui.fmt import dec, delta_pp, esc, fmt_params, num, pct, ratio, signed
from avis_ui.widgets import OBSERVED, SIMULATED, chart, label_badge, local_date, percent_columns

TYPE_LABELS = {"add_reviews": "Ajouter des avis", "shift_share": "Déplacer une part", "reach_target": "Atteindre une cible",
               "model_counterfactual": "Autre modèle", "inject_reviews": "Avis injectés", "monte_carlo": "Monte-Carlo"}


def render(result: dict, key: str) -> None:
    left, right = st.columns(2)
    with left:
        _side("Observé", OBSERVED, result["observed"], None)
    with right:
        _side("Simulé", SIMULATED, result["simulated"], result["delta_pp"])
    with st.container(border=True):
        st.markdown(f"**Comparaison détaillée** {SIMULATED}")
        params = result["params"]
        st.caption(f"Scénario #{result['scenario_id']} « {esc(result['name'])} » · {TYPE_LABELS.get(params.get('type'), '—')} · "
                   f"{esc(fmt_params(params)) or 'tout le périmètre'} · {esc(result['author'])} · {local_date(result['created_at'])}")
        if show := DETAILS.get(params.get("type")):
            show(result["details"])
        table, figure = st.columns(2)
        with table:
            _comparison(result)
        with figure:
            st.markdown("**Parts (%) — plein : observé, hachuré : simulé**")
            chart(charts.observed_vs_simulated(result["observed"], result["simulated"]), height=280, key=f"{key}_chart")


def _side(title: str, badge: str, agg: dict, delta: dict | None) -> None:
    with st.container(border=True, height="stretch"):
        st.markdown(f"**{title}** {badge}")
        st.markdown(f"**{num(agg['total'])}** avis · indice {signed(agg['index'])}")
        for lab in LABELS:
            change = f" · **{delta_pp(delta[lab])}**" if delta else ""
            st.progress(min(1.0, agg["shares"][lab] / 100), text=f"{label_badge(lab)} {num(agg['counts'][lab])} · {pct(agg['shares'][lab])}{change}")


def _comparison(r: dict) -> None:
    obs, sim = r["observed"], r["simulated"]
    rows = [{"Mesure": lab, "Observé": f"{num(obs['counts'][lab])} ({pct(obs['shares'][lab])})",
             "Simulé": f"{num(sim['counts'][lab])} ({pct(sim['shares'][lab])})", "Écart": delta_pp(r["delta_pp"][lab])} for lab in LABELS]
    rows += [{"Mesure": "Indice de satisfaction", "Observé": signed(obs["index"]), "Simulé": signed(sim["index"]),
              "Écart": delta_pp(r["details"].get("index_delta"))},
             {"Mesure": "Total", "Observé": num(obs["total"]), "Simulé": num(sim["total"]), "Écart": ""}]
    st.table(pd.DataFrame(rows), hide_index=True, alt="Parts observées et simulées avec l'écart en points")


def _reach_target(d: dict) -> None:
    kind = f"de classe {label_badge(d['label'])}" if d["direction"] == "up" else "d'autres classes"
    st.markdown(f"**{num(d['required_reviews'])} avis** {kind} seraient nécessaires ({pct(d['required_pct_of_volume'])} du volume actuel) "
                f"pour passer de {pct(d['current_pct'])} à {pct(d['target_pct'])} de {label_badge(d['label'])}.")
    if added := [f"{num(n)} {lab}" for lab, n in (d.get("added") or {}).items() if n > 0]:
        st.caption(f"Ajout simulé : {', '.join(added)}.")


def _counterfactual(d: dict) -> None:
    st.markdown(f"Échantillon réel de **{num(d['sample_size'])}** avis sur {num(d['population'])} reclassés avec **{esc(d['model_version'])}** · "
                f"accord avec les étiquettes enregistrées : **{pct(d['agreement_pct'])}** · confiance moyenne {ratio(d['avg_confidence'], 2)}.")
    st.caption("Changements de classe (ligne : modèle d'origine, colonne : autre modèle)")
    st.table(pd.DataFrame([{"Origine": a, **{b: num(d["transitions"][a][b]) for b in LABELS}} for a in LABELS]), hide_index=True,
             alt="Nombre d'avis passés d'une classe à l'autre")
    st.caption(d["note"])


def _injected(d: dict) -> None:
    low = f" · {num(d['low_confidence_count'])} à confiance faible" if d["low_confidence_count"] else ""
    st.markdown(f"**{num(d['injected'])}** avis rédigés par vous, classés réellement par **{esc(d['model_version'])}** ({dec(d['inference_ms'], 0)} ms){low}.")
    rows = [{"Avis": i["text"], "Classe": i["label"], "Confiance": 100 * i["confidence"], "Fiabilité": "⚠ faible" if i["low_confidence"] else "ok"}
            for i in d["items"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config=percent_columns(["Confiance"]), alt="Classe de chaque avis injecté")
    st.caption(d["note"])


def _monte_carlo(d: dict) -> None:
    boost = f" (négatifs ×{dec(d['negative_boost'])})" if d["negative_boost"] != 1 else ""
    st.markdown(f"{num(d['draws'])} tirages aléatoires d'un lot de **{num(d['batch_size'])}** avis{boost}. "
                f"Probabilité que le lot dépasse {dec(d['threshold_pct'])} % de négatifs : **{ratio(d['prob_batch_negative_above_threshold'], 2)}** · "
                f"que l'ensemble les dépasse : **{ratio(d['prob_combined_negative_above_threshold'], 2)}**.")
    shares = d["batch_share_p2_5_p50_p97_5"]
    st.caption("Part du prochain lot : médiane et intervalle à 95 %")
    st.table(pd.DataFrame([{"Classe": lab, "2,5 %": pct(shares[lab][0]), "Médiane": pct(shares[lab][1]), "97,5 %": pct(shares[lab][2])} for lab in LABELS]),
             hide_index=True, alt="Médiane et intervalle à 95 % de chaque classe dans le prochain lot")
    st.caption(d["note"])


DETAILS = {"reach_target": _reach_target, "model_counterfactual": _counterfactual, "inject_reviews": _injected, "monte_carlo": _monte_carlo}
