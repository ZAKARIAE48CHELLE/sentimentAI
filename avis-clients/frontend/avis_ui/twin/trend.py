"""Statistical projection of the observed trend."""
import pandas as pd
import streamlit as st

from avis_ui import charts
from avis_ui.client import ApiError
from avis_ui.config import LABELS
from avis_ui.fmt import dec, p_value, to_csv, to_json
from avis_ui.session import call
from avis_ui.widgets import OBSERVED, PROJECTED, chart, exports, percent_columns, show_error

UNIT = {"day": "jour", "week": "semaine", "month": "mois"}


def render(scope: dict) -> None:
    with st.container(border=True):
        st.subheader("Tendance et projection")
        st.markdown(f"{OBSERVED} {PROJECTED}")
        st.caption("Tendance linéaire pondérée par le volume de chaque période, avec intervalle de prédiction à 95 % et test sur les dernières "
                   "périodes. Trait plein : observé · pointillé : projeté.")
        horizon = st.number_input("Horizon (périodes)", 1, 30, 7, key="twin_horizon", persist_state="session", width=200)
    try:
        data = call("GET", "/digital-twin/forecast", params={**scope, "horizon": horizon})
    except ApiError as e:
        show_error(e)
        if e.status == 422:
            st.caption("Importez des avis couvrant davantage de périodes, ou choisissez une granularité plus fine.")
        return
    _projection(data)
    left, right = st.columns(2)
    with left:
        _slopes(data["trend"])
    with right:
        _reliability(data)
    _values(data)


def _projection(data: dict) -> None:
    with st.container(border=True):
        for w in data["warnings"]:
            st.warning(w)
        st.markdown(f"**Parts (%) par {UNIT[data['granularity']]}** — {data['periods_used']} périodes observées, {data['horizon']} projetées. "
                    "La bande violette est l'intervalle à 95 % des négatifs.")
        chart(charts.forecast(data), height=380, key="twin_forecast")


def _slopes(trend: dict) -> None:
    with st.card("Pente de la tendance"):
        rows = [{"Classe": lab, "pp / période": dec(trend[lab]["slope_pp_per_period"]), "p-value": p_value(trend[lab]["p_value"]),
                 "Significative (5 %)": "oui" if trend[lab]["significant"] else "non"} for lab in LABELS]
        st.table(pd.DataFrame(rows), hide_index=True, alt="Pente et significativité de la tendance par classe")


def _reliability(data: dict) -> None:
    bt = data["backtest"]
    with st.card("Fiabilité (test sur l'historique)"):
        if bt["mae_pp"] is None:
            st.caption("Historique trop court pour tester la projection.")
        else:
            st.markdown(f"Sur les {bt['holdout_periods']} dernière(s) période(s) mises de côté, la projection se trompe en moyenne de "
                        f"**{dec(bt['mae_pp'])} pp**, contre **{dec(bt['naive_mae_pp'])} pp** si l'on reconduit simplement la dernière valeur.")
            st.markdown(":green-badge[Meilleure que la reconduction]" if bt["beats_naive"] else ":orange-badge[Pas meilleure que la reconduction]")
        st.caption(data["disclaimer"])


def _values(data: dict) -> None:
    points = data["forecast"]
    with st.container(border=True):
        st.subheader("Valeurs projetées")
        st.markdown(PROJECTED)
        headers = ["period", "volume", *(f"{lab}_{c}" for lab in LABELS for c in ("pct", "lower", "upper"))]
        rows = [[f["period"], f["volume"], *(f[c][lab] for lab in LABELS for c in ("shares", "lower", "upper"))] for f in points]
        exports("digital-twin-forecast", to_csv(headers, rows), to_json(data), key="twin_forecast_export")
        table = [{"Période": f["period"], "Volume attendu": round(f["volume"]),
                  **{c: v for lab in LABELS for c, v in ((lab, f["shares"][lab]), (f"{lab} IC 95 %", f"[{dec(f['lower'][lab])} ; {dec(f['upper'][lab])}]"))}}
                 for f in points]
        st.dataframe(pd.DataFrame(table), hide_index=True, column_config=percent_columns(list(LABELS)), alt="Parts projetées et intervalles par période")
