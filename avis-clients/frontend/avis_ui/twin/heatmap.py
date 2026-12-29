"""World map of the observed sentiment per city."""
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from avis_ui.config import COLORS
from avis_ui.fmt import esc, num
from avis_ui.session import call
from avis_ui.twin.interpret import MIN_REVIEWS, interpret
from avis_ui.twin.morocco import OUTLINE
from avis_ui.widgets import OBSERVED, api_errors, kpis, percent_columns

METRICS = {"negatif": "Avis négatifs", "positif": "Avis positifs", "neutre": "Avis neutres"}
SCALES = {"negatif": [[0, "#fde68a"], [0.5, "#fb7185"], [1, "#be123c"]], "positif": [[0, "#e0f2fe"], [0.5, "#34d399"], [1, "#047857"]],
          "neutre": [[0, "#fef9c3"], [0.5, "#fbbf24"], [1, "#b45309"]]}
HALOS = ((2.8, 0.09), (2.0, 0.15), (1.45, 0.25))  # soft circles behind each city give the heat effect
TYPING_S = 0.012
LAND, COAST = "#1e293b", "#64748b"
ZOOMS = {"Monde": None, "Maroc": ((20, 37), (-18, 1)), "Europe": ((35, 58), (-12, 32))}  # (latitudes, longitudes)


def figure(cities: list[dict], label: str, zoom: str = "Monde") -> go.Figure:
    values = [c["shares"][label] for c in cities]
    low, high = min(values), max(values)
    biggest = max(c["total"] for c in cities)
    sizes = [9 + 17 * (c["total"] / biggest) ** 0.5 for c in cities]
    where = {"lat": [c["lat"] for c in cities], "lon": [c["lon"] for c in cities]}
    color = {"color": values, "colorscale": SCALES[label], "cmin": low, "cmax": high if high > low else low + 1}
    fig = go.Figure()
    # Morocco as one country: this shape covers the border that Plotly draws across the Sahara. First trace, so cities stay on top.
    lon, lat = zip(*OUTLINE[50 if ZOOMS[zoom] else 110])
    fig.add_trace(go.Scattergeo(lon=lon, lat=lat, mode="lines", fill="toself", fillcolor=LAND, line={"color": COAST, "width": 1},
                                hoverinfo="skip"))
    for factor, opacity in HALOS:
        fig.add_trace(go.Scattergeo(**where, mode="markers", hoverinfo="skip",
                                    marker={**color, "size": [s * factor for s in sizes], "opacity": opacity, "line": {"width": 0}}))
    hover = [f"<b>{c['city']}</b> · {c['country']}<br>{num(c['total'])} avis<br>Négatifs {c['shares']['negatif']:.1f} %<br>"
             f"Positifs {c['shares']['positif']:.1f} %<br>Neutres {c['shares']['neutre']:.1f} %" for c in cities]
    fig.add_trace(go.Scattergeo(**where, mode="markers", text=hover, hovertemplate="%{text}<extra></extra>",
                                marker={**color, "size": sizes, "line": {"width": 1, "color": "white"},
                                        "colorbar": {"title": {"text": "%"}, "thickness": 12, "len": 0.75, "x": 0.99}}))
    fig.update_geos(projection_type="natural earth", showland=True, landcolor=LAND, showocean=True, oceancolor="#0b1220",
                    showcountries=True, countrycolor="#475569", showcoastlines=True, coastlinecolor=COAST, showframe=False,
                    bgcolor="#0b1220", lataxis_range=[-58, 80])
    if box := ZOOMS[zoom]:
        fig.update_geos(projection_type="mercator", lataxis_range=list(box[0]), lonaxis_range=list(box[1]), resolution=50)
    fig.update_layout(height=520, margin={"l": 0, "r": 0, "t": 0, "b": 0}, paper_bgcolor="#0b1220", font={"color": "#e2e8f0"},
                      showlegend=False)
    return fig


def _typed(text: str):
    """Reveals the text word by word, like a language model streaming its answer."""
    for word in text.split(" "):
        yield word + " "
        time.sleep(TYPING_S)


def render(scope: dict) -> None:
    params = {k: v for k, v in scope.items() if k != "granularity"}
    data = None
    with api_errors():
        data = call("GET", "/digital-twin/cities", params=params)
    if data is None:
        return
    st.markdown(OBSERVED)
    cities = data["cities"]
    if not cities:
        st.info("Aucun avis avec une ville sur ce périmètre. Importez un CSV avec une colonne `city` (ou `ville`), "
                "par exemple `samples/reviews_cities.csv`, ou saisissez la ville en classant un avis.", icon=":material/location_off:")
        return
    if data["demo_located"]:
        st.warning(f"Démonstration : pour {num(data['demo_located'])} avis (source `demo-villes`), la ville a été attribuée au hasard. "
                   "Le classement du sentiment est réel, la géographie ne l'est pas.", icon=":material/science:")
    ranked = [c for c in cities if c["total"] >= MIN_REVIEWS] or cities
    worst, best = max(ranked, key=lambda c: c["shares"]["negatif"]), max(ranked, key=lambda c: c["shares"]["positif"])
    kpis([{"label": "Avis localisés", "value": num(data["total_located"]), "sub": f"{num(data['without_city'])} sans ville"},
          {"label": "Villes", "value": str(len(cities))},
          {"label": "Plus négative", "value": worst["city"], "sub": f"{worst['shares']['negatif']:.1f} % négatifs"},
          {"label": "Plus positive", "value": best["city"], "sub": f"{best['shares']['positif']:.1f} % positifs"}])
    with st.container(horizontal=True):
        label = st.segmented_control("Afficher", list(METRICS), format_func=METRICS.get, default="negatif", required=True, key="map_metric")
        zoom = st.segmented_control("Zoom", list(ZOOMS), default="Monde", required=True, key="map_zoom")
    st.plotly_chart(figure(cities, label, zoom), width="stretch", config={"displayModeBar": False, "scrollZoom": False})
    st.caption("Couleur : part de la classe choisie · taille : nombre d'avis · survolez une ville pour le détail.")

    with st.container(border=True):
        st.subheader(":material/neurology: Analyste IA")
        st.caption("Simulation : un script à règles rédige ce texte à partir des chiffres ci-dessus. Aucun LLM, aucune API.")
        answer = interpret(cities, data["demo_located"])
        if st.button("Interpréter la carte", type="primary", icon=":material/auto_awesome:"):
            st.session_state["map_reading"] = answer
            with st.spinner("Lecture des données…"):
                time.sleep(0.8)
            st.write_stream(_typed(answer))
        elif st.session_state.get("map_reading") == answer:  # kept only while the figures are unchanged
            st.markdown(answer)

    rows = [{"Ville": c["city"], "Pays": c["country"], "Avis": c["total"], "Négatif (%)": c["shares"]["negatif"],
             "Positif (%)": c["shares"]["positif"], "Neutre (%)": c["shares"]["neutre"]} for c in cities]
    st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Sentiment par ville",
                 column_config=percent_columns(["Négatif (%)", "Positif (%)", "Neutre (%)"]))
