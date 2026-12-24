"""ECharts options. Builders take plain API data and return (option, alt text)."""
import pandas as pd

from avis_ui.config import COLORS, LABELS
from avis_ui.fmt import dec, num, pct

DENSE_PERIODS = 31  # above this, stacked bars become unreadable: use areas
PCT_FORMAT = "%.2f %%"
SIM_DECAL = {"symbol": "rect", "dashArrayX": [1, 0], "dashArrayY": [3, 4], "rotation": -0.785, "color": "rgba(255,255,255,0.75)"}
BAND_COLOR = "#6d28d9"
LEGEND = {"top": 0}  # the default position covers the axis labels


def _base(df: pd.DataFrame, value_format: str, y_axis: dict | None = None) -> dict:
    return {"legend": LEGEND, "tooltip": {"trigger": "axis", "valueFormatter": value_format}, "dataset": {"source": df},
            "grid": {"left": 8, "right": 16, "top": 40, "bottom": 8, "containLabel": True},
            "xAxis": {"type": "category", "axisLabel": {"hideOverlap": True}}, "yAxis": y_axis or {"type": "value", "minInterval": 1}}


def _by_label(x: str, **series) -> list[dict]:
    return [{"name": lab, "itemStyle": {"color": COLORS[lab]}, "encode": {"x": x, "y": lab}, **series} for lab in LABELS]


def _shares_text(counts: dict, total: int) -> str:
    return ", ".join(f"{lab} {pct(100 * counts[lab] / total if total else 0)}" for lab in LABELS)


def stacked_periods(rows: list[dict]) -> tuple[dict, str]:
    """rows: [{"period", "positif", "neutre", "negatif"}]"""
    df = pd.DataFrame(rows, columns=["period", *LABELS])
    shape = ({"type": "line", "areaStyle": {"opacity": 0.35}, "showSymbol": False} if len(df) > DENSE_PERIODS else {"type": "bar"})
    counts = {lab: int(df[lab].sum()) for lab in LABELS}
    alt = f"Avis par période, {len(df)} périodes : {_shares_text(counts, sum(counts.values()))}"
    return {**_base(df, "localized"), "series": _by_label("period", stack="avis", **shape)}, alt


def donut(counts: dict, shares: dict, total: int) -> tuple[dict, str]:
    data = [{"name": lab, "value": counts[lab], "itemStyle": {"color": COLORS[lab]}} for lab in LABELS]
    option = {"legend": LEGEND, "tooltip": {"trigger": "item", "formatter": "{b} : {c} ({d} %)"},
              "title": {"text": num(total), "subtext": "avis", "left": "center", "top": "center"},
              "series": [{"type": "pie", "radius": ["50%", "75%"], "top": 24, "label": {"formatter": "{d} %"}, "data": data}]}
    return option, "Répartition des classes : " + ", ".join(f"{lab} {pct(shares[lab])}" for lab in LABELS)


def grouped_sources(by_source: list[dict]) -> tuple[dict, str]:
    df = pd.DataFrame([{"source": s["source"], **s["counts"]} for s in by_source], columns=["source", *LABELS])
    return {**_base(df, "localized"), "series": _by_label("source", type="bar")}, f"Avis par source et par classe, {len(df)} sources"


def _pct_axis(**extra) -> dict:
    return {"type": "value", "axisLabel": {"formatter": "{value} %"}, **extra}


def snapshot_shares(items: list[dict]) -> tuple[dict, str]:
    df = pd.DataFrame([{"instantané": f"#{s['snapshot_id']}", **s["shares"]} for s in items], columns=["instantané", *LABELS])
    option = {**_base(df, PCT_FORMAT, _pct_axis(min=0, max=100)), "series": _by_label("instantané", type="line", showSymbol=len(df) < 25)}
    return option, f"Parts de chaque classe sur {len(df)} instantanés"


def scenario_shares(scenarios: list[dict]) -> tuple[dict, str]:
    df = pd.DataFrame([{"scénario": f"#{s['scenario_id']} {s['name']}"[:28], **s["simulated"]["shares"]} for s in scenarios],
                      columns=["scénario", *LABELS])
    series = [{**s, "itemStyle": {**s["itemStyle"], "decal": SIM_DECAL}} for s in _by_label("scénario", type="bar")]
    return {**_base(df, PCT_FORMAT, _pct_axis()), "series": series}, f"Parts simulées de {len(df)} scénarios"


def observed_vs_simulated(observed: dict, simulated: dict) -> tuple[dict, str]:
    def bars(name: str, shares: dict, decal: dict | None) -> dict:
        style = {"decal": decal} if decal else {}
        return {"type": "bar", "name": name, "itemStyle": {"color": "#64748b", **style},
                "data": [{"value": shares[lab], "itemStyle": {"color": COLORS[lab], **style}} for lab in LABELS]}

    option = {"legend": LEGEND, "tooltip": {"trigger": "axis", "valueFormatter": PCT_FORMAT},
              "grid": {"left": 8, "right": 16, "top": 40, "bottom": 8, "containLabel": True},
              "xAxis": {"type": "category", "data": list(LABELS)}, "yAxis": _pct_axis(),
              "series": [bars("Observé", observed["shares"], None), bars("Simulé (hypothétique)", simulated["shares"], SIM_DECAL)]}
    alt = "Parts observées puis simulées : " + ", ".join(
        f"{lab} {pct(observed['shares'][lab])} puis {pct(simulated['shares'][lab])}" for lab in LABELS)
    return option, alt


def forecast(data: dict) -> tuple[dict, str]:
    """Solid: observed. Dashed: projected, starting from the last observed point. Band: 95 % interval of the negatives."""
    last = data["history"][-1]
    rows = [{"période": h["period"], **{f"obs_{lab}": h["shares"][lab] for lab in LABELS}} for h in data["history"]]
    rows[-1].update({f"proj_{lab}": last["shares"][lab] for lab in LABELS}, basse=last["shares"]["negatif"], largeur=0.0)
    rows += [{"période": f["period"], **{f"proj_{lab}": f["shares"][lab] for lab in LABELS}, "basse": f["lower"]["negatif"],
              "largeur": f["upper"]["negatif"] - f["lower"]["negatif"]} for f in data["forecast"]]
    columns = ["période", *(f"obs_{lab}" for lab in LABELS), *(f"proj_{lab}" for lab in LABELS), "basse", "largeur"]
    df = pd.DataFrame(rows, columns=columns)

    def line(prefix: str, lab: str, suffix: str, style: str) -> dict:
        return {"type": "line", "name": f"{lab} ({suffix})", "itemStyle": {"color": COLORS[lab]}, "lineStyle": {"type": style, "width": 2},
                "showSymbol": len(df) < 40, "encode": {"x": "période", "y": f"{prefix}_{lab}"}}

    band = {"type": "line", "name": "IC 95 % négatifs (projeté)", "stack": "ic", "stackStrategy": "all", "showSymbol": False, "silent": True,
            "tooltip": {"show": False}, "lineStyle": {"width": 0}, "itemStyle": {"color": BAND_COLOR}}
    observed = [line("obs", lab, "observé", "solid") for lab in LABELS]
    observed[0]["markLine"] = {"symbol": "none", "label": {"formatter": "dernier observé"}, "lineStyle": {"color": "#64748b"}, "data": [{"xAxis": last["period"]}]}
    base = _base(df, PCT_FORMAT, _pct_axis(min=0, max=100))
    option = {**base, "grid": {**base["grid"], "top": 72},  # the legend takes two lines
              "series": [{**band, "encode": {"x": "période", "y": "basse"}},
                         {**band, "encode": {"x": "période", "y": "largeur"}, "areaStyle": {"opacity": 0.15}},
                         *observed, *(line("proj", lab, "projeté", "dashed") for lab in LABELS)]}
    end = data["forecast"][-1]
    alt = f"Projection à {end['period']} : " + ", ".join(f"{lab} {pct(end['shares'][lab])}" for lab in LABELS)
    return option, alt


def score_bars(scores: dict) -> tuple[dict, str]:
    data = [{"value": scores[lab], "itemStyle": {"color": COLORS[lab]}} for lab in LABELS]
    option = {"grid": {"left": 8, "right": 64, "top": 4, "bottom": 4, "containLabel": True},
              "xAxis": {"type": "value", "min": 0, "max": 1, "show": False},
              "yAxis": {"type": "category", "data": list(LABELS), "inverse": True},
              "series": [{"type": "bar", "name": "Score", "data": data, "showBackground": True,
                          "label": {"show": True, "position": "right", "formatter": "percent"}}]}
    return option, "Scores : " + ", ".join(f"{lab} {pct(100 * scores[lab])}" for lab in LABELS)


def language_f1(langs: list[dict]) -> tuple[dict, str]:
    df = pd.DataFrame(langs, columns=["langue", "f1"])
    option = {"dataset": {"source": df}, "grid": {"left": 8, "right": 56, "top": 4, "bottom": 4, "containLabel": True},
              "xAxis": {"type": "value", "min": 0, "max": 1, "show": False}, "yAxis": {"type": "category", "inverse": True},
              "series": [{"type": "bar", "encode": {"x": "f1", "y": "langue"}, "label": {"show": True, "position": "right", "formatter": "%.3f"}}]}
    return option, "F1 macro par langue : " + ", ".join(f"{r['langue']} {dec(r['f1'], 3)}" for r in langs)


def confusion(labels: list[str], matrix: list[list[int]]) -> tuple[dict, str]:
    rows = []
    for i, line in enumerate(matrix):
        total = sum(line)
        for j, n in enumerate(line):
            share = n / total if total else 0.0
            rows.append({"prédit": labels[j], "réel": labels[i], "part": share, "texte": f"{num(n)}\n{pct(100 * share)}"})
    df = pd.DataFrame(rows, columns=["prédit", "réel", "part", "texte"])
    option = {"dataset": {"source": df}, "grid": {"left": 24, "right": 16, "top": 8, "bottom": 32, "containLabel": True},
              "xAxis": {"type": "category", "name": "Classe prédite", "nameLocation": "middle", "nameGap": 32},
              "yAxis": {"type": "category", "inverse": True, "name": "Classe réelle", "nameLocation": "middle", "nameGap": 64},
              "visualMap": {"show": False, "min": 0, "max": 1, "dimension": "part", "inRange": {"color": ["#eef2ff", "#818cf8"]}},
              "series": [{"type": "heatmap", "encode": {"x": "prédit", "y": "réel", "value": "part"},
                          "label": {"show": True, "formatter": "{@texte}", "color": "#0f172a"}}]}
    correct = ", ".join(f"{labels[i]} {pct(100 * r[i] / sum(r) if sum(r) else 0)}" for i, r in enumerate(matrix))
    return option, f"Part bien classée par classe réelle : {correct}"
