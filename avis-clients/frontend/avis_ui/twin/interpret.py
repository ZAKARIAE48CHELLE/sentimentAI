"""A SIMULATED language model: deterministic rules that turn the city figures into a written reading.
No model, no API, no network call. No Streamlit here, so it can be tested alone."""
from avis_ui.fmt import esc, num, pct

MIN_REVIEWS = 30  # below this a city's rate is too unstable to rank

WORDS = {"negatif": "négatifs", "positif": "positifs", "neutre": "neutres"}


def _line(c: dict, label: str) -> str:
    return f"**{esc(c['city'])}** ({esc(c['country'])}) : {pct(c['shares'][label])} d'avis {WORDS[label]} sur {num(c['total'])}"


def interpret(cities: list[dict], demo_located: int = 0) -> str:
    if not cities:
        return "Aucun avis localisé sur ce périmètre : il n'y a rien à interpréter."
    total = sum(c["total"] for c in cities)
    share = {lab: 100 * sum(c["counts"][lab] for c in cities) / total for lab in ("positif", "neutre", "negatif")}
    out = [f"#### Vue d'ensemble\n{num(total)} avis localisés dans {len(cities)} villes : **{pct(share['negatif'])} négatifs**, "
           f"{pct(share['positif'])} positifs et {pct(share['neutre'])} neutres."]
    solid = [c for c in cities if c["total"] >= MIN_REVIEWS]
    if not solid:
        out.append(f"#### Prudence\nAucune ville n'atteint {MIN_REVIEWS} avis : les écarts entre villes ne sont pas fiables.")
        return "\n\n".join(out)
    worst = sorted(solid, key=lambda c: -c["shares"]["negatif"])[:3]
    best = max(solid, key=lambda c: c["shares"]["positif"])
    out.append("#### Points chauds\n" + "\n".join(f"- {_line(c, 'negatif')}" for c in worst))
    out.append(f"#### Point fort\n{_line(best, 'positif')}.")
    gap = worst[0]["shares"]["negatif"] - share["negatif"]
    if gap >= 10:
        advice = f"Priorité à **{esc(worst[0]['city'])}** : sa part de négatifs dépasse la moyenne de {pct(gap)[:-2]} points. Lisez ses avis avant d'agir."
    else:
        advice = f"Les villes restent proches de la moyenne (écart maximal de {pct(max(gap, 0))[:-2]} points) : le problème paraît général plutôt que local."
    out.append(f"#### Recommandation\n{advice}")
    limits = []
    if small := len(cities) - len(solid):
        limits.append(f"{small} ville(s) sous {MIN_REVIEWS} avis ne sont pas classées")
    if demo_located:
        limits.append(f"{num(demo_located)} avis ont une ville attribuée au hasard pour la démonstration : ne tirez aucune conclusion géographique")
    if limits:
        out.append("#### Limites\n" + " ; ".join(limits) + ".")
    return "\n\n".join(out)
