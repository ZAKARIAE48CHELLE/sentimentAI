"""Formatting, exports and the HTTP client."""
from datetime import date

import pytest
import requests

from avis_ui import client, fmt
from avis_ui.client import ApiError, clean_params
from avis_ui.twin.simulate import build_body


def test_french_numbers():
    assert fmt.num(1234567) == "1\u202f234\u202f567"
    assert fmt.dec(0.65) == "0,65"
    assert fmt.dec(100) == "100"
    assert fmt.dec(None) == "—"
    assert fmt.pct(12.5) == "12,50 %"
    assert fmt.ratio(0.873) == "87,3 %"
    assert (fmt.signed(3), fmt.signed(-3.5), fmt.signed(0)) == ("+3", "−3,5", "±0")
    assert fmt.delta_pp(-1.2) == "−1,20 pp"
    assert (fmt.p_value(0.0001), fmt.p_value(0.04)) == ("< 0,001", "0,04")


def test_dates_are_shown_in_the_given_time_zone():
    assert fmt.fmt_date("2026-01-01T23:30:00", "Africa/Casablanca") == "02/01/2026 00:30:00"
    assert fmt.fmt_date("2026-01-01T23:30:00Z") == "01/01/2026 23:30:00"
    assert fmt.fmt_date("2026-01-01T23:30:00Z", "Not/AZone") == "01/01/2026 23:30:00"
    assert fmt.fmt_date(None) == "—"


def test_user_text_cannot_inject_markdown():
    assert fmt.esc("**x** [a](b)\n:red[c]") == r"\*\*x\*\* \[a\]\(b\) \:red\[c\]"


def test_csv_export_neutralises_formulas_and_keeps_numbers():
    text = fmt.to_csv(["a", "b"], [["=1+1", -2.5], [None, "x"]]).decode("utf-8-sig")
    assert text == "a,b\n'=1+1,-2.5\n,x\n"


def test_empty_filters_are_not_sent():
    assert clean_params({"a": "", "b": None, "c": False, "d": 0, "e": "x"}) == {"d": 0, "e": "x"}


def test_api_error_messages():
    assert str(ApiError(503, {"detail": "x"})) == "Service NLP indisponible : x"
    assert str(ApiError(500, "not json")) == "Erreur 500"
    assert ApiError(422, {"detail": "d", "errors": [{"line": 2}]}).errors == [{"line": 2}]


def test_unreachable_server(monkeypatch):
    def refuse(*_, **__):
        raise requests.ConnectionError

    monkeypatch.setattr(client.requests, "request", refuse)
    with pytest.raises(ApiError, match="Serveur injoignable") as e:
        client.request("GET", "/x")
    assert e.value.status == 0


def test_simulation_body_leaves_out_the_granularity():
    body = build_body("add_reviews", {"label": "negatif", "percent": 10.0}, {"date_from": date(2026, 1, 2), "granularity": "day", "source": "web"}, " n ")
    assert body == {"type": "add_reviews", "date_from": "2026-01-02", "source": "web", "label": "negatif", "percent": 10.0, "name": "n"}


def _city(name, total, negative):
    return {"city": name, "country": "X", "total": total, "counts": {"positif": total - negative, "neutre": 0, "negatif": negative},
            "shares": {"positif": 100 * (total - negative) / total, "neutre": 0.0, "negatif": 100 * negative / total}}


def test_simulated_analyst_ranks_only_cities_with_enough_reviews():
    from avis_ui.twin.interpret import interpret

    reading = interpret([_city("Rouge", 100, 80), _city("Verte", 100, 10), _city("Rare", 2, 2)], demo_located=5)
    hot = reading.split("#### Points chauds")[1].split("####")[0]
    assert hot.index("Rouge") < hot.index("Verte") and "Rare" not in hot
    assert "Priorité à **Rouge**" in reading and "au hasard" in reading
    assert "rien à interpréter" in interpret([])


@pytest.mark.parametrize("zoom", ["Monde", "Maroc", "Europe"])
def test_morocco_is_drawn_as_one_country(zoom):
    from avis_ui.twin.heatmap import LAND, ZOOMS, figure

    shares = {"negatif": 50, "positif": 30, "neutre": 20}
    shape = figure([{"city": "Rabat", "country": "Maroc", "lat": 34.02, "lon": -6.84, "total": 3, "shares": shares}], "negatif", zoom).data[0]
    assert (shape.fill, shape.fillcolor) == ("toself", LAND)  # opaque and first: hides Plotly's Sahara border, stays under the cities
    assert (shape.lon[0], shape.lat[0]) == (shape.lon[-1], shape.lat[-1])
    assert min(shape.lat) < 21 and max(shape.lat) > 35  # Lagouira to Tangier
    assert not any(27.6 < lat < 27.7 and -13 < lon < -8.7 for lon, lat in zip(shape.lon, shape.lat))  # no point along that border
    (south, north), (west, east) = ZOOMS["Maroc"]
    assert south < min(shape.lat) and max(shape.lat) < north and west < min(shape.lon) and max(shape.lon) < east
