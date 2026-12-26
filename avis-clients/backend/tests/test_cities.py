"""City capture (predict and CSV) and the per-city aggregation behind the world heatmap."""
from sqlalchemy import create_engine, inspect, text

from app.db import _ensure_columns
from app.services.geo import canonical_city
from app.config import _database_url


def test_city_names_are_normalised():
    assert canonical_city("  fes ") == "Fès"
    assert canonical_city("LONDON") == "Londres"
    assert canonical_city("الرباط") == "Rabat"
    assert canonical_city("Ville Inconnue") == "Ville Inconnue"
    assert canonical_city("  ") is None


def test_hosting_database_urls_use_psycopg():
    assert _database_url("postgres://u:p@h:1/d") == "postgresql+psycopg://u:p@h:1/d"
    assert _database_url("postgresql://u:p@h:1/d") == "postgresql+psycopg://u:p@h:1/d"
    assert _database_url("sqlite:///x.db") == "sqlite:///x.db"


def test_old_database_gets_the_city_column(tmp_path):
    eng = create_engine(f"sqlite:///{(tmp_path / 'old.db').as_posix()}")
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE reviews (id INTEGER PRIMARY KEY)"))
    _ensure_columns(eng)
    assert "city" in {c["name"] for c in inspect(eng).get_columns("reviews")}


def test_cities_are_captured_and_aggregated(client, analyst_h):
    client.post("/sentiment/predict", headers=analyst_h, json={"text": "terrible", "city": "casa"})
    csv = b"text,ville\nsuper,Casablanca\nbad,Paris\nok,Atlantide\nsans ville,\n"
    assert client.post("/sentiment/batch", headers=analyst_h, files={"file": ("r.csv", csv, "text/csv")}).status_code == 201
    body = client.get("/digital-twin/cities", headers=analyst_h).json()
    casa = body["cities"][0]
    assert (casa["city"], casa["country"], casa["total"]) == ("Casablanca", "Maroc", 2)
    assert casa["shares"] == {"positif": 50.0, "neutre": 0.0, "negatif": 50.0}
    assert (body["total_located"], body["without_city"], body["unmapped_city"], body["demo_located"]) == (3, 1, 1, 0)


def test_cities_require_authentication(client):
    assert client.get("/digital-twin/cities").status_code == 401


def test_demo_seed_only_fills_an_empty_database(client, analyst_h, monkeypatch):
    from app.routers import sentiment
    from app.services import demo
    from conftest import FakePredictor

    monkeypatch.setenv("SEED_DEMO", "1")
    assert demo.seed_if_empty(lambda _: FakePredictor(), sentiment._store) == 1800
    assert demo.seed_if_empty(lambda _: FakePredictor(), sentiment._store) == 0
    assert client.get("/digital-twin/cities", headers=analyst_h).json()["demo_located"] == 1800
