"""Offline gazetteer and per-city sentiment aggregation for the world heatmap. No geocoding service is called."""
import unicodedata
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from app import config
from app.models import Prediction, Review

DEMO_SOURCE = "demo-villes"  # cities of these rows are assigned for demonstration, see services/demo.py

# name: (country, latitude, longitude)
CITIES = {
    "Casablanca": ("Maroc", 33.57, -7.59), "Rabat": ("Maroc", 34.02, -6.84), "Marrakech": ("Maroc", 31.63, -8.00),
    "Fès": ("Maroc", 34.03, -5.00), "Tanger": ("Maroc", 35.76, -5.83), "Agadir": ("Maroc", 30.43, -9.60),
    "Oujda": ("Maroc", 34.68, -1.91), "Meknès": ("Maroc", 33.89, -5.55),
    "Alger": ("Algérie", 36.75, 3.06), "Tunis": ("Tunisie", 36.81, 10.18), "Le Caire": ("Égypte", 30.04, 31.24),
    "Dakar": ("Sénégal", 14.72, -17.47), "Lagos": ("Nigeria", 6.52, 3.38), "Johannesburg": ("Afrique du Sud", -26.20, 28.05),
    "Paris": ("France", 48.86, 2.35), "Lyon": ("France", 45.76, 4.84), "Marseille": ("France", 43.30, 5.37),
    "Londres": ("Royaume-Uni", 51.51, -0.13), "Madrid": ("Espagne", 40.42, -3.70), "Berlin": ("Allemagne", 52.52, 13.40),
    "Rome": ("Italie", 41.90, 12.50), "Bruxelles": ("Belgique", 50.85, 4.35), "Istanbul": ("Turquie", 41.01, 28.98),
    "Moscou": ("Russie", 55.76, 37.62), "Dubaï": ("Émirats arabes unis", 25.20, 55.27), "Riyad": ("Arabie saoudite", 24.71, 46.68),
    "Mumbai": ("Inde", 19.08, 72.88), "Delhi": ("Inde", 28.61, 77.21), "Pékin": ("Chine", 39.90, 116.41),
    "Tokyo": ("Japon", 35.68, 139.69), "Séoul": ("Corée du Sud", 37.57, 126.98), "Singapour": ("Singapour", 1.35, 103.82),
    "Sydney": ("Australie", -33.87, 151.21), "New York": ("États-Unis", 40.71, -74.01),
    "Los Angeles": ("États-Unis", 34.05, -118.24), "Chicago": ("États-Unis", 41.88, -87.63),
    "Boston": ("États-Unis", 42.36, -71.06), "San Francisco": ("États-Unis", 37.77, -122.42),
    "Montréal": ("Canada", 45.50, -73.57), "Toronto": ("Canada", 43.65, -79.38), "Mexico": ("Mexique", 19.43, -99.13),
    "São Paulo": ("Brésil", -23.55, -46.63), "Buenos Aires": ("Argentine", -34.60, -58.38),
}
ALIASES = {"casa": "Casablanca", "london": "Londres", "cairo": "Le Caire", "algiers": "Alger", "moscow": "Moscou",
           "dubai": "Dubaï", "riyadh": "Riyad", "beijing": "Pékin", "seoul": "Séoul", "singapore": "Singapour",
           "brussels": "Bruxelles", "tangier": "Tanger", "fez": "Fès", "mexico city": "Mexico", "nyc": "New York",
           "الدار البيضاء": "Casablanca", "الرباط": "Rabat", "مراكش": "Marrakech", "فاس": "Fès", "طنجة": "Tanger",
           "أكادير": "Agadir", "وجدة": "Oujda", "مكناس": "Meknès"}


def _key(name: str) -> str:
    decomposed = unicodedata.normalize("NFKD", name.strip().casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


_LOOKUP = {**{_key(c): c for c in CITIES}, **{_key(a): c for a, c in ALIASES.items()}}


def canonical_city(name: str | None) -> str | None:
    """Known cities get their canonical spelling; unknown names are kept as typed (stored, not mapped)."""
    if not name or not name.strip():
        return None
    return _LOOKUP.get(_key(name), name.strip())


def city_stats(db: Session, date_from: date | None = None, date_to: date | None = None, source: str | None = None,
               product: str | None = None) -> dict:
    q = select(Review.city, Review.source, Prediction.label).join(Prediction, Prediction.review_id == Review.id)
    if date_from:
        q = q.where(Review.period_date >= date_from)
    if date_to:
        q = q.where(Review.period_date <= date_to)
    if source:
        q = q.where(Review.source == source)
    if product:
        q = q.where(Review.product == product)
    counts: dict = {}
    without = unmapped = demo = 0
    for city, src, label in db.execute(q):
        if not city:
            without += 1
        elif city not in CITIES:
            unmapped += 1
        else:
            counts.setdefault(city, dict.fromkeys(config.LABELS, 0))[label] += 1
            demo += src == DEMO_SOURCE
    rows = []
    for city, c in counts.items():
        total = sum(c.values())
        country, lat, lon = CITIES[city]
        rows.append({"city": city, "country": country, "lat": lat, "lon": lon, "total": total, "counts": c,
                     "shares": {k: round(100 * v / total, 2) for k, v in c.items()}})
    rows.sort(key=lambda r: (-r["total"], r["city"]))
    return {"cities": rows, "total_located": sum(r["total"] for r in rows), "without_city": without,
            "unmapped_city": unmapped, "demo_located": demo}
