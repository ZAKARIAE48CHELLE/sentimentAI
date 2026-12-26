"""Builds reviews_cities.csv: real airline tweets and the hand-written Darija lexicon, with a city assigned AT RANDOM
for the heatmap demonstration (the texts were not written in those cities). Deterministic."""
import csv
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "nlp"))
import darija_seed  # noqa: E402

rng = random.Random(42)
WORLD = ["New York", "Los Angeles", "Chicago", "Boston", "San Francisco", "Toronto", "Montréal", "Mexico", "São Paulo",
         "Buenos Aires", "Londres", "Paris", "Madrid", "Berlin", "Rome", "Bruxelles", "Istanbul", "Le Caire", "Dubaï",
         "Mumbai", "Tokyo", "Singapour", "Sydney", "Johannesburg", "Lagos", "Dakar"]
MOROCCO = ["Casablanca", "Rabat", "Marrakech", "Fès", "Tanger", "Agadir", "Oujda", "Meknès"]

with open(HERE / "airline_tweets_real.csv", encoding="utf-8-sig", newline="") as f:
    tweets = rng.sample(list(csv.DictReader(f)), 1400)
rows = [{"text": t["text"], "date": t["date"], "city": rng.choice(WORLD)} for t in tweets]
dates = sorted({r["date"] for r in rows})
darija = rng.sample(darija_seed.make_rows("train", seed=1), 400)
rows += [{"text": d["text"], "date": rng.choice(dates), "city": rng.choice(MOROCCO)} for d in darija]
rng.shuffle(rows)
with open(HERE / "reviews_cities.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, ["text", "date", "city", "source", "product"])
    w.writeheader()
    w.writerows({**r, "source": "demo-villes", "product": "démonstration"} for r in rows)
print(len(rows), "rows")
